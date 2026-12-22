//! The encoder against plain CPU code, on a small model with random weights.

use std::path::PathBuf;

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Image, ImageReader, Prepared};
use monopoly_vision::Vision;
use monopoly_vision::tiny::{self, GRID, LAYERS, SIZE};

/// Values of an embedding of the text model.
const WIDTH: usize = 96;

struct Cpu(Gguf);

impl Cpu {
    fn values(&self, name: &str) -> Vec<f32> {
        let t = self.0.require(name).unwrap();
        dequant_row(t.ty.id(), self.0.data(t), t.n_elements() as usize)
    }

    fn linear(&self, name: &str, x: &[f32], k: usize) -> Vec<f32> {
        let (w, bias) = (self.values(&format!("{name}.weight")), self.values(&format!("{name}.bias")));
        product(&w, x, k).iter().zip(bias.iter().cycle()).map(|(v, b)| v + b).collect()
    }

    fn norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let (w, bias) = (self.values(&format!("{name}.weight")), self.values(&format!("{name}.bias")));
        let row = |x: &[f32]| {
            let n = x.len() as f32;
            let mean = x.iter().sum::<f32>() / n;
            let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n + 1e-6).sqrt();
            x.iter().zip(&w).zip(&bias).map(|((v, w), b)| (v - mean) / deviation * w + b).collect::<Vec<_>>()
        };
        x.chunks(w.len()).flat_map(row).collect()
    }
}

/// Every row of `x` times every row of `w`.
fn product(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    x.chunks(k).flat_map(|x| w.chunks(k).map(move |w| dot(w, x))).collect()
}

/// The error function, by its series.
fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn encode(m: &Cpu, image: &Prepared) -> Vec<f32> {
    let (d, heads, hidden) = SIZE;
    let head = d / heads;
    let (columns, rows) = (image.width / 16, image.height / 16);
    // the patches of a token follow each other
    let places: Vec<(usize, usize)> = (0..rows * columns)
        .map(|i| {
            let (token, y, x) = (i / 4, i / 2 % 2, i % 2);
            (token / (columns / 2) * 2 + y, token % (columns / 2) * 2 + x)
        })
        .collect();
    let mut patches = Vec::new();
    for &(row, column) in &places {
        for i in 0..3 * 16 * 16 {
            let (channel, y, x) = (i / 256, i / 16 % 16, i % 16);
            let pixel = (row * 16 + y) * image.width + column * 16 + x;
            patches.push(image.pixels[channel * image.width * image.height + pixel]);
        }
    }
    let mut x = m.linear("v.patch_embd", &patches, 768);
    let second = product(&m.values("v.patch_embd.weight.1"), &patches, 768);
    x.iter_mut().zip(second).for_each(|(x, v)| *x += v);
    let grid = m.values("v.position_embd.weight");
    for (x, &(row, column)) in x.chunks_mut(d).zip(&places) {
        let place = |i: usize, n: usize| i as f32 * (GRID - 1) as f32 / (n - 1) as f32;
        let (y, c) = (place(row, rows), place(column, columns));
        for gy in 0..GRID {
            for gx in 0..GRID {
                let near = |at: f32, g: usize| (1.0 - (at - g as f32).abs()).max(0.0);
                let weight = near(y, gy) * near(c, gx);
                x.iter_mut().zip(&grid[(gy * GRID + gx) * d..]).for_each(|(x, g)| *x += weight * g);
            }
        }
    }
    for l in 0..LAYERS {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        let mut qkv = m.linear(&name("attn_qkv"), &m.norm(&name("ln1"), &x), d);
        for (row, &(y, c)) in qkv.chunks_mut(3 * d).zip(&places) {
            for h in row[..2 * d].chunks_mut(head) {
                for i in 0..head / 2 {
                    let quarter = head / 4;
                    let place = if i < quarter { y } else { c } as f32;
                    let angle = place * 10000f32.powf(-((i % quarter) as f32) * 4.0 / head as f32);
                    let (a, b) = (h[i], h[i + head / 2]);
                    h[i] = a * angle.cos() - b * angle.sin();
                    h[i + head / 2] = a * angle.sin() + b * angle.cos();
                }
            }
        }
        let mut out = vec![0f32; x.len()];
        for (t, out) in out.chunks_mut(d).enumerate() {
            for h in 0..heads {
                let part = |t: usize, which: usize| &qkv[(t * 3 + which) * d + h * head..][..head];
                let score = |s: usize| {
                    let dot: f32 = part(t, 0).iter().zip(part(s, 1)).map(|(q, k)| q * k).sum();
                    dot / (head as f32).sqrt()
                };
                let scores: Vec<f32> = (0..places.len()).map(score).collect();
                let most = scores.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - most).exp()).sum();
                for (s, score) in scores.iter().enumerate() {
                    let weight = (score - most).exp() / sum;
                    out[h * head..][..head].iter_mut().zip(part(s, 2)).for_each(|(o, v)| *o += weight * v);
                }
            }
        }
        x.iter_mut().zip(m.linear(&name("attn_out"), &out, d)).for_each(|(x, v)| *x += v);
        let mut inner = m.linear(&name("ffn_up"), &m.norm(&name("ln2"), &x), d);
        let gelu = |v: f32| 0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh());
        inner.iter_mut().for_each(|v| *v = gelu(*v));
        x.iter_mut().zip(m.linear(&name("ffn_down"), &inner, hidden)).for_each(|(x, v)| *x += v);
    }
    let mut joined = m.linear("mm.0", &m.norm("v.post_ln", &x), 4 * d);
    joined.iter_mut().for_each(|v| *v *= 0.5 * (1.0 + erf(f64::from(*v) / 2f64.sqrt()) as f32));
    m.linear("mm.2", &joined, 4 * d)
}

#[test]
fn the_encoder() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-vision.gguf");
    tiny::write(&path, WIDTH).unwrap();
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let vision = Vision::load(&gpu, &path, 1, WIDTH).unwrap();
    let cpu = Cpu(Gguf::open(&path).unwrap());
    let mut rng = Rng::new(3);
    for (width, height) in [(64, 64), (160, 96), (32, 256), (300, 170)] {
        let rgb = (0..3 * width * height).map(|_| (rng.uniform() * 256.0) as u8).collect();
        let image = vision.reader.prepare(&Image { width, height, rgb });
        let (got, want) = (vision.encode(&gpu, &image).unwrap(), encode(&cpu, &image));
        assert_eq!((got.len(), want.len()), (image.tokens() * WIDTH, image.tokens() * WIDTH));
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-3 * size, "{width} x {height}, value {i}: {a} for {b}");
        }
    }
}
