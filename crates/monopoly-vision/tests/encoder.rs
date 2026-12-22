//! The encoder against plain CPU code, on a small model with random weights.

use std::path::{Path, PathBuf};

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Image, ImageReader, Prepared};
use monopoly_vision::tiny::{self, INKLING, MUSE, QWEN3, Tiny};
use monopoly_vision::{Home, Vision};

/// Values of an embedding of the text model.
const WIDTH: usize = 96;

struct Cpu(Gguf);

impl Cpu {
    fn values(&self, name: &str) -> Vec<f32> {
        let t = self.0.require(name).unwrap();
        dequant_row(t.ty.id(), self.0.data(t), t.n_elements() as usize)
    }

    fn linear(&self, name: &str, x: &[f32], k: usize) -> Vec<f32> {
        let w = self.values(&format!("{name}.weight"));
        let bias = format!("{name}.bias");
        let bias = self.0.tensor(&bias).map_or(vec![0.0; w.len() / k], |_| self.values(&bias));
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

fn encode(m: &Cpu, tiny: &Tiny, image: &Prepared) -> Vec<f32> {
    let &Tiny { d, heads, hidden, layers, grid, patch, .. } = tiny;
    let [muse, qwen] = [MUSE, QWEN3].map(|t| t.name == tiny.name);
    let inkling = !muse && !qwen;
    let head = d / heads;
    let (columns, rows) = (image.width / patch, image.height / patch);
    // the patches of a token follow each other
    let places: Vec<(usize, usize)> = (0..rows * columns)
        .map(|i| {
            let (token, y, x) = (i / 4, i / 2 % 2, i % 2);
            (token / (columns / 2) * 2 + y, token % (columns / 2) * 2 + x)
        })
        .collect();
    let (area, pixels) = (patch * patch, 3 * patch * patch);
    let mut patches = Vec::new();
    for &(row, column) in &places {
        for i in 0..pixels {
            let (channel, y, x) = (i / area, i / patch % patch, i % patch);
            let pixel = (row * patch + y) * image.width + column * patch + x;
            patches.push(image.pixels[channel * image.width * image.height + pixel]);
        }
    }
    let mut x = m.linear("v.patch_embd", &patches, pixels);
    if !inkling {
        let second = product(&m.values("v.patch_embd.weight.1"), &patches, pixels);
        x.iter_mut().zip(second).for_each(|(x, v)| *x += v);
    }
    let table = m.values("v.position_embd.weight");
    for (x, &(row, column)) in x.chunks_mut(d).zip(&places) {
        let place = |i: usize, n: usize| match qwen {
            false => ((i as f32 + 0.5) * grid as f32 / n as f32 - 0.5).clamp(0.0, (grid - 1) as f32),
            true => i as f32 * (grid - 1) as f32 / (n - 1) as f32,
        };
        let (y, c) = (place(row, rows), place(column, columns));
        for gy in 0..grid {
            for gx in 0..grid {
                let near = |at: f32, g: usize| (1.0 - (at - g as f32).abs()).max(0.0);
                let weight = near(y, gy) * near(c, gx);
                x.iter_mut().zip(&table[(gy * grid + gx) * d..]).for_each(|(x, g)| *x += weight * g);
            }
        }
    }
    // where each row is, counted from 1; the row for the whole image is at 0
    let mut at: Vec<_> = places.iter().map(|&(y, c)| (y + 1, c + 1)).collect();
    if inkling {
        let [whole, place] = ["v.class_embd", "v.class_position_embd.weight"].map(|name| m.values(name));
        x.splice(0..0, whole.iter().zip(place).map(|(a, b)| a + b));
        at.insert(0, (0, 0));
    }
    if !qwen {
        x = m.norm("v.pre_ln", &x);
    }
    let erf_gelu = |v: f32| v * 0.5 * (1.0 + erf(f64::from(v) / 2f64.sqrt()) as f32);
    let tanh_gelu = |v: f32| 0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh());
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        let normed = m.norm(&name("ln1"), &x);
        let [mut q, mut k, v] = match qwen {
            false => ["attn_q", "attn_k", "attn_v"].map(|s| m.linear(&name(s), &normed, d)),
            true => {
                let all = m.linear(&name("attn_qkv"), &normed, d);
                [0, 1, 2].map(|i| all.chunks(3 * d).flat_map(|row| &row[i * d..][..d]).copied().collect())
            }
        };
        for values in [&mut q, &mut k] {
            for (row, &(y, c)) in values.chunks_mut(d).zip(&at) {
                for h in row.chunks_mut(head) {
                    for i in 0..head / 2 {
                        let quarter = head / 4;
                        // Qwen counts from 0, the rows first; the others have pairs of neighbours, the columns first
                        let (place, one, other) = match qwen {
                            false => (if i < quarter { c } else { y }, 2 * i, 2 * i + 1),
                            true => (if i < quarter { y - 1 } else { c - 1 }, i, i + head / 2),
                        };
                        let angle = place as f32 * 10000f32.powf(-((i % quarter) as f32) * 4.0 / head as f32);
                        let (a, b) = (h[one], h[other]);
                        h[one] = a * angle.cos() - b * angle.sin();
                        h[other] = a * angle.sin() + b * angle.cos();
                    }
                }
            }
        }
        // the tokens a patch sees
        let windows = muse && (l + 1) % 4 != 0 && l + 1 != layers;
        let window = |t: usize| if windows { (places[t].0 / grid, places[t].1 / grid) } else { (0, 0) };
        let mut out = vec![0f32; x.len()];
        for (t, out) in out.chunks_mut(d).enumerate() {
            let seen: Vec<usize> = (0..at.len()).filter(|&s| window(s) == window(t)).collect();
            for h in 0..heads {
                let part = |values: &[f32], t: usize| values[t * d + h * head..][..head].to_vec();
                let query = part(&q, t);
                let score = |&s: &usize| {
                    let dot: f32 = query.iter().zip(part(&k, s)).map(|(q, k)| q * k).sum();
                    dot / (head as f32).sqrt()
                };
                let scores: Vec<f32> = seen.iter().map(score).collect();
                let most = scores.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - most).exp()).sum();
                for (&s, score) in seen.iter().zip(&scores) {
                    let weight = (score - most).exp() / sum;
                    out[h * head..][..head].iter_mut().zip(part(&v, s)).for_each(|(o, v)| *o += weight * v);
                }
            }
        }
        // how much of an output is added
        let scale = |s: &str| if inkling { m.values(&name(s)) } else { vec![1.0; d] };
        let add = |x: &mut [f32], more: Vec<f32>, s: &str| {
            x.iter_mut().zip(more).zip(scale(s).iter().cycle()).for_each(|((x, v), s)| *x += s * v);
        };
        add(&mut x, m.linear(&name("attn_out"), &out, d), "ls1.weight");
        let mut inner = m.linear(&name("ffn_up"), &m.norm(&name("ln2"), &x), d);
        inner.iter_mut().for_each(|v| *v = if qwen { tanh_gelu(*v) } else { erf_gelu(*v) });
        add(&mut x, m.linear(&name("ffn_down"), &inner, hidden), "ls2.weight");
    }
    if inkling {
        let joined = m.linear("mm.1", &x[d..], 4 * d).into_iter().map(erf_gelu).collect::<Vec<_>>();
        return m.linear("mm.2", &joined, 4 * d);
    }
    let x = m.norm("v.post_ln", &x);
    if qwen {
        let mut joined = m.linear("mm.0", &x, 4 * d);
        joined.iter_mut().for_each(|v| *v = erf_gelu(*v));
        return m.linear("mm.2", &joined, 4 * d);
    }
    // the first value of each patch, the second one of each, ...
    let mut x: Vec<f32> = x.chunks(4 * d).flat_map(|t| (0..4 * d).map(|i| t[i % 4 * d + i / 4])).collect();
    for (name, k) in [("mm.0", 4 * d), ("mm.1", 3 * d)] {
        x = m.linear(name, &x, k).into_iter().map(erf_gelu).collect();
    }
    m.linear("mm.2", &x, 2 * d)
}

fn check(name: &str, tiny: &Tiny, home: Home, limit: f32) {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    tiny::write(&path, tiny, WIDTH).unwrap();
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let vision = Vision::load(&gpu, &path, 1, WIDTH, home).unwrap();
    let cpu = Cpu(Gguf::open(&path).unwrap());
    let mut rng = Rng::new(3);
    for (width, height) in [(64, 64), (160, 96), (32, 256), (300, 170)] {
        let rgb = (0..3 * width * height).map(|_| (rng.uniform() * 256.0) as u8).collect();
        let image = vision.reader.prepare(&Image { width, height, rgb });
        let (got, want) = (vision.encode(&gpu, &image).unwrap(), encode(&cpu, tiny, &image));
        assert_eq!((got.len(), want.len()), (image.tokens() * WIDTH, image.tokens() * WIDTH));
        let size = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        let apart = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / size;
        println!("{width} x {height}: {apart:.1e} apart");
        // with 11 bits per value, and more of a difference after every block
        assert!(apart <= limit, "{width} x {height}: {apart} apart");
    }
}

#[test]
fn qwen3() {
    check("small-qwen3-vision.gguf", &QWEN3, Home::Vram, 1e-2);
}

#[test]
fn muse() {
    check("small-muse-vision.gguf", &MUSE, Home::Vram, 5e-2);
}

#[test]
fn inkling() {
    check("small-inkling-vision.gguf", &INKLING, Home::Vram, 1e-2);
}

#[test]
fn from_ram() {
    check("small-ram-vision.gguf", &MUSE, Home::Ram, 5e-2);
}

/// The kernels' times for an image: `ENCODER=mmproj.gguf WIDTH=6656 SIDE=900 cargo test ... -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement of a real encoder"]
fn speed() {
    let number = |name: &str, usual: usize| std::env::var(name).map_or(usual, |v| v.parse().unwrap());
    let path = PathBuf::from(std::env::var("ENCODER").expect("ENCODER names no file"));
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let home = if number("RAM", 0) == 0 { Home::Vram } else { Home::Ram };
    let vision = Vision::load(&gpu, &path, 1, number("WIDTH", 2048), home).unwrap();
    let side = number("SIDE", 900);
    let image = vision.reader.prepare(&Image { width: side, height: side, rgb: vec![128; 3 * side * side] });
    for _ in 0..3 {
        let start = std::time::Instant::now();
        vision.encode(&gpu, &image).unwrap();
        println!("{} tokens in {:.0} ms", image.tokens(), start.elapsed().as_secs_f64() * 1e3);
    }
    gpu.profile_start();
    vision.encode(&gpu, &image).unwrap();
    println!("{:#?}", gpu.profile_stop().unwrap());
}

/// Prints what `inkling visiontest` of InklingEngine and llama.cpp's `llama-mtmd-debug --image rainbow` print.
#[test]
#[ignore = "needs an image encoder and a GPU"]
fn rainbow() {
    const N: usize = 400;
    const WIDTH: usize = 2304;
    let path = std::env::var("ENCODER").expect("ENCODER names an mmproj file");
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let vision = Vision::load(&gpu, Path::new(&path), 1, WIDTH, Home::Vram).unwrap();
    let color = |i: usize| {
        let center = N as f32 / 2.0;
        let (dx, dy) = ((i % N) as f32 - center, (i / N) as f32 - center);
        let hue = (dy.atan2(dx) / (2.0 * 3.14159265)).rem_euclid(1.0) * 6.0;
        let s = ((dx * dx + dy * dy).sqrt() / (2.0 * center * center).sqrt()).min(1.0);
        let f = hue.fract();
        let (p, q, t) = (1.0 - s, 1.0 - s * f, 1.0 - s * (1.0 - f));
        [[1.0, t, p], [q, 1.0, p], [p, 1.0, t], [p, q, 1.0], [t, p, 1.0], [1.0, p, q]][hue as usize % 6]
    };
    let pixels = (0..3).flat_map(|c| (0..N * N).map(move |i| color(i)[c])).collect();
    let image = Prepared { width: N, height: N, pixels, columns: N / 40, rows: N / 40, hash: 0 };
    let rows = vision.encode(&gpu, &image).unwrap();
    for i in [0, 1, 2, 97, 98, 99] {
        let r = &rows[i * WIDTH..][..WIDTH];
        println!("{:.4?} ... {:.4?}", &r[..3], &r[WIDTH - 3..]);
    }
    println!("sum = {:.6}", rows.iter().map(|&v| f64::from(v)).sum::<f64>());
    for side in [640, 1280, 2560] {
        let image = vision.reader.prepare(&Image { width: side, height: side, rgb: vec![128; 3 * side * side] });
        vision.encode(&gpu, &image).unwrap();
        let start = std::time::Instant::now();
        vision.encode(&gpu, &image).unwrap();
        println!("{side} x {side}: {} tokens in {:.1} ms", image.tokens(), start.elapsed().as_secs_f64() * 1e3);
    }
}
