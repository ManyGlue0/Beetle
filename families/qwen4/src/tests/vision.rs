//! The image encoder against plain CPU code, and images in prompts.

use std::sync::Arc;

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_runtime::{Image, ImageReader, Input, Model, Placed, Prepared, Row};

use super::tiny::{D, FUSED, GRID, IMAGE_TOKEN, TinyFile, VISION, VOCAB};
use super::{GREEDY, close, noise, options, prompt};
use crate::engine::{Engine, Options};
use crate::vision::Vision;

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
    let (d, heads, hidden) = VISION;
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
    for l in 0..2 {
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

fn picture(width: usize, height: usize, seed: u64) -> Image {
    let rgb = noise(3 * width * height, seed).iter().map(|v| (v * 80.0 + 128.0).clamp(0.0, 255.0) as u8).collect();
    Image { width, height, rgb }
}

#[test]
fn the_encoder() {
    let (file, model) = (TinyFile::vision(), TinyFile::new(FUSED));
    let e = super::engine(&model, 64);
    let vision = Vision::load(e.gpu(), file.path(), e.config()).unwrap();
    let cpu = Cpu(file.open());
    for (width, height) in [(64, 64), (160, 96), (32, 256), (300, 170)] {
        let image = vision.reader.prepare(&picture(width, height, 3));
        let got = vision.encode(e.gpu(), &image).unwrap();
        assert_eq!(got.len(), image.tokens() * D);
        close(&format!("{width} x {height}"), &got, &encode(&cpu, &image), 1e-3);
    }
}

/// `before`, the image, and `after`.
fn with_image(e: &Engine, before: &[u32], image: &Image, after: &[u32]) -> Input {
    let image = Arc::new(e.images().unwrap().prepare(image));
    let tokens = [before, &vec![IMAGE_TOKEN; image.tokens()], after].concat();
    Input { tokens, images: vec![Placed { first: before.len(), image }] }
}

fn answer(e: &mut Engine, row: Row, input: &Input, n: usize) -> (usize, Vec<u32>, Vec<f32>) {
    let begun = e.begin(row, input, true, &mut |_| true).unwrap().unwrap();
    let logits = e.logits().unwrap();
    let mut tokens = vec![begun.token];
    while tokens.len() < n {
        e.decode(&[Row { most: n - tokens.len(), ..row }], &mut |_, token| {
            tokens.push(token);
            true
        })
        .unwrap();
    }
    (begun.reused, tokens, logits)
}

#[test]
fn images_in_prompts() {
    let (file, encoder) = (TinyFile::new(FUSED), TinyFile::vision());
    let load = |chunk, streams, drafts| {
        let images = Some(encoder.path().to_owned());
        super::load(&file, Options { images, streams, drafts: Some(drafts), ..options(chunk) })
    };
    let mut e = load(64, 1, 0);
    let text = prompt(60);
    let one = picture(160, 96, 1);
    let reddish = |(i, v): (usize, &u8)| if i % 3 == 0 { 255 } else { v / 4 };
    let other = Image { rgb: one.rgb.iter().enumerate().map(reddish).collect(), ..one };
    let input = with_image(&e, &text[..30], &one, &text[30..]);
    assert_eq!((input.len(), input.images[0].image.columns), (75, 5));
    let (_, first, want) = answer(&mut e, GREEDY, &input, 12);

    // the image over several chunks, and with a copy of its state for the next prompt
    for chunk in [7, 16, 33] {
        let mut e = load(chunk, 1, 0);
        close(&format!("chunks of {chunk}"), &answer(&mut e, GREEDY, &input, 1).2, &want, 0.05);
    }
    // the same prompt again, the same image twice, and the same places with another image
    assert_eq!(answer(&mut e, GREEDY, &input, 12), (75, first.clone(), want.clone()));
    let mut longer = input.clone();
    longer.extend(first[..11].to_vec().into());
    longer.extend(with_image(&e, &text[..3], &other, &text[..9]));
    let (reused, _, after) = answer(&mut e, GREEDY, &longer, 1);
    // the prompt and all of the answer but its last token
    assert_eq!(reused, 75 + 11);
    close("a second image", &after, &answer(&mut load(64, 1, 0), GREEDY, &longer, 1).2, 0.05);
    let changed = with_image(&e, &text[..30], &other, &text[30..]);
    assert_eq!(e.reusable(0, &changed), 0);
    assert_eq!(answer(&mut e, GREEDY, &changed, 1).0, 0);
    let [a, b] = [&one, &other].map(|image| with_image(&e, &text[..30], image, &text[..1]));
    let [a, b] = [a, b].map(|input| answer(&mut e, GREEDY, &input, 1).2);
    let difference = super::error(&a, &b);
    assert!(difference > 0.05, "the image hardly matters: {difference}");
    // text alone, with the rope as if there had never been an image
    let plain: Input = text[..].into();
    let alone = answer(&mut super::engine(&file, 64), GREEDY, &plain, 1).2;
    assert_eq!(answer(&mut e, GREEDY, &plain, 1).2, alone);

    // streams with images of their own, and drafts
    let mut e = load(64, 2, 2);
    let rows = [0, 1].map(|stream| Row { stream, ..GREEDY });
    let mut got = [&input, &changed].map(|_| Vec::new());
    for (i, input) in [&input, &changed].into_iter().enumerate() {
        got[i].push(e.begin(rows[i], input, true, &mut |_| true).unwrap().unwrap().token);
    }
    while got.iter().any(|got| got.len() < 12) {
        e.decode(&rows, &mut |i, token| {
            got[i].push(token);
            true
        })
        .unwrap();
    }
    for (got, input) in got.iter().zip([&input, &changed]) {
        // read as one prompt, every token has to be a good choice after the ones before it
        let mut e = load(64, 1, 0);
        for n in [0, 5, 11] {
            let mut so_far = input.clone();
            so_far.extend(got[..n].into());
            let logits = answer(&mut e, GREEDY, &so_far, 1).2;
            let size = logits.iter().fold(0f32, |m, v| m.max(v.abs()));
            let best = logits.iter().copied().fold(f32::MIN, f32::max);
            assert!(best - logits[got[n] as usize] <= 0.05 * size, "token {n}");
        }
    }

    // places that do not fit
    let mut wrong = input.clone();
    wrong.images[0].first += 1;
    assert!(e.begin(GREEDY, &wrong, true, &mut |_| true).is_err());
    assert!(super::engine(&file, 64).begin(GREEDY, &input, true, &mut |_| true).is_err());
    assert!(VOCAB > IMAGE_TOKEN as usize);
}
