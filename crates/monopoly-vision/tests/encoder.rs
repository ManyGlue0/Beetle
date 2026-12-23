//! The encoder against plain CPU code, on a small model with random weights.

use std::path::{Path, PathBuf};

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Image, ImageReader, Prepared};
use monopoly_vision::tiny::{self, GEMMA, GEMMA_12B, INKLING, LFM2, LFM3, MUSE, MUSE_1, PIXTRAL, QWEN3, Tiny};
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

    /// With a bias a LayerNorm, and without one only the root mean square.
    fn norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let (w, bias) = (self.values(&format!("{name}.weight")), format!("{name}.bias"));
        let rms = self.0.tensor(&bias).is_none();
        let bias = if rms { vec![0.0; w.len()] } else { self.values(&bias) };
        let row = |x: &[f32]| {
            let n = x.len() as f32;
            let mean = if rms { 0.0 } else { x.iter().sum::<f32>() / n };
            let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n + 1e-6).sqrt();
            x.iter().zip(&w).zip(&bias).map(|((v, w), b)| (v - mean) / deviation * w + b).collect::<Vec<_>>()
        };
        x.chunks(w.len()).flat_map(row).collect()
    }
}

/// The places of the patches in rows and columns, where those of a token of two by two follow each other.
fn by_token(columns: usize, rows: usize) -> Vec<(usize, usize)> {
    let place = |i: usize| {
        let (token, y, x) = (i / 4, i / 2 % 2, i % 2);
        (token / (columns / 2) * 2 + y, token % (columns / 2) * 2 + x)
    };
    (0..rows * columns).map(place).collect()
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
    let [muse, qwen, inkling, lfm2, lfm3] = [MUSE, QWEN3, INKLING, LFM2, LFM3].map(|t| t.name == tiny.name);
    let lying = tiny.name == MUSE_1.name;
    let muse = muse || lying;
    let head = d / heads;
    let (columns, rows) = (image.width / patch, image.height / patch);
    let places = by_token(columns, rows);
    let (area, pixels) = (patch * patch, 3 * patch * patch);
    let patches = |frame: &[f32]| {
        let mut patches = Vec::new();
        for &(row, column) in &places {
            for i in 0..pixels {
                let (channel, y, x) = (i / area, i / patch % patch, i % patch);
                let pixel = (row * patch + y) * image.width + column * patch + x;
                patches.push(frame[channel * image.width * image.height + pixel]);
            }
        }
        patches
    };
    // an image is the same frame twice
    let mut frames = image.pixels.chunks(3 * image.width * image.height);
    let first = frames.next().unwrap();
    let mut x = m.linear("v.patch_embd", &patches(first), pixels);
    if !inkling && !lfm2 {
        let second = patches(frames.next().unwrap_or(first));
        let second = product(&m.values("v.patch_embd.weight.1"), &second, pixels);
        x.iter_mut().zip(second).for_each(|(x, v)| *x += v);
    }
    let table = if lfm3 { Vec::new() } else { m.values("v.position_embd.weight") };
    for (x, &(row, column)) in x.chunks_mut(d).zip(&places) {
        // as if the image were on its side, and its patches in the same order
        let (row, column, rows, columns) = match (lying, row * columns + column) {
            (true, at) => (at / rows, at % rows, columns, rows),
            _ => (row, column, rows, columns),
        };
        // how much each place of the grid adds
        let smooth = |i: usize, n: usize| {
            let scale = grid as f32 / n as f32;
            let near = move |g: usize| (1.0 - (g as f32 + 0.5 - (i as f32 + 0.5) * scale).abs() / scale.max(1.0)).max(0.0);
            let all: f32 = (0..grid).map(near).sum();
            move |g: usize| near(g) / all
        };
        let (smooth_y, smooth_x) = (smooth(row, rows), smooth(column, columns));
        let place = |i: usize, n: usize| match qwen {
            false => ((i as f32 + 0.5) * grid as f32 / n as f32 - 0.5).clamp(0.0, (grid - 1) as f32),
            true => i as f32 * (grid - 1) as f32 / (n - 1) as f32,
        };
        let (y, c) = (place(row, rows), place(column, columns));
        for gy in 0..grid {
            for gx in 0..grid {
                let near = |at: f32, g: usize| (1.0 - (at - g as f32).abs()).max(0.0);
                let weight = if lfm2 { smooth_y(gy) * smooth_x(gx) } else { near(y, gy) * near(c, gx) };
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
    if muse || inkling {
        x = m.norm("v.pre_ln", &x);
    } else if lfm3 {
        x = m.norm("v.embedding_norm", &x);
    }
    let rows_first = qwen || lfm3;
    let base = if lfm3 { 1e6f32 } else { 1e4 };
    let erf_gelu = |v: f32| v * 0.5 * (1.0 + erf(f64::from(v) / 2f64.sqrt()) as f32);
    let tanh_gelu = |v: f32| 0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh());
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        let normed = m.norm(&name("ln1"), &x);
        let up = |x: &[f32]| {
            let mut up = m.linear(&name("ffn_up"), x, d);
            if !lfm3 {
                up.iter_mut().for_each(|v| *v = if qwen || lfm2 { tanh_gelu(*v) } else { erf_gelu(*v) });
                return up;
            }
            let gate = m.linear(&name("ffn_gate"), x, d);
            up.iter().zip(gate).map(|(up, g)| up * g / (1.0 + (-g).exp())).collect()
        };
        if lfm3 && l % 2 == 0 {
            let abc = m.linear(&name("conv2d_in_proj"), &normed, d);
            let part = |t: usize, i: usize, which: usize| abc[(3 * t + which) * d + i];
            let w = m.values(&name("conv2d_spatial.weight"));
            let mut out = vec![0f32; x.len()];
            for (t, &(y, c)) in places.iter().enumerate() {
                for (s, &(sy, sx)) in places.iter().enumerate().filter(|(_, s)| s.0.abs_diff(y) < 2 && s.1.abs_diff(c) < 2) {
                    let at = (sy + 1 - y) * 3 + sx + 1 - c;
                    (0..d).for_each(|i| out[t * d + i] += w[i * 9 + at] * part(s, i, 0) * part(s, i, 2) * part(t, i, 1));
                }
            }
            let more = m.linear(&name("conv2d_out_proj"), &out, d);
            x.iter_mut().zip(more).for_each(|(x, v)| *x += v);
            let more = m.linear(&name("ffn_down"), &up(&m.norm(&name("ln2"), &x)), hidden);
            x.iter_mut().zip(more).for_each(|(x, v)| *x += v);
            continue;
        }
        let [mut q, mut k, mut v] = match qwen {
            false => ["attn_q", "attn_k", "attn_v"].map(|s| m.linear(&name(s), &normed, d)),
            true => {
                let all = m.linear(&name("attn_qkv"), &normed, d);
                [0, 1, 2].map(|i| all.chunks(3 * d).flat_map(|row| &row[i * d..][..d]).copied().collect())
            }
        };
        if lfm3 {
            // one head of keys and values for both
            [k, v] = [k, v].map(|own| own.chunks(head).flat_map(|h| h.repeat(heads)).collect());
            q = m.norm(&name("attn_q_norm"), &q);
            k = m.norm(&name("attn_k_norm"), &k);
        }
        for values in [&mut q, &mut k] {
            if lfm2 {
                continue;
            }
            for (row, &(y, c)) in values.chunks_mut(d).zip(&at) {
                for h in row.chunks_mut(head) {
                    for i in 0..head / 2 {
                        let quarter = head / 4;
                        // Qwen and LFM3 count from 0, the rows first; the others have pairs of neighbours, the columns
                        // first
                        let (place, one, other) = match rows_first {
                            false => (if i < quarter { c } else { y }, 2 * i, 2 * i + 1),
                            true => (if i < quarter { y - 1 } else { c - 1 }, i, i + head / 2),
                        };
                        let angle = place as f32 * base.powf(-((i % quarter) as f32) * 4.0 / head as f32);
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
        let inner = up(&m.norm(&name("ln2"), &x));
        add(&mut x, m.linear(&name("ffn_down"), &inner, hidden), "ls2.weight");
    }
    if inkling {
        let joined = m.linear("mm.1", &x[d..], 4 * d).into_iter().map(erf_gelu).collect::<Vec<_>>();
        return m.linear("mm.2", &joined, 4 * d);
    }
    if lfm2 {
        let x = m.norm("mm.input_norm", &m.norm("v.post_ln", &x));
        let joined = m.linear("mm.1", &x, 4 * d).into_iter().map(tanh_gelu).collect::<Vec<_>>();
        return m.linear("mm.2", &joined, 4 * d);
    }
    let mut x = m.norm(if lfm3 { "mm.input_norm" } else { "v.post_ln" }, &x);
    if columns == 4 * image.columns {
        // the mean of two by two patches takes the place of a patch
        let mean = |(row, column): (usize, usize)| {
            let is_near = |i: &usize| (places[*i].0 / 2, places[*i].1 / 2) == (row, column);
            let near: Vec<usize> = (0..places.len()).filter(is_near).collect();
            let x = &x;
            (0..d).map(move |i| near.iter().map(|at| x[at * d + i]).sum::<f32>() / 4.0)
        };
        x = by_token(columns / 2, rows / 2).into_iter().flat_map(mean).collect();
    }
    if qwen || lfm3 {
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

/// The encoder of Mistral.
fn encode_pixtral(m: &Cpu, tiny: &Tiny, image: &Prepared) -> Vec<f32> {
    let &Tiny { d, heads, hidden, layers, patch, .. } = tiny;
    let (head, columns, rows) = (d / heads, image.width / patch, image.height / patch);
    let area = patch * patch;
    let mut patches = Vec::new();
    // row by row, and not token by token
    for (row, column) in (0..rows * columns).map(|i| (i / columns, i % columns)) {
        for i in 0..3 * area {
            let (y, x) = (row * patch + i / patch % patch, column * patch + i % patch);
            patches.push(image.pixels[(i / area * image.height + y) * image.width + x]);
        }
    }
    let mut x = m.norm("v.pre_ln", &m.linear("v.patch_embd", &patches, 3 * area));
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        let normed = m.norm(&name("ln1"), &x);
        let [mut q, mut k, v] = ["attn_q", "attn_k", "attn_v"].map(|s| m.linear(&name(s), &normed, d));
        for values in [&mut q, &mut k] {
            for (t, row) in values.chunks_mut(d).enumerate() {
                for (i, pair) in row.chunks_mut(2).enumerate() {
                    // the pairs of a head: half of them for the row, with every second frequency, then for the column
                    // with the ones between
                    let (i, quarter) = (i % (head / 2), head / 4);
                    let (place, step) = match i < quarter {
                        true => (t / columns, 2 * i),
                        false => (t % columns, 2 * (i - quarter) + 1),
                    };
                    let angle = place as f32 * 1e4f32.powf(-2.0 * step as f32 / head as f32);
                    let (a, b) = (pair[0], pair[1]);
                    pair[0] = a * angle.cos() - b * angle.sin();
                    pair[1] = a * angle.sin() + b * angle.cos();
                }
            }
        }
        let mut out = vec![0f32; x.len()];
        for (t, out) in out.chunks_mut(d).enumerate() {
            for h in (0..d).step_by(head) {
                let part = |values: &[f32], t: usize| values[t * d + h..][..head].to_vec();
                let query = part(&q, t);
                let dot = |s: usize| query.iter().zip(part(&k, s)).map(|(q, k)| q * k).sum::<f32>();
                let scores: Vec<f32> = (0..rows * columns).map(|s| dot(s) / (head as f32).sqrt()).collect();
                let most = scores.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - most).exp()).sum();
                for (s, score) in scores.iter().enumerate() {
                    let weight = (score - most).exp() / sum;
                    out[h..][..head].iter_mut().zip(part(&v, s)).for_each(|(o, v)| *o += weight * v);
                }
            }
        }
        x.iter_mut().zip(m.linear(&name("attn_out"), &out, d)).for_each(|(x, v)| *x += v);
        let normed = m.norm(&name("ln2"), &x);
        let [gate, up] = ["ffn_gate", "ffn_up"].map(|s| m.linear(&name(s), &normed, d));
        let inner: Vec<f32> = up.iter().zip(gate).map(|(up, g)| up * g / (1.0 + (-g).exp())).collect();
        x.iter_mut().zip(m.linear(&name("ffn_down"), &inner, hidden)).for_each(|(x, v)| *x += v);
    }
    let x = m.norm("mm.input_norm", &x);
    let mut out = Vec::new();
    for row in (0..rows).step_by(2) {
        if row > 0 {
            out.extend(m.values("v.token_embd.img_break"));
        }
        for column in (0..columns).step_by(2) {
            let corner = row * columns + column;
            let token = [corner, corner + 1, corner + columns, corner + columns + 1];
            let joined: Vec<f32> = (0..4 * d).map(|i| x[token[i % 4] * d + i / 4]).collect();
            let mut inner = m.linear("mm.1", &m.linear("mm.patch_merger", &joined, 4 * d), d);
            let tanh = |v: f32| ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh();
            inner.iter_mut().for_each(|v| *v *= 0.5 * (1.0 + tanh(*v)));
            out.extend(m.linear("mm.2", &inner, WIDTH));
        }
    }
    out
}

/// The encoders of Gemma 4.
fn encode_gemma(m: &Cpu, tiny: &Tiny, image: &Prepared) -> Vec<f32> {
    let &Tiny { d, heads, hidden, layers, grid, .. } = tiny;
    // patches of a token along a side, and pixels of a patch
    let (merge, patch) = if layers > 0 { (3, tiny.patch) } else { (1, 3 * tiny.patch) };
    let places: Vec<(usize, usize)> = (0..image.rows * image.columns)
        .flat_map(|t| {
            let (row, column) = (t / image.columns * merge, t % image.columns * merge);
            (0..merge * merge).map(move |i| (row + i / merge, column + i % merge))
        })
        .collect();
    let pixels = 3 * patch * patch;
    let mut patches = Vec::new();
    for &(row, column) in &places {
        for i in 0..pixels {
            let (channel, y, x) = (i / (patch * patch), i / patch % patch, i % patch);
            let pixel = (row * patch + y) * image.width + column * patch + x;
            patches.push(image.pixels[channel * image.width * image.height + pixel]);
        }
    }
    // the epsilon makes no difference
    if layers == 0 {
        patches = m.norm("v.patch_norm.1", &patches);
    }
    let mut x = m.linear("v.patch_embd", &patches, pixels);
    if layers == 0 {
        x = m.norm("v.patch_norm.2", &x);
    }
    let table = m.values("v.position_embd.weight");
    for (x, &(row, column)) in x.chunks_mut(d).zip(&places) {
        (0..d).for_each(|i| x[i] += table[column * d + i] + table[(grid + row) * d + i]);
    }
    if layers == 0 {
        x = m.norm("v.patch_norm.3", &x);
    }
    let limited = |name: &str, x: &[f32], k: usize| {
        let limit = |x: &[f32], end: &str| -> Vec<f32> {
            let [least, most] = ["min", "max"].map(|which| m.values(&format!("{name}.{end}_{which}"))[0]);
            assert!(x.iter().any(|v| *v > most) && x.iter().any(|v| *v < least), "{name}: nothing to limit");
            x.iter().map(|v| v.clamp(least, most)).collect()
        };
        limit(&m.linear(name, &limit(x, "input"), k), "output")
    };
    let rms = |x: &[f32], n: usize| -> Vec<f32> {
        let row = |x: &[f32]| {
            let root = (x.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
            x.iter().map(|v| v / root).collect::<Vec<_>>()
        };
        x.chunks(n).flat_map(row).collect()
    };
    let gelu = |v: f32| 0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh());
    let (head, n) = (d / heads, places.len());
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        let normed = m.norm(&name("ln1"), &x);
        let [q, k, v] = ["attn_q", "attn_k", "attn_v"].map(|s| limited(&name(s), &normed, d));
        let [mut q, mut k] = [("attn_q_norm", q), ("attn_k_norm", k)].map(|(s, x)| m.norm(&name(s), &x));
        let v = rms(&v, head);
        for values in [&mut q, &mut k] {
            for (row, &(y, c)) in values.chunks_mut(d).zip(&places) {
                // the first half of a head for the column, the other for the row
                for (half, place) in row.chunks_mut(head / 2).zip([c, y].into_iter().cycle()) {
                    let pairs = head / 4;
                    for i in 0..pairs {
                        let angle = place as f32 * 100f32.powf(-(i as f32) / pairs as f32);
                        let (a, b) = (half[i], half[i + pairs]);
                        half[i] = a * angle.cos() - b * angle.sin();
                        half[i + pairs] = a * angle.sin() + b * angle.cos();
                    }
                }
            }
        }
        let mut out = vec![0f32; x.len()];
        for t in 0..n {
            for h in 0..heads {
                let part = |values: &[f32], t: usize| values[t * d + h * head..][..head].to_vec();
                let query = part(&q, t);
                let score = |s| query.iter().zip(part(&k, s)).map(|(q, k)| q * k).sum::<f32>();
                let scores: Vec<f32> = (0..n).map(score).collect();
                let most = scores.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = scores.iter().map(|s| (s - most).exp()).sum();
                for (s, score) in scores.iter().enumerate() {
                    let weight = (score - most).exp() / sum;
                    out[t * d + h * head..][..head].iter_mut().zip(part(&v, s)).for_each(|(o, v)| *o += weight * v);
                }
            }
        }
        let more = m.norm(&name("attn_post_norm"), &limited(&name("attn_out"), &out, d));
        x.iter_mut().zip(more).for_each(|(x, v)| *x += v);
        let normed = m.norm(&name("ln2"), &x);
        let [gate, up] = ["ffn_gate", "ffn_up"].map(|s| limited(&name(s), &normed, d));
        let inner: Vec<f32> = gate.iter().zip(up).map(|(g, u)| gelu(*g) * u).collect();
        let more = m.norm(&name("ffn_post_norm"), &limited(&name("ffn_down"), &inner, hidden));
        x.iter_mut().zip(more).for_each(|(x, v)| *x += v);
    }
    if layers > 0 {
        let (less, scale) = (m.values("v.std_bias"), m.values("v.std_scale"));
        let token = |rows: &[f32]| -> Vec<f32> {
            let mean = |i: usize| rows.iter().skip(i).step_by(d).sum::<f32>() / 9.0;
            (0..d).map(|i| (mean(i) * (d as f32).sqrt() - less[i]) * scale[i]).collect()
        };
        x = x.chunks(9 * d).flat_map(token).collect();
    }
    m.linear("mm.input_projection", &rms(&x, d), d)
}

fn load(gpu: &Gpu, name: &str, tiny: &Tiny, home: Home) -> (Vision, Cpu) {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    tiny::write(&path, tiny, WIDTH).unwrap();
    (Vision::load(gpu, &path, 1, WIDTH, home).unwrap(), Cpu(Gguf::open(&path).unwrap()))
}

fn compare(name: &str, got: &[f32], want: &[f32], tokens: usize, limit: f32) {
    assert_eq!((got.len(), want.len()), (tokens * WIDTH, tokens * WIDTH));
    let size = want.iter().map(|v| v * v).sum::<f32>().sqrt();
    let apart = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / size;
    println!("{name}: {apart:.1e} apart");
    // with 11 bits per value, and more of a difference after every block
    assert!(apart <= limit, "{name}: {apart} apart");
}

fn check(name: &str, tiny: &Tiny, home: Home, limit: f32) {
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let (vision, cpu) = load(&gpu, name, tiny, home);
    let mut rng = Rng::new(3);
    for (width, height) in [(64, 64), (160, 96), (32, 256), (300, 170)] {
        let rgb = (0..3 * width * height).map(|_| (rng.uniform() * 256.0) as u8).collect();
        let image = vision.reader.prepare(&Image { width, height, rgb });
        let gemma = [GEMMA.name, GEMMA_12B.name].contains(&tiny.name);
        let want = match gemma {
            true => encode_gemma(&cpu, tiny, &image),
            false if tiny.name == PIXTRAL.name => encode_pixtral(&cpu, tiny, &image),
            false => encode(&cpu, tiny, &image),
        };
        let got = vision.encode(&gpu, &image).unwrap();
        compare(&format!("{width} x {height}"), &got, &want, image.tokens(), limit);
    }
}

/// Two frames of a video as one image, with tokens of so many patches a side.
#[test]
fn frames() {
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let mut rng = Rng::new(4);
    for (name, tiny, side, limit) in [("qwen3", &QWEN3, 2, 1e-2), ("lfm3", &LFM3, 2, 1e-2), ("muse", &MUSE, 4, 5e-2)] {
        let (vision, cpu) = load(&gpu, &format!("small-{name}-video.gguf"), tiny, Home::Vram);
        for (columns, rows) in [(3, 2), (1, 4)] {
            let [width, height] = [columns, rows].map(|n| n * side * tiny.patch);
            let mut pixels = |n: usize| -> Vec<f32> { (0..n).map(|_| 2.0 * rng.uniform() as f32 - 1.0).collect() };
            let pixels = pixels(6 * width * height);
            let pair = Prepared { width, height, pixels, columns, rows, ..Prepared::default() };
            let got = vision.encode(&gpu, &pair).unwrap();
            compare(name, &got, &encode(&cpu, tiny, &pair), pair.tokens(), limit);
            // the same frame twice is an image
            let first = pair.pixels[..3 * width * height].to_vec();
            let image = vision.encode(&gpu, &Prepared { pixels: first.clone(), ..pair.clone() }).unwrap();
            let twice = vision.encode(&gpu, &Prepared { pixels: first.repeat(2), ..pair }).unwrap();
            assert!(image == twice && image != got);
        }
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
fn muse_1() {
    check("small-muse-1-vision.gguf", &MUSE_1, Home::Vram, 5e-2);
}

#[test]
fn inkling() {
    check("small-inkling-vision.gguf", &INKLING, Home::Vram, 1e-2);
}

#[test]
fn lfm2() {
    check("small-lfm2-vision.gguf", &LFM2, Home::Vram, 1e-2);
}

#[test]
fn lfm3() {
    check("small-lfm3-vision.gguf", &LFM3, Home::Vram, 1e-2);
}

#[test]
fn gemma() {
    check("small-gemma-vision.gguf", &GEMMA, Home::Vram, 1e-2);
    check("small-gemma-ram-vision.gguf", &GEMMA, Home::Ram, 1e-2);
}

#[test]
fn gemma_12b() {
    check("small-gemma-12b-vision.gguf", &GEMMA_12B, Home::Vram, 1e-2);
}

#[test]
fn pixtral() {
    check("small-pixtral-vision.gguf", &PIXTRAL, Home::Vram, 1e-2);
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
    let (columns, rows) = (N / 40, N / 40);
    let image = Prepared { width: N, height: N, pixels, columns, rows, ..Prepared::default() };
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
