//! The GPU kernels against the same computations on the CPU. These need an NVIDIA GPU.

use half::f16;
use monopoly_core::codecs::{self, F16, IQ2_XXS, Q2_K, Q8_0};
use monopoly_cuda::{DevBuf, Gpu, Limits};
use monopoly_deepseek::ops::{self, *};

const EPS: f32 = 1e-6;

fn gpu() -> Gpu {
    monopoly_deepseek::gpu(Limits::default()).unwrap()
}

fn noise(n: usize, mut seed: u64) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform()).collect()
}

#[track_caller]
fn close(got: &[f32], want: &[f32], most: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let size = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= most * size, "{what}: {a} instead of {b} at {i}, where the largest is {size}");
    }
}

fn blank(gpu: &Gpu, n: usize) -> DevBuf {
    gpu.upload(&vec![f32::NAN; n]).unwrap()
}

fn read(gpu: &Gpu, b: &DevBuf) -> Vec<f32> {
    gpu.read(b.ptr, b.bytes / 4).unwrap()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn inverse_rms(x: &[f32]) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + EPS).sqrt()
}

fn swiglu_of(gate: f32, up: f32, clamp: f32) -> f32 {
    let gate = gate.min(clamp);
    gate * sigmoid(gate) * up.clamp(-clamp, clamp)
}

/// What is left of a row as Q8_K.
fn rounded(x: &[f32]) -> Vec<f32> {
    let block = |x: &[f32]| {
        let largest = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        x.iter().map(|v| (127.0 / largest * v).round_ties_even() * (largest / 127.0)).collect::<Vec<_>>()
    };
    x.chunks_exact(BLOCK).flat_map(block).collect()
}

/// Random weights, on the GPU and decoded.
struct Sample {
    gpu: DevBuf,
    rows: Vec<Vec<f32>>,
}

impl Sample {
    fn new(gpu: &Gpu, fmt: u32, k: usize, n: usize, seed: u64) -> Self {
        let data = codecs::random_rows(fmt, k, n, seed);
        let rows = data.chunks_exact(codecs::row_bytes(fmt, k)).map(|r| codecs::dequant_row(fmt, r, k)).collect();
        Self { gpu: gpu.upload(&data).unwrap(), rows }
    }

    fn times(&self, x: &[f32]) -> Vec<f32> {
        self.rows.iter().map(|r| dot(r, x)).collect()
    }
}

/// Rows as Q8_K on the GPU.
fn on_gpu_q8k(gpu: &Gpu, x: &[f32], n: usize) -> DevBuf {
    let from = gpu.upload(x).unwrap();
    let to = gpu.alloc(q8k(x.len())).unwrap();
    ops::to_q8k(gpu, from.ptr, to.ptr, n, x.len() / n).unwrap();
    gpu.sync().unwrap();
    to
}

#[test]
fn products() {
    let gpu = gpu();
    let (n_in, n_out, t) = (512, 77, 3);
    let x = noise(t * n_in, 1);
    let (plain, quantized) = (gpu.upload(&x).unwrap(), on_gpu_q8k(&gpu, &x, n_in));
    let rows = |w: &Sample, x: &[f32]| x.chunks_exact(n_in).flat_map(|x| w.times(x)).collect::<Vec<_>>();

    let w = Sample::new(&gpu, F16, n_in, n_out, 2);
    let want = rows(&w, &x);
    let y = blank(&gpu, t * n_out);
    ops::products_f16(&gpu, w.gpu.ptr, plain.ptr, y.ptr, n_in, n_out, t).unwrap();
    close(&read(&gpu, &y), &want, 2e-6, "f16");
    let y = blank(&gpu, n_out);
    ops::product_f16(&gpu, w.gpu.ptr, plain.ptr, y.ptr, n_in, n_out).unwrap();
    close(&read(&gpu, &y), &want[..n_out], 2e-6, "f16, one row");

    let (w, v) = (Sample::new(&gpu, Q8_0, n_in, n_out, 3), Sample::new(&gpu, Q8_0, n_in, n_out, 4));
    let want = rows(&w, &rounded(&x));
    let y = blank(&gpu, t * n_out);
    ops::product_q8(&gpu, w.gpu.ptr, quantized.ptr, y.ptr, n_in, n_out, t).unwrap();
    close(&read(&gpu, &y), &want, 2e-6, "q8");
    let (a, b) = (blank(&gpu, n_out), blank(&gpu, n_out));
    let one = [w.gpu.ptr, v.gpu.ptr];
    ops::product_q8_pair(&gpu, one, quantized.ptr, [a.ptr, b.ptr], n_in, n_out).unwrap();
    close(&read(&gpu, &a), &want[..n_out], 2e-6, "the first of a pair");
    close(&read(&gpu, &b), &v.times(&rounded(&x[..n_in])), 2e-6, "the second of a pair");
}

#[test]
fn products_in_groups() {
    let gpu = gpu();
    let (n_in, rank, groups) = (512, 40, 4);
    let x = noise(groups * n_in, 5);
    let w = Sample::new(&gpu, Q8_0, n_in, groups * rank, 6);
    let from = on_gpu_q8k(&gpu, &x, groups * n_in);
    let y = blank(&gpu, groups * rank);
    ops::product_q8_grouped(&gpu, w.gpu.ptr, from.ptr, y.ptr, n_in, rank, groups).unwrap();
    let x = rounded(&x);
    let want: Vec<f32> = (0..groups * rank).map(|i| dot(&w.rows[i], &x[i / rank * n_in..][..n_in])).collect();
    close(&read(&gpu, &y), &want, 2e-6, "groups");
}

#[test]
fn norms() {
    let gpu = gpu();
    let (n, t) = (1024, 3);
    let (x, w) = (noise(t * n, 7), noise(n, 8));
    let (from, weights) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap());
    let y = blank(&gpu, t * n);
    ops::rmsnorm(&gpu, from.ptr, weights.ptr, y.ptr, t, n, EPS).unwrap();
    let normed = |x: &[f32]| {
        let scale = inverse_rms(x);
        x.iter().map(|v| v * scale).collect::<Vec<_>>()
    };
    let plain: Vec<f32> = x.chunks_exact(n).flat_map(normed).collect();
    let want: Vec<f32> = plain.iter().enumerate().map(|(i, v)| v * w[i % n]).collect();
    close(&read(&gpu, &y), &want, 1e-6, "with weights");
    let y = blank(&gpu, n);
    ops::rmsnorm_plain(&gpu, from.ptr, y.ptr, n, EPS).unwrap();
    close(&read(&gpu, &y), &plain[..n], 1e-6, "without");
    ops::rmsnorm_heads(&gpu, from.ptr, t, n, EPS).unwrap();
    close(&read(&gpu, &from), &plain, 1e-6, "in place");
}

#[test]
fn sums() {
    let gpu = gpu();
    let (a, b) = (noise(700, 9), noise(700, 10));
    let (y, x) = (gpu.upload(&a).unwrap(), gpu.upload(&b).unwrap());
    ops::add(&gpu, y.ptr, x.ptr, 700).unwrap();
    let want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    assert_eq!(read(&gpu, &y), want);
    ops::fill(&gpu, y.ptr, EMPTY, 699).unwrap();
    let got = read(&gpu, &y);
    assert!(got[..699].iter().all(|&v| v == EMPTY) && got[699] == want[699]);
}

/// The weights of the streams, as `hc_split_sinkhorn` makes them.
fn split(mix: &[f32], base: &[f32], scale: &[f32], s: Sinkhorn) -> Vec<f32> {
    let at = |i: usize| mix[i] * scale[(i / HYPER).min(2)] + base[i];
    let mut out: Vec<f32> = (0..HYPER).map(|i| sigmoid(at(i)) + s.eps).collect();
    out.extend((HYPER..2 * HYPER).map(|i| 2.0 * sigmoid(at(i))));
    let mut c: Vec<f32> = (2 * HYPER..MIX).map(at).collect();
    for row in c.chunks_exact_mut(HYPER) {
        let most = row.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = row.iter().map(|v| (v - most).exp()).sum();
        row.iter_mut().for_each(|v| *v = (*v - most).exp() / sum + s.eps);
    }
    for i in 0..s.iterations {
        for row in c.chunks_exact_mut(HYPER).filter(|_| i > 0) {
            let sum = row.iter().sum::<f32>() + s.eps;
            row.iter_mut().for_each(|v| *v /= sum);
        }
        for column in 0..HYPER {
            let sum = c.iter().skip(column).step_by(HYPER).sum::<f32>() + s.eps;
            c.iter_mut().skip(column).step_by(HYPER).for_each(|v| *v /= sum);
        }
    }
    out.extend(c);
    out
}

#[test]
fn hyper_connections() {
    let gpu = gpu();
    let (d, t) = (768, 3);
    let wide = HYPER * d;
    let s = Sinkhorn { iterations: 20, eps: EPS };
    let streams = noise(t * wide, 11);
    let w = Sample::new(&gpu, F16, wide, MIX, 12);
    let (base, scale, norm) = (noise(MIX, 13), vec![0.02, 0.03, 0.04], noise(d, 14));
    let buffers = [&streams, &base, &scale, &norm].map(|v| gpu.upload(v).unwrap());
    let [on_gpu, base_gpu, scale_gpu, norm_gpu] = &buffers;
    let hyper = Hyper { mix: w.gpu.ptr, base: base_gpu.ptr, scale: scale_gpu.ptr };

    let (inverse, mixed, weights) = (blank(&gpu, t), blank(&gpu, t * MIX), blank(&gpu, t * MIX));
    ops::hyper_scale(&gpu, on_gpu.ptr, inverse.ptr, d, t, EPS).unwrap();
    ops::hyper_mix(&gpu, hyper.mix, on_gpu.ptr, inverse.ptr, mixed.ptr, d, t).unwrap();
    ops::hyper_split(&gpu, mixed.ptr, &hyper, weights.ptr, t, s).unwrap();
    let token = |i: usize| &streams[i * wide..][..wide];
    let mixes = |i: usize| w.times(token(i)).iter().map(|v| v * inverse_rms(token(i))).collect::<Vec<_>>();
    let want: Vec<f32> = (0..t).flat_map(mixes).collect();
    close(&read(&gpu, &mixed), &want, 1e-5, "mix");
    let want: Vec<f32> = want.chunks_exact(MIX).flat_map(|m| split(m, &base, &scale, s)).collect();
    close(&read(&gpu, &weights), &want, 1e-5, "split");

    let sums = |weights: &[f32], i: usize| -> Vec<f32> {
        (0..d).map(|k| (0..HYPER).map(|h| token(i)[h * d + k] * weights[h]).sum()).collect()
    };
    let y = blank(&gpu, t * d);
    ops::hyper_enter(&gpu, on_gpu.ptr, weights.ptr, norm_gpu.ptr, y.ptr, d, t, EPS).unwrap();
    let enter = |i: usize| {
        let sum = sums(&want[i * MIX..], i);
        let scale = inverse_rms(&sum);
        sum.iter().zip(&norm).map(|(v, w)| v * scale * w).collect::<Vec<_>>()
    };
    close(&read(&gpu, &y), &(0..t).flat_map(enter).collect::<Vec<_>>(), 1e-5, "enter");

    let x = noise(t * d, 15);
    let (from, to) = (gpu.upload(&x).unwrap(), blank(&gpu, t * wide));
    ops::hyper_leave(&gpu, from.ptr, on_gpu.ptr, weights.ptr, to.ptr, d, t).unwrap();
    let mut left = vec![0.0; t * wide];
    for (at, y) in left.iter_mut().enumerate() {
        let (i, h, k) = (at / wide, at % wide / d, at % d);
        let weights = &want[i * MIX..][..MIX];
        let kept: f32 = (0..HYPER).map(|g| weights[(2 + g) * HYPER + h] * token(i)[g * d + k]).sum();
        *y = weights[HYPER + h] * x[i * d + k] + kept;
    }
    close(&read(&gpu, &to), &left, 1e-5, "leave");

    let (gates, y) = (blank(&gpu, HYPER), blank(&gpu, d));
    ops::hyper_gate(&gpu, mixed.ptr, &hyper, gates.ptr, EPS).unwrap();
    ops::hyper_sum(&gpu, on_gpu.ptr, gates.ptr, y.ptr, d).unwrap();
    let mixed = read(&gpu, &mixed);
    let want: Vec<f32> = (0..HYPER).map(|i| sigmoid(mixed[i] * scale[0] + base[i]) + EPS).collect();
    close(&read(&gpu, &gates), &want, 1e-6, "gate");
    close(&read(&gpu, &y), &sums(&want, 0), 1e-6, "sum");
}

#[test]
fn positions() {
    let gpu = gpu();
    let (t, heads, dim, at) = (3, 2, 128, 5000);
    let plain = Rope {
        dims: 64,
        original_context: 65536,
        base: 10000.0,
        scale: 1.0,
        extrapolation: 0.0,
        attention: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let x = noise(t * heads * dim, 16);
    for r in [plain, Rope { scale: 1.0 / 16.0, extrapolation: 1.0, attention: 0.8, ..plain }] {
        let y = gpu.upload(&x).unwrap();
        ops::rope(&gpu, y.ptr, t, heads, dim, at, &r, false).unwrap();
        // yarn: slow pairs keep the interpolated angle, fast ones the extrapolated one
        let edge = |beta: f64| {
            64.0 * (65536.0 / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * (r.base as f64).ln())
        };
        let (low, high) = (edge(32.0).floor().max(0.0), edge(1.0).ceil().min(63.0));
        let size = if r.extrapolation == 0.0 { 1.0 } else { 0.8 * (1.0 + 0.1 * (16f64).ln()) };
        let mut want = x.clone();
        for (row, values) in want.chunks_exact_mut(dim).enumerate() {
            for (i, pair) in values[64..].chunks_exact_mut(2).enumerate() {
                let far = (at + row / heads) as f64 * (r.base as f64).powf(-(2.0 * i as f64) / 64.0);
                let mix = (1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0)) * r.extrapolation as f64;
                let (sin, cos) = (far * r.scale as f64 * (1.0 - mix) + far * mix).sin_cos();
                let (a, b) = (pair[0] as f64, pair[1] as f64);
                pair[0] = ((a * cos - b * sin) * size) as f32;
                pair[1] = ((a * sin + b * cos) * size) as f32;
            }
        }
        close(&read(&gpu, &y), &want, 1e-3, "turned");
        ops::rope(&gpu, y.ptr, t, heads, dim, at, &r, true).unwrap();
        let size = (size * size) as f32;
        let turned = |(i, v): (usize, &f32)| if i % dim < 64 { *v } else { v * size };
        close(&read(&gpu, &y), &x.iter().enumerate().map(turned).collect::<Vec<_>>(), 1e-5, "turned back");
    }
}

/// The value of `values` nearest to `v`, that with an even place if two are.
fn nearest(values: &[f32], v: f32) -> f32 {
    let far = |i: usize| (values[i] - v.abs()).abs();
    let best = (0..values.len()).min_by(|&a, &b| far(a).total_cmp(&far(b)).then((a % 2).cmp(&(b % 2)))).unwrap();
    values[best].copysign(v)
}

#[test]
fn kept_rows() {
    let gpu = gpu();
    let (dim, turned, t) = (256, 64, 2);
    let x: Vec<f32> = noise(t * dim, 17).iter().map(|v| v * v * v).collect();
    let (from, to) = (gpu.upload(&x).unwrap(), blank(&gpu, t * dim));
    ops::keep(&gpu, from.ptr, to.ptr, dim, turned, t).unwrap();
    // 4 bits of exponent and 3 of mantissa
    let eights = |e: i32| (0..8).map(move |m| (8 + m) as f32 * (2f32).powi(e - 10));
    let values: Vec<f32> = (0..8).map(|m| m as f32 / 512.0).chain((1..=15).flat_map(eights)).take(127).collect();
    let mut want = Vec::new();
    for (i, x) in x.chunks_exact(64).enumerate() {
        let largest = x.iter().fold(1e-4f32, |m, v| m.max(v.abs()));
        let scale = (largest / 448.0).log2().ceil().exp2();
        let short = |v: &f32| if i % 4 == 3 { *v } else { nearest(&values, v / scale) * scale };
        want.extend(x.iter().map(|v| f16::from_f32(short(v)).to_f32()));
    }
    assert_eq!(read(&gpu, &to), want);
}

/// Attention of one head over rows that are keys and values in one; the sink takes a share and gives nothing.
fn attend(q: &[f32], rows: &[&[f32]], sink: f32) -> Vec<f32> {
    let scale = 1.0 / (q.len() as f32).sqrt();
    let scores: Vec<f32> = rows.iter().map(|r| dot(q, r) * scale).collect();
    let most = scores.iter().copied().fold(sink, f32::max);
    let shares: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
    let sum = shares.iter().sum::<f32>() + (sink - most).exp();
    (0..q.len()).map(|i| rows.iter().zip(&shares).map(|(r, s)| r[i] * s).sum::<f32>() / sum).collect()
}

#[test]
fn attention_over_window_and_rows() {
    let gpu = gpu();
    let (heads, dim) = (3, 128);
    // the second number of rows needs more shared memory than a kernel has by itself
    for (n, compressed) in [(100, 37), (128, 15000)] {
        let (q, window) = (noise(heads * dim, 18), noise(n * dim, 19));
        let (rows, sinks) = (noise(compressed * dim, 20), noise(heads, 21));
        let allowed: Vec<u8> = (0..compressed).map(|i| (i % 3 != 1) as u8).collect();
        let buffers = [&q, &window, &rows, &sinks].map(|v| gpu.upload(v).unwrap());
        let [q_gpu, window_gpu, rows_gpu, sinks_gpu] = &buffers;
        let mask = gpu.upload(&allowed).unwrap();
        let seen = Seen { ptr: window_gpu.ptr, n };
        let all = |see: &dyn Fn(usize) -> bool| {
            let chosen = rows.chunks_exact(dim).enumerate().filter(|(i, _)| see(*i)).map(|(_, r)| r);
            let rows: Vec<&[f32]> = window.chunks_exact(dim).chain(chosen).collect();
            q.chunks_exact(dim).zip(&sinks).flat_map(|(q, &s)| attend(q, &rows, s)).collect::<Vec<_>>()
        };
        let y = blank(&gpu, heads * dim);
        ops::attention(&gpu, q_gpu.ptr, seen, sinks_gpu.ptr, y.ptr, heads, dim).unwrap();
        close(&read(&gpu, &y), &all(&|_| false), 2e-5, "window");
        let compressed = Seen { ptr: rows_gpu.ptr, n: compressed };
        for (ptr, masked) in [(0, false), (mask.ptr, true)] {
            let y = blank(&gpu, heads * dim);
            ops::attention_mixed(&gpu, q_gpu.ptr, seen, compressed, ptr, sinks_gpu.ptr, y.ptr, heads, dim).unwrap();
            let want = all(&|i| !masked || allowed[i] == 1);
            close(&read(&gpu, &y), &want, 2e-5, &format!("{} rows, masked: {masked}", compressed.n));
        }
    }
}

#[test]
fn compressed_rows() {
    let gpu = gpu();
    let dim = 256;
    for ratio in [4, 128] {
        let shape = Pool { keys: 0, scores: 0, ratio, dim };
        let (width, tokens) = (shape.width(), 3 * ratio);
        let (keys, scores) = (noise(tokens * width, 22), noise(tokens * width, 23));
        let places = Sample::new(&gpu, F16, width, ratio, 24);
        let norm = noise(dim, 25);
        let buffers = [&keys, &scores, &norm].map(|v| gpu.upload(v).unwrap());
        let [keys_gpu, scores_gpu, norm_gpu] = &buffers;
        let state = [0.0, EMPTY].map(|v| gpu.upload(&vec![v; shape.rows() * width]).unwrap());
        let pool = Pool { keys: state[0].ptr, scores: state[1].ptr, ..shape };
        let y = blank(&gpu, dim);
        for at in 0..tokens {
            let row = (at * width * 4) as u64;
            ops::pool_store(&gpu, keys_gpu.ptr + row, scores_gpu.ptr + row, places.gpu.ptr, &pool, at).unwrap();
            if (at + 1) % ratio != 0 {
                continue;
            }
            ops::pool_row(&gpu, &pool, norm_gpu.ptr, y.ptr, EPS).unwrap();
            if pool.overlaps() {
                ops::pool_shift(&gpu, &pool).unwrap();
            }
            // the first half of the values comes from the positions before, the second from its own
            let first = at + 1 - ratio;
            let score = |t: usize, i: usize| scores[t * width + i] + places.rows[t % ratio][i];
            let value = |k: usize| {
                let own = (first..=at).map(|t| (t, k + width - dim));
                let before = (first.saturating_sub(ratio)..first).filter(|_| pool.overlaps()).map(|t| (t, k));
                let seen: Vec<_> = own.chain(before).collect();
                let sum: f32 = seen.iter().map(|&(t, i)| score(t, i).exp()).sum();
                seen.iter().map(|&(t, i)| score(t, i).exp() * keys[t * width + i]).sum::<f32>() / sum
            };
            let pooled: Vec<f32> = (0..dim).map(value).collect();
            let scale = inverse_rms(&pooled);
            let want: Vec<f32> = pooled.iter().zip(&norm).map(|(v, w)| v * scale * w).collect();
            close(&read(&gpu, &y), &want, 1e-5, &format!("ratio {ratio}, position {at}"));
        }
    }
}

#[test]
fn index() {
    let gpu = gpu();
    let (heads, dim, n) = (64, 128, 3000);
    let mut x = noise(n * dim, 26);
    let rows = gpu.upload(&x).unwrap();
    ops::round_index(&gpu, rows.ptr, n).unwrap();
    for row in x.chunks_exact_mut(dim) {
        for stride in (0..7).map(|s| 1 << s) {
            for i in (0..dim).filter(|i| i & stride == 0) {
                (row[i], row[i + stride]) = (row[i] + row[i + stride], row[i] - row[i + stride]);
            }
        }
        for part in row.chunks_exact_mut(32) {
            part.iter_mut().for_each(|v| *v *= 0.088_388_35);
            let largest = part.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = (largest / 6.0).log2().ceil().exp2();
            let short = |v: f32| nearest(&[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], v / scale) * scale;
            part.iter_mut().for_each(|v| *v = f16::from_f32(short(*v)).to_f32());
        }
    }
    assert_eq!(read(&gpu, &rows), x);

    let (q, w) = (noise(heads * dim, 27), noise(heads, 28));
    let (q_gpu, w_gpu, y) = (gpu.upload(&q).unwrap(), gpu.upload(&w).unwrap(), blank(&gpu, n));
    ops::index_scores(&gpu, q_gpu.ptr, w_gpu.ptr, rows.ptr, y.ptr, heads, dim, n).unwrap();
    let head = |row: &[f32], h: usize| dot(&q[h * dim..][..dim], row).max(0.0) * w[h];
    let score = |row: &[f32]| (0..heads).map(|h| head(row, h)).sum::<f32>() / ((heads * dim) as f32).sqrt();
    close(&read(&gpu, &y), &x.chunks_exact(dim).map(score).collect::<Vec<_>>(), 1e-5, "scores");

    // few different scores, so that some at the edge are equal: the first of them are taken
    let scores: Vec<f32> = noise(n, 29).iter().map(|v| (v * 20.0).round()).collect();
    let on_gpu = gpu.upload(&scores).unwrap();
    for top in [512, 1, n + 5] {
        let allowed = gpu.upload(&vec![7u8; n]).unwrap();
        ops::index_mask(&gpu, on_gpu.ptr, allowed.ptr, n, top).unwrap();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mut want = vec![0u8; n];
        order.iter().take(top).for_each(|&i| want[i] = 1);
        assert_eq!(gpu.read::<u8>(allowed.ptr, n).unwrap(), want, "the best {top}");
    }
}

#[test]
fn experts_one_by_one_and_together() {
    let gpu = gpu();
    for (embd, ff) in [(4096, 2048), (2048, 4096), (8192, 2048)] {
        let s = Shape { embd, ff, clamp: 2.0 };
        let x = noise(embd, 30);
        let from = on_gpu_q8k(&gpu, &x, embd);
        let x = rounded(&x);
        let mut want = vec![0.0; embd];
        let (one, mid, mid_q8k) = (gpu.alloc(embd * 4).unwrap(), blank(&gpu, ff), gpu.alloc(q8k(ff)).unwrap());
        let mut samples = Vec::new();
        for e in 0..3 {
            let [gate, up] = [31, 32].map(|seed| Sample::new(&gpu, IQ2_XXS, embd, ff, seed + 10 * e));
            let down = Sample::new(&gpu, Q2_K, ff, embd, 33 + 10 * e);
            let weight = 0.3 + e as f32;
            let (g, u) = (gate.times(&x), up.times(&x));
            let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu_of(g, u, s.clamp) * weight).collect();
            want.iter_mut().zip(down.times(&rounded(&h))).for_each(|(y, v)| *y += v);
            ops::expert_up(&gpu, gate.gpu.ptr, up.gpu.ptr, from.ptr, mid.ptr, &s, weight).unwrap();
            close(&read(&gpu, &mid), &h, 1e-5, "gate and up");
            ops::to_q8k(&gpu, mid.ptr, mid_q8k.ptr, ff, 1).unwrap();
            ops::expert_down(&gpu, down.gpu.ptr, mid_q8k.ptr, one.ptr, &s).unwrap();
            samples.push(([gate.gpu, up.gpu, down.gpu], weight));
        }
        close(&read(&gpu, &one), &want, 1e-3, "one by one");
        let (mid, mid_q8k, y) = (blank(&gpu, 3 * ff), gpu.alloc(3 * q8k(ff)).unwrap(), blank(&gpu, embd));
        let group: Vec<_> = samples.iter().map(|([g, u, d], w)| ([g.ptr, u.ptr, d.ptr], *w)).collect();
        ops::experts(&gpu, &group, from.ptr, mid.ptr, mid_q8k.ptr, y.ptr, &s).unwrap();
        close(&read(&gpu, &y), &want, 1e-3, "together");
        // both ways of a token's experts must agree to the bit, or prompts and answers would differ
        assert_eq!(read(&gpu, &y), read(&gpu, &one));
    }
}

#[test]
fn shared_expert() {
    let gpu = gpu();
    let (n, clamp) = (1024, 0.8);
    let (g, u) = (noise(n, 60), noise(n, 61));
    let (gate, up, y) = (gpu.upload(&g).unwrap(), gpu.upload(&u).unwrap(), blank(&gpu, n));
    ops::swiglu(&gpu, gate.ptr, up.ptr, y.ptr, n, clamp).unwrap();
    let want: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu_of(g, u, clamp)).collect();
    close(&read(&gpu, &y), &want, 1e-6, "swiglu");
    let (two, one) = (gpu.alloc(q8k(n)).unwrap(), gpu.alloc(q8k(n)).unwrap());
    ops::to_q8k(&gpu, y.ptr, two.ptr, n, 1).unwrap();
    ops::swiglu_q8k(&gpu, gate.ptr, up.ptr, one.ptr, n, clamp).unwrap();
    assert_eq!(gpu.read::<u8>(two.ptr, q8k(n)).unwrap(), gpu.read::<u8>(one.ptr, q8k(n)).unwrap());
}
