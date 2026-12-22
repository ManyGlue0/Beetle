//! Every GPU kernel against the same computation on the CPU. These need an NVIDIA GPU.

use half::f16;
use monopoly_core::codecs::{self, BF16, F16, F32, IQ2_S, IQ2_XXS, IQ3_XXS, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0};
use monopoly_cuda::ops::{PAD, Rows, Weights};
use monopoly_cuda::{DevBuf, Gpu, Limits};
use monopoly_glm::ops::{self, *};

const FORMATS: [u32; 13] =
    [F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ4_XS];

fn gpu() -> Gpu {
    monopoly_glm::gpu(Limits::default()).unwrap()
}

fn noise(n: usize, mut seed: u64) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform()).collect()
}

/// Largest difference relative to the largest value.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let differences = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, |m: f32, d| if d.is_nan() || m.is_nan() { f32::NAN } else { m.max(d) }) / size
}

#[track_caller]
fn close(got: &[f32], want: &[f32], most: f32, what: &str) {
    let e = error(got, want);
    assert!(e < most, "{what}: off by {e:e}");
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

/// Random weights, on the GPU and decoded.
struct Sample {
    gpu: Weights,
    _memory: DevBuf,
    rows: Vec<Vec<f32>>,
}

impl Sample {
    fn new(gpu: &Gpu, fmt: u32, k: usize, n: usize, seed: u64) -> Self {
        let mut data = codecs::random_rows(fmt, k, n, seed);
        let rows = data.chunks_exact(codecs::row_bytes(fmt, k)).map(|r| codecs::dequant_row(fmt, r, k)).collect();
        data.resize(data.len() + PAD, 0);
        let memory = gpu.upload(&data).unwrap();
        Self { gpu: Weights { ptr: memory.ptr, fmt, n, k }, _memory: memory, rows }
    }

    fn times(&self, x: &[f32]) -> Vec<f32> {
        self.rows.iter().map(|r| dot(r, x)).collect()
    }
}

/// How far a product may be off: long passes round the weights and activations to f16.
fn allowed(t: usize) -> f32 {
    if t > SHORT { 2e-3 } else { 2e-6 }
}

fn check_products(k: usize, n: usize, formats: &[u32], tokens: &[usize]) {
    let gpu = gpu();
    let most = *tokens.iter().max().unwrap();
    let x = noise(most * k, 1);
    let on_gpu = gpu.upload(&x).unwrap();
    for &fmt in formats {
        let w = Sample::new(&gpu, fmt, k, n, fmt as u64);
        let want: Vec<f32> = x.chunks_exact(k).flat_map(|x| w.times(x)).collect();
        for &t in tokens {
            let y = blank(&gpu, t * n);
            let (from, to) = (Rows { ptr: on_gpu.ptr, stride: k }, Rows { ptr: y.ptr, stride: n });
            ops::product(&gpu, &w.gpu, from, to, t, false).unwrap();
            close(&read(&gpu, &y), &want[..t * n], allowed(t), &format!("format {fmt}, {n} x {k}, {t} tokens"));
            ops::product(&gpu, &w.gpu, from, to, t, true).unwrap();
            let twice: Vec<f32> = want[..t * n].iter().map(|v| 2.0 * v).collect();
            close(&read(&gpu, &y), &twice, allowed(t), &format!("format {fmt}, {n} x {k}, {t} tokens, added"));
        }
    }
}

#[test]
fn products() {
    check_products(512, 200, &FORMATS, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 70]);
}

#[test]
fn products_of_few_long_rows() {
    check_products(2048, 24, &FORMATS, &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn products_of_many_rows() {
    // enough of them for 2 and then 4 rows per warp
    let sm = gpu().info.sm_count;
    for per_block in [8, 16] {
        check_products(256, 4 * per_block * sm + 3, &[F32, F16, BF16, Q8_0, IQ2_XXS], &[1, 2, 3]);
    }
}

#[test]
fn products_per_head() {
    let gpu = gpu();
    const HEADS: usize = 5;
    let (k, n, most) = (256, 48, 40);
    let x = noise(most * HEADS * k, 2);
    let on_gpu = gpu.upload(&x).unwrap();
    for fmt in [F16, Q8_0, Q6_K, IQ2_XXS] {
        let all = Sample::new(&gpu, fmt, k, HEADS * n, 3);
        let want: Vec<f32> = x
            .chunks_exact(k)
            .enumerate()
            .flat_map(|(i, x)| all.rows[i % HEADS * n..][..n].iter().map(|r| dot(r, x)).collect::<Vec<_>>())
            .collect();
        let first = Weights { n, ..all.gpu };
        for t in [1, 3, most] {
            let y = blank(&gpu, t * HEADS * n);
            let from = Rows { ptr: on_gpu.ptr, stride: HEADS * k };
            let to = Rows { ptr: y.ptr, stride: HEADS * n };
            ops::product_heads(&gpu, &first, HEADS, from, k, to, n, t).unwrap();
            close(&read(&gpu, &y), &want[..t * HEADS * n], allowed(t), &format!("format {fmt}, {t} tokens"));
        }
    }
}

#[test]
fn fused_experts() {
    let gpu = gpu();
    let (embd, ff, clamp) = (512, 256, 1.5);
    let x = noise(2 * embd, 4);
    let on_gpu = gpu.upload(&x).unwrap();
    for (gate_up, down) in [(IQ2_XXS, IQ3_XXS), (IQ3_XXS, IQ4_XS), (IQ2_S, Q2_K), (Q3_K, IQ2_XXS), (Q4_K, Q8_0)] {
        let shape = ExpertShape { embd, ff, gate_up, down };
        for (n, t) in [(1, 1), (BATCH, 1), (5, 2), (BATCH, 2)] {
            let mut batch = Experts::default();
            let mut all = Vec::new();
            let mut want = vec![1.0; t * embd];
            for e in 0..n {
                let seed = (e * 3 + 10) as u64;
                let gate = Sample::new(&gpu, gate_up, embd, ff, seed);
                let up = Sample::new(&gpu, gate_up, embd, ff, seed + 1);
                let out = Sample::new(&gpu, down, ff, embd, seed + 2);
                // the second token goes to every other one
                let weights = [0.3 + e as f32, if e % 2 == 0 && t == 2 { 1.0 / (e + 1) as f32 } else { 0.0 }];
                batch.push([gate.gpu.ptr, up.gpu.ptr, out.gpu.ptr], weights);
                for i in 0..t {
                    let x = &x[i * embd..][..embd];
                    let (g, u) = (gate.times(x), up.times(x));
                    let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, clamp)).collect();
                    for (y, v) in want[i * embd..].iter_mut().zip(out.times(&h)) {
                        *y += weights[i] * v;
                    }
                }
                all.push((gate, up, out));
            }
            assert_eq!(batch.is_full(), n == BATCH);
            let h = blank(&gpu, BATCH * t * ff);
            let y = gpu.upload(&vec![1f32; t * embd]).unwrap();
            ops::experts(&gpu, &batch, shape, on_gpu.ptr, h.ptr, y.ptr, t, clamp).unwrap();
            close(&read(&gpu, &y), &want, 1e-5, &format!("formats {gate_up} and {down}, {n} experts, {t} tokens"));
        }
    }
}

fn swiglu(g: f32, u: f32, clamp: f32) -> f32 {
    let (g, u) = if clamp > 0.0 { (g.min(clamp), u.clamp(-clamp, clamp)) } else { (g, u) };
    g * sigmoid(g) * u
}

#[test]
fn norms() {
    let gpu = gpu();
    let (rows, eps) = (3, 1e-3);
    for n in [64, 128, 4096] {
        let [x, w, b] = [1, 2, 3].map(|s| noise(rows * n, s));
        let [gx, gw, gb] = [&x, &w, &b].map(|v| gpu.upload(v).unwrap());
        let y = blank(&gpu, rows * n);
        let each = |f: &dyn Fn(&[f32], usize, usize) -> f32| -> Vec<f32> {
            (0..rows * n).map(|i| f(&x[i / n * n..][..n], i / n, i % n)).collect()
        };
        let square = |r: &[f32]| dot(r, r);
        let size = n as f32;

        ops::rmsnorm(&gpu, gx.ptr, gw.ptr, y.ptr, rows, n, eps).unwrap();
        let want = each(&|r, _, c| r[c] / (square(r) / size + eps).sqrt() * w[c]);
        close(&read(&gpu, &y), &want, 1e-6, "rmsnorm");

        ops::rmsnorm_gated(&gpu, gx.ptr, gw.ptr, gb.ptr, y.ptr, rows, n, eps).unwrap();
        let got = read(&gpu, &y);
        let want = each(&|r, i, c| r[c] / (square(r) / size + eps).sqrt() * w[c] * sigmoid(b[i * n + c]));
        close(&got, &want, 1e-6, "rmsnorm_gated");

        ops::layernorm(&gpu, gx.ptr, gw.ptr, gb.ptr, y.ptr, rows, n, eps).unwrap();
        let want = each(&|r, _, c| {
            let mean = r.iter().sum::<f32>() / size;
            let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / size;
            (r[c] - mean) / (var + eps).sqrt() * w[c] + b[c]
        });
        close(&read(&gpu, &y), &want, 1e-5, "layernorm");

        ops::l2norm(&gpu, gx.ptr, y.ptr, rows, n, eps, 0.5).unwrap();
        let want = each(&|r, _, c| 0.5 * r[c] / (square(r) + eps).sqrt());
        close(&read(&gpu, &y), &want, 1e-6, "l2norm");
    }
}

#[test]
fn elements_and_rows() {
    let gpu = gpu();
    let (rows, n) = (5, 700);
    let [a, b] = [1, 2].map(|s| noise(rows * n, s));
    let [ga, gb] = [&a, &b].map(|v| gpu.upload(v).unwrap());
    let y = blank(&gpu, rows * n);
    for clamp in [0.0, 0.7] {
        ops::swiglu(&gpu, ga.ptr, gb.ptr, y.ptr, rows * n, clamp).unwrap();
        let want: Vec<f32> = a.iter().zip(&b).map(|(&g, &u)| swiglu(g, u, clamp)).collect();
        close(&read(&gpu, &y), &want, 1e-6, "swiglu");
    }

    let ids = [4i32, 0, 3];
    let gids = gpu.upload(&ids).unwrap();
    let out = blank(&gpu, ids.len() * n);
    ops::gather(&gpu, ga.ptr, gids.ptr, out.ptr, ids.len(), n).unwrap();
    let want: Vec<f32> = ids.iter().flat_map(|&i| a[i as usize * n..][..n].to_vec()).collect();
    assert_eq!(read(&gpu, &out), want);

    let scales = [0.5f32, -2.0, 3.0];
    let gscales = gpu.upload(&scales).unwrap();
    let mut sums = b.clone();
    for (row, (&i, &s)) in want.chunks_exact(n).zip(ids.iter().zip(&scales)) {
        sums[i as usize * n..][..n].iter_mut().zip(row).for_each(|(y, x)| *y += s * x);
    }
    ops::scatter_add(&gpu, gb.ptr, gids.ptr, gscales.ptr, out.ptr, ids.len(), n).unwrap();
    close(&read(&gpu, &gb), &sums, 1e-6, "scatter_add");

    ops::axpy(&gpu, gb.ptr, ga.ptr, -1.5, rows * n).unwrap();
    sums.iter_mut().zip(&a).for_each(|(y, x)| *y -= 1.5 * x);
    close(&read(&gpu, &gb), &sums, 1e-6, "axpy");
}

#[test]
fn hyper_connections() {
    let gpu = gpu();
    let (t, n, eps, iterations) = (3, 640, 1e-6, 5);
    let x = noise(t * n, 1);
    let (gx, streams) = (gpu.upload(&x).unwrap(), blank(&gpu, 4 * t * n));
    ops::hyper_expand(&gpu, gx.ptr, streams.ptr, t, n).unwrap();
    let want: Vec<f32> = x.chunks_exact(n).flat_map(|r| [r; 4].concat()).collect();
    assert_eq!(read(&gpu, &streams), want);

    let mut s = noise(4 * t * n, 2);
    let (logits, scale, base) = (noise(24 * t, 3), [0.5f32, 0.7, 1.3], noise(24, 4));
    let streams = gpu.upload(&s).unwrap();
    let [glogits, gscale, gbase] = [&logits[..], &scale, &base].map(|v| gpu.upload(v).unwrap());
    let (mix, y) = (blank(&gpu, 24 * t), blank(&gpu, t * n));
    let m = Mix { scale: gscale.ptr, base: gbase.ptr };
    ops::hyper_pre(&gpu, streams.ptr, glogits.ptr, m, mix.ptr, y.ptr, t, n, eps, iterations).unwrap();
    ops::hyper_post(&gpu, streams.ptr, gx.ptr, mix.ptr, t, n).unwrap();
    let (mut inputs, mut mixes) = (Vec::new(), Vec::new());
    for i in 0..t {
        let logit = |j: usize, s: usize| logits[24 * i + j] * scale[s] + base[j];
        let pre: Vec<f32> = (0..4).map(|j| sigmoid(logit(j, 0)) + eps).collect();
        let post: Vec<f32> = (4..8).map(|j| 2.0 * sigmoid(logit(j, 1))).collect();
        // a softmax per row, then made doubly stochastic
        let mut c: Vec<f32> = (8..24).map(|j| logit(j, 2).exp()).collect();
        for row in c.chunks_exact_mut(4) {
            let sum: f32 = row.iter().sum();
            row.iter_mut().for_each(|v| *v = *v / sum + eps);
        }
        for step in 0..2 * iterations - 1 {
            for a in 0..4 {
                let line = |b: usize| if step % 2 == 0 { 4 * b + a } else { 4 * a + b };
                let sum: f32 = (0..4).map(|b| c[line(b)]).sum();
                (0..4).for_each(|b| c[line(b)] /= sum + eps);
            }
        }
        let old = s[4 * i * n..][..4 * n].to_vec();
        inputs.extend((0..n).map(|d| (0..4).map(|j| pre[j] * old[j * n + d]).sum::<f32>()));
        for (at, v) in s[4 * i * n..][..4 * n].iter_mut().enumerate() {
            let (to, d) = (at / n, at % n);
            *v = post[to] * x[i * n + d] + (0..4).map(|from| c[4 * from + to] * old[from * n + d]).sum::<f32>();
        }
        mixes.extend([pre, post, c].concat());
    }
    close(&read(&gpu, &mix), &mixes, 1e-5, "the mix");
    close(&read(&gpu, &y), &inputs, 1e-5, "the layer's input");
    close(&read(&gpu, &streams), &s, 1e-5, "the streams after");

    ops::hyper_mean(&gpu, streams.ptr, y.ptr, t, n).unwrap();
    let mean = (0..t * n).map(|i| (0..4).map(|j| s[(i / n * 4 + j) * n + i % n]).sum::<f32>() / 4.0);
    close(&read(&gpu, &y), &mean.collect::<Vec<_>>(), 1e-5, "the mean");
}

#[test]
fn convolution() {
    let gpu = gpu();
    let (t, n, width) = (7, 300, 4);
    let (x, past, w) = (noise(t * n, 1), noise(n * (width - 1), 2), noise(n * width, 3));
    let input = |c: usize, i: isize| {
        let before = past[c * (width - 1)..][..width - 1].to_vec();
        if i < 0 { before[(width as isize - 1 + i) as usize] } else { x[i as usize * n + c] }
    };
    let want: Vec<f32> = (0..t * n)
        .map(|at| {
            let (i, c) = ((at / n) as isize, at % n);
            let v = (0..width).map(|j| w[c * width + j] * input(c, i + 1 + j as isize - width as isize)).sum();
            v * sigmoid(v)
        })
        .collect();
    let state_after = |tokens: isize| -> Vec<f32> {
        (0..n * (width - 1)).map(|s| input(s / (width - 1), tokens - 3 + (s % (width - 1)) as isize)).collect()
    };
    let [gx, state, gw] = [&x, &past, &w].map(|v| gpu.upload(v).unwrap());
    let (y, saved) = (blank(&gpu, t * n), blank(&gpu, past.len()));
    // in two passes
    let at = |b: &DevBuf, i: usize| b.at(i * n * 4);
    let save = Save { token: 1, to: saved.ptr };
    ops::conv(&gpu, gx.ptr, state.ptr, gw.ptr, y.ptr, 4, n, width, save).unwrap();
    ops::conv(&gpu, at(&gx, 4), state.ptr, gw.ptr, at(&y, 4), t - 4, n, width, NOWHERE).unwrap();
    close(&read(&gpu, &y), &want, 1e-6, "convolution");
    assert_eq!(read(&gpu, &state), state_after(t as isize));
    assert_eq!(read(&gpu, &saved), state_after(2));
}

#[test]
fn delta_attention() {
    let gpu = gpu();
    const D: usize = 128;
    let (t, h) = (9, 3);
    let n = t * h * D;
    let [q, k, v, f] = [1, 2, 3, 4].map(|s| noise(n, s).iter().map(|v| v * 0.2).collect::<Vec<_>>());
    let (beta, dt, a) = (noise(t * h, 5), noise(h * D, 6), [-0.5f32, -1.0, -1.7]);
    let [gq, gk, gv, gf, gbeta, gdt, ga] = [&q[..], &k, &v, &f, &beta, &dt, &a].map(|v| gpu.upload(v).unwrap());

    let gate = blank(&gpu, n);
    let mut g = Vec::new();
    for low in [f32::NEG_INFINITY, -0.8] {
        ops::delta_gate(&gpu, gf.ptr, gdt.ptr, ga.ptr, gate.ptr, n, D, h, low).unwrap();
        g = (0..n)
            .map(|i| {
                let (c, a) = (i % (h * D), a[i / D % h]);
                let x = f[i] + dt[c];
                if low.is_infinite() { a * x.exp().ln_1p() } else { low * sigmoid(-a * x) }
            })
            .collect();
        close(&read(&gpu, &gate), &g, 1e-6, "the forget gate");
    }

    let start = noise(h * D * D, 7);
    let mut s = start.clone();
    let (mut out, mut saved) = (vec![0f32; n], Vec::new());
    for i in 0..t {
        for head in 0..h {
            let at = (i * h + head) * D;
            let state = &mut s[head * D * D..][..D * D];
            let b = sigmoid(beta[i * h + head]);
            for j in 0..D {
                (0..D).for_each(|r| state[r * D + j] *= g[at + r].exp());
                let kv: f32 = (0..D).map(|r| state[r * D + j] * k[at + r]).sum();
                let delta = (v[at + j] - kv) * b;
                (0..D).for_each(|r| state[r * D + j] += k[at + r] * delta);
                out[at + j] = (0..D).map(|r| state[r * D + j] * q[at + r]).sum();
            }
        }
        if i == 2 {
            saved = s.clone();
        }
    }
    // in passes for the kernel for many tokens and the one for few
    for passes in [vec![9], vec![4, 1, 2, 2]] {
        let (state, y, save) = (gpu.upload(&start).unwrap(), blank(&gpu, n), blank(&gpu, start.len()));
        let mut first = 0;
        for &t in &passes {
            let at = |b: &DevBuf| b.at(first * h * D * 4);
            let d = Delta { q: at(&gq), k: at(&gk), v: at(&gv), gate: at(&gate), beta: gbeta.at(first * h * 4) };
            let to = if first == 0 { Save { token: 2, to: save.ptr } } else { NOWHERE };
            ops::delta(&gpu, state.ptr, d, at(&y), t, h, to).unwrap();
            first += t;
        }
        close(&read(&gpu, &y), &out, 1e-5, &format!("passes {passes:?}"));
        close(&read(&gpu, &state), &s, 1e-5, &format!("the state after passes {passes:?}"));
        close(&read(&gpu, &save), &saved, 1e-5, &format!("the state saved in passes {passes:?}"));
    }
}

#[test]
fn latent_attention() {
    let gpu = gpu();
    let (t, heads, n, scale) = (10, 32, 333, 0.2);
    let latents: Vec<f32> = noise(n * LATENT, 1).iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let glatents = gpu.upload(&latents).unwrap();
    let q = noise(t * heads * LATENT, 2);
    let gq = gpu.upload(&q).unwrap();
    let half = gpu.alloc(n * LATENT * 2).unwrap();
    ops::to_f16(&gpu, glatents.ptr, half.ptr, n * LATENT).unwrap();
    let (bytes, scales) = (gpu.alloc(n * LATENT).unwrap(), gpu.alloc(n * LATENT / 32 * 2).unwrap());
    ops::to_q8(&gpu, glatents.ptr, bytes.ptr, scales.ptr, n * LATENT).unwrap();
    let scale_bits: Vec<u32> = gpu.read(scales.ptr, n * LATENT / 64).unwrap();
    let steps: Vec<f32> =
        scale_bits.iter().flat_map(|&b| [b as u16, (b >> 16) as u16]).map(|b| f16::from_bits(b).to_f32()).collect();
    let values: Vec<i32> = gpu.read(bytes.ptr, n * LATENT / 4).unwrap();
    let values = values.iter().flat_map(|v| v.to_le_bytes()).map(|b| b as i8 as f32);
    let rounded: Vec<f32> = values.enumerate().map(|(i, v)| v * steps[i / 32]).collect();
    close(&rounded, &latents, 0.6 / 127.0, "int8 latents");

    // each token attends to its own number of positions, spread over all of them
    let counts: Vec<i32> = (0..t as i32).map(|i| [1, 31, 32, 33, 200, 332, 333, 64, 100, 7][i as usize]).collect();
    let ids: Vec<i32> = (0..t * n).map(|i| ((i % n * 5 + i / n) % n) as i32).collect();
    let (gcounts, gids) = (gpu.upload(&counts).unwrap(), gpu.upload(&ids).unwrap());
    let scratch = gpu.alloc(ops::latent_scratch(heads) * 4).unwrap();
    for (keys, from, d) in [(&latents, half.ptr, 0), (&rounded, bytes.ptr, scales.ptr)] {
        let mut want = Vec::new();
        for (i, q) in q.chunks_exact(LATENT).enumerate() {
            let token = i / heads;
            let ids = &ids[token * n..][..counts[token] as usize];
            let keys: Vec<&[f32]> = ids.iter().map(|&s| &keys[s as usize * LATENT..][..LATENT]).collect();
            let scores: Vec<f32> = keys.iter().map(|k| scale * dot(q, k)).collect();
            let most = scores.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
            let sum: f32 = p.iter().sum();
            want.extend((0..LATENT).map(|c| keys.iter().zip(&p).map(|(k, p)| k[c] * p).sum::<f32>() / sum));
        }
        for tokens in [1, 2, 8, t] {
            let y = blank(&gpu, tokens * heads * LATENT);
            let s = Selection { ids: gids.ptr, stride: n, count: gcounts.ptr };
            ops::latent(&gpu, gq.ptr, from, d, s, scale, y.ptr, scratch.ptr, tokens, heads).unwrap();
            close(&read(&gpu, &y), &want[..tokens * heads * LATENT], 2e-3, &format!("{tokens} tokens"));
        }
    }
}

#[test]
fn sparse_index() {
    let gpu = gpu();
    let (dim, pool, heads, tokens, scale) = (128, 4, 3, 150, 0.4);
    let (keys, gates, positions) = (noise(tokens * dim, 1), noise(tokens * dim, 2), noise(pool * dim, 3));
    let [gkeys, ggates, gpositions] = [&keys, &gates, &positions].map(|v| gpu.upload(v).unwrap());
    let (pools, rk, rg) = (blank(&gpu, tokens / pool * dim), blank(&gpu, pool * dim), blank(&gpu, pool * dim));
    let p = Pools {
        pools: pools.ptr,
        ring_keys: rk.ptr,
        ring_gates: rg.ptr,
        positions: gpositions.ptr,
        dim,
        pool,
    };
    // passes that end inside a pool, fill one, and stay within one
    let mut at = 0;
    for t in [1, 1, 5, 2, 90, 3, 48] {
        ops::index_pool(&gpu, p, gkeys.at(at * dim * 4), ggates.at(at * dim * 4), at, t).unwrap();
        at += t;
    }
    assert_eq!(at, tokens);
    let mut pooled = Vec::new();
    for i in 0..tokens / pool * dim {
        let (first, c) = (i / dim * pool, i % dim);
        let e: Vec<f32> = (0..pool).map(|m| (gates[(first + m) * dim + c] + positions[m * dim + c]).exp()).collect();
        let sum: f32 = e.iter().sum();
        pooled.push((0..pool).map(|m| e[m] * keys[(first + m) * dim + c]).sum::<f32>() / sum);
    }
    close(&read(&gpu, &pools), &pooled, 1e-6, "the pooled keys");

    // the last tokens look for their pools
    let (t, at) = (6, tokens - 6);
    let (q, w) = (noise(t * heads * dim, 4), noise(t * heads, 5));
    let [gq, gw] = [&q, &w].map(|v| gpu.upload(v).unwrap());
    let stride = 40;
    let scores = blank(&gpu, t * stride);
    let to = Rows { ptr: scores.ptr, stride };
    ops::index_score(&gpu, p, gq.ptr, gw.ptr, to, at, t, heads, scale).unwrap();
    let got = read(&gpu, &scores);
    let mut rows = Vec::new();
    for i in 0..t {
        let score = |key: &[f32]| -> f32 {
            (0..heads).map(|h| w[i * heads + h] * (scale * dot(&q[(i * heads + h) * dim..][..dim], key)).max(0.0)).sum()
        };
        let want: Vec<f32> = pooled.chunks_exact(dim).take((at + i + 1) / pool).map(score).collect();
        close(&got[i * stride..][..want.len()], &want, 1e-5, "the scores");
        rows.push(want.len());
    }

    let sizes = gpu.upload(&vec![-1i32; t]).unwrap();
    let ids = gpu.upload(&vec![-1i32; t * tokens]).unwrap();
    let s = Selection { ids: ids.ptr, stride: tokens, count: sizes.ptr };
    for (top, ordered) in [(10, true), (10, false), (100, true)] {
        ops::index_select(&gpu, to, s, at, t, pool, top, ordered).unwrap();
        let (n, all): (Vec<i32>, Vec<i32>) =
            (gpu.read(sizes.ptr, t).unwrap(), gpu.read(ids.ptr, t * tokens).unwrap());
        for i in 0..t {
            let mut chosen: Vec<usize> = (0..rows[i]).collect();
            chosen.sort_by(|&a, &b| got[i * stride + b].total_cmp(&got[i * stride + a]));
            chosen.truncate(top);
            chosen.sort();
            let mut want: Vec<i32> = chosen.iter().flat_map(|p| p * pool..(p + 1) * pool).map(|i| i as i32).collect();
            want.extend((rows[i] * pool..=at + i).map(|i| i as i32));
            let mut got = all[i * tokens..][..n[i] as usize].to_vec();
            if !ordered {
                got.sort();
            }
            assert_eq!(got, want, "token {i}, the best {top}");
        }
    }
}
