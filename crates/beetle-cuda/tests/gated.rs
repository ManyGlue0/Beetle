//! The token mixers of `beetle_cuda::gated` against plain CPU code. These need an NVIDIA GPU.

use beetle_cuda::gated::Gate;
use beetle_cuda::{DevBuf, Gpu, Limits, args};

fn gpu() -> Gpu {
    Gpu::new(0, &[], Limits::default()).unwrap()
}

fn read(gpu: &Gpu, buf: &DevBuf) -> Vec<f32> {
    gpu.read(buf.ptr, buf.bytes / 4).unwrap()
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15);
    let mut uniform = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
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
fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let e = error(got, want);
    assert!(e <= tolerance, "{what}: error {e:.1e}, more than {tolerance:.0e}");
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[test]
fn causal_conv_in_chunks() {
    let gpu = gpu();
    let (c, k, dilation, t) = (300usize, 4usize, 3usize, 16usize);
    let history = (k - 1) * dilation;
    let (x, w, before) = (noise(t * c, 1), noise(c * k, 2), noise(history * c, 3));
    let all = [&before[..], &x[..]].concat();
    let want: Vec<f32> = (0..t * c)
        .map(|i| {
            let (row, ch) = (i / c + history, i % c);
            silu((0..k).map(|j| w[ch * k + j] * all[(row - (k - 1 - j) * dilation) * c + ch]).sum())
        })
        .collect();
    let (bx, bw, state) = (gpu.upload(&x).unwrap(), gpu.upload(&w).unwrap(), gpu.upload(&before).unwrap());
    let y = gpu.alloc(t * c * 4).unwrap();
    let mut done = 0;
    // shorter and longer than the history
    for n in [1usize, 2, 10, 3] {
        let (from, to) = (bx.at(done * c * 4), y.at(done * c * 4));
        let (ci, ki, di) = (c as i32, k as i32, dilation as i32);
        let blocks = c.div_ceil(256);
        gpu.launch("qw_conv", (blocks, n), 256, args![from, ci, state.ptr, bw.ptr, to, ci, ci, ki, di]).unwrap();
        gpu.launch("qw_conv_state", blocks, 256, args![from, ci, state.ptr, ci, ki, di, n as i32]).unwrap();
        done += n;
    }
    close("conv", &read(&gpu, &y), &want, 1e-5);
    assert!(read(&gpu, &state) == all[t * c..]);
}

/// The kernel for a few tokens against those for a chunk: the output, the state and the states after each token.
#[test]
fn conv_of_a_few_tokens() {
    let gpu = gpu();
    // two blocks of queries, two of keys and one more
    let (c, k, heads, eps) = (5 * 256usize, 4usize, 4usize, 1e-6f32);
    for (dilation, t) in [(1usize, 1usize), (1, 3), (2, 8), (5, 4)] {
        let history = (k - 1) * dilation;
        let (x, w) = (gpu.upload(&noise(t * c, 1)).unwrap(), gpu.upload(&noise(c * k, 2)).unwrap());
        let run = |few: bool| {
            let state = gpu.upload(&noise(history * c, 3)).unwrap();
            let [y, slots] = [t, t * history].map(|rows| gpu.upload(&vec![0f32; rows * c]).unwrap());
            let (ci, ki, di, ti, blocks, n) = (c as i32, k as i32, dilation as i32, t as i32, c / 256, t as i32 - 1);
            if few {
                let args = args![
                    x.ptr, ci, state.ptr, w.ptr, y.ptr, ci, ci, ki, di, ti, slots.ptr, n, heads as i32, eps,
                ];
                gpu.launch("qw_conv_tokens", blocks, 256, args).unwrap();
            } else {
                let args = args![x.ptr, ci, state.ptr, w.ptr, y.ptr, ci, ci, ki, di];
                gpu.launch("qw_conv", (blocks, t), 256, args).unwrap();
                let args = args![x.ptr, ci, state.ptr, slots.ptr, ci, ki, di, n];
                gpu.launch("qw_conv_slots", blocks, 256, args).unwrap();
                gpu.launch("qw_conv_state", blocks, 256, args![x.ptr, ci, state.ptr, ci, ki, di, ti]).unwrap();
                gpu.launch("qw_l2norm_qk", (2 * heads, t), 128, args![y.ptr, ci, heads as i32, eps]).unwrap();
            }
            [y, state, slots].map(|buf| read(&gpu, &buf))
        };
        let (got, want) = (run(true), run(false));
        close("output", &got[0], &want[0], 1e-6);
        assert!(got[1..] == want[1..], "states after {t} tokens, dilation {dilation}");
    }
}

/// The recurrence, for one token and for a chunk.
#[test]
fn delta_net() {
    const HD: usize = 128;
    let gpu = gpu();
    let (nk, nv, t, eps) = (2usize, 4usize, 6usize, 1e-6f32);
    let channels = (2 * nk + nv) * HD;
    let (conv, ba, z) = (noise(t * channels, 1), noise(t * 2 * nv, 2), noise(t * nv * HD, 3));
    let (dt, norm) = (noise(nv, 4), noise(HD, 5));
    let a: Vec<f32> = noise(nv, 6).iter().map(|v| -(v.abs() + 0.1)).collect();
    let start: Vec<f32> = noise(nv * HD * HD, 7).iter().map(|v| 0.1 * v).collect();

    let mut state = start.clone();
    let mut want = Vec::new();
    for i in 0..t {
        let conv = &conv[i * channels..][..channels];
        for h in 0..nv {
            let normed = |head: usize, scale: f32| -> Vec<f32> {
                let v = &conv[head * HD..(head + 1) * HD];
                let size = (v.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                v.iter().map(|x| x / size * scale).collect()
            };
            let (q, k) = (normed(h % nk, 1.0 / (HD as f32).sqrt()), normed(nk + h % nk, 1.0));
            let v = &conv[(2 * nk + h) * HD..][..HD];
            let beta = sigmoid(ba[i * 2 * nv + h]);
            let decay = ((ba[i * 2 * nv + nv + h] + dt[h]).exp().ln_1p() * a[h]).exp();
            let s = &mut state[h * HD * HD..][..HD * HD];
            s.iter_mut().for_each(|v| *v *= decay);
            for j in 0..HD {
                let predicted: f32 = (0..HD).map(|r| s[r * HD + j] * k[r]).sum();
                let delta = (v[j] - predicted) * beta;
                (0..HD).for_each(|r| s[r * HD + j] += k[r] * delta);
                want.push((0..HD).map(|r| s[r * HD + j] * q[r]).sum::<f32>());
            }
        }
    }

    let [bconv, bba, bz, bdt, bnorm, ba_] = [&conv, &ba, &z, &dt, &norm, &a].map(|v| gpu.upload(v).unwrap());
    let out = gpu.alloc(t * nv * HD * 4).unwrap();
    let (nki, nvi, ci) = (nk as i32, nv as i32, channels as i32);
    let s = gpu.upload(&start).unwrap();
    for i in 0..t {
        let args = args![
            bconv.at(i * channels * 4), bba.at(i * 2 * nv * 4), bdt.ptr, ba_.ptr, s.ptr, out.at(i * nv * HD * 4), nki,
            nvi, eps,
        ];
        gpu.launch("qw_deltanet", (nv, 4), 128, args).unwrap();
    }
    close("steps", &read(&gpu, &out), &want, 1e-4);
    close("state after steps", &read(&gpu, &s), &state, 1e-4);

    gpu.write(s.ptr, &start).unwrap();
    gpu.launch("qw_l2norm_qk", (2 * nk, t), 128, args![bconv.ptr, ci, nki, eps]).unwrap();
    let args = args![
        bconv.ptr, ci, bba.ptr, 2 * nvi, bdt.ptr, ba_.ptr, s.ptr, out.ptr, nki, nvi, t as i32, 0u64, 0i32,
    ];
    gpu.launch("qw_deltanet_seq", (nv, 4), 128, args).unwrap();
    close("chunk", &read(&gpu, &out), &want, 1e-4);
    close("state after a chunk", &read(&gpu, &s), &state, 1e-4);

    // the norm and gate of the output, through its quantized form
    let (xq, xd) = (gpu.alloc(t * nv * HD).unwrap(), gpu.alloc(t * nv * HD / 32 * 4).unwrap());
    for (gate, function) in [(Gate::Sigmoid, sigmoid as fn(f32) -> f32), (Gate::Silu, silu)] {
        let args = args![out.ptr, bz.ptr, (nv * HD) as i32, bnorm.ptr, xq.ptr, xd.ptr, eps, gate as i32];
        gpu.launch("qw_delta_out", (nv, t), 128, args).unwrap();
        let gated: Vec<f32> = want
            .chunks(HD)
            .zip(z.chunks(HD))
            .flat_map(|(o, z)| {
                let rms = (o.iter().map(|v| v * v).sum::<f32>() / HD as f32 + eps).sqrt();
                (0..HD).map(|j| o[j] / rms * norm[j] * function(z[j])).collect::<Vec<_>>()
            })
            .collect();
        let (q, d): (Vec<i8>, Vec<f32>) = (gpu.read(xq.ptr, xq.bytes).unwrap(), read(&gpu, &xd));
        let got: Vec<f32> = q.iter().enumerate().map(|(i, &q)| q as f32 * d[i / 32]).collect();
        close(&format!("output, {gate:?}"), &got, &gated, 0.51 / 127.0);
    }
}
