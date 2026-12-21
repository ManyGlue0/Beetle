use monopoly_cuda::{DevBuf, Gpu, Limits, args};

use super::{close, noise, sigmoid, silu};
use crate::kv::{KvFormat, KvFormats};

fn gpu() -> Gpu {
    Gpu::new(0, crate::KERNELS, Limits::default()).unwrap()
}

fn read(gpu: &Gpu, buf: &DevBuf) -> Vec<f32> {
    gpu.read(buf.ptr, buf.bytes / 4).unwrap()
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
    let args = args![out.ptr, bz.ptr, (nv * HD) as i32, bnorm.ptr, xq.ptr, xd.ptr, eps];
    gpu.launch("qw_delta_out", (nv, t), 128, args).unwrap();
    let gated: Vec<f32> = want
        .chunks(HD)
        .zip(z.chunks(HD))
        .flat_map(|(o, z)| {
            let rms = (o.iter().map(|v| v * v).sum::<f32>() / HD as f32 + eps).sqrt();
            (0..HD).map(|j| o[j] / rms * norm[j] * sigmoid(z[j])).collect::<Vec<_>>()
        })
        .collect();
    let (q, d): (Vec<i8>, Vec<f32>) = (gpu.read(xq.ptr, xq.bytes).unwrap(), read(&gpu, &xd));
    let got: Vec<f32> = q.iter().enumerate().map(|(i, &q)| q as f32 * d[i / 32]).collect();
    close("output", &got, &gated, 0.51 / 127.0);
}

fn half(bytes: &[u8], i: usize) -> f32 {
    let h = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if h >> 15 == 1 { -v } else { v }
}

/// A row of the KV cache as the layout in `kv.cuh` says.
fn kv_row(fmt: KvFormat, row: &[u8]) -> Vec<f32> {
    let low = |c: usize| (row[c / 2] >> (4 * (c % 2)) & 15) as i32;
    let value = |c: usize| match fmt {
        KvFormat::F16 => half(row, c),
        KvFormat::Q8 => row[c] as i8 as f32 * half(&row[256..], c / 32),
        KvFormat::Q6 => {
            let high = (row[128 + c / 4] >> (2 * (c % 4)) & 3) as i32;
            (low(c) + 16 * high - 32) as f32 * half(&row[192..], c / 32)
        }
        KvFormat::Q4 => (low(c) - 8) as f32 * half(&row[128..], c / 32),
    };
    (0..256).map(value).collect()
}

/// The cache of every format, and attention over all the cells before a token (tensor cores) or a list of them.
#[test]
fn attention() {
    const HD: usize = 256;
    let gpu = gpu();
    let (heads, kv_heads, n_rot, t, eps) = (8usize, 2usize, 64usize, 150usize, 1e-6f32);
    let group = heads / kv_heads;
    let (qg, k, v) = (noise(t * heads * 2 * HD, 1), noise(t * kv_heads * HD, 2), noise(t * kv_heads * HD, 3));
    let (q_norm, k_norm) = (noise(HD, 4), noise(HD, 5));
    let freq: Vec<f32> = (0..n_rot / 2).map(|p| 1e6f32.powf(-2.0 * p as f32 / n_rot as f32)).collect();
    let rope = [&freq[..], &vec![0.0; n_rot / 2 + 4]].concat();
    let prepared = |x: &[f32], w: &[f32], position: usize| -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / HD as f32 + eps).sqrt();
        let x: Vec<f32> = x.iter().zip(w).map(|(x, w)| x / rms * w).collect();
        let half = n_rot / 2;
        let turned = |i: usize| {
            let (sin, cos) = (position as f64 * freq[i % half] as f64).sin_cos();
            let (a, b) = (x[i % half] as f64, x[i % half + half] as f64);
            (if i < half { a * cos - b * sin } else { a * sin + b * cos }) as f32
        };
        (0..HD).map(|i| if i < n_rot { turned(i) } else { x[i] }).collect()
    };
    let q: Vec<f32> =
        (0..t * heads).flat_map(|i| prepared(&qg[i * 2 * HD..][..HD], &q_norm, i / heads)).collect();
    let keys: Vec<f32> =
        (0..t * kv_heads).flat_map(|i| prepared(&k[i * HD..][..HD], &k_norm, i / kv_heads)).collect();

    let [bqg, bk, bv, bqn, bkn, brope] = [&qg, &k, &v, &q_norm, &k_norm, &rope].map(|v| gpu.upload(v).unwrap());
    let position = gpu.upload(&[0i32]).unwrap();
    let chunks = 8usize;
    let bq = gpu.alloc(q.len() * 4).unwrap();
    let partial = gpu.alloc(t * heads * chunks * HD * 4).unwrap();
    let sums = gpu.alloc(t * heads * chunks * 2 * 4).unwrap();
    let out = gpu.alloc(t * heads * HD * 4).unwrap();
    let (hi, ki, hdi, ci) = (heads as i32, kv_heads as i32, HD as i32, chunks as i32);
    let scale = 1.0 / (HD as f32).sqrt();
    for formats in ["f16", "q8", "q6", "q4", "q8:q4"] {
        let kv: KvFormats = formats.parse().unwrap();
        let (kf, vf) = (kv.keys as i32, kv.values as i32);
        let kc = gpu.alloc(t * kv_heads * kv.keys.row_bytes()).unwrap();
        let vc = gpu.alloc(t * kv_heads * kv.values.row_bytes()).unwrap();
        let args = args![
            bqg.ptr, bk.ptr, bv.ptr, bqn.ptr, bkn.ptr, bq.ptr, kc.ptr, vc.ptr, kf, vf, position.ptr, hi, ki, hdi,
            n_rot as i32, brope.ptr, eps, 0i32,
        ];
        gpu.launch_shared("qw_attn_prep", (heads + kv_heads, t), HD, HD * 4, args).unwrap();
        close("queries", &read(&gpu, &bq), &q, 1e-5);
        let cache = |buf: &DevBuf, fmt: KvFormat| -> Vec<f32> {
            let bytes: Vec<u8> = gpu.read(buf.ptr, buf.bytes).unwrap();
            bytes.chunks(fmt.row_bytes()).flat_map(|row| kv_row(fmt, row)).collect()
        };
        let (kc_cpu, vc_cpu) = (cache(&kc, kv.keys), cache(&vc, kv.values));
        let step = |fmt| match fmt {
            KvFormat::F16 => 1e-3,
            KvFormat::Q8 => 0.51 / 127.0,
            KvFormat::Q6 => 0.51 / 31.0,
            KvFormat::Q4 => 0.13,
        };
        close(&format!("keys in {}", kv.keys), &kc_cpu, &keys, step(kv.keys));
        close(&format!("values in {}", kv.values), &vc_cpu, &v, step(kv.values));

        let attend = |token: usize, cells: &[usize]| -> Vec<f32> {
            let mut out = Vec::new();
            for h in 0..heads {
                let q = &q[(token * heads + h) * HD..][..HD];
                let row = |c: usize| (c * kv_heads + h / group) * HD;
                let dot = |&c: &usize| q.iter().zip(&kc_cpu[row(c)..]).map(|(a, b)| a * b).sum::<f32>() * scale;
                let scores: Vec<f32> = cells.iter().map(dot).collect();
                let best = scores.iter().fold(f32::MIN, |m, &s| m.max(s));
                let weights: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
                let sum: f32 = weights.iter().sum();
                out.extend((0..HD).map(|i| {
                    let value: f32 = cells.iter().zip(&weights).map(|(&c, w)| w * vc_cpu[row(c) + i]).sum();
                    value / sum * sigmoid(qg[(token * heads + h) * 2 * HD + HD + i])
                }));
            }
            out
        };

        // every third cell missing, but never the token's own; the first token has one cell
        let stride = t;
        let lists: Vec<Vec<usize>> = (0..t).map(|i| (0..=i).filter(|c| (i - c) % 3 != 1).collect()).collect();
        let mut cells = vec![0i32; t * stride];
        for (row, list) in cells.chunks_mut(stride).zip(&lists) {
            row.iter_mut().zip(list).for_each(|(to, &c)| *to = c as i32);
        }
        let counts: Vec<i32> = lists.iter().map(|l| l.len() as i32).collect();
        let (bcells, bcounts) = (gpu.upload(&cells).unwrap(), gpu.upload(&counts).unwrap());
        let args = args![
            bq.ptr, kc.ptr, vc.ptr, kf, vf, bcells.ptr, bcounts.ptr, partial.ptr, sums.ptr, 0i32, ki, scale,
            stride as i32,
        ];
        gpu.launch(&format!("qw_attn_split_{group}"), (kv_heads, chunks, t), 256, args).unwrap();
        let args = args![
            partial.ptr, sums.ptr, bqg.ptr, out.ptr, hi, ki, ci, hdi, bcells.ptr, bcounts.ptr, 0i32, stride as i32,
        ];
        gpu.launch("qw_attn_combine", (heads, t), HD, args).unwrap();
        let want: Vec<f32> = lists.iter().enumerate().flat_map(|(i, list)| attend(i, list)).collect();
        close(&format!("{formats}, chosen cells"), &read(&gpu, &out), &want, 1e-4);

        if gpu.info.compute_capability.0 < 8 {
            continue;
        }
        let width = 128usize;
        let args = args![
            bq.ptr, kc.ptr, vc.ptr, kf, vf, position.ptr, partial.ptr, sums.ptr, t as i32, ki, ci, width as i32, scale,
        ];
        let grid = (t.div_ceil(64 / group), kv_heads, t.div_ceil(width));
        gpu.launch(&format!("qw_attn_prefix_{group}"), grid, 128, args).unwrap();
        let args = args![partial.ptr, sums.ptr, bqg.ptr, out.ptr, position.ptr, hi, ci, width as i32, hdi];
        gpu.launch("qw_attn_prefix_combine", (heads, t), HD, args).unwrap();
        let want: Vec<f32> = (0..t).flat_map(|i| attend(i, &(0..=i).collect::<Vec<_>>())).collect();
        // it calculates in f16
        close(&format!("{formats}, every cell"), &read(&gpu, &out), &want, 5e-3);
    }
}

#[test]
fn best_blocks() {
    let gpu = gpu();
    // few levels make ties, which go to the earlier block; the second case takes several passes over the scores
    for (blocks, top, levels) in [(1500usize, 512usize, 5.0f32), (40000, 2048, 1e9), (300, 512, 5.0)] {
        let block = 4;
        let last = blocks * block + 1;
        let scores: Vec<f32> = noise(blocks, 1).iter().map(|v| (v * levels).round().max(0.0) / levels).collect();
        let (bs, position) = (gpu.upload(&scores).unwrap(), gpu.upload(&[last as i32]).unwrap());
        let (cells, count) = (gpu.alloc((top + 1) * block * 4).unwrap(), gpu.alloc(4).unwrap());
        let args = args![
            bs.ptr, blocks as i32, position.ptr, top as i32, block as i32, cells.ptr, ((top + 1) * block) as i32,
            count.ptr, 0i32, 0i32,
        ];
        gpu.launch("qw_select", 1, 1024, args).unwrap();
        let n = gpu.read::<i32>(count.ptr, 1).unwrap()[0] as usize;
        let got: Vec<i32> = gpu.read(cells.ptr, n).unwrap();
        let mut best: Vec<usize> = (0..blocks).collect();
        best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        best.truncate(top);
        best.sort();
        let want = best.iter().flat_map(|b| b * block..(b + 1) * block).chain(blocks * block..last + 1);
        assert!(got.iter().map(|&c| c as usize).eq(want), "the best {top} of {blocks}");
    }
}

/// The routing of a chunk, and the router kernel that also does the product and quantizes.
#[test]
fn routing() {
    let gpu = gpu();
    let (d, experts, used) = (512usize, 256usize, 8usize);
    let (w, x) = (noise((experts + 1) * d, 1), noise(d, 2));
    let logits: Vec<f32> = w.chunks(d).map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
    let mut best: Vec<usize> = (0..experts).collect();
    best.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    best.truncate(used);
    let sum: f32 = best.iter().map(|&e| (logits[e] - logits[best[0]]).exp()).sum();
    let shares: Vec<f32> = best.iter().map(|&e| (logits[e] - logits[best[0]]).exp() / sum).collect();

    let (bw, bx, y) = (gpu.upload(&w).unwrap(), gpu.upload(&x).unwrap(), gpu.alloc((experts + 1) * 4).unwrap());
    let (ids, weights) = (gpu.alloc(used * 4).unwrap(), gpu.alloc(used * 4).unwrap());
    let (xq, xd, done) = (gpu.alloc(d).unwrap(), gpu.alloc(d / 32 * 4).unwrap(), gpu.alloc(4).unwrap());
    let check = |what: &str| {
        let got: Vec<i32> = gpu.read(ids.ptr, used).unwrap();
        assert!(got.iter().map(|&e| e as usize).eq(best.iter().copied()), "{what}");
        close(what, &read(&gpu, &weights), &shares, 1e-4);
        gpu.clear(&ids).unwrap();
    };
    let (n, k, e, u) = ((experts + 1) as i32, d as i32, experts as i32, used as i32);
    for _ in 0..2 {
        let args = args![bw.ptr, bx.ptr, y.ptr, n, k, xq.ptr, xd.ptr, ids.ptr, weights.ptr, e, u, done.ptr];
        gpu.launch("qw_router", (experts + 1).div_ceil(4), 256, args).unwrap();
        close("router", &read(&gpu, &y), &logits, 1e-5);
        check("one token");
        let q: Vec<i8> = gpu.read(xq.ptr, d).unwrap();
        let off = monopoly_core::codecs::quant_q8_1(&x).0.iter().zip(&q).map(|(a, b)| (a - b).abs()).max();
        assert!(off <= Some(1));
    }
    gpu.launch("qw_route", 1, 32, args![y.ptr, n, ids.ptr, weights.ptr, e, u]).unwrap();
    check("a chunk");
}
