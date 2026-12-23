//! The kernels between the products of a block, against plain arithmetic.

use monopoly_core::sampling::Rng;
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{Gpu, Limits, args};

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * 6.0 - 3.0) as f32).collect()
}

/// Rows of values and what they are quantized to.
fn check(what: &str, got: &[f32], quantized: (&[i8], &[f32]), want: &[f32]) {
    for (i, want) in want.iter().enumerate() {
        assert!((got[i] - want).abs() < 2e-5 * want.abs().max(1.0), "{what} {i}: {} for {want}", got[i]);
        let back = quantized.0[i] as f32 * quantized.1[i / 32];
        assert!((back - want).abs() <= 0.51 * quantized.1[i / 32], "{what} {i}: {back} for {want}");
    }
}

/// Rows of values, each divided by its root mean square, times `w`.
fn normed(rows: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    let row = |row: &[f32]| {
        let rms = (row.iter().map(|v| (v * v) as f64).sum::<f64>() / d as f64 + 1e-6).sqrt() as f32;
        row.iter().zip(w).map(|(v, w)| v / rms * w).collect::<Vec<_>>()
    };
    rows.chunks(d).flat_map(row).collect()
}

#[test]
fn norms_and_activations() {
    let gpu = Gpu::new(0, monopoly_engine::kernels(), Limits::default()).unwrap();
    let t = 3;
    // more and fewer values than a block has threads, and no multiple of them
    for d in [384, 1024, 2560] {
        let (h, y, w) = (noise(t * d, 1), noise(t * d, 2), noise(d, 3));
        let q = Q8Buf::new(&gpu, t * d).unwrap();
        let (weights, out) = (gpu.upload(&w).unwrap(), gpu.alloc(t * d * 4).unwrap());
        for (pending, few) in [(false, false), (true, false), (false, true), (true, true)] {
            let (hb, yb) = (gpu.upload(&h).unwrap(), gpu.upload(&y).unwrap());
            let sums: Vec<f32> = h.iter().zip(&y).map(|(h, y)| if pending { h + y } else { *h }).collect();
            let (q8, yb) = (q.q8(), if pending { yb.ptr } else { 0 });
            if few {
                let (grid, parts) = ((d.div_ceil(256), t), gpu.alloc(t * d).unwrap());
                gpu.launch("mp_norm_sum", grid, 256, args![hb.ptr, yb, parts.ptr, d as i32]).unwrap();
                gpu.launch("mp_norm_scale", grid, 256, args![
                    hb.ptr, parts.ptr, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
                ])
                .unwrap();
            } else {
                gpu.launch("mp_norm", t, 1024, args![
                    hb.ptr, yb, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
                ])
                .unwrap();
            }
            let want = normed(&sums, &w);
            let values: Vec<i8> = gpu.read(q8.values, t * d).unwrap();
            let scales: Vec<f32> = gpu.read(q8.scales, t * d / 32).unwrap();
            check("norm", &gpu.read(out.ptr, t * d).unwrap(), (&values, &scales), &want);
            assert_eq!(gpu.read::<f32>(hb.ptr, t * d).unwrap(), sums);
        }

        // an output with a norm of its own, and the sums scaled
        let scale = 0.7f32;
        let after = noise(d, 8);
        let own = gpu.upload(&after).unwrap();
        let sums: Vec<f32> = h.iter().zip(normed(&y, &after)).map(|(h, y)| (h + y) * scale).collect();
        for few in [false, true] {
            let (hb, yb, q8) = (gpu.upload(&h).unwrap(), gpu.upload(&y).unwrap(), q.q8());
            if few {
                let (grid, parts) = ((d.div_ceil(256), t), gpu.alloc(t * d).unwrap());
                let second = parts.at(grid.0 * t * 4);
                gpu.launch("mp_norm_sum", grid, 256, args![yb.ptr, 0u64, parts.ptr, d as i32]).unwrap();
                gpu.launch("mp_norm_add", grid, 256, args![
                    hb.ptr, yb.ptr, own.ptr, parts.ptr, d as i32, 1e-6f32, scale,
                ])
                .unwrap();
                gpu.launch("mp_norm_scale", grid, 256, args![
                    hb.ptr, second, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
                ])
                .unwrap();
            } else {
                gpu.launch("mp_norm_both", t, 1024, args![
                    hb.ptr, yb.ptr, own.ptr, 1e-6f32, scale, weights.ptr, out.ptr, q8.values, q8.scales, d as i32,
                    1e-6f32,
                ])
                .unwrap();
            }
            let alone = gpu.upload(&h).unwrap();
            gpu.launch("mp_add_normed", t, 1024, args![alone.ptr, yb.ptr, own.ptr, d as i32, 1e-6f32, scale]).unwrap();
            for sum in [&hb, &alone] {
                let got: Vec<f32> = gpu.read(sum.ptr, t * d).unwrap();
                assert!(got.iter().zip(&sums).all(|(a, b)| (a - b).abs() < 1e-5), "the sums");
            }
            let values: Vec<i8> = gpu.read(q8.values, t * d).unwrap();
            let scales: Vec<f32> = gpu.read(q8.scales, t * d / 32).unwrap();
            check("both norms", &gpu.read(out.ptr, t * d).unwrap(), (&values, &scales), &normed(&sums, &w));
            let got: Vec<f32> = gpu.read(hb.ptr, t * d).unwrap();
            assert!(got.iter().zip(&sums).all(|(a, b)| (a - b).abs() < 1e-5));
        }

        // the drafting head's input: the embeddings, and the states before them
        let (states, second) = (noise(t * d, 6), noise(d, 7));
        let [e, s, w2] = [&h, &states, &second].map(|v| gpu.upload(v).unwrap());
        let q = Q8Buf::new(&gpu, 2 * t * d).unwrap();
        gpu.launch("mp_head_input", (2, t), 1024, args![
            e.ptr, s.ptr, s.at(d * 4), weights.ptr, w2.ptr, q.q8().values, q.q8().scales, d as i32, 1e-6f32,
        ])
        .unwrap();
        let (e, s) = (normed(&h, &w), normed(&states, &second));
        let rows = e.chunks(d).zip(s.chunks(d)).flat_map(|(e, s)| [e, s].concat()).collect::<Vec<_>>();
        let values: Vec<i8> = gpu.read(q.q8().values, 2 * t * d).unwrap();
        let scales: Vec<f32> = gpu.read(q.q8().scales, 2 * t * d / 32).unwrap();
        check("input of the head", &rows, (&values, &scales), &rows);
    }

    let n = 640;
    let (gate, up) = (noise(t * n, 4), noise(t * n, 5));
    let q = Q8Buf::new(&gpu, t * n).unwrap();
    let out = gpu.alloc(t * n * 4).unwrap();
    // one after the other, then row by row
    let rows = gate.chunks(n).zip(up.chunks(n)).flat_map(|(g, u)| [g, u]).collect::<Vec<_>>().concat();
    for (both, stride, second) in [([&gate[..], &up].concat(), n, t * n), (rows, 2 * n, n)] {
        let both = gpu.upload(&both).unwrap();
        let silu = |g: f32, u: f32| g / (1.0 + (-g).exp()) * u;
        let gelu = |g: f32, u: f32| 0.5 * g * (1.0 + (0.7978846 * (g + 0.044715 * g.powi(3))).tanh()) * u;
        let limit = 1.5f32;
        let square = |_: f32, u: f32| (limit * (u / limit).tanh()).max(0.0).powi(2);
        for (act, f) in [(0i32, &silu as &dyn Fn(f32, f32) -> f32), (1, &gelu), (2, &square)] {
            let want: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| f(g, u)).collect();
            gpu.launch("mp_gated", (n.div_ceil(256), t), 256, args![
                both.ptr, stride as i32, both.at(second * 4), stride as i32, act, limit, out.ptr,
                q.q8().values, q.q8().scales, n as i32,
            ])
            .unwrap();
            let values: Vec<i8> = gpu.read(q.q8().values, t * n).unwrap();
            let scales: Vec<f32> = gpu.read(q.q8().scales, t * n / 32).unwrap();
            check("gated", &gpu.read(out.ptr, t * n).unwrap(), (&values, &scales), &want);
        }
    }
}
