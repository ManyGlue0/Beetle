//! What adapters add to products, against the same sums on the CPU. This needs an NVIDIA GPU.

use std::sync::Arc;

use monopoly_core::codecs::{self, F16, Q8_0};
use monopoly_core::lora::Pair;
use monopoly_cuda::gated::{Step, Tokens};
use monopoly_cuda::lora::{Change, room};
use monopoly_cuda::ops::{Matrix, Q8Buf};
use monopoly_cuda::{Gpu, Limits};

const K: usize = 512;
const MOST: usize = 130;

fn noise(n: usize, mut seed: u64) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform()).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[test]
fn changes_match_the_cpu() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let activations = noise(MOST * K, 1);
    let x = gpu.upload(&activations).unwrap();
    let q = Q8Buf::new(&gpu, MOST * K).unwrap();
    q.q8().quantize(&gpu, x.ptr, MOST * K).unwrap();
    // what the GPU makes of them
    let (values, scales) = codecs::quant_q8_1(&activations);
    let rounded: Vec<f32> = values.iter().enumerate().map(|(i, &v)| v as f32 * scales[i / 32]).collect();

    let room = Arc::new(gpu.alloc(room(150, MOST)).unwrap());
    let parts = gpu.alloc(MOST * 4096 * 4).unwrap();
    // (format, rows of the matrix, then for each change: from which row on, rows, rank)
    let matrices: [(u32, usize, &[(usize, usize, usize)]); 5] = [
        (Q8_0, 700, &[(0, 700, 16)]),
        (Q8_0, 300, &[(0, 100, 5), (100, 200, 64)]),
        (F16, 200, &[(0, 200, 150)]),
        (Q8_0, 100, &[]),
        (Q8_0, 40, &[(0, 40, 24)]),
    ];
    let mut wanted = Vec::new();
    let loaded: Vec<[Matrix; 2]> = matrices
        .iter()
        .map(|&(format, n, changes)| {
            let rows = codecs::random_rows(format, K, n, n as u64);
            let load = || Matrix::upload(&gpu, format, K, &rows).unwrap();
            let mut changed = load();
            for &(first, n, rank) in changes {
                // small values, as in real ones
                let a: Vec<f32> = noise(K * rank, rank as u64).iter().map(|v| 1e-4 * v).collect();
                let b = noise(rank * n, 7);
                let pair = Pair { target: "a matrix".into(), k: K, n, rank, scale: 1e3 };
                let u = |x: &[f32]| a.chunks(K).map(|a| 1e3 * dot(a, x)).collect::<Vec<_>>();
                let inner: Vec<Vec<f32>> = rounded.chunks(K).map(u).collect();
                let rows = b.chunks(rank);
                wanted.push(inner.iter().map(|u| rows.clone().map(|b| dot(b, u)).collect()).collect::<Vec<Vec<f32>>>());
                changed.changes.push(Change::new(&gpu, &pair, [a.clone(), b.clone()], first, &room).unwrap());
            }
            [load(), changed]
        })
        .collect();

    for t in [1, 2, 7, 16, 17, MOST] {
        for single in [true, false] {
            if single && t > 1 {
                continue;
            }
            let tokens = Tokens::Next { stream: 0 };
            let step = Step { gpu: &gpu, q8: q.q8(), parts: &parts, t, single, tokens };
            let out: Vec<_> = matrices.iter().map(|m| gpu.alloc(t * m.1 * 4).unwrap()).collect();
            let results = [0, 1].map(|which| {
                let products: Vec<_> = loaded.iter().zip(&out).map(|(m, y)| (&m[which], y.ptr)).collect();
                step.products(x.ptr, &products).unwrap();
                out.iter().map(|y| gpu.read::<f32>(y.ptr, y.bytes / 4).unwrap()).collect::<Vec<_>>()
            });
            let mut wanted = wanted.iter();
            for (i, &(_, n, changes)) in matrices.iter().enumerate() {
                let [plain, changed] = [0, 1].map(|which| &results[which][i][..t * n]);
                if changes.is_empty() {
                    assert_eq!(plain, changed);
                }
                for &(first, rows, rank) in changes {
                    let want = wanted.next().unwrap();
                    let largest = want.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
                    for (token, want) in want[..t].iter().enumerate() {
                        for (row, want) in want.iter().enumerate() {
                            let at = token * n + first + row;
                            let off = (changed[at] - plain[at] - want).abs() / largest;
                            // A is rounded to 8 bits
                            assert!(off < 1e-2, "matrix {i}, rank {rank}, {rows} rows, token {token} of {t}: {off}");
                        }
                    }
                }
            }
        }
    }
}
