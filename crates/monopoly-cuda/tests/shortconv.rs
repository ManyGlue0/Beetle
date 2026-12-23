//! The convolutions over tokens against plain code.

use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits, args};

const D: usize = 288;
const T: usize = 21;

/// b * x of each token and channel, c, and the weights.
fn values(k: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(9);
    let mut some = |n: usize| (0..n).map(|_| 2.0 * rng.uniform() as f32 - 1.0).collect::<Vec<f32>>();
    (some(T * 3 * D), some(D * k))
}

#[test]
fn both_ways() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    for (k, apart) in [(3, 0), (3, 8), (7, T), (5, 1)] {
        let (rows, w) = values(k);
        let [input, weights] = [&rows, &w].map(|v| gpu.upload(v).unwrap());
        let [out, quantized, scales] = [4, 1, 4].map(|n| gpu.alloc(T * D * n).unwrap());
        gpu.launch("mp_centred_conv", (D.div_ceil(256), T), 256, args![
            input.ptr, weights.ptr, T as i32, apart as i32, D as i32, k as i32, out.ptr, quantized.ptr, scales.ptr,
        ])
        .unwrap();
        let got: Vec<f32> = gpu.read(out.ptr, T * D).unwrap();
        let bytes: Vec<i8> = gpu.read(quantized.ptr, T * D).unwrap();
        let scales: Vec<f32> = gpu.read(scales.ptr, T * D / 32).unwrap();
        for (i, got) in got.iter().enumerate() {
            let (token, channel) = (i / D, i % D);
            let seen = if token < apart { 0..apart } else { 0..T };
            let term = |j: usize| {
                let from = (token + j).checked_sub(k / 2).filter(|from| seen.contains(from))?;
                let row = &rows[from * 3 * D..][..3 * D];
                Some(w[channel * k + j] * row[channel] * row[2 * D + channel])
            };
            let want = (0..k).filter_map(term).sum::<f32>() * rows[(3 * token + 1) * D + channel];
            assert!((got - want).abs() < 1e-5, "{k} tokens, {apart} apart, token {token}: {got} and {want}");
            let rounded = f32::from(bytes[i]) * scales[i / 32];
            assert!((rounded - want).abs() <= 0.51 * scales[i / 32] + 1e-5, "{rounded} and {want}");
        }
    }
}
