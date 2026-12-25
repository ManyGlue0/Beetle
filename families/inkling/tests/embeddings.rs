//! These need an NVIDIA GPU, and no model.

use beetle_core::codecs::{BF16, F16, F32, IQ4_XS, Q4_K, Q5_1, Q6_K, dequant_row, random_rows, row_bytes};
use beetle_cuda::{Limits, args};

#[test]
fn tokens_get_their_rows_in_every_kind_of_format() {
    const D: usize = 2048;
    let gpu = beetle_inkling::gpu(Limits::default()).unwrap();
    let norm: Vec<f32> = (0..D).map(|i| 1.0 + (i % 7) as f32 * 0.25).collect();
    let tokens = [3i32, 0, 5];
    let (weights, at) = (gpu.upload(&norm).unwrap(), gpu.upload(&tokens).unwrap());
    for fmt in [F32, F16, BF16, Q4_K, Q5_1, Q6_K, IQ4_XS] {
        let table = random_rows(fmt, D, 6, 11);
        let rows = gpu.upload(&[&table[..], &[0; 64]].concat()).unwrap();
        let out = gpu.alloc(tokens.len() * D * 4).unwrap();
        let row = |t: i32| dequant_row(fmt, &table[t as usize * row_bytes(fmt, D)..], D);

        let normed = args![rows.ptr, fmt as i32, at.ptr, weights.ptr, out.ptr, D as i32, 1e-6f32];
        gpu.launch("ink_embed_gen", tokens.len(), 256, normed).unwrap();
        for (got, &t) in gpu.read::<f32>(out.ptr, tokens.len() * D).unwrap().chunks(D).zip(&tokens) {
            let row = row(t);
            let scale = (row.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-6).sqrt().recip();
            for ((got, v), norm) in got.iter().zip(&row).zip(&norm) {
                let want = v * scale * norm;
                assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "format {fmt}: {got}, not {want}");
            }
        }

        // for training they are taken as they are
        let plain = args![at.ptr, rows.ptr, fmt as i32, D as i32, out.ptr];
        gpu.launch("tr_embed", tokens.len(), 64, plain).unwrap();
        let want: Vec<f32> = tokens.iter().flat_map(|&t| row(t)).collect();
        assert_eq!(gpu.read::<f32>(out.ptr, tokens.len() * D).unwrap(), want, "format {fmt}");
    }
}
