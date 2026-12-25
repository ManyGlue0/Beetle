use super::*;

/// ggml's `dequantize_row_q2_K`, transcribed.
#[test]
fn q2_k_matches_ggml() {
    let row = random_rows(Q2_K, 1024, 1, 7);
    let mut expected = Vec::new();
    for b in row.chunks_exact(84) {
        let (d, dmin) = (f16(&b[80..]), f16(&b[82..]));
        let mut scales = b[..16].iter();
        for q in b[16..80].chunks_exact(32) {
            for shift in [0, 2, 4, 6] {
                for half in q.chunks_exact(16) {
                    let sc = scales.next().unwrap();
                    let (dl, ml) = (d * (sc & 15) as f32, dmin * (sc >> 4) as f32);
                    expected.extend(half.iter().map(|v| dl * ((v >> shift) & 3) as f32 - ml));
                }
            }
        }
    }
    assert_eq!(dequant_row(Q2_K, &row, 1024), expected);
}

/// ggml's `dequantize_row_q4_1`, transcribed.
#[test]
fn q4_1_matches_ggml() {
    let row = random_rows(Q4_1, 256, 1, 7);
    let mut expected = Vec::new();
    for b in row.chunks_exact(20) {
        let (d, m) = (f16(b), f16(&b[2..]));
        expected.extend(b[4..].iter().map(|v| (v & 15) as f32 * d + m));
        expected.extend(b[4..].iter().map(|v| (v >> 4) as f32 * d + m));
    }
    assert_eq!(dequant_row(Q4_1, &row, 256), expected);
}

#[test]
fn every_format_decodes_to_finite_varied_values() {
    for &fmt in QUANTIZED {
        let v = dequant_row(fmt, &random_rows(fmt, 512, 1, fmt as u64), 512);
        assert_eq!(v.len(), 512);
        assert!(v.iter().all(|x| x.is_finite()), "format {fmt}");
        assert!(v.iter().any(|x| *x > 0.0) && v.iter().any(|x| *x < 0.0), "format {fmt}");
    }
}

#[test]
fn repacked_q8_0_holds_the_same_values() {
    let row = random_rows(Q8_0, 512, 1, 3);
    let (fmt, packed) = repack(Q8_0, 512, &row);
    assert_eq!((fmt, packed.len()), (Q8_0R, row.len()));
    assert_eq!(dequant_row(fmt, &packed, 512), dequant_row(Q8_0, &row, 512));
    // not in whole blocks of 256: left alone
    assert_eq!(repack(Q8_0, 288, &row[..306]).0, Q8_0);
}

#[test]
fn activations_quantize_within_half_a_step() {
    let mut x: Vec<f32> = (0..64).map(|i| ((i * 37) % 64) as f32 - 31.5).collect();
    x[32..].fill(0.0);
    let (q, d) = quant_q8_1(&x);
    assert_eq!(d[1], 0.0);
    for i in 0..64 {
        assert!((q[i] as f32 * d[i / 32] - x[i]).abs() <= d[i / 32] * 0.5001);
    }
}
