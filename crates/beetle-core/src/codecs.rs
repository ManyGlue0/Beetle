//! CPU decoders for the quantization formats: the reference the GPU decoders (beetle-cuda's kernels/codecs.cuh) are
//! checked against, and what the CPU paths use.
//!
//! A row decodes in groups of 32 values to int8 q, with a scale and an offset per half of the group:
//! `w_i = s q_i - m`, with (s0, m0) for i < 16 and (s1, m1) for i >= 16. Formats are ggml type ids.

use std::borrow::Cow;

use crate::codec_tables::*;
use crate::types::GgmlType;

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q8_0: u32 = 8;
pub const BF16: u32 = 30;
pub const Q5_0: u32 = 6;
pub const Q5_1: u32 = 7;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ2_XXS: u32 = 16;
pub const IQ2_XS: u32 = 17;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ2_S: u32 = 22;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;
pub const MXFP4: u32 = 39;
pub const Q2_0: u32 = 42;
/// Q8_0 repacked on the GPU (not a ggml type): per 256 values the 8 f16 scales, then the 256 int8 values, so every
/// group of 32 starts 16-byte aligned. Same size as Q8_0.
pub const Q8_0R: u32 = 108;

/// Added to a format whose rows are woven on the GPU, 16 at a time (`beetle_cuda::woven`); no decoder here reads those.
pub const WOVEN: u32 = 200;

#[derive(Clone, Copy, Debug, Default)]
pub struct G32 {
    pub q: [i8; 32],
    pub s0: f32,
    pub s1: f32,
    pub m0: f32,
    pub m1: f32,
}

/// The quantized formats with a decoder.
pub const QUANTIZED: &[u32] = &[
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S,
    IQ4_XS, IQ1_M, MXFP4, Q2_0, Q8_0R,
];

/// Whether weights in this format can be used.
pub fn supported(fmt: u32) -> bool {
    is_float(fmt) || QUANTIZED.contains(&fmt)
}

/// Unquantized formats, decoded value by value.
pub fn is_float(fmt: u32) -> bool {
    matches!(fmt, F32 | F16 | BF16)
}

/// Bytes of a row of `k` values. Panics on an unknown format or a partial block.
pub fn row_bytes(fmt: u32, k: usize) -> usize {
    let fmt = if fmt >= WOVEN { fmt - WOVEN } else { fmt };
    let ty = GgmlType::from_id(if fmt == Q8_0R { Q8_0 } else { fmt });
    ty.and_then(|t| t.row_bytes(k as u64)).unwrap_or_else(|| panic!("no rows of {k} values in format {fmt}")) as usize
}

#[inline]
fn f16(b: &[u8]) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

#[inline]
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// 8 grid values (bytes of `grid`), negated where `signs` has a bit set.
#[inline]
fn signed8(grid: u64, signs: u8, out: &mut [i8]) {
    for (j, o) in out.iter_mut().enumerate().take(8) {
        let v = ((grid >> (8 * j)) & 0xff) as i8;
        *o = if signs & (1 << j) != 0 { -v } else { v };
    }
}

/// 2^(e-128): the E8M0 scale with the FP4 0.5 factor (ggml_e8m0_to_fp32_half)
#[inline]
fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 })
}

/// 6-bit scale and min j of a Q4_K / Q5_K super-block.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Decode group `g` (values 32g..32g+32) of a row.
pub fn g32(fmt: u32, row: &[u8], g: usize) -> G32 {
    let mut r = G32::default();
    let j = g % 8;
    match fmt {
        Q4_0 => {
            let b = &row[g * 18..];
            for l in 0..16 {
                r.q[l] = (b[2 + l] & 15) as i8 - 8;
                r.q[l + 16] = (b[2 + l] >> 4) as i8 - 8;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
        }
        Q4_1 => {
            // d, m | qs 16: w = d q + m
            let b = &row[g * 20..];
            for l in 0..16 {
                r.q[l] = (b[4 + l] & 15) as i8;
                r.q[l + 16] = (b[4 + l] >> 4) as i8;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
            r.m0 = -f16(&b[2..]);
            r.m1 = r.m0;
        }
        Q8_0 => {
            let b = &row[g * 34..];
            for l in 0..32 {
                r.q[l] = b[2 + l] as i8;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
        }
        Q4_K | Q5_K => {
            let bs = if fmt == Q4_K { 144 } else { 176 };
            let b = &row[g / 8 * bs..];
            let (p, sh) = (j / 2, 4 * (j & 1));
            let (sc, mn) = scale_min_k4(j, &b[4..16]);
            let qs = &b[if fmt == Q4_K { 16 } else { 48 } + 32 * p..];
            for l in 0..32 {
                let mut v = (qs[l] >> sh) & 15;
                if fmt == Q5_K {
                    v |= ((b[16 + l] >> j) & 1) << 4;
                }
                r.q[l] = v as i8;
            }
            r.s0 = f16(&b[0..2]) * sc as f32;
            r.s1 = r.s0;
            r.m0 = f16(&b[2..4]) * mn as f32;
            r.m1 = r.m0;
        }
        Q6_K => {
            let b = &row[g / 8 * 210..];
            let (h, jj) = (j / 4, j % 4);
            let ql = &b[64 * h + 32 * (jj & 1)..];
            let qh = &b[128 + 32 * h..];
            for l in 0..32 {
                let v = ((ql[l] >> (4 * (jj >> 1))) & 15) | (((qh[l] >> (2 * jj)) & 3) << 4);
                r.q[l] = v as i8 - 32;
            }
            let d = f16(&b[208..210]);
            r.s0 = d * (b[192 + 8 * h + 2 * jj] as i8) as f32;
            r.s1 = d * (b[192 + 8 * h + 2 * jj + 1] as i8) as f32;
        }
        Q2_K => {
            // scales 16 (low nibble scale, high nibble offset) | qs 64 | d | dmin; group G = 4n + j: qs[32n + l] >> 2j
            let b = &row[g / 8 * 84..];
            let (n, jj) = (j / 4, j % 4);
            for l in 0..32 {
                r.q[l] = ((b[16 + 32 * n + l] >> (2 * jj)) & 3) as i8;
            }
            let (d, dmin) = (f16(&b[80..]), f16(&b[82..]));
            let (sc0, sc1) = (b[2 * j], b[2 * j + 1]);
            r.s0 = d * (sc0 & 15) as f32;
            r.s1 = d * (sc1 & 15) as f32;
            r.m0 = dmin * (sc0 >> 4) as f32;
            r.m1 = dmin * (sc1 >> 4) as f32;
        }
        Q3_K => {
            // hmask 32 | qs 64 | scales 12 | d; group G = 4n + j: qs[32n + l] >> 2j, minus 4 unless hmask bit 4n + j
            let b = &row[g / 8 * 110..];
            let (n, jj) = (j / 4, j % 4);
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let (a0, a1, tmp) = (u32le(&b[96..]), u32le(&b[100..]), u32le(&b[104..]));
            let aux = [
                (a0 & k2) | ((tmp & k1) << 4),
                (a1 & k2) | (((tmp >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
            ];
            let sc = |i: usize| ((aux[i / 4] >> (8 * (i % 4))) & 0xff) as i8 as i32 - 32;
            for l in 0..32 {
                let v = (b[32 + 32 * n + l] >> (2 * jj)) & 3;
                r.q[l] = v as i8 - if b[l] & (1 << (4 * n + jj)) != 0 { 0 } else { 4 };
            }
            let d = f16(&b[108..110]);
            r.s0 = d * sc(8 * n + 2 * jj) as f32;
            r.s1 = d * sc(8 * n + 2 * jj + 1) as f32;
        }
        IQ2_XXS => {
            let b = &row[g / 8 * 66..];
            let (a0, a1) = (u32le(&b[2 + 8 * j..]), u32le(&b[6 + 8 * j..]));
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                signed8(IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize], signs, &mut r.q[8 * l..]);
            }
            r.s0 = f16(b) * (0.5 + (a1 >> 28) as f32) * 0.25;
            r.s1 = r.s0;
        }
        IQ2_XS => {
            let b = &row[g / 8 * 74..];
            for l in 0..4 {
                let v = u16::from_le_bytes([b[2 + 8 * j + 2 * l], b[3 + 8 * j + 2 * l]]);
                signed8(IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize], &mut r.q[8 * l..]);
            }
            let (d, sc) = (f16(b), b[66 + j]);
            r.s0 = d * (0.5 + (sc & 15) as f32) * 0.25;
            r.s1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
        }
        IQ2_S => {
            let b = &row[g / 8 * 82..];
            let qh = b[66 + j] as usize;
            for l in 0..4 {
                let idx = b[2 + 4 * j + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                signed8(IQ2S_GRID[idx], b[34 + 4 * j + l], &mut r.q[8 * l..]);
            }
            let (d, sc) = (f16(b), b[74 + j]);
            r.s0 = d * (0.5 + (sc & 15) as f32) * 0.25;
            r.s1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
        }
        IQ3_XXS => {
            let b = &row[g / 8 * 98..];
            let aux = u32le(&b[66 + 4 * j..]);
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[b[2 + 8 * j + 2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[b[3 + 8 * j + 2 * l] as usize] as u64;
                signed8(g1 | (g2 << 32), signs, &mut r.q[8 * l..]);
            }
            r.s0 = f16(b) * (0.5 + (aux >> 28) as f32) * 0.5;
            r.s1 = r.s0;
        }
        IQ3_S => {
            let b = &row[g / 8 * 110..];
            let qh = b[66 + j] as usize;
            for l in 0..4 {
                let i1 = b[2 + 8 * j + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                let i2 = b[3 + 8 * j + 2 * l] as usize | ((qh << (7 - 2 * l)) & 256);
                let grid = IQ3S_GRID[i1] as u64 | ((IQ3S_GRID[i2] as u64) << 32);
                signed8(grid, b[74 + 4 * j + l], &mut r.q[8 * l..]);
            }
            let sc = (b[106 + j / 2] >> (4 * (j & 1))) & 15;
            r.s0 = f16(b) * (1 + 2 * sc as i32) as f32;
            r.s1 = r.s0;
        }
        IQ1_S => {
            let b = &row[g / 8 * 50..];
            let qh = u16::from_le_bytes([b[34 + 2 * j], b[35 + 2 * j]]) as usize;
            for l in 0..4 {
                let idx = b[2 + 4 * j + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                let gv = IQ1S_GRID[idx];
                for jj in 0..8 {
                    r.q[8 * l + jj] = ((gv >> (8 * jj)) & 0xff) as u8 as i8;
                }
            }
            let dl = f16(b) * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
            r.s0 = dl;
            r.s1 = dl;
            r.m0 = -dl * delta;
            r.m1 = r.m0;
        }
        IQ4_NL | MXFP4 => {
            let (bs, lut) = if fmt == IQ4_NL { (18, &KVALUES_IQ4NL) } else { (17, &KVALUES_FP4) };
            let b = &row[g * bs..];
            let qs = &b[bs - 16..];
            for l in 0..16 {
                r.q[l] = lut[(qs[l] & 15) as usize];
                r.q[l + 16] = lut[(qs[l] >> 4) as usize];
            }
            r.s0 = if fmt == IQ4_NL { f16(b) } else { e8m0_half(b[0]) };
            r.s1 = r.s0;
        }
        IQ4_XS => {
            let b = &row[g / 8 * 136..];
            let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
            let ls = ((b[4 + j / 2] as u32 >> (4 * (j % 2))) & 15) | (((sh >> (2 * j)) & 3) << 4);
            let qs = &b[8 + 16 * j..];
            for l in 0..16 {
                r.q[l] = KVALUES_IQ4NL[(qs[l] & 15) as usize];
                r.q[l + 16] = KVALUES_IQ4NL[(qs[l] >> 4) as usize];
            }
            r.s0 = f16(b) * (ls as i32 - 32) as f32;
            r.s1 = r.s0;
        }
        Q5_0 => {
            // d | qh u32 | qs 16: value l = (low nibble of qs[l] | bit l of qh << 4) - 16, value 16 + l: high nibble,
            // bit 16 + l
            let b = &row[g * 22..];
            let qh = u32le(&b[2..]);
            for l in 0..16 {
                r.q[l] = ((b[6 + l] & 15) | (((qh >> l) & 1) << 4) as u8) as i8 - 16;
                r.q[l + 16] = ((b[6 + l] >> 4) | (((qh >> (l + 16)) & 1) << 4) as u8) as i8 - 16;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
        }
        Q5_1 => {
            // d, m | qh u32 | qs 16: like Q5_0 without the -16, plus the offset m (w = d q + m)
            let b = &row[g * 24..];
            let qh = u32le(&b[4..]);
            for l in 0..16 {
                r.q[l] = ((b[8 + l] & 15) | (((qh >> l) & 1) << 4) as u8) as i8;
                r.q[l + 16] = ((b[8 + l] >> 4) | (((qh >> (l + 16)) & 1) << 4) as u8) as i8;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
            r.m0 = -f16(&b[2..]);
            r.m1 = r.m0;
        }
        IQ1_M => {
            // qs 32 | qh 16 | scales 8. Group j: 4 grid indices (8 bits in qs, 3 in a qh nibble), a +-1/8 delta per
            // 8 values (bit 3 of the nibble), 3-bit scales for each half. 8 (grid + delta) is an integer in [-9, 9],
            // so the scales carry the 1/8 (exact: a power of two).
            let b = &row[g / 8 * 56..];
            let sc = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]) as u32;
            let bits = (sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000);
            let d = half::f16::from_bits(bits as u16).to_f32();
            for l in 0..4 {
                let h = (b[32 + 2 * j + l / 2] >> (4 * (l % 2))) as usize;
                let gv = IQ1S_GRID[b[4 * j + l] as usize | ((h & 7) << 8)];
                let delta = if h & 8 != 0 { -1 } else { 1 };
                for jj in 0..8 {
                    r.q[8 * l + jj] = 8 * ((gv >> (8 * jj)) & 0xff) as u8 as i8 + delta;
                }
            }
            let s = sc(j / 2) >> (6 * (j % 2));
            r.s0 = d * (2 * (s & 7) + 1) as f32 * 0.125;
            r.s1 = d * (2 * ((s >> 3) & 7) + 1) as f32 * 0.125;
        }
        Q2_0 => {
            // 64 values per block: d | qs 16, value i = ((qs[i/4] >> 2 (i%4)) & 3) - 1
            let b = &row[g / 2 * 18..];
            let h = g % 2;
            for l in 0..32 {
                r.q[l] = ((b[2 + 8 * h + l / 4] >> (2 * (l % 4))) & 3) as i8 - 1;
            }
            r.s0 = f16(b);
            r.s1 = r.s0;
        }
        Q8_0R => {
            // Q8_0 repacked by 8 groups: the 8 f16 scales, then the 8 x 32 values
            let b = &row[g / 8 * 272..];
            for l in 0..32 {
                r.q[l] = b[16 + 32 * j + l] as i8;
            }
            r.s0 = f16(&b[2 * j..]);
            r.s1 = r.s0;
        }
        _ => panic!("codecs: unsupported format {fmt}"),
    }
    r
}

/// Dequantize a row of `k` values.
pub fn dequant_row(fmt: u32, row: &[u8], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(k);
    dequant_row_into(fmt, row, k, &mut out);
    out
}

/// Append the `k` dequantized values of a row to `out`.
pub fn dequant_row_into(fmt: u32, row: &[u8], k: usize, out: &mut Vec<f32>) {
    let row = &row[..row_bytes(fmt, k)];
    let pairs = || row.chunks_exact(2);
    match fmt {
        F32 => out.extend(row.chunks_exact(4).map(|b| f32::from_bits(u32le(b)))),
        F16 => out.extend(pairs().map(f16)),
        BF16 => out.extend(pairs().map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())),
        _ => {
            for g in 0..k / 32 {
                let r = g32(fmt, row, g);
                out.extend(r.q[..16].iter().map(|&q| r.s0 * q as f32 - r.m0));
                out.extend(r.q[16..].iter().map(|&q| r.s1 * q as f32 - r.m1));
            }
        }
    }
}

/// q8_1 activations, as the GPU computes them (blocks of 32: d = amax / 127, q = round(x / d)).
pub fn quant_q8_1(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 32];
    for (b, chunk) in x.chunks(32).enumerate() {
        let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        d[b] = amax / 127.0;
        if amax > 0.0 {
            for (i, v) in chunk.iter().enumerate() {
                q[32 * b + i] = (v / d[b]).round() as i8;
            }
        }
    }
    (q, d)
}

/// Values as Q8_0, in whole blocks of 32.
pub fn quant_q8_0(x: &[f32]) -> Vec<u8> {
    let (values, scales) = quant_q8_1(x);
    let block = |(values, scale): (&[i8], &f32)| {
        let scale = half::f16::from_f32(*scale).to_le_bytes();
        scale.into_iter().chain(values.iter().map(|&v| v as u8)).collect::<Vec<u8>>()
    };
    values.chunks_exact(32).zip(&scales).flat_map(block).collect()
}

/// Rows of `k` values for kernels that only know quantized formats: those in a float format as Q8_0, to which the
/// activations that they are multiplied with are rounded as well.
pub fn quantized(fmt: u32, k: usize, data: &[u8]) -> (u32, Cow<'_, [u8]>) {
    if !is_float(fmt) || k % 32 != 0 {
        return (fmt, data.into());
    }
    let (from, to) = (row_bytes(fmt, k), row_bytes(Q8_0, k));
    let rows = data.len() / from;
    let mut out = vec![0; rows * to];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (data, out) in data.chunks(share * from).zip(out.chunks_mut(share * to)) {
            scope.spawn(move || {
                for (row, out) in data.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
                    out.copy_from_slice(&quant_q8_0(&dequant_row(fmt, row, k)));
                }
            });
        }
    });
    (Q8_0, out.into())
}

/// The format the GPU keeps rows of `k` values in, and the bytes: Q8_0 in whole blocks of 256 becomes Q8_0R, the rest
/// stays as stored.
pub fn repack(fmt: u32, k: usize, data: &[u8]) -> (u32, Cow<'_, [u8]>) {
    if fmt != Q8_0 || k % 256 != 0 {
        return (fmt, data.into());
    }
    let mut out = Vec::with_capacity(data.len());
    for block in data.chunks_exact(8 * 34) {
        block.chunks_exact(34).for_each(|g| out.extend_from_slice(&g[..2]));
        block.chunks_exact(34).for_each(|g| out.extend_from_slice(&g[2..]));
    }
    (Q8_0R, out.into())
}

/// `n` rows of `k` values with random contents, for checking decoders: any bits except in the scales, which keep an
/// ordinary size.
pub fn random_rows(fmt: u32, k: usize, n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut data: Vec<u8> = (0..n * row_bytes(fmt, k))
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u8
        })
        .collect();
    // the high byte of each f16 scale of a block; its exponent becomes 2^-6
    let scales: &[usize] = match fmt {
        F16 => &[1],
        Q4_1 | Q5_1 | Q4_K | Q5_K => &[1, 3],
        Q2_K => &[81, 83],
        Q3_K => &[109],
        Q6_K => &[209],
        Q8_0R => &[1, 3, 5, 7, 9, 11, 13, 15],
        F32 | BF16 | MXFP4 | IQ1_M => &[],
        _ => &[1],
    };
    let block = GgmlType::from_id(fmt).map_or(272, |t| t.block().1 as usize);
    for b in data.chunks_exact_mut(block) {
        scales.iter().for_each(|&i| b[i] = b[i] & 0x83 | 0x24);
        match fmt {
            F32 => b[3] = b[3] & 0x80 | 0x3e,
            BF16 => b[1] = b[1] & 0x80 | 0x3e,
            MXFP4 => b[0] = b[0] & 7 | 0x78,
            // the top bits of the scale are spread over the block
            IQ1_M => b[55] = b[55] & 0x8f | 0x20,
            _ => {}
        }
    }
    data
}

#[cfg(test)]
mod tests;
