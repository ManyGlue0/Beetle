//! The products with AVX2.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

use monopoly_core::codec_tables::*;
use monopoly_core::codecs::{
    self, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0R,
};

use super::{Activations, Layout, NVFP4_VALUES};

/// 32 values: with a scale and an offset for each half.
struct Group {
    q: __m256i,
    scales: [f32; 2],
    mins: [f32; 2],
}

/// # Safety
/// The CPU must have AVX2, FMA and F16C, and `row` and `x` must have `k` values.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot(layout: Layout, [row, scales]: [&[u8]; 2], k: usize, x: &Activations) -> f32 {
    let p = row.as_ptr();
    let fmt = match layout {
        Layout::Stored(fmt) => fmt,
        Layout::SplitQ8 => return dot_split_q8(p, scales.as_ptr(), k, x),
        Layout::SplitNvfp4 => return dot_split_nvfp4(p, scales.as_ptr(), k, x),
    };
    if k % 256 == 0 {
        match fmt {
            IQ4_XS => return dot_iq4xs(p, k, x),
            Q4_K => return dot_q4k(p, k, x),
            Q5_K => return dot_q5k(p, k, x),
            Q6_K => return dot_q6k(p, k, x),
            _ => {}
        }
    }
    let ones = _mm256_set1_epi16(1);
    let mut sum = _mm256_setzero_ps();
    let mut offset = 0.0;
    for g in 0..k / 32 {
        let w = group(fmt, row, g);
        let v = values(x, g);
        let product = _mm256_madd_epi16(products(w.q, v), ones);
        let (a, b) = (x.scales[2 * g], x.scales[2 * g + 1]);
        let scale = _mm256_set_m128(_mm_set1_ps(w.scales[1] * b), _mm_set1_ps(w.scales[0] * a));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, sum);
        offset += w.mins[0] * a * x.sums[2 * g] as f32 + w.mins[1] * b * x.sums[2 * g + 1] as f32;
    }
    total(sum) - offset
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn values(x: &Activations, g: usize) -> __m256i {
    _mm256_loadu_si256(x.values.as_ptr().add(32 * g).cast())
}

/// The sums of two products each. No weight is -128.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn products(w: __m256i, x: __m256i) -> __m256i {
    _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_split_q8(row: *const u8, scales: *const u8, k: usize, x: &Activations) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut sum = _mm256_setzero_ps();
    for g in 0..k / 32 {
        let product = _mm256_madd_epi16(products(load(row.add(32 * g)), values(x, g)), ones);
        let [a, b] = [_mm_set1_ps(x.scales[2 * g]), _mm_set1_ps(x.scales[2 * g + 1])];
        let scale = _mm256_mul_ps(_mm256_set1_ps(f16(scales.add(2 * g))), _mm256_set_m128(b, a));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, sum);
    }
    total(sum)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_split_nvfp4(row: *const u8, scales: *const u8, k: usize, x: &Activations) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(NVFP4_VALUES.as_ptr().cast()));
    let low = _mm256_set1_epi8(15);
    let twice = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    let mut sum = _mm256_setzero_ps();
    for b in 0..k / 64 {
        let q = load(row.add(32 * b));
        let first = _mm256_shuffle_epi8(table, _mm256_and_si256(q, low));
        let second = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), low));
        let product = _mm256_add_epi16(products(first, values(x, 2 * b)), products(second, values(x, 2 * b + 1)));
        let scale = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32_at(scales.add(4 * b)) as i32));
        let scale = _mm_castsi128_ps(_mm_slli_epi32(scale, 20));
        let scale = _mm_mul_ps(scale, _mm_loadu_ps(x.scales.as_ptr().add(4 * b)));
        let scale = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(scale), twice);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(product, ones)), scale, sum);
    }
    total(sum)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn total(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16(p: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned()))))
}

/// The scale and minimum, 6 bits each, of group `j` of a block in Q4_K or Q5_K.
#[inline]
unsafe fn scale_min(b: *const u8, j: usize) -> (f32, f32) {
    let s = |i: usize| *b.add(4 + i);
    let (scale, min) = if j < 4 {
        (s(j) & 63, s(j + 4) & 63)
    } else {
        ((s(j + 4) & 15) | ((s(j - 4) >> 6) << 4), (s(j + 4) >> 4) | ((s(j) >> 6) << 4))
    };
    (scale.into(), min.into())
}

/// Group `g` of a row, in the common formats without the plain decoder.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn group(fmt: u32, row: &[u8], g: usize) -> Group {
    let one = |q, s: f32| Group { q, scales: [s; 2], mins: [0.0; 2] };
    let two = |q, s0: f32, s1: f32| Group { q, scales: [s0, s1], mins: [0.0; 2] };
    let r = row.as_ptr();
    let (block, j) = (g / 8, g % 8);
    match fmt {
        Q3_K => {
            let b = r.add(block * 110);
            let (half, jj) = (j / 4, j % 4);
            let (low, high) = (load(b.add(32 + 32 * half)), load(b));
            let low = _mm256_and_si256(shift(low, 2 * jj), _mm256_set1_epi8(3));
            let high = _mm256_andnot_si256(shift(high, j), _mm256_set1_epi8(1));
            let q = _mm256_sub_epi8(low, _mm256_slli_epi16(high, 2));
            // 16 scales of 6 bits: the low four of each first, then the high two of all
            let scale = |i: usize| {
                let low = *b.add(96 + i % 8) >> (4 * (i / 8)) & 15;
                let high = *b.add(104 + i % 4) >> (2 * (i / 4)) & 3;
                f32::from((low | high << 4) as i8 - 32)
            };
            let d = f16(b.add(108));
            two(q, d * scale(2 * j), d * scale(2 * j + 1))
        }
        IQ2_XXS => {
            let b = r.add(block * 66);
            let (grid, rest) = (u32_at(b.add(2 + 8 * j)), u32_at(b.add(6 + 8 * j)));
            let grid = |l: usize| IQ2XXS_GRID[(grid >> (8 * l) & 255) as usize];
            let sign = |l: usize| KSIGNS_IQ2XS[(rest >> (7 * l) & 127) as usize];
            one(signed(grid, sign), f16(b) * (0.5 + (rest >> 28) as f32) * 0.25)
        }
        IQ2_XS => {
            let b = r.add(block * 74);
            let v = |l: usize| usize::from(b.add(2 + 8 * j + 2 * l).cast::<u16>().read_unaligned());
            let (d, scales) = (f16(b), *b.add(66 + j));
            let q = signed(|l| IQ2XS_GRID[v(l) & 511], |l| KSIGNS_IQ2XS[v(l) >> 9]);
            two(q, d * (0.5 + f32::from(scales & 15)) * 0.25, d * (0.5 + f32::from(scales >> 4)) * 0.25)
        }
        IQ2_S => {
            let b = r.add(block * 82);
            let high = usize::from(*b.add(66 + j));
            let grid = |l: usize| IQ2S_GRID[usize::from(*b.add(2 + 4 * j + l)) | high << (8 - 2 * l) & 0x300];
            let (d, scales) = (f16(b), *b.add(74 + j));
            let q = signed(grid, |l| *b.add(34 + 4 * j + l));
            two(q, d * (0.5 + f32::from(scales & 15)) * 0.25, d * (0.5 + f32::from(scales >> 4)) * 0.25)
        }
        IQ3_XXS => {
            let b = r.add(block * 98);
            let rest = u32_at(b.add(66 + 4 * j));
            let four = |i: usize| u64::from(IQ3XXS_GRID[usize::from(*b.add(2 + 8 * j + i))]);
            let sign = |l: usize| KSIGNS_IQ2XS[(rest >> (7 * l) & 127) as usize];
            let q = signed(|l| four(2 * l) | four(2 * l + 1) << 32, sign);
            one(q, f16(b) * (0.5 + (rest >> 28) as f32) * 0.5)
        }
        IQ3_S => {
            let b = r.add(block * 110);
            let high = usize::from(*b.add(66 + j));
            let four = |i: usize| u64::from(IQ3S_GRID[usize::from(*b.add(2 + 8 * j + i)) | high << (8 - i) & 256]);
            let q = signed(|l| four(2 * l) | four(2 * l + 1) << 32, |l| *b.add(74 + 4 * j + l));
            let scale = *b.add(106 + j / 2) >> (4 * (j % 2)) & 15;
            one(q, f16(b) * f32::from(1 + 2 * scale))
        }
        IQ1_S => {
            let b = r.add(block * 50);
            let high = usize::from(b.add(34 + 2 * j).cast::<u16>().read_unaligned());
            let grid = |l: usize| IQ1S_GRID[usize::from(*b.add(2 + 4 * j + l)) | (high >> (3 * l) & 7) << 8];
            let scale = f16(b) * (2 * (high >> 12 & 7) + 1) as f32;
            let min = -scale * if high & 0x8000 != 0 { -0.125 } else { 0.125 };
            Group { q: signed(grid, |_| 0), scales: [scale; 2], mins: [min; 2] }
        }
        IQ4_NL => {
            let b = r.add(g * 18);
            one(looked_up(&KVALUES_IQ4NL, b.add(2)), f16(b))
        }
        MXFP4 => {
            let b = r.add(g * 17);
            let e = u32::from(*b);
            one(looked_up(&KVALUES_FP4, b.add(1)), f32::from_bits(if e < 2 { 0x0020_0000 << e } else { (e - 1) << 23 }))
        }
        Q8_0R => {
            let b = r.add(block * 272);
            one(load(b.add(16 + 32 * j)), f16(b.add(2 * j)))
        }
        _ => {
            let w = codecs::g32(fmt, row, g);
            Group { q: load(w.q.as_ptr().cast()), scales: [w.s0, w.s1], mins: [w.m0, w.m1] }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(p: *const u8) -> __m256i {
    _mm256_loadu_si256(p.cast())
}

#[inline]
unsafe fn u32_at(p: *const u8) -> u32 {
    p.cast::<u32>().read_unaligned()
}

/// Shift right by `n` bits. Bits move between the bytes of a pair, so the ones that come in must be masked.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn shift(v: __m256i, n: usize) -> __m256i {
    _mm256_srl_epi16(v, _mm_cvtsi32_si128(n as i32))
}

/// 16 bytes as 32 values, the low halves of the bytes first.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn nibbles(p: *const u8) -> __m256i {
    let v = _mm_loadu_si128(p.cast());
    let mask = _mm_set1_epi8(15);
    _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask), _mm_and_si128(v, mask))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn looked_up(table: &[i8; 16], p: *const u8) -> __m256i {
    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast())), nibbles(p))
}

/// Four times 8 values of a grid, negative where the sign byte has a bit.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn signed(grid: impl Fn(usize) -> u64, signs: impl Fn(usize) -> u8) -> __m256i {
    let four = |f: &dyn Fn(usize) -> u64| _mm256_set_epi64x(f(3) as i64, f(2) as i64, f(1) as i64, f(0) as i64);
    let mask = four(&|l| MASKS[usize::from(signs(l))]);
    _mm256_sub_epi8(_mm256_xor_si256(four(&grid), mask), mask)
}

/// Every byte as 8 bytes, 0xff where it has a bit.
static MASKS: [u64; 256] = {
    let mut masks = [0; 256];
    let mut i = 0;
    while i < 8 * 256 {
        if i / 8 & (1 << (i % 8)) != 0 {
            masks[i / 8] |= 0xff << (8 * (i % 8));
        }
        i += 1;
    }
    masks
};

// The most common formats, a block of 256 values at a time.

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_iq4xs(row: *const u8, k: usize, x: &Activations) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut sums = [_mm256_setzero_ps(); 2];
    for block in 0..k / 256 {
        let b = row.add(block * 136);
        let d = f16(b);
        let (high, low) = (u32::from(b.add(2).cast::<u16>().read_unaligned()), u32_at(b.add(4)));
        for j in 0..8 {
            let g = 8 * block + j;
            let scale = (low >> (4 * j) & 15 | (high >> (2 * j) & 3) << 4) as i32 - 32;
            let q = looked_up(&KVALUES_IQ4NL, b.add(8 + 16 * j));
            let v = _mm256_sign_epi8(values(x, g), q);
            let product = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q), v), ones);
            // both halves of a group have the same scales
            let scale = _mm256_set1_ps(d * scale as f32 * x.scales[2 * g]);
            sums[j % 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, sums[j % 2]);
        }
    }
    total(_mm256_add_ps(sums[0], sums[1]))
}

/// The values of Q4_K and Q5_K are unsigned; their minimums are applied to the sums of the activations.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4k(row: *const u8, k: usize, x: &Activations) -> f32 {
    let (m4, ones) = (_mm256_set1_epi8(15), _mm256_set1_epi16(1));
    let mut sums = [_mm256_setzero_ps(); 2];
    let mut offset = 0.0;
    for block in 0..k / 256 {
        let b = row.add(block * 144);
        let (d, dmin) = (f16(b), f16(b.add(2)));
        for pair in 0..4 {
            let both = load(b.add(16 + 32 * pair));
            for half in 0..2 {
                let j = 2 * pair + half;
                let g = 8 * block + j;
                let (scale, min) = scale_min(b, j);
                let q = _mm256_and_si256(if half == 0 { both } else { _mm256_srli_epi16(both, 4) }, m4);
                let product = _mm256_madd_epi16(_mm256_maddubs_epi16(q, values(x, g)), ones);
                let scale = _mm256_set1_ps(d * scale * x.scales[2 * g]);
                sums[half] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, sums[half]);
                offset += dmin * min * x.scales[2 * g] * (x.sums[2 * g] + x.sums[2 * g + 1]) as f32;
            }
        }
    }
    total(_mm256_add_ps(sums[0], sums[1])) - offset
}

/// Q4_K with a fifth bit for each value, those of group j being the bits j of 32 bytes.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q5k(row: *const u8, k: usize, x: &Activations) -> f32 {
    let (m4, one, ones) = (_mm256_set1_epi8(15), _mm256_set1_epi8(1), _mm256_set1_epi16(1));
    let mut sums = [_mm256_setzero_ps(); 2];
    let mut offset = 0.0;
    for block in 0..k / 256 {
        let b = row.add(block * 176);
        let (d, dmin) = (f16(b), f16(b.add(2)));
        let fifth = load(b.add(16));
        for pair in 0..4 {
            let both = load(b.add(48 + 32 * pair));
            for half in 0..2 {
                let j = 2 * pair + half;
                let g = 8 * block + j;
                let (scale, min) = scale_min(b, j);
                let low = _mm256_and_si256(if half == 0 { both } else { _mm256_srli_epi16(both, 4) }, m4);
                let high = _mm256_slli_epi16(_mm256_and_si256(shift(fifth, j), one), 4);
                let q = _mm256_or_si256(low, high);
                let product = _mm256_madd_epi16(_mm256_maddubs_epi16(q, values(x, g)), ones);
                let scale = _mm256_set1_ps(d * scale * x.scales[2 * g]);
                sums[half] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, sums[half]);
                offset += dmin * min * x.scales[2 * g] * (x.sums[2 * g] + x.sums[2 * g + 1]) as f32;
            }
        }
    }
    total(_mm256_add_ps(sums[0], sums[1])) - offset
}

/// The values stay unsigned here too, and the 32 to subtract is applied to the sums of the activations.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q6k(row: *const u8, k: usize, x: &Activations) -> f32 {
    let (m4, m2, ones) = (_mm256_set1_epi8(15), _mm256_set1_epi8(3), _mm256_set1_epi16(1));
    let mut sums = [_mm256_setzero_ps(); 2];
    let mut offset = 0.0;
    for block in 0..k / 256 {
        let b = row.add(block * 210);
        let d = f16(b.add(208));
        for half in 0..2 {
            let low = [load(b.add(64 * half)), load(b.add(64 * half + 32))];
            let high = load(b.add(128 + 32 * half));
            for j in 0..4 {
                let g = 8 * block + 4 * half + j;
                let both = low[j % 2];
                let four = _mm256_and_si256(if j < 2 { both } else { _mm256_srli_epi16(both, 4) }, m4);
                let two = _mm256_slli_epi16(_mm256_and_si256(shift(high, 2 * j), m2), 4);
                let q = _mm256_or_si256(four, two);
                let product = _mm256_madd_epi16(_mm256_maddubs_epi16(q, values(x, g)), ones);
                let scale = |i: usize| {
                    let scale = b.add(192 + 8 * half + 2 * j + i).cast::<i8>().read();
                    d * f32::from(scale) * x.scales[2 * g + i]
                };
                let (s0, s1) = (scale(0), scale(1));
                let scales = _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
                sums[j % 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scales, sums[j % 2]);
                offset += 32.0 * (s0 * x.sums[2 * g] as f32 + s1 * x.sums[2 * g + 1] as f32);
            }
        }
    }
    total(_mm256_add_ps(sums[0], sums[1])) - offset
}
