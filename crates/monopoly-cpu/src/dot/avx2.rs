//! The products with AVX2.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

use monopoly_core::codec_tables::*;
use monopoly_core::codecs::{
    self, F16, F32, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q3_K, Q4_0, Q4_K, Q5_0, Q5_1,
    Q5_K, Q6_K, Q8_0, Q8_0R,
};

use super::{Activations, Layout, NVFP4_VALUES};

/// Most activations for `dots`.
pub const TOGETHER: usize = 8;
/// How many bytes ahead of the products rows are fetched from RAM.
const AHEAD: usize = 1024;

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
    if codecs::is_float(fmt) {
        return dot_float(fmt, p, k, x);
    }
    let mut out = [0.0];
    if dots(fmt, row, k, std::slice::from_ref(x), &mut out) {
        return out[0];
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
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_float(fmt: u32, row: *const u8, k: usize, x: &Activations) -> f32 {
    let mut sum = _mm256_setzero_ps();
    for i in 0..k / 8 {
        let w = match fmt {
            F32 => _mm256_loadu_ps(row.add(32 * i).cast()),
            F16 => _mm256_cvtph_ps(_mm_loadu_si128(row.add(16 * i).cast())),
            _ => {
                let half = _mm256_cvtepu16_epi32(_mm_loadu_si128(row.add(16 * i).cast()));
                _mm256_castsi256_ps(_mm256_slli_epi32(half, 16))
            }
        };
        let v = if x.floats.is_empty() {
            let v = _mm256_cvtepi8_epi32(_mm_loadl_epi64(x.values.as_ptr().add(8 * i).cast()));
            _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(x.scales[i / 2]))
        } else {
            _mm256_loadu_ps(x.floats.as_ptr().add(8 * i))
        };
        sum = _mm256_fmadd_ps(v, w, sum);
    }
    total(sum)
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

// Formats whose blocks are groups with one scale.

struct Block {
    q: __m256i,
    scale: f32,
    min: f32,
}

/// Products of a row with several activations, which are added to `out`. `block` decodes a block of `size` bytes, and
/// its values are not negative if `POSITIVE`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_of_groups<const POSITIVE: bool>(
    (row, k, size): (*const u8, usize, usize),
    xs: &[Activations],
    out: &mut [f32],
    block: impl Fn(*const u8) -> Block,
) {
    let ones = _mm256_set1_epi16(1);
    let (mut sums, mut offsets) = ([_mm256_setzero_ps(); TOGETHER], [0f32; TOGETHER]);
    for g in 0..k / 32 {
        let b = row.add(g * size);
        _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(AHEAD).cast());
        let Block { q, scale, min } = block(b);
        for ((x, sum), offset) in xs.iter().zip(&mut sums).zip(&mut offsets) {
            let v = values(x, g);
            let two = if POSITIVE { _mm256_maddubs_epi16(q, v) } else { products(q, v) };
            let product = _mm256_cvtepi32_ps(_mm256_madd_epi16(two, ones));
            let (a, b) = (*x.scales.get_unchecked(2 * g), *x.scales.get_unchecked(2 * g + 1));
            let scales = _mm256_set_m128(_mm_set1_ps(scale * b), _mm_set1_ps(scale * a));
            *sum = _mm256_fmadd_ps(product, scales, *sum);
            if POSITIVE {
                let [first, second] = [0, 1].map(|i| *x.sums.get_unchecked(2 * g + i) as f32);
                *offset += min * (a * first + b * second);
            }
        }
    }
    out.iter_mut().zip(sums).zip(offsets).for_each(|((out, sum), offset)| *out = total(sum) + offset);
}

/// 16 for every value whose bit in the four bytes at `p` is set.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fifth_bits(p: *const u8) -> __m256i {
    let bytes = _mm256_set1_epi32(u32_at(p) as i32);
    let each = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bytes, each), bit), bit);
    _mm256_and_si256(set, _mm256_set1_epi8(16))
}

// The most common formats, a block of 256 values at a time.

/// Four groups of 32 values, which are half a block of 256.
struct Four {
    q: [__m256i; 4],
    /// For the lower halves of the groups, and then for the upper ones.
    scales: __m256,
    mins: __m256,
}

/// What the values of a `Four` are.
type Kind = u8;
/// Not negative, and so small that the sums of eight products fit in 16 bits.
const SMALL: Kind = 0;
/// Not negative.
const POSITIVE: Kind = 1;
/// Of both signs, but never -128, and without minimums.
const SIGNED: Kind = 2;

/// Products of a row with several activations, which are added to `out`. `four` decodes half a block of `size` bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dots_of_blocks<const KIND: Kind>(
    (row, k, size): (*const u8, usize, usize),
    xs: &[Activations],
    out: &mut [f32],
    four: impl Fn(*const u8, usize) -> Four,
) {
    let mut sums = [_mm256_setzero_ps(); TOGETHER];
    for block in 0..k / 256 {
        let b = row.add(block * size);
        _mm_prefetch::<_MM_HINT_T0>(b.add(AHEAD).cast());
        _mm_prefetch::<_MM_HINT_T0>(b.add(AHEAD + 64).cast());
        _mm_prefetch::<_MM_HINT_T0>(b.add(AHEAD + 128).cast());
        for half in 0..2 {
            let w = four(b, half);
            let at = 2 * block + half;
            for (x, sum) in xs.iter().zip(&mut sums) {
                *sum = _mm256_add_ps(*sum, product::<KIND>(&w, x, at));
            }
        }
    }
    out.iter_mut().zip(sums).for_each(|(out, sum)| *out = total(sum));
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn product<const KIND: Kind>(w: &Four, x: &Activations, at: usize) -> __m256 {
    let ones = _mm256_set1_epi16(1);
    let two = |j: usize| {
        let (q, v) = (w.q[j], values(x, 4 * at + j));
        if KIND == SIGNED { products(q, v) } else { _mm256_maddubs_epi16(q, v) }
    };
    let (x_scales, x_sums) = x.fours.get_unchecked(at);
    let x_scales = _mm256_loadu_ps(x_scales.as_ptr());
    let all = if KIND == SMALL {
        let sums = _mm256_hadd_epi16(_mm256_hadd_epi16(two(0), two(1)), _mm256_hadd_epi16(two(2), two(3)));
        _mm256_madd_epi16(sums, ones)
    } else {
        let four = |j: usize| _mm256_madd_epi16(two(j), ones);
        _mm256_hadd_epi32(_mm256_hadd_epi32(four(0), four(1)), _mm256_hadd_epi32(four(2), four(3)))
    };
    let all = _mm256_mul_ps(_mm256_cvtepi32_ps(all), w.scales);
    if KIND == SIGNED {
        return _mm256_mul_ps(all, x_scales);
    }
    let x_sums = _mm256_cvtepi32_ps(load(x_sums.as_ptr().cast()));
    _mm256_mul_ps(_mm256_fnmadd_ps(w.mins, x_sums, all), x_scales)
}

/// Four bytes, one for each group, for both halves of the groups.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn for_both(bytes: u32) -> __m256 {
    let four = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(bytes as i32));
    _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(four))
}

/// The scales of half a block in Q4_K or Q5_K, and its minimums, 6 bits each.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn scales_mins(b: *const u8, half: usize) -> (__m256, __m256) {
    let [a, m, c] = [4, 8, 12].map(|i| u32_at(b.add(i)));
    let (six, four, two) = (0x3f3f_3f3f, 0x0f0f_0f0f, 0x0303_0303);
    let (scales, mins) = if half == 0 {
        (a & six, m & six)
    } else {
        (c & four | (a >> 6 & two) << 4, c >> 4 & four | (m >> 6 & two) << 4)
    };
    let of = |bytes: u32, scale: *const u8| _mm256_mul_ps(_mm256_set1_ps(f16(scale)), for_both(bytes));
    (of(scales, b), of(mins, b.add(2)))
}

/// The products of a row with up to `TOGETHER` activations, for the formats that have a function for that; false for
/// others.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C, and `row` and all of `xs` must have `k` values.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dots(fmt: u32, row: &[u8], k: usize, xs: &[Activations], out: &mut [f32]) -> bool {
    let (m4, row) = (_mm256_set1_epi8(15), row.as_ptr());
    let signed = |q, scale| Block { q, scale, min: 0.0 };
    match fmt {
        Q8_0 => {
            dots_of_groups::<false>((row, k, 34), xs, out, |b| signed(load(b.add(2)), f16(b)));
            return true;
        }
        Q4_0 => {
            let eight = _mm256_set1_epi8(8);
            let block = |b: *const u8| signed(_mm256_sub_epi8(nibbles(b.add(2)), eight), f16(b));
            dots_of_groups::<false>((row, k, 18), xs, out, block);
            return true;
        }
        Q5_0 => {
            let sixteen = _mm256_set1_epi8(16);
            dots_of_groups::<false>((row, k, 22), xs, out, |b| {
                let q = _mm256_or_si256(nibbles(b.add(6)), fifth_bits(b.add(2)));
                signed(_mm256_sub_epi8(q, sixteen), f16(b))
            });
            return true;
        }
        Q5_1 => {
            dots_of_groups::<true>((row, k, 24), xs, out, |b| {
                let q = _mm256_or_si256(nibbles(b.add(8)), fifth_bits(b.add(4)));
                Block { q, scale: f16(b), min: f16(b.add(2)) }
            });
            return true;
        }
        IQ4_NL => {
            let block = |b: *const u8| signed(looked_up(&KVALUES_IQ4NL, b.add(2)), f16(b));
            dots_of_groups::<false>((row, k, 18), xs, out, block);
            return true;
        }
        MXFP4 => {
            dots_of_groups::<false>((row, k, 17), xs, out, |b| {
                let e = u32::from(*b);
                let scale = f32::from_bits(if e < 2 { 0x0020_0000 << e } else { (e - 1) << 23 });
                signed(looked_up(&KVALUES_FP4, b.add(1)), scale)
            });
            return true;
        }
        _ if k % 256 != 0 => return false,
        _ => {}
    }
    let low = |both: __m256i, second: bool| {
        _mm256_and_si256(if second { _mm256_srli_epi16(both, 4) } else { both }, m4)
    };
    match fmt {
        Q4_K => dots_of_blocks::<SMALL>((row, k, 144), xs, out, |b, half| {
            let two = [load(b.add(16 + 64 * half)), load(b.add(48 + 64 * half))];
            let (scales, mins) = scales_mins(b, half);
            let q = [low(two[0], false), low(two[0], true), low(two[1], false), low(two[1], true)];
            Four { q, scales, mins }
        }),
        // Q4_K with a fifth bit for each value, those of group j being the bits j of 32 bytes
        Q5_K => dots_of_blocks::<SMALL>((row, k, 176), xs, out, |b, half| {
            let two = [load(b.add(48 + 64 * half)), load(b.add(80 + 64 * half))];
            let bits = load(b.add(16));
            let bits = if half == 0 { bits } else { _mm256_srli_epi16(bits, 4) };
            let with = |low, high| _mm256_or_si256(low, _mm256_and_si256(high, _mm256_set1_epi8(16)));
            let (scales, mins) = scales_mins(b, half);
            let q = [
                with(low(two[0], false), _mm256_slli_epi16(bits, 4)),
                with(low(two[0], true), _mm256_slli_epi16(bits, 3)),
                with(low(two[1], false), _mm256_slli_epi16(bits, 2)),
                with(low(two[1], true), _mm256_slli_epi16(bits, 1)),
            ];
            Four { q, scales, mins }
        }),
        // the 32 to subtract is a minimum
        Q6_K => dots_of_blocks::<POSITIVE>((row, k, 210), xs, out, |b, half| {
            let two = [load(b.add(64 * half)), load(b.add(64 * half + 32))];
            let bits = load(b.add(128 + 32 * half));
            let with = |low, high| _mm256_or_si256(low, _mm256_and_si256(high, _mm256_set1_epi8(48)));
            let q = [
                with(low(two[0], false), _mm256_slli_epi16(bits, 4)),
                with(low(two[1], false), _mm256_slli_epi16(bits, 2)),
                with(low(two[0], true), bits),
                with(low(two[1], true), _mm256_srli_epi16(bits, 2)),
            ];
            // one for each half of a group
            let order = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
            let scales = _mm_shuffle_epi8(_mm_loadl_epi64(b.add(192 + 8 * half).cast()), order);
            let d = _mm256_set1_ps(f16(b.add(208)));
            let scales = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(scales)));
            Four { q, scales, mins: _mm256_mul_ps(scales, _mm256_set1_ps(32.0)) }
        }),
        Q8_0R => dots_of_blocks::<SIGNED>((row, k, 272), xs, out, |b, half| {
            let scales = _mm_cvtph_ps(_mm_loadl_epi64(b.add(8 * half).cast()));
            let q = [0, 1, 2, 3].map(|j| load(b.add(16 + 128 * half + 32 * j)));
            Four { q, scales: _mm256_set_m128(scales, scales), mins: _mm256_setzero_ps() }
        }),
        IQ4_XS => dots_of_blocks::<SIGNED>((row, k, 136), xs, out, |b, half| {
            // the low four bits of the scales, and the high two
            let low = u32::from(b.add(4 + 2 * half).cast::<u16>().read_unaligned());
            let high = u32::from(*b.add(2 + half));
            let scale = |j: usize| (low >> (4 * j) & 15 | (high >> (2 * j) & 3) << 4) << (8 * j);
            let scales = for_both(scale(0) | scale(1) | scale(2) | scale(3));
            let scales = _mm256_mul_ps(_mm256_set1_ps(f16(b)), _mm256_sub_ps(scales, _mm256_set1_ps(32.0)));
            let q = [0, 1, 2, 3].map(|j| looked_up(&KVALUES_IQ4NL, b.add(8 + 64 * half + 16 * j)));
            Four { q, scales, mins: _mm256_setzero_ps() }
        }),
        _ => return false,
    }
    true
}
