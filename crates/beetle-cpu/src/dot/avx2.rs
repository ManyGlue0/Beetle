//! The products with AVX2.

#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

use beetle_core::codec_tables::*;
use beetle_core::codecs::{
    self, F16, F32, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K,
    Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Q8_0R,
};

use super::{Activations, Layout, NVFP4_VALUES};

/// Most activations for `dots`.
pub const TOGETHER: usize = 8;
/// How many bytes ahead of the products rows are fetched from RAM.
const AHEAD: usize = 1024;

/// An array from one of four. The closure of `map` would not be compiled for AVX2 with the rest.
macro_rules! each {
    ($i:pat in $of:expr => $e:expr) => {{
        let [a, b, c, d] = $of;
        [
            {
                let $i = a;
                $e
            },
            {
                let $i = b;
                $e
            },
            {
                let $i = c;
                $e
            },
            {
                let $i = d;
                $e
            },
        ]
    }};
}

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

/// Group `g` of a row in a format without a function of its own.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn group(fmt: u32, row: &[u8], g: usize) -> Group {
    let w = codecs::g32(fmt, row, g);
    Group { q: load(w.q.as_ptr().cast()), scales: [w.s0, w.s1], mins: [w.m0, w.m1] }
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

#[inline]
unsafe fn u64_at(p: *const u8) -> u64 {
    p.cast::<u64>().read_unaligned()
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

/// Four times 8 bytes from a table.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn eights<const N: usize>(table: &[u64; N], index: impl Fn(usize) -> usize) -> __m256i {
    let at = |l: usize| table.as_ptr().add(index(l)).cast::<f64>();
    let two = |l: usize| _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(at(l)), at(l + 1)));
    _mm256_inserti128_si256(_mm256_castsi128_si256(two(0)), two(2), 1)
}

/// Eight times 4 bytes from a table.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn fours<const N: usize>(table: &[u32; N], index: impl Fn(usize) -> usize) -> __m256i {
    let of = |i: usize| *table.get_unchecked(index(i)) as i32;
    let four = |i: usize| _mm_setr_epi32(of(i), of(i + 1), of(i + 2), of(i + 3));
    _mm256_set_m128i(four(4), four(0))
}

/// The masks of the negative values of four groups from a bit for each.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn negative(bits: __m128i) -> [__m256i; 4] {
    let (bits, bit) = (_mm256_broadcastsi128_si256(bits), _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64));
    let first = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    each!(j in [0, 4, 8, 12] => {
        let bytes = _mm256_shuffle_epi8(bits, _mm256_add_epi8(first, _mm256_set1_epi8(j)));
        _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit)
    })
}

/// The signs of eight values each from the first seven: an even number of them is negative.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn with_eighth(seven: __m128i) -> __m128i {
    let odd = _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    let high = _mm_and_si128(_mm_srli_epi16(seven, 4), _mm_set1_epi8(7));
    _mm_or_si128(seven, _mm_xor_si128(_mm_shuffle_epi8(odd, seven), _mm_shuffle_epi8(odd, high)))
}

/// The same for four groups with 28 bits each, the lowest ones of 32.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sevens(groups: __m128i) -> __m128i {
    let (by, seven) = (_mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21), _mm256_set1_epi32(127));
    let both = _mm256_broadcastsi128_si256(groups);
    let two = |v: __m256i| _mm256_and_si256(_mm256_srlv_epi32(v, by), seven);
    let first = two(_mm256_permutevar8x32_epi32(both, _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2)));
    let second = two(_mm256_permutevar8x32_epi32(both, _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3)));
    let words = _mm256_packs_epi32(first, second);
    with_eighth(_mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1)))
}

// Formats whose blocks are groups with one scale.

struct Block {
    q: __m256i,
    scale: f32,
    min: f32,
}

/// Products of a row with several activations, or of several rows with one. `block` decodes a block of `size` bytes,
/// and its values are not negative if `POSITIVE`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_of_groups<const POSITIVE: bool>(
    (row, k, size): (*const u8, usize, usize),
    xs: &[Activations],
    out: &mut [f32],
    block: impl Fn(*const u8) -> Block,
) {
    if xs.len() > 1 {
        return row_of_groups::<POSITIVE>((row, k, size), xs, out, &block);
    }
    for (i, out) in out.iter_mut().enumerate() {
        let row = row.add(i * (k / 32 * size));
        row_of_groups::<POSITIVE>((row, k, size), xs, std::slice::from_mut(out), &block);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_of_groups<const POSITIVE: bool>(
    (row, k, size): (*const u8, usize, usize),
    xs: &[Activations],
    out: &mut [f32],
    block: &impl Fn(*const u8) -> Block,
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
    _mm256_and_si256(signs(p), _mm256_set1_epi8(16))
}

// The formats with blocks of 256 values, half a block at a time.

/// Four groups of 32 values, which are half a block of 256.
struct Four {
    q: [__m256i; 4],
    /// For `APART`: all bits of the values that are negative.
    signs: [__m256i; 4],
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
/// Not negative and without minimums; `signs` has the signs.
const APART: Kind = 3;

/// Products of a row with several activations, or of several rows with one. `four` decodes half a block of `size`
/// bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dots_of_blocks<const KIND: Kind>(
    (row, k, size): (*const u8, usize, usize),
    xs: &[Activations],
    out: &mut [f32],
    four: impl Fn(*const u8, usize) -> Four,
) {
    if let [x] = xs {
        // one after the other, each a row of its own: by far the most common case with experts
        for (i, out) in out.iter_mut().enumerate() {
            let row = row.add(i * (k / 256 * size));
            let mut sum = _mm256_setzero_ps();
            for at in 0..k / 128 {
                let b = row.add(at / 2 * size);
                if at % 2 == 0 {
                    fetch_ahead(b, size);
                }
                sum = _mm256_add_ps(sum, product::<KIND>(&four(b, at % 2), x, at));
            }
            *out = total(sum);
        }
        return;
    }
    let mut sums = [_mm256_setzero_ps(); TOGETHER];
    for block in 0..k / 256 {
        let b = row.add(block * size);
        fetch_ahead(b, size);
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
unsafe fn fetch_ahead(b: *const u8, size: usize) {
    for line in 0..size.div_ceil(64) {
        _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(AHEAD + 64 * line).cast());
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn product<const KIND: Kind>(w: &Four, x: &Activations, at: usize) -> __m256 {
    let ones = _mm256_set1_epi16(1);
    let two = |j: usize| {
        let (q, v) = (w.q[j], values(x, 4 * at + j));
        match KIND {
            SIGNED => products(q, v),
            APART => _mm256_maddubs_epi16(q, _mm256_sub_epi8(_mm256_xor_si256(v, w.signs[j]), w.signs[j])),
            _ => _mm256_maddubs_epi16(q, v),
        }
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
    if KIND == SIGNED || KIND == APART {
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

/// The products of a row with up to `TOGETHER` activations, or of as many rows as `out` has places with one, for the
/// formats that have a function for that; false for others.
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C, and the rows and all of `xs` must have `k` values.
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
        Q4_1 => {
            let block = |b: *const u8| Block { q: nibbles(b.add(4)), scale: f16(b), min: f16(b.add(2)) };
            dots_of_groups::<true>((row, k, 20), xs, out, block);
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
    let (none, zero) = ([_mm256_setzero_si256(); 4], _mm256_setzero_ps());
    // the scales of the halves of the groups from integers: first those of the lower halves
    let scaled = |d: f32, scales: [i32; 8]| {
        _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(load(scales.as_ptr().cast())))
    };
    // d (a + 0.5) / 4
    let halves = |d: f32, scales: __m256i| {
        let (quarter, eighth) = (_mm256_set1_ps(d * 0.25), _mm256_set1_ps(d * 0.125));
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(scales), quarter, eighth)
    };
    // the low four bits of four bytes, and then the high ones
    let both_halves = |bytes: u32| {
        let bytes = _mm256_broadcastsi128_si256(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(bytes as i32)));
        let shifts = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
        _mm256_and_si256(_mm256_srlv_epi32(bytes, shifts), _mm256_set1_epi32(15))
    };
    let groups = [0, 1, 2, 3];
    match fmt {
        Q4_K => dots_of_blocks::<SMALL>((row, k, 144), xs, out, |b, half| {
            let two = [load(b.add(16 + 64 * half)), load(b.add(48 + 64 * half))];
            let (scales, mins) = scales_mins(b, half);
            let q = [low(two[0], false), low(two[0], true), low(two[1], false), low(two[1], true)];
            Four { q, signs: none, scales, mins }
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
            Four { q, signs: none, scales, mins }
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
            Four { q, signs: none, scales, mins: _mm256_mul_ps(scales, _mm256_set1_ps(32.0)) }
        }),
        Q8_0R => dots_of_blocks::<SIGNED>((row, k, 272), xs, out, |b, half| {
            let scales = _mm_cvtph_ps(_mm_loadl_epi64(b.add(8 * half).cast()));
            let q = each!(j in [0, 1, 2, 3] => load(b.add(16 + 128 * half + 32 * j)));
            Four { q, signs: none, scales: _mm256_set_m128(scales, scales), mins: zero }
        }),
        IQ4_XS => dots_of_blocks::<SIGNED>((row, k, 136), xs, out, |b, half| {
            // the low four bits of the scales, and the high two
            let low = u32::from(b.add(4 + 2 * half).cast::<u16>().read_unaligned());
            let high = u32::from(*b.add(2 + half));
            let scale = |j: usize| (low >> (4 * j) & 15 | (high >> (2 * j) & 3) << 4) << (8 * j);
            let scales = for_both(scale(0) | scale(1) | scale(2) | scale(3));
            let scales = _mm256_mul_ps(_mm256_set1_ps(f16(b)), _mm256_sub_ps(scales, _mm256_set1_ps(32.0)));
            let q = each!(j in [0, 1, 2, 3] => looked_up(&KVALUES_IQ4NL, b.add(8 + 64 * half + 16 * j)));
            Four { q, signs: none, scales, mins: zero }
        }),
        Q3_K => dots_of_blocks::<SIGNED>((row, k, 110), xs, out, |b, half| {
            let (low, high) = (load(b.add(32 + 32 * half)), load(b));
            let q = each!(j in groups => {
                let low = _mm256_and_si256(shift(low, 2 * j), _mm256_set1_epi8(3));
                let high = _mm256_andnot_si256(shift(high, 4 * half + j), _mm256_set1_epi8(1));
                _mm256_sub_epi8(low, _mm256_slli_epi16(high, 2))
            });
            // 16 scales of 6 bits: the low four of each first, then the high two of all
            let scale = |i: usize| {
                let low = *b.add(96 + i % 8) >> (4 * (i / 8)) & 15;
                let high = *b.add(104 + i % 4) >> (2 * (i / 4)) & 3;
                i32::from(low | high << 4) - 32
            };
            let scales = std::array::from_fn(|i| scale(8 * half + 2 * (i % 4) + i / 4));
            Four { q, signs: none, scales: scaled(f16(b.add(108)), scales), mins: zero }
        }),
        Q2_K => dots_of_blocks::<SMALL>((row, k, 84), xs, out, |b, half| {
            let all = load(b.add(16 + 32 * half));
            let q = each!(j in groups => _mm256_and_si256(shift(all, 2 * j), _mm256_set1_epi8(3)));
            // a byte for each half of a group: the scale, and the minimum above it
            let order = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1);
            let both = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(_mm_loadl_epi64(b.add(8 * half).cast()), order));
            let of = |v: __m256i, d: *const u8| _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(f16(d)));
            let scales = of(_mm256_and_si256(both, _mm256_set1_epi32(15)), b.add(80));
            Four { q, signs: none, scales, mins: of(_mm256_srli_epi32(both, 4), b.add(82)) }
        }),
        IQ2_XXS => dots_of_blocks::<APART>((row, k, 66), xs, out, |b, half| {
            let b = b.add(2 + 32 * half);
            let q = each!(j in groups => eights(&IQ2XXS_GRID, |l| usize::from(*b.add(8 * j + l))));
            // above the indices of a group are the signs, and the scale in the highest 4 bits
            let all = _mm256_permutevar8x32_epi32(load(b), _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7));
            let rest = _mm256_castsi256_si128(all);
            let d = f16(b.sub(2 + 32 * half));
            Four { q, signs: negative(sevens(rest)), scales: halves(d, _mm256_srli_epi32(all, 28)), mins: zero }
        }),
        IQ2_XS => dots_of_blocks::<APART>((row, k, 74), xs, out, |b, half| {
            let at = b.add(2 + 32 * half);
            let word = |i: usize| usize::from(at.add(2 * i).cast::<u16>().read_unaligned());
            let q = each!(j in groups => eights(&IQ2XS_GRID, |l| word(4 * j + l) & 511));
            let rest = _mm256_srli_epi16(load(at), 9);
            let seven = _mm_packus_epi16(_mm256_castsi256_si128(rest), _mm256_extracti128_si256(rest, 1));
            let scales = both_halves(u32_at(b.add(66 + 4 * half)));
            Four { q, signs: negative(with_eighth(seven)), scales: halves(f16(b), scales), mins: zero }
        }),
        IQ2_S => dots_of_blocks::<APART>((row, k, 82), xs, out, |b, half| {
            let (at, more) = (b.add(2 + 16 * half), u32_at(b.add(66 + 4 * half)) as usize);
            let index = |i: usize| usize::from(*at.add(i)) | (more >> (2 * i) & 3) << 8;
            let q = each!(j in groups => eights(&IQ2S_GRID, |l| index(4 * j + l)));
            let signs = negative(_mm_loadu_si128(b.add(34 + 16 * half).cast()));
            Four { q, signs, scales: halves(f16(b), both_halves(u32_at(b.add(74 + 4 * half)))), mins: zero }
        }),
        IQ3_XXS => dots_of_blocks::<APART>((row, k, 98), xs, out, |b, half| {
            let at = b.add(2 + 32 * half);
            let q = each!(j in groups => fours(&IQ3XXS_GRID, |i| usize::from(*at.add(8 * j + i))));
            let rest = _mm_loadu_si128(b.add(66 + 16 * half).cast());
            let scales = _mm256_srli_epi32(_mm256_broadcastsi128_si256(rest), 28);
            Four { q, signs: negative(sevens(rest)), scales: halves(2.0 * f16(b), scales), mins: zero }
        }),
        IQ3_S => dots_of_blocks::<APART>((row, k, 110), xs, out, |b, half| {
            // the indices are a byte and one more bit
            let (low, high) = (load(b.add(2 + 32 * half)), signs(b.add(66 + 4 * half)));
            let high = _mm256_and_si256(high, _mm256_set1_epi8(1));
            let indices = [_mm256_unpacklo_epi8(low, high), _mm256_unpackhi_epi8(low, high)];
            let indices = indices.as_ptr().cast::<u16>();
            let q = each!(first in [0, 16, 8, 24] => fours(&IQ3S_GRID, |i| usize::from(*indices.add(first + i))));
            let signs = negative(_mm_loadu_si128(b.add(74 + 16 * half).cast()));
            let two = u32::from(b.add(106 + 2 * half).cast::<u16>().read_unaligned());
            let shifts = _mm256_setr_epi32(0, 4, 8, 12, 0, 4, 8, 12);
            let scales = _mm256_srlv_epi32(_mm256_set1_epi32(two as i32), shifts);
            let scales = _mm256_and_si256(scales, _mm256_set1_epi32(15));
            Four { q, signs, scales: halves(8.0 * f16(b), scales), mins: zero }
        }),
        // -1, 0 and 1, here with 1 added to all
        IQ1_S => dots_of_blocks::<SMALL>((row, k, 50), xs, out, |b, half| {
            let (at, rest) = (b.add(2 + 16 * half), u64_at(b.add(34 + 8 * half)));
            let one = _mm256_set1_epi8(1);
            let q = each!(j in groups => {
                let high = (rest >> (16 * j)) as usize;
                let index = |l: usize| usize::from(*at.add(4 * j + l)) | (high >> (3 * l) & 7) << 8;
                _mm256_add_epi8(eights(&IQ1S_GRID, index), one)
            });
            let rest = _mm_cvtepu16_epi32(_mm_cvtsi64_si128(rest as i64));
            let rest = _mm256_broadcastsi128_si256(rest);
            // three bits of scale: 2 a + 1
            let scale = _mm256_and_si256(_mm256_srli_epi32(rest, 11), _mm256_set1_epi32(14));
            let scale = _mm256_cvtepi32_ps(_mm256_or_si256(scale, _mm256_set1_epi32(1)));
            let scales = _mm256_mul_ps(_mm256_set1_ps(f16(b)), scale);
            // the values are 1/8 more than whole, or less where the highest bit is set
            let less = _mm256_castsi256_ps(_mm256_slli_epi32(rest, 16));
            let part = _mm256_blendv_ps(_mm256_set1_ps(0.875), _mm256_set1_ps(1.125), less);
            Four { q, signs: none, scales, mins: _mm256_mul_ps(scales, part) }
        }),
        _ => return false,
    }
    true
}

/// All bits of the values whose bit in the four bytes at `p` is set.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn signs(p: *const u8) -> __m256i {
    let bytes = _mm256_set1_epi32(u32_at(p) as i32);
    let each = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bytes, each), bit), bit)
}
