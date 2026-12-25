//! Products of rows, quantized or not, with q8 activations.
//!
//! The arithmetic is the GPU's: int8 products summed in groups, then scaled. The groups are added up in another order,
//! so the results differ in the last bits.

use beetle_core::codecs;
use half::f16;

/// How the rows of a matrix are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// As in a file, in the format with this ggml id.
    Stored(u32),
    /// Q8_0 with the scales, one f16 for every 32 values, apart from the values.
    SplitQ8,
    /// NVFP4 with the scales, 4 bytes for every 64 values, apart from the values. None of them may be zero, negative or
    /// subnormal.
    SplitNvfp4,
}

/// Rows of `k` values, one after the other.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    values: *const u8,
    /// Not used by stored rows.
    scales: *const u8,
    layout: Layout,
    k: usize,
    /// Bytes of a row's values, and of its scales.
    row_bytes: [usize; 2],
    n: usize,
}

// SAFETY: it only reads, and `new` asks for memory that stays as it is
unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}

/// Activations: int8 values and, for every 16 of them, their scale and sum. `Rows::activations` makes them.
pub struct Activations {
    values: Vec<i8>,
    scales: Vec<f32>,
    /// Empty if they are arranged for split NVFP4.
    sums: Vec<i32>,
    /// Scales and sums in the order in which products of four groups of 32 values are added up: for every 128 values
    /// first those of the lower halves of the groups, and then of the upper ones. Only for whole blocks of 256 values.
    fours: Vec<([f32; 8], [i32; 8])>,
    /// What the values were before they were rounded, for rows of floats; empty if that is not known.
    floats: Vec<f32>,
}

impl Activations {
    /// The same with the values before they were rounded, which products with rows of floats then take, as on the GPU.
    pub fn with(self, floats: &[f32]) -> Self {
        assert_eq!(floats.len(), self.values.len());
        Self { floats: floats.to_vec(), ..self }
    }
}

/// The bits of an NVFP4 scale moved to the place they have in an f32 make 2^-119 times what the scale stands for, if
/// the values are read as twice what they are. The activations' scales make up for it.
const NVFP4_FACTOR: f32 = f32::from_bits((119 + 127) << 23);

/// Twice the values of the 4-bit floats.
const NVFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

impl Rows {
    /// # Safety
    /// `ptr` must point to `n` rows, which nobody changes while this or a copy of it is used.
    pub unsafe fn new(ptr: *const u8, fmt: u32, k: usize, n: usize) -> Self {
        assert!(codecs::supported(fmt) && k % 32 == 0, "rows of {k} in format {fmt}");
        let row_bytes = [codecs::row_bytes(fmt, k), 0];
        Self { values: ptr, scales: ptr, layout: Layout::Stored(fmt), k, row_bytes, n }
    }

    /// Rows with their scales apart.
    ///
    /// # Safety
    /// Both pointers must point to `n` rows, which nobody changes while this or a copy of it is used.
    pub unsafe fn split(values: *const u8, scales: *const u8, layout: Layout, k: usize, n: usize) -> Self {
        let row_bytes = match layout {
            Layout::SplitQ8 => [k, k / 16],
            Layout::SplitNvfp4 => [k / 2, k / 16],
            Layout::Stored(_) => panic!("stored rows have their scales inside"),
        };
        assert!(k % 64 == 0, "split rows of {k}");
        Self { values, scales, layout, k, row_bytes, n }
    }

    /// Whether activations made for these rows are also right for `other`.
    pub fn same_activations(&self, other: &Rows) -> bool {
        self.k == other.k && (self.layout == Layout::SplitNvfp4) == (other.layout == Layout::SplitNvfp4)
    }

    /// Activations for products with these rows. `scales`: one for every 32 values, or for every 16. The values are
    /// never
    /// -128.
    pub fn activations(&self, values: &[i8], scales: &[f32]) -> Activations {
        assert_eq!(values.len(), self.k);
        assert!(scales.len() == self.k / 32 || scales.len() == self.k / 16);
        let scale = |i: usize| scales[i * scales.len() / (self.k / 16)];
        let sixteens = 0..self.k / 16;
        if self.layout != Layout::SplitNvfp4 {
            let sums: Vec<i32> = values.chunks_exact(16).map(|v| v.iter().map(|&v| i32::from(v)).sum()).collect();
            let scales: Vec<f32> = sixteens.map(scale).collect();
            let place = |i: usize| i / 4 + i % 4 * 2;
            let four = |f: usize| {
                let of = |i: usize| 8 * f + place(i);
                (std::array::from_fn(|i| scales[of(i)]), std::array::from_fn(|i| sums[of(i)]))
            };
            let fours = if self.k % 256 == 0 { (0..self.k / 128).map(four).collect() } else { Vec::new() };
            return Activations { values: values.to_vec(), scales, sums, fours, floats: Vec::new() };
        }
        // a byte has the values i and i + 8 of 16: first the ones in the low halves of 32 bytes, then the others
        let mut arranged = Vec::with_capacity(self.k);
        for block in values.chunks_exact(64) {
            for half in [0, 8] {
                (0..4).for_each(|s| arranged.extend_from_slice(&block[16 * s + half..][..8]));
            }
        }
        let scales = sixteens.map(|i| scale(i) * NVFP4_FACTOR).collect();
        Activations { values: arranged, scales, sums: Vec::new(), fours: Vec::new(), floats: Vec::new() }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// Whether the rows are floats.
    pub fn is_float(&self) -> bool {
        matches!(self.layout, Layout::Stored(fmt) if codecs::is_float(fmt))
    }

    /// Values of a row.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The values of a row, and its scales.
    fn row(&self, i: usize) -> [&[u8]; 2] {
        assert!(i < self.n, "row {i} of {}", self.n);
        let [values, scales] = self.row_bytes;
        // SAFETY: `new` or `split` was promised that many rows
        unsafe {
            [
                std::slice::from_raw_parts(self.values.add(i * values), values),
                std::slice::from_raw_parts(self.scales.add(i * scales), scales),
            ]
        }
    }

    /// The product of row `i` with `x`.
    #[inline]
    pub fn dot(&self, i: usize, x: &Activations) -> f32 {
        let row = self.row(i);
        assert_eq!(x.values.len(), self.k);
        assert_eq!(x.sums.is_empty(), self.layout == Layout::SplitNvfp4);
        #[cfg(target_arch = "x86_64")]
        if crate::has_avx2() {
            // SAFETY: the CPU has the instructions, and the row and the activations have k values
            return unsafe { avx2::dot(self.layout, row, self.k, x) };
        }
        plain(self.layout, row, self.k, x)
    }
}

impl Rows {
    /// The products of the rows from `first` on with `x`, one for each place of `out`. Faster than one after the other.
    #[inline]
    pub fn dot_rows(&self, first: usize, x: &Activations, out: &mut [f32]) {
        assert!(first + out.len() <= self.n, "{} rows from {first} on of {}", out.len(), self.n);
        #[cfg(target_arch = "x86_64")]
        if let (Layout::Stored(fmt), true) = (self.layout, crate::has_avx2()) {
            assert!(x.values.len() == self.k && !x.sums.is_empty());
            let [bytes, _] = self.row_bytes;
            // SAFETY: `new` was promised that many rows, the CPU has the instructions, and all have k values
            let done = unsafe {
                let rows = std::slice::from_raw_parts(self.values.add(first * bytes), out.len() * bytes);
                avx2::dots(fmt, rows, self.k, std::slice::from_ref(x), out)
            };
            if done {
                return;
            }
        }
        out.iter_mut().enumerate().for_each(|(i, out)| *out = self.dot(first + i, x));
    }

    /// The products of row `i` with all of `xs`, which is faster than one after the other.
    #[inline]
    pub fn dots(&self, i: usize, xs: &[Activations], out: &mut [f32]) {
        assert_eq!(xs.len(), out.len());
        #[cfg(target_arch = "x86_64")]
        if let (Layout::Stored(fmt), true) = (self.layout, crate::has_avx2()) {
            assert!(xs.iter().all(|x| x.values.len() == self.k && !x.sums.is_empty()));
            let [row, _] = self.row(i);
            let mut parts = xs.chunks(avx2::TOGETHER).zip(out.chunks_mut(avx2::TOGETHER));
            // SAFETY: the CPU has the instructions, and the row and the activations have k values
            if parts.all(|(xs, out)| unsafe { avx2::dots(fmt, row, self.k, xs, out) }) {
                return;
            }
        }
        xs.iter().zip(out).for_each(|(x, out)| *out = self.dot(i, x));
    }
}

fn plain(layout: Layout, [row, scales]: [&[u8]; 2], k: usize, x: &Activations) -> f32 {
    let product = |w: &mut dyn Iterator<Item = i8>, x: &[i8]| -> i32 {
        w.zip(x).map(|(w, &x)| i32::from(w) * i32::from(x)).sum()
    };
    let mut sum = 0.0;
    let fmt = match layout {
        Layout::Stored(fmt) => fmt,
        Layout::SplitQ8 => {
            for i in 0..k / 16 {
                let scale = f16::from_le_bytes([scales[i / 2 * 2], scales[i / 2 * 2 + 1]]).to_f32();
                let w = &mut row[16 * i..][..16].iter().map(|&w| w as i8);
                sum += x.scales[i] * scale * product(w, &x.values[16 * i..]) as f32;
            }
            return sum;
        }
        Layout::SplitNvfp4 => {
            for i in 0..k / 16 {
                let w = &row[8 * i..][..8];
                let (low, high) = (i / 4 * 64 + i % 4 * 8, i / 4 * 64 + 32 + i % 4 * 8);
                let value = |w: u8| NVFP4_VALUES[usize::from(w)];
                let w = product(&mut w.iter().map(|&w| value(w & 15)), &x.values[low..])
                    + product(&mut w.iter().map(|&w| value(w >> 4)), &x.values[high..]);
                sum += w as f32 * (f32::from_bits(u32::from(scales[i]) << 20) * x.scales[i]);
            }
            return sum;
        }
    };
    if codecs::is_float(fmt) {
        let rounded = |i: usize| f32::from(x.values[i]) * x.scales[i / 16];
        let x = |i: usize| x.floats.get(i).copied().unwrap_or_else(|| rounded(i));
        return codecs::dequant_row(fmt, row, k).iter().enumerate().map(|(i, w)| w * x(i)).sum();
    }
    for g in 0..k / 32 {
        let w = codecs::g32(fmt, row, g);
        for (half, scale, min) in [(0, w.s0, w.m0), (1, w.s1, w.m1)] {
            let i = 2 * g + half;
            let (w, x_) = (&w.q[16 * half..][..16], &x.values[16 * i..][..16]);
            sum += x.scales[i] * (scale * product(&mut w.iter().copied(), x_) as f32 - min * x.sums[i] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(test)]
mod tests {
    use super::*;

    fn activations(k: usize) -> (Vec<i8>, Vec<f32>) {
        let values: Vec<i8> = (0..k).map(|i| ((i * i * 31 + 7 * i) % 255) as i16 - 127).map(|v| v as i8).collect();
        let scales: Vec<f32> = (0..k / 32).map(|i| 0.01 + i as f32 * 1e-3).collect();
        (values, scales)
    }

    #[test]
    fn products_of_every_format() {
        for &fmt in codecs::QUANTIZED.iter().chain(&[codecs::F32, codecs::F16, codecs::BF16]) {
            // whole blocks of 256 values have functions of their own in some formats
            for k in [512, 32 * 5] {
                use codecs::{IQ4_NL, MXFP4, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
                let blocks = [Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4, Q5_0, Q5_1];
                if k % 256 != 0 && !blocks.contains(&fmt) && !codecs::is_float(fmt) {
                    continue;
                }
                let (n, (values, scales)) = (4, activations(k));
                let data = codecs::random_rows(fmt, k, n, 7);
                let rows = unsafe { Rows::new(data.as_ptr(), fmt, k, n) };
                let x = rows.activations(&values, &scales);
                // together with more others than are computed at once
                let others: Vec<Activations> = (0..11)
                    .map(|i| {
                        let mut other = scales.clone();
                        other.iter_mut().for_each(|s| *s *= i as f32);
                        rows.activations(&values, &other)
                    })
                    .collect();
                let exact: Vec<f32> = (0..k).map(|i| (i as f32).sin()).collect();
                let unrounded = rows.activations(&values, &scales).with(&exact);
                let mut together = [0.0; 3];
                rows.dot_rows(1, &x, &mut together);
                assert_eq!(together, [1, 2, 3].map(|i| rows.dot(i, &x)), "format {fmt}, several rows");
                for i in 0..n {
                    if codecs::is_float(fmt) {
                        let weights = codecs::dequant_row(fmt, rows.row(i)[0], k);
                        let want: f32 = weights.iter().zip(&exact).map(|(w, x)| w * x).sum();
                        for got in [rows.dot(i, &unrounded), plain(rows.layout, rows.row(i), k, &unrounded)] {
                            assert!((got - want).abs() < 1e-3 * want.abs().max(0.1), "format {fmt}: {got}, not {want}");
                        }
                    }
                    let mut all = [0.0; 11];
                    rows.dots(i, &others, &mut all);
                    let one = rows.dot(i, &x);
                    let size = 1e-3 * all[10].abs().max(1.0);
                    let right = |(i, v): (usize, &f32)| (v - i as f32 * one).abs() < size;
                    assert!(all.iter().enumerate().all(right), "format {fmt}: {all:?}, and {one} alone");
                    let weights = codecs::dequant_row(fmt, rows.row(i)[0], k);
                    let product = |i: usize| f64::from(weights[i] * x.scales[i / 16] * f32::from(x.values[i]));
                    let want: f64 = (0..k).map(product).sum();
                    let size: f64 = (0..k).map(|i| product(i).abs()).sum();
                    for got in [rows.dot(i, &x), plain(rows.layout, rows.row(i), k, &x)] {
                        assert!((f64::from(got) - want).abs() < 1e-6 * size, "format {fmt}: {got}, not {want}");
                    }
                }
            }
        }
    }
    #[test]
    fn products_of_split_rows() {
        let (k, n) = (320, 3);
        let bytes = |n: usize, seed: usize| -> Vec<u8> { (0..n).map(|i| (i * i * 13 + seed * i) as u8).collect() };
        let (values, scales) = activations(k);
        // also with a scale for every 16 activations
        let more: Vec<f32> = (0..k / 16).map(|i| 0.02 + i as f32 * 1e-3).collect();
        for layout in [Layout::SplitQ8, Layout::SplitNvfp4] {
            let q8 = layout == Layout::SplitQ8;
            let mut row_values = bytes(n * k, 7);
            row_values.iter_mut().filter(|v| **v == 128).for_each(|v| *v = 5);
            let row_scales: Vec<u8> = match q8 {
                true => (0..n * k / 32).flat_map(|i| f16::from_f32(0.1 + i as f32 / 64.0).to_le_bytes()).collect(),
                false => (0..n * k / 16).map(|i| 0x30 + (i % 0x40) as u8).collect(),
            };
            let weight = |i: usize| -> f64 {
                if q8 {
                    let scale = f16::from_le_bytes([row_scales[i / 32 * 2], row_scales[i / 32 * 2 + 1]]);
                    return f64::from(row_values[i] as i8) * scale.to_f64();
                }
                let byte = row_values[i / 16 * 8 + i % 8];
                let bits = if i % 16 < 8 { byte & 15 } else { byte >> 4 };
                let (e, m) = (i32::from(bits >> 1 & 3), f64::from(bits & 1));
                let size = if e == 0 { m / 2.0 } else { (1.0 + m / 2.0) * 2f64.powi(e - 1) };
                let scale = row_scales[i / 16];
                let scale = (1.0 + f64::from(scale & 7) / 8.0) * 2f64.powi(i32::from(scale >> 3) - 7);
                if bits & 8 == 0 { size * scale } else { -size * scale }
            };
            let rows = unsafe { Rows::split(row_values.as_ptr(), row_scales.as_ptr(), layout, k, n) };
            for (scales, per) in [(&scales, 32), (&more, 16)] {
                let x = rows.activations(&values, scales);
                for row in 0..n {
                    let product = |i: usize| weight(row * k + i) * f64::from(scales[i / per]) * f64::from(values[i]);
                    let want: f64 = (0..k).map(product).sum();
                    let size: f64 = (0..k).map(|i| product(i).abs()).sum();
                    for got in [rows.dot(row, &x), plain(layout, rows.row(row), k, &x)] {
                        assert!((f64::from(got) - want).abs() < 1e-6 * size, "{layout:?}: {got}, not {want}");
                    }
                }
            }
        }
    }
}
