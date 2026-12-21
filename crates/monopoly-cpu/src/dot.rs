//! Products of quantized rows with q8 activations.
//!
//! The arithmetic is the GPU's: int8 products summed in groups, then scaled. The groups are added up in another order,
//! so the results differ in the last bits.

use monopoly_core::codecs;

/// Rows of `k` values in format `fmt`, one after the other.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    ptr: *const u8,
    fmt: u32,
    k: usize,
    row_bytes: usize,
    n: usize,
}

// SAFETY: it only reads, and `new` asks for memory that stays as it is
unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}

/// Activations: int8 values and, for every 16 of them, their scale and sum.
pub struct Activations {
    values: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}

impl Activations {
    /// `scales`: one for every 32 values. The values are never -128.
    pub fn new(values: &[i8], scales: &[f32]) -> Self {
        assert!(values.len() % 32 == 0 && scales.len() == values.len() / 32);
        Self {
            values: values.to_vec(),
            scales: scales.iter().flat_map(|&s| [s, s]).collect(),
            sums: values.chunks_exact(16).map(|v| v.iter().map(|&v| i32::from(v)).sum()).collect(),
        }
    }
}

impl Rows {
    /// # Safety
    /// `ptr` must point to `n` rows, which nobody changes while this or a copy of it is used.
    pub unsafe fn new(ptr: *const u8, fmt: u32, k: usize, n: usize) -> Self {
        assert!(codecs::supported(fmt) && !codecs::is_float(fmt) && k % 32 == 0, "rows of {k} in format {fmt}");
        Self { ptr, fmt, k, row_bytes: codecs::row_bytes(fmt, k), n }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    fn row(&self, i: usize) -> &[u8] {
        assert!(i < self.n, "row {i} of {}", self.n);
        // SAFETY: `new` was promised that many rows
        unsafe { std::slice::from_raw_parts(self.ptr.add(i * self.row_bytes), self.row_bytes) }
    }

    /// The product of row `i` with `x`.
    #[inline]
    pub fn dot(&self, i: usize, x: &Activations) -> f32 {
        let row = self.row(i);
        assert_eq!(x.values.len(), self.k);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU has the instructions, and the row and the activations have k values
            return unsafe { avx2::dot(self.fmt, row, self.k, x) };
        }
        plain(self.fmt, row, self.k, x)
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

fn plain(fmt: u32, row: &[u8], k: usize, x: &Activations) -> f32 {
    let mut sum = 0.0;
    for g in 0..k / 32 {
        let w = codecs::g32(fmt, row, g);
        for (half, scale, min) in [(0, w.s0, w.m0), (1, w.s1, w.m1)] {
            let i = 2 * g + half;
            let (w, x_) = (&w.q[16 * half..][..16], &x.values[16 * i..][..16]);
            let product: i32 = w.iter().zip(x_).map(|(&w, &x)| i32::from(w) * i32::from(x)).sum();
            sum += x.scales[i] * (scale * product as f32 - min * x.sums[i] as f32);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(test)]
mod tests {
    use super::*;

    fn activations(k: usize) -> Activations {
        let values: Vec<i8> = (0..k).map(|i| ((i * i * 31 + 7 * i) % 255) as i16 - 127).map(|v| v as i8).collect();
        let scales: Vec<f32> = (0..k / 32).map(|i| 0.01 + i as f32 * 1e-3).collect();
        Activations::new(&values, &scales)
    }

    #[test]
    fn products_of_every_format() {
        for &fmt in codecs::QUANTIZED {
            // whole blocks of 256 values have functions of their own in some formats
            for k in [512, 32 * 5] {
                let blocks = [codecs::Q4_0, codecs::Q8_0, codecs::IQ4_NL, codecs::MXFP4, codecs::Q5_0, codecs::Q5_1];
                if k % 256 != 0 && !blocks.contains(&fmt) {
                    continue;
                }
                let (n, x) = (4, activations(k));
                let data = codecs::random_rows(fmt, k, n, 7);
                let rows = unsafe { Rows::new(data.as_ptr(), fmt, k, n) };
                for i in 0..n {
                    let weights = codecs::dequant_row(fmt, rows.row(i), k);
                    let product = |i: usize| f64::from(weights[i] * x.scales[i / 16] * f32::from(x.values[i]));
                    let want: f64 = (0..k).map(product).sum();
                    let size: f64 = (0..k).map(|i| product(i).abs()).sum();
                    for got in [rows.dot(i, &x), plain(fmt, rows.row(i), k, &x)] {
                        assert!((f64::from(got) - want).abs() < 1e-6 * size, "format {fmt}: {got}, not {want}");
                    }
                }
            }
        }
    }
}
