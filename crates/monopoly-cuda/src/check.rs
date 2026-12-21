//! Checks the GPU decoders against the CPU ones.

use std::collections::BTreeMap;

use anyhow::Result;
use monopoly_core::{Gguf, GgmlType, TensorInfo, codecs};

use crate::Gpu;
use crate::ops::{self, Matrix, Q8Buf};

/// How far a format's GPU kernels are from the CPU reference.
#[derive(Debug, Clone, Copy)]
pub struct Difference {
    /// Largest error of a matrix-vector product, relative to the sum of its terms' magnitudes.
    pub product: f64,
    /// Decoded values that are not equal.
    pub values: usize,
}

impl Difference {
    /// Decoding must be exact; a product may differ by float rounding.
    pub fn ok(&self) -> bool {
        self.product < 1e-6 && self.values == 0
    }
}

/// Activation-like values: roughly normal, with a few large ones.
fn activations(n: usize) -> Vec<f32> {
    let mut s = 0x5eedu64;
    let mut uniform = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform() + uniform()).collect()
}

/// Decode and multiply rows of `k` values, held in `data` in format `fmt`, on the GPU and on the CPU.
pub fn compare(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<Difference> {
    let w = Matrix::upload(gpu, fmt, k, data)?;
    let weights: Vec<Vec<f32>> =
        data.chunks_exact(codecs::row_bytes(fmt, k)).map(|row| codecs::dequant_row(fmt, row, k)).collect();

    let rows: Vec<i32> = (0..w.n as i32).rev().collect();
    let (ids, out) = (gpu.upload(&rows)?, gpu.alloc(w.n * k * 4)?);
    ops::gather_rows(gpu, &w, ids.ptr, w.n, out.ptr)?;
    let decoded: Vec<f32> = gpu.read(out.ptr, w.n * k)?;
    let expected = weights.iter().rev().flatten();
    let values = decoded.iter().zip(expected).filter(|(a, b)| a != b).count();

    let mut x = activations(k);
    let on_gpu = gpu.upload(&x)?;
    let buf = Q8Buf::new(gpu, k)?;
    let q = buf.q8();
    q.quantize(gpu, on_gpu.ptr, k)?;
    let mut results = Vec::new();
    let y = gpu.alloc(w.n * 4)?;
    if codecs::is_float(fmt) {
        ops::matvec(gpu, &w, on_gpu.ptr, q, y.ptr, false)?;
        results.push((1.0, gpu.read::<f32>(y.ptr, w.n)?));
    } else {
        let (values, scales) = codecs::quant_q8_1(&x);
        x = values.iter().enumerate().map(|(i, &v)| v as f32 * scales[i / 32]).collect();
        for threads in [8, 16, 32, 64, 128] {
            ops::matvec_with(gpu, &w, q, y.ptr, false, threads)?;
            results.push((1.0, gpu.read::<f32>(y.ptr, w.n)?));
        }
    }
    // and once more on top of the last one
    ops::matvec(gpu, &w, on_gpu.ptr, q, y.ptr, true)?;
    results.push((2.0, gpu.read::<f32>(y.ptr, w.n)?));

    let mut product = 0f64;
    for (r, row) in weights.iter().enumerate() {
        let terms = || row.iter().zip(&x).map(|(&w, &x)| w as f64 * x as f64);
        let (sum, size) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>().max(f64::MIN_POSITIVE));
        for (times, y) in &results {
            product = product.max((y[r] as f64 - times * sum).abs() / (times * size));
        }
    }
    Ok(Difference { product, values })
}

/// `compare` on the first rows of a model's first matrix in each format; None for a format without a decoder.
pub fn model<'m>(gpu: &Gpu, model: &'m Gguf) -> Result<Vec<(&'m TensorInfo, Option<Difference>)>> {
    const ROWS: usize = 256;
    let mut first: BTreeMap<GgmlType, &TensorInfo> = BTreeMap::new();
    for t in model.tensors.iter().filter(|t| t.dims.len() >= 2 && t.dims[0] >= 32) {
        first.entry(t.ty).or_insert(t);
    }
    let check = |t: &'m TensorInfo| {
        if !codecs::supported(t.ty.id()) {
            return Ok((t, None));
        }
        let data = &model.data(t)[..t.n_rows().min(ROWS) * t.row_bytes()];
        Ok((t, Some(compare(gpu, t.ty.id(), t.row_len(), data)?)))
    };
    first.into_values().map(check).collect()
}
