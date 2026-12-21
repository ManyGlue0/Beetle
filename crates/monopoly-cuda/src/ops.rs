//! The shared kernels (`kernels/matvec.cu`): weight matrices in their GGUF formats, quantized activations, products.

use anyhow::{Result, ensure};
use monopoly_core::{Gguf, TensorInfo, codecs};

use crate::{DevBuf, Gpu, as_bytes};

/// Zero bytes kept after a matrix: the decoders' unaligned loads read up to 4 bytes past the last row.
const PAD: usize = 16;

/// A weight matrix on the GPU: `n` rows of `k` values in format `fmt` (a ggml type id or `codecs::Q8_0R`).
pub struct Matrix {
    pub fmt: u32,
    pub n: usize,
    pub k: usize,
    pub buf: DevBuf,
}

impl Matrix {
    pub fn upload(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<Self> {
        ensure!(codecs::supported(fmt), "no decoder for format {fmt}");
        let row = codecs::row_bytes(fmt, k);
        ensure!(row > 0 && data.len() % row == 0, "{} bytes are not whole rows of {row}", data.len());
        let n = data.len() / row;
        let (fmt, data) = codecs::repack(fmt, k, data);
        let buf = gpu.alloc(data.len() + PAD)?;
        gpu.write(buf.ptr, &data[..])?;
        Ok(Self { fmt, n, k, buf })
    }

    /// A whole tensor: rows of `dims[0]` values, over all the other dimensions.
    pub fn load(gpu: &Gpu, model: &Gguf, t: &TensorInfo) -> Result<Self> {
        ensure!(codecs::supported(t.ty.id()), "{}: no decoder for {}", t.name, t.ty);
        Self::upload(gpu, t.ty.id(), t.row_len(), model.data(t))
    }
}

/// Room for a vector of up to `k` values as q8_1: int8 values and a scale per 32 of them.
pub struct Quantized {
    pub values: DevBuf,
    pub scales: DevBuf,
}

impl Quantized {
    pub fn new(gpu: &Gpu, k: usize) -> Result<Self> {
        Ok(Self { values: gpu.alloc(k)?, scales: gpu.alloc(k.div_ceil(32) * 4)? })
    }

    /// Quantize the `n` f32 values at `x`; `n` is a multiple of 32.
    pub fn quantize(&self, gpu: &Gpu, x: u64, n: usize) -> Result<()> {
        ensure!(n % 32 == 0 && n <= self.values.bytes, "cannot quantize {n} values into {}", self.values.bytes);
        let grid = (n.div_ceil(256) as u32, 1, 1);
        gpu.launch("mp_quant_q8_1", grid, 256, &[&x, &self.values.ptr, &self.scales.ptr, &(n as i32)])
    }
}

/// Threads per row of a quantized product: one per group of 32 values up to 32, then more as long as the blocks would
/// not fill the GPU twice over.
pub fn threads_per_row(gpu: &Gpu, n: usize, k: usize) -> usize {
    let groups = k / 32;
    let mut t = match groups {
        32.. => 32,
        16.. => 16,
        _ => 8,
    };
    while t < 128 && groups >= 2 * t && (n * t).div_ceil(256) < 2 * gpu.info.sm_count {
        t *= 2;
    }
    t
}

/// y = W x, or y += W x with `add`. A quantized W reads the activations from `q`, already quantized from x; a float W
/// reads the f32 values at `x`.
pub fn matvec(gpu: &Gpu, w: &Matrix, x: u64, q: &Quantized, y: u64, add: bool) -> Result<()> {
    if codecs::is_float(w.fmt) {
        let grid = (w.n.div_ceil(8) as u32, 1, 1);
        let args = (w.fmt as i32, w.n as i32, w.k as i32, add as i32);
        return gpu.launch("mp_mv_f", grid, 256, &[&w.buf.ptr, &args.0, &x, &y, &args.1, &args.2, &args.3]);
    }
    matvec_with(gpu, w, q, y, add, threads_per_row(gpu, w.n, w.k))
}

/// `matvec` of a quantized W with 8, 16, 32, 64 or 128 threads per row.
pub fn matvec_with(gpu: &Gpu, w: &Matrix, q: &Quantized, y: u64, add: bool, threads: usize) -> Result<()> {
    let grid = ((w.n * threads).div_ceil(256) as u32, 1, 1);
    let (n, k, add, threads) = (w.n as i32, w.k as i32, add as i32, threads as i32);
    let args: [&dyn crate::Param; 8] = [&w.buf.ptr, &q.values.ptr, &q.scales.ptr, &y, &n, &k, &add, &threads];
    gpu.launch(&format!("mp_mv_q_{}", w.fmt), grid, 256, &args)
}

/// The rows `rows` of W as f32, one after the other.
pub fn gather_rows(gpu: &Gpu, w: &Matrix, rows: &[i32]) -> Result<DevBuf> {
    ensure!(rows.iter().all(|&r| (r as usize) < w.n), "a row is past the matrix's {}", w.n);
    let ids = gpu.upload(as_bytes(rows))?;
    let out = gpu.alloc(rows.len() * w.k * 4)?;
    let grid = (rows.len() as u32, 1, 1);
    gpu.launch("mp_rows", grid, 128, &[&w.buf.ptr, &(w.fmt as i32), &ids.ptr, &(w.k as i32), &out.ptr])?;
    Ok(out)
}
