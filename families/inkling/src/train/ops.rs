//! The operations that training is made of, on rows of `self.t` tokens.

use anyhow::{Result, ensure};
use monopoly_cuda::args;

use super::Trainer;
use super::room::{F32, PARTS_FEW, tiles};
use crate::args::States;
use crate::config::{CHOSEN, WIDTH};
use crate::format::Format;
use crate::weights::{Scale, Table};

/// A matrix of the model, or some of its rows. The kernels decode it as they multiply.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    kind: i32,
    format: i32,
    values: u64,
    scales: u64,
    /// A factor per expert.
    factors: u64,
    first: usize,
    pub rows: usize,
    pub k: usize,
}

/// Values that are not in a quantized format, by the kernels' numbers.
#[derive(Clone, Copy, Debug)]
pub enum Plain {
    F32 = 4,
    F16 = 5,
    BF16 = 6,
}

impl Matrix {
    pub fn of(table: &Table, first: usize, rows: usize) -> Self {
        let (kind, format) = match table.format {
            Format::Q8 => (0, 0),
            Format::Nvfp4 => (1, 0),
            Format::Stored(_) => (2, table.format.code()),
            Format::Split(_) => (3, table.format.code()),
        };
        Self { kind, format, values: table.values(), scales: table.scales(), factors: 0, first, rows, k: table.k }
    }

    /// The experts' matrices, of `rows` rows each.
    pub fn experts(table: &Table, factors: &Option<Scale>, rows: usize) -> Self {
        let factors = factors.as_ref().map_or(0, |s| s.on_gpu.ptr);
        Self { factors, ..Self::of(table, 0, rows) }
    }

    pub fn plain(values: u64, plain: Plain, rows: usize, k: usize) -> Self {
        Self { kind: plain as i32, format: 0, values, scales: 0, factors: 0, first: 0, rows, k }
    }
}

/// C = scale · A B^T + keep · C, on matrices of `m` × `n` with sums over `k`; A and B are BF16, and each can be
/// transposed. Rows start `lda`, `ldb` and `ldc` values apart.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub turned: (bool, bool),
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub scale: f32,
    pub keep: f32,
    pub heads: Heads,
}

/// Products of several heads in one go, which know where the attention's probabilities are zero.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub count: usize,
    /// Values from the matrix of one head to that of the next.
    pub steps: [usize; 3],
    /// What the product has to do with the probabilities: 0 nothing, 1 it has their shape, 2 A is them, 3 A is them
    /// transposed.
    pub mode: i32,
    /// Of the attention, 0 for none.
    pub window: usize,
    /// The sum is computed in so many parts, one after the other in C.
    pub parts: usize,
}

impl Heads {
    pub const ONE: Self = Self { count: 1, steps: [0; 3], mode: 0, window: 0, parts: 1 };
}

impl Trainer {
    /// Threads in blocks of 256, one for each value.
    fn each(n: usize) -> usize {
        n.div_ceil(256)
    }

    pub fn fill(&self, x: u64, n: usize, value: f32) -> Result<()> {
        self.gpu.launch("tr_fill", Self::each(n), 256, args![x, n as i64, value])
    }

    /// to += from
    pub fn add(&self, to: u64, from: u64, n: usize) -> Result<()> {
        self.gpu.launch("tr_add", Self::each(n), 256, args![to, from, n as i64, 1f32])
    }

    /// Copy the values of a row per token.
    pub fn copy(&self, from: u64, to: u64) -> Result<()> {
        let (n, width) = (self.t * WIDTH, WIDTH as i32);
        self.gpu.launch("tr_copy2d", Self::each(n), 256, args![from, width, to, width, self.t as i32, width, 0i32])
    }

    /// F32 to BF16; rows of `cols` values that start `from.1` and `to.1` values apart.
    pub fn convert(&self, from: (u64, usize), to: (u64, usize), rows: usize, cols: usize) -> Result<()> {
        let args = args![from.0, from.1 as i32, to.0, to.1 as i32, rows as i32, cols as i32];
        self.gpu.launch("tr_cvt", Self::each(rows * cols), 256, args)
    }

    /// Rows of `cols` values for each token as BF16, in memory that the next call uses again.
    pub fn as_bf16(&self, from: u64, stride: usize, cols: usize) -> Result<u64> {
        self.convert((from, stride), (self.room.any_b, cols), self.t, cols)?;
        Ok(self.room.any_b)
    }

    pub fn product(&self, p: &Product) -> Result<()> {
        let &Product { turned, a, b, c, m, n, k, lda, ldb, ldc, scale, keep, heads: h } = p;
        let name = match turned {
            (false, false) => "tr_gemm00",
            (false, true) => "tr_gemm01",
            (true, false) => "tr_gemm10",
            (true, true) => "tr_gemm11",
        };
        let sizes = [m, n, k, lda, ldb, ldc].map(|n| n as i32);
        let steps = h.steps.map(|n| n as i64);
        let grid = (n.div_ceil(64), m.div_ceil(64), h.count * h.parts);
        self.gpu.launch(name, grid, 128, args![
            a, b, c, sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], steps[0], steps[1], steps[2], 1i32,
            1i32, scale, keep, h.mode, h.window as i32, h.parts as i32,
        ])
    }

    /// y = x M^T (+ y), for a row of BF16 per token.
    pub fn times(&self, x: u64, m: &Matrix, y: u64, stride: usize) -> Result<()> {
        self.matrix(m, false, x, m.k, (y, stride), None, 0.0)
    }

    /// gx = gy M (+ gx), with gy BF16 and as wide as M has rows.
    pub fn back(&self, gy: u64, m: &Matrix, gx: u64, more: bool) -> Result<()> {
        self.matrix(m, true, gy, m.rows, (gx, m.k), None, if more { 1.0 } else { 0.0 })
    }

    /// A product with the experts' matrices: rows sorted by expert.
    pub fn experts(&self, x: u64, m: &Matrix, back: bool, y: u64) -> Result<()> {
        let (from, to) = if back { (m.rows, m.k) } else { (m.k, m.rows) };
        self.matrix(m, back, x, from, (y, to), Some(self.room.starts), 0.0)
    }

    /// `starts`: where the rows of each expert start, if it is a product with the experts' matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn matrix(
        &self,
        m: &Matrix,
        back: bool,
        a: u64,
        lda: usize,
        (c, ldc): (u64, usize),
        starts: Option<u64>,
        keep: f32,
    ) -> Result<()> {
        ensure!(m.k.is_multiple_of(64) && lda.is_multiple_of(8), "a product of {} and {lda} values", m.k);
        let (n, sum) = if back { (m.k, m.rows) } else { (m.rows, m.k) };
        let name = if back { "tr_qgemm_tb" } else { "tr_qgemm_nt" };
        // with few results and long sums, the blocks of the results alone would not keep the GPU busy
        let split = starts.is_none() && n <= 64 && sum >= 1024;
        let parts = if split { PARTS_FEW } else { 1 };
        let (to, stride, kept) = if split { (self.room.parts, n, 0.0) } else { (c, ldc, keep) };
        let (tall, rows, of_expert) = match starts {
            Some(_) => (tiles(&self.cfg, self.t), 0, m.rows),
            None => (self.t.div_ceil(64), self.t, 0),
        };
        // the number of tiles comes after where each expert starts and the last ends
        let count = starts.map_or(0, |s| s + (self.cfg.n_expert as u64 + 1) * 4);
        let list = if starts.is_some() { self.room.tiles } else { 0 };
        self.gpu.launch(name, (n.div_ceil(64), tall, parts), 128, args![
            m.kind, m.format, m.values, m.scales, m.factors, 0i32, m.first as i32, of_expert as i32, m.k as i32, a,
            lda as i32, to, stride as i32, starts.unwrap_or(0), rows as i32, n as i32, sum as i32, 1f32, kept,
            parts as i32, list, count,
        ])?;
        if split { self.sum_parts(parts, n, (c, ldc), keep) } else { Ok(()) }
    }

    /// Add up the parts in which a product was computed, of `cols` values per token.
    pub fn sum_parts(&self, parts: usize, cols: usize, (to, stride): (u64, usize), keep: f32) -> Result<()> {
        let args = args![self.room.parts, parts as i32, self.t as i32, cols as i32, to, stride as i32, keep];
        self.gpu.launch("tr_sum_slices", Self::each(self.t * cols), 256, args)
    }

    /// Scale rows of `n` values to a mean square of 1, then by the weights `w` unless that is 0.
    pub fn norm(&self, x: u64, w: u64, y: u64, rows: usize, n: usize) -> Result<()> {
        let k = n as i32;
        self.gpu.launch("tr_rmsw", rows, 256, args![x, k, w, y, k, k, self.cfg.rms_eps])
    }

    /// `gy`: where the gradients are, and how far their rows are apart. With `more`, adds to `gx`.
    pub fn norm_back(
        &self,
        x: u64,
        w: u64,
        (gy, stride): (u64, usize),
        gx: u64,
        (rows, n): (usize, usize),
        more: bool,
    ) -> Result<()> {
        let k = n as i32;
        let args = args![x, k, w, gy, stride as i32, gx, k, k, self.cfg.rms_eps, more as i32];
        self.gpu.launch("tr_rmsw_b", rows, 256, args)
    }

    /// Mix earlier rows, for each of the queries.
    pub fn mix(&self, rows: &[u64], queries: u64, count: usize, y: u64) -> Result<()> {
        let args = args![
            States::new(rows)?, rows.len() as i32, queries, count as i32, y, self.longest as i32, WIDTH as i32
        ];
        self.gpu.launch("tr_mix_f", self.t, 256, args)
    }

    /// Adds to the gradients of the rows.
    pub fn mix_back(&self, rows: &[u64], queries: u64, count: usize, gy: u64, gradients: &[u64]) -> Result<()> {
        let args = args![
            States::new(rows)?, rows.len() as i32, queries, count as i32, gy, States::new(gradients)?,
            self.longest as i32, WIDTH as i32
        ];
        self.gpu.launch("tr_mix_b", self.t, 256, args)
    }

    /// A short convolution over tokens. `taps`: the tokens' own, for `heads` heads, unless 0.
    pub fn conv(&self, x: u64, w: u64, (taps, heads): (u64, usize), y: u64, n: usize) -> Result<()> {
        let (k, sink) = (n as i32, super::room::SINK as i32);
        let args = args![x, k, w, taps, sink, heads as i32, y, k, self.t as i32, k];
        self.gpu.launch("tr_conv_f", (Self::each(n), self.t), 256, args)
    }

    pub fn conv_back(&self, w: u64, (taps, heads): (u64, usize), gy: u64, gx: u64, n: usize) -> Result<()> {
        let (k, sink) = (n as i32, super::room::SINK as i32);
        let args = args![w, taps, sink, heads as i32, gy, k, gx, k, self.t as i32, k, 0i32];
        self.gpu.launch("tr_conv_b", (Self::each(n), self.t), 256, args)
    }

    /// Norm and clip the heads' rows of `n` values, with weights per head and a scale per token unless they are 0.
    pub fn clip(&self, c: &Clip, x: u64, y: u64) -> Result<()> {
        let (t, heads, n) = (self.t as i32, c.heads as i32, c.n as i32);
        let args = args![x, c.weights, c.limit, c.scales, y, t, heads, n];
        self.gpu.launch("tr_clip_f", (self.t * c.heads).div_ceil(8), 256, args)
    }

    pub fn clip_back(&self, c: &Clip, x: u64, gy: u64, gx: u64) -> Result<()> {
        let (t, heads, n) = (self.t as i32, c.heads as i32, c.n as i32);
        let args = args![x, c.weights, c.limit, c.scales, gy, gx, t, heads, n];
        self.gpu.launch("tr_clip_b", (self.t * c.heads).div_ceil(8), 256, args)
    }

    /// The adapter's part of a projection: y += scale · B (A x).
    pub fn adapt(&self, layer: usize, target: usize, x: u64, y: u64) -> Result<()> {
        let (room, l, t) = (&self.room, &self.adapter, self.t);
        let (r, m) = (l.rank, l.matrices(layer, target));
        let ax = self.nth_lora(target);
        self.convert((m.a, m.inputs), (room.lora_ma, m.inputs), r, m.inputs)?;
        let whole = Product {
            turned: (false, false),
            a: x,
            b: room.lora_ma,
            c: ax,
            m: t,
            n: r,
            k: m.inputs,
            lda: m.inputs,
            ldb: m.inputs,
            ldc: r,
            scale: 1.0,
            keep: 0.0,
            heads: Heads::ONE,
        };
        self.product(&whole)?;
        self.convert((ax, r), (room.lora_b, r), t, r)?;
        self.convert((m.b, r), (room.lora_mb, r), m.outputs, r)?;
        self.product(&Product {
            a: room.lora_b,
            b: room.lora_mb,
            c: y,
            n: m.outputs,
            k: r,
            lda: r,
            ldb: r,
            ldc: m.outputs,
            scale: l.scale,
            keep: 1.0,
            ..whole
        })
    }

    /// Adds to the gradients of A, B and `gx`, for `gy` in BF16.
    pub fn adapt_back(&self, layer: usize, target: usize, x: u64, gy: u64, gx: u64) -> Result<()> {
        let (room, l, t) = (&self.room, &self.adapter, self.t);
        let (r, m) = (l.rank, l.matrices(layer, target));
        let (i, o) = (m.inputs, m.outputs);
        self.convert((self.nth_lora(target), r), (room.lora_b, r), t, r)?;
        let to_b = Product {
            turned: (true, true),
            a: gy,
            b: room.lora_b,
            c: m.gb,
            m: o,
            n: r,
            k: t,
            lda: o,
            ldb: r,
            ldc: r,
            scale: l.scale,
            keep: 1.0,
            heads: Heads::ONE,
        };
        self.product(&to_b)?;
        self.convert((m.b, r), (room.lora_mb, r), o, r)?;
        let inside = Product { turned: (false, true), b: room.lora_mb, c: room.g_lora, m: t, k: o, keep: 0.0, ..to_b };
        self.product(&inside)?;
        self.convert((room.g_lora, r), (room.g_lora_b, r), t, r)?;
        let gradient = room.g_lora_b;
        let to_a = Product { a: gradient, b: x, c: m.ga, m: r, n: i, lda: r, ldb: i, ldc: i, scale: 1.0, ..to_b };
        self.product(&to_a)?;
        self.convert((m.a, i), (room.lora_ma, i), r, i)?;
        self.product(&Product { turned: (false, true), b: room.lora_ma, c: gx, m: t, k: r, ..to_a })
    }

    fn nth_lora(&self, target: usize) -> u64 {
        self.room.lora + (target * self.longest * self.adapter.rank * F32) as u64
    }

    /// Tokens and choices of a visit.
    pub fn n_choices(&self) -> usize {
        self.t * CHOSEN
    }
}

/// How rows are normed and clipped.
#[derive(Clone, Copy, Debug)]
pub struct Clip {
    pub weights: u64,
    pub limit: f32,
    pub scales: u64,
    pub heads: usize,
    pub n: usize,
}
