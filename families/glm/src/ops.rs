//! GLM's operations on the GPU: launching the kernels in `kernels/`.
//!
//! Addresses are the caller's: every function trusts its pointers and sizes, which `config.rs` checks when a model
//! opens. `t` is a number of tokens; tensors are row-major, tokens first.

use anyhow::{Result, ensure};
use monopoly_core::codecs::{self, *};
use monopoly_cuda::ops::{Rows, Weights};
use monopoly_cuda::{Gpu, Param, args};

/// Most tokens of a pass whose products read each weight once for all of them.
pub const SHORT: usize = 8;

/// Experts and tokens of one fused launch.
pub const BATCH: usize = 16;
pub const BATCH_TOKENS: usize = 2;

/// The latent size the attention kernel is written for, its heads per block, and its keys per tile.
pub const LATENT: usize = 512;
/// Hyper-connection streams, and the values per token of the mix that `hyper_pre` prepares for `hyper_post`.
pub const HYPER: usize = 4;
pub const MIX: usize = 2 * HYPER + HYPER * HYPER;
const HEADS_PER_BLOCK: usize = 16;
const KEYS: usize = 32;

/// Shared memory a format's decoder keeps its tables in; None without kernels for it.
fn tables(fmt: u32) -> Option<usize> {
    Some(match fmt {
        F32 | F16 | BF16 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K => 0,
        IQ2_XXS => 2048,
        IQ2_S => 8192,
        IQ3_XXS => 1024,
        IQ4_XS => 16,
        _ => return None,
    })
}

/// Whether the family has kernels for a weight format.
pub fn supported(fmt: u32) -> bool {
    tables(fmt).is_some()
}

fn check(w: &Weights) -> Result<usize> {
    let Some(tables) = tables(w.fmt) else { anyhow::bail!("GLM has no kernels for weight format {}", w.fmt) };
    let block = if matches!(w.fmt, F32 | F16 | BF16 | Q8_0) { 32 } else { 256 };
    ensure!(w.k.is_multiple_of(block), "rows of {} values in format {} (a multiple of {block})", w.k, w.fmt);
    Ok(tables)
}

/// Blocks for `rows` rows in groups of `group`: formats with tables get at most 16 per multiprocessor, since each block
/// fills its tables first.
fn blocks(gpu: &Gpu, rows: usize, group: usize, tables: usize) -> usize {
    let need = rows.div_ceil(group);
    if tables > 0 { need.min(16 * gpu.info.sm_count) } else { need }
}

/// `n` matrices of the same shape, one after the other, each with inputs `x` and outputs `y` values after the last.
#[derive(Clone, Copy)]
struct Stack {
    n: usize,
    x: usize,
    y: usize,
}

const ONE: Stack = Stack { n: 1, x: 0, y: 0 };

/// y = x W^T, or y += x W^T with `add`, for `t` rows of x.
pub fn product(gpu: &Gpu, w: &Weights, x: Rows, y: Rows, t: usize, add: bool) -> Result<()> {
    if t <= SHORT { short(gpu, w, x, y, t, add, ONE) } else { long(gpu, w, x, y, t, add, ONE) }
}

/// One matrix per attention head, `w` being the first: y[t][h] = W[h] x[t][h], with x and y of consecutive heads `dx`
/// and `dy` values apart.
#[allow(clippy::too_many_arguments)]
pub fn product_heads(
    gpu: &Gpu,
    w: &Weights,
    heads: usize,
    x: Rows,
    dx: usize,
    y: Rows,
    dy: usize,
    t: usize,
) -> Result<()> {
    let stack = Stack { n: heads, x: dx, y: dy };
    if t > SHORT {
        return long(gpu, w, x, y, t, false, stack);
    }
    let row = |r: Rows, i: usize| Rows { ptr: r.ptr + (i * r.stride * 4) as u64, stride: 0 };
    (0..t).try_for_each(|i| short(gpu, w, row(x, i), row(y, i), 1, false, stack))
}

fn short(gpu: &Gpu, w: &Weights, x: Rows, y: Rows, t: usize, add: bool, s: Stack) -> Result<()> {
    let tables = check(w)?;
    let stride = codecs::row_bytes(w.fmt, w.k);
    let args = args![
        w.ptr,
        stride as i64,
        w.k as i32,
        w.n as i32,
        x.ptr,
        x.stride as i64,
        y.ptr,
        y.stride as i64,
        add as i32,
        (w.n * stride) as i64,
        s.x as i64,
        s.y as i64
    ];
    let sm = gpu.info.sm_count;
    // few long rows: one block for each
    if w.n * s.n < 4 * sm && w.k >= 2048 {
        return gpu.launch_shared(&format!("glm_mv_wide_{}_{t}", w.fmt), (w.n, s.n), 256, tables, args);
    }
    // rows per warp: more share each load of x, as long as enough warps are left to fill the GPU
    let full = w.n * s.n / 4;
    let per_warp = match () {
        _ if t > 2 || !matches!(w.fmt, F32 | F16 | BF16 | Q8_0) => 1,
        _ if full >= 16 * sm => 4,
        _ if full >= 8 * sm => 2,
        _ => 1,
    };
    let grid = (blocks(gpu, w.n, 4 * per_warp, tables), s.n);
    gpu.launch_shared(&format!("glm_mv_{}_{t}_{per_warp}", w.fmt), grid, 128, tables, args)
}

fn long(gpu: &Gpu, w: &Weights, x: Rows, y: Rows, t: usize, add: bool, s: Stack) -> Result<()> {
    let tables = check(w)?;
    let stride = codecs::row_bytes(w.fmt, w.k);
    // the tables, two tiles of f16 values with 8 more a row, and the sums
    let shared = tables.next_multiple_of(16) + 16 + 32 + (64 + 64) * 40 * 2 + 64 * 68 * 4;
    let args = args![
        w.ptr,
        stride as i64,
        w.k as i32,
        w.n as i32,
        x.ptr,
        x.stride as i64,
        y.ptr,
        y.stride as i64,
        t as i32,
        add as i32,
        (w.n * stride) as i64,
        s.x as i64,
        s.y as i64
    ];
    let grid = (w.n.div_ceil(64), t.div_ceil(64), s.n);
    gpu.launch_shared(&format!("glm_mm_{}", w.fmt), grid, 256, shared, args)
}

/// Routed experts of one layer for one or two tokens, which the kernels take by value. A token's weight for an expert
/// it isn't routed to is 0.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Experts {
    pub gate: [u64; BATCH],
    pub up: [u64; BATCH],
    pub down: [u64; BATCH],
    pub weights: [[f32; BATCH]; BATCH_TOKENS],
    pub n: i32,
    _pad: i32,
}

// SAFETY: `MoeBatch` in products.cuh, with its padding spelled out
unsafe impl Param for Experts {}

impl Experts {
    /// Add an expert with a weight for each token.
    pub fn push(&mut self, [gate, up, down]: [u64; 3], weights: [f32; BATCH_TOKENS]) {
        let i = self.n as usize;
        (self.gate[i], self.up[i], self.down[i]) = (gate, up, down);
        for (all, w) in self.weights.iter_mut().zip(weights) {
            all[i] = w;
        }
        self.n += 1;
    }

    pub fn is_full(&self) -> bool {
        self.n as usize == BATCH
    }
}

/// The shape and format of an expert's gate and up matrices, and of its down matrix.
#[derive(Clone, Copy, Debug)]
pub struct ExpertShape {
    pub embd: usize,
    pub ff: usize,
    pub gate_up: u32,
    pub down: u32,
}

/// y[t] += the weighted sum of the experts' outputs for x[t]. `h` holds `BATCH * t * ff` values in between.
#[allow(clippy::too_many_arguments)]
pub fn experts(gpu: &Gpu, e: &Experts, s: ExpertShape, x: u64, h: u64, y: u64, t: usize, clamp: f32) -> Result<()> {
    if e.n == 0 {
        return Ok(());
    }
    let first = Weights { ptr: 0, fmt: s.gate_up, n: s.ff, k: s.embd };
    let last = Weights { ptr: 0, fmt: s.down, n: s.embd, k: s.ff };
    let (tables, stride) = (check(&first)?, codecs::row_bytes(first.fmt, first.k));
    let args = args![*e, stride as i64, s.embd as i32, s.ff as i32, x, h, clamp];
    let grid = (blocks(gpu, s.ff, 4, tables), e.n as usize);
    gpu.launch_shared(&format!("glm_moe_gateup_{}_{t}", first.fmt), grid, 128, tables, args)?;
    let (tables, stride) = (check(&last)?, codecs::row_bytes(last.fmt, last.k));
    let args = args![*e, stride as i64, s.ff as i32, s.embd as i32, h, y];
    gpu.launch_shared(&format!("glm_moe_down_{}_{t}", last.fmt), blocks(gpu, s.embd, 4, tables), 128, tables, args)
}

/// y = x / rms(x) * w for `rows` rows of `n` values.
pub fn rmsnorm(gpu: &Gpu, x: u64, w: u64, y: u64, rows: usize, n: usize, eps: f32) -> Result<()> {
    gpu.launch("glm_rmsnorm", rows, if n >= 1024 { 512 } else { 128 }, args![x, w, y, n as i32, eps])
}

/// `rmsnorm`, times sigmoid(gate) for each value.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gated(gpu: &Gpu, x: u64, w: u64, gate: u64, y: u64, rows: usize, n: usize, eps: f32) -> Result<()> {
    gpu.launch("glm_rmsnorm_gated", rows, 128, args![x, w, gate, y, n as i32, eps])
}

/// y = (x - mean) / sqrt(var + eps) * w + b
#[allow(clippy::too_many_arguments)]
pub fn layernorm(gpu: &Gpu, x: u64, w: u64, b: u64, y: u64, rows: usize, n: usize, eps: f32) -> Result<()> {
    gpu.launch("glm_layernorm", rows, 128, args![x, w, b, y, n as i32, eps])
}

/// y = scale * x / sqrt(sum x^2 + eps)
pub fn l2norm(gpu: &Gpu, x: u64, y: u64, rows: usize, n: usize, eps: f32, scale: f32) -> Result<()> {
    gpu.launch("glm_l2norm", rows, 128, args![x, y, n as i32, eps, scale])
}

/// y = silu(g) * u, with the activations clamped to `clamp` when it is above 0.
pub fn swiglu(gpu: &Gpu, g: u64, u: u64, y: u64, n: usize, clamp: f32) -> Result<()> {
    gpu.launch("glm_swiglu", n.div_ceil(256), 256, args![g, u, y, n as i64, clamp])
}

/// y += a x
pub fn axpy(gpu: &Gpu, y: u64, x: u64, a: f32, n: usize) -> Result<()> {
    gpu.launch("glm_axpy", n.div_ceil(256), 256, args![y, x, a, n as i64])
}

/// y[i] = x[ids[i]], rows of `n` values.
pub fn gather(gpu: &Gpu, x: u64, ids: u64, y: u64, rows: usize, n: usize) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    gpu.launch("glm_gather_rows", (n.div_ceil(256), rows), 256, args![x, ids, y, n as i32])
}

/// acc[ids[i]] += weights[i] * y[i], rows of `n` values; no id twice.
pub fn scatter_add(gpu: &Gpu, acc: u64, ids: u64, weights: u64, y: u64, rows: usize, n: usize) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    gpu.launch("glm_scatter_add_rows", (n.div_ceil(256), rows), 256, args![acc, ids, weights, y, n as i32])
}

pub fn to_f16(gpu: &Gpu, x: u64, y: u64, n: usize) -> Result<()> {
    gpu.launch("glm_f32_to_f16", n.div_ceil(256), 256, args![x, y, n as i64])
}

/// `n` values as int8 `q`, with an f16 scale in `d` for every 32.
pub fn to_q8(gpu: &Gpu, x: u64, q: u64, d: u64, n: usize) -> Result<()> {
    gpu.launch("glm_quant_q8_rows", n.div_ceil(256), 256, args![x, q, d, (n / 32) as i64])
}

/// The learned mix of a layer's hyper-connections.
#[derive(Clone, Copy)]
pub struct Mix {
    pub scale: u64,
    pub base: u64,
}

/// A layer's input, collapsed from the four streams, and in `mix` how `hyper_post` spreads its output over them.
/// `logits` is what the layer's mixing matrix gave for the streams.
#[allow(clippy::too_many_arguments)]
pub fn hyper_pre(
    gpu: &Gpu,
    streams: u64,
    logits: u64,
    m: Mix,
    mix: u64,
    x: u64,
    t: usize,
    n: usize,
    eps: f32,
    iterations: usize,
) -> Result<()> {
    gpu.launch("glm_hc_pre", t, 256, args![
        streams,
        logits,
        m.scale,
        m.base,
        mix,
        x,
        n as i32,
        eps,
        iterations as i32
    ])
}

/// Mix the streams and add a layer's output to them.
pub fn hyper_post(gpu: &Gpu, streams: u64, out: u64, mix: u64, t: usize, n: usize) -> Result<()> {
    gpu.launch("glm_hc_post", (n.div_ceil(256), t), 256, args![streams, out, mix, n as i32])
}

/// y = the mean of the streams.
pub fn hyper_mean(gpu: &Gpu, streams: u64, y: u64, t: usize, n: usize) -> Result<()> {
    gpu.launch("glm_hc_mean", (n.div_ceil(256), t), 256, args![streams, y, n as i32])
}

/// Every stream = x.
pub fn hyper_expand(gpu: &Gpu, x: u64, streams: u64, t: usize, n: usize) -> Result<()> {
    gpu.launch("glm_hc_expand", (n.div_ceil(256), t), 256, args![x, streams, n as i32])
}

/// Where a recurrent kernel also writes its state as it was after token `token` of the pass, to go back to.
#[derive(Clone, Copy)]
pub struct Save {
    pub token: i32,
    pub to: u64,
}

pub const NOWHERE: Save = Save { token: -1, to: 0 };

/// silu of a causal depthwise convolution of width `width` over `t` rows of `n` values. `state` [n][width - 1] has the
/// inputs before them.
#[allow(clippy::too_many_arguments)]
pub fn conv(gpu: &Gpu, x: u64, state: u64, w: u64, y: u64, t: usize, n: usize, width: usize, s: Save) -> Result<()> {
    ensure!((2..=8).contains(&width), "a convolution of width {width}");
    let args = args![x, state, w, y, t as i32, n as i32, width as i32, s.token, s.to];
    gpu.launch("glm_conv_scan", n.div_ceil(256), 256, args)
}

/// The forget gate of linear attention: `n` values, `dim` to each of `heads` heads.
#[allow(clippy::too_many_arguments)]
pub fn delta_gate(
    gpu: &Gpu,
    f: u64,
    dt: u64,
    a: u64,
    g: u64,
    n: usize,
    dim: usize,
    heads: usize,
    low: f32,
) -> Result<()> {
    gpu.launch("glm_kda_gate", n.div_ceil(256), 256, args![f, dt, a, g, n as i64, dim as i32, heads as i32, low])
}

/// The inputs of linear attention, [t][heads][128] each, and `beta` [t][heads].
#[derive(Clone, Copy)]
pub struct Delta {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub gate: u64,
    pub beta: u64,
}

/// Linear attention over `t` tokens, which updates the 128 x 128 `state` of each head.
pub fn delta(gpu: &Gpu, state: u64, d: Delta, out: u64, t: usize, heads: usize, s: Save) -> Result<()> {
    let args = args![state, d.q, d.k, d.v, d.gate, d.beta, out, t as i32, heads as i32, s.token, s.to];
    if t <= 4 {
        gpu.launch("glm_kda_step", (heads, 4usize), 256, args)
    } else {
        gpu.launch("glm_kda_scan", heads, 128, args)
    }
}

/// Which cached latents each token attends to.
#[derive(Clone, Copy)]
pub struct Selection {
    /// [t][stride] positions.
    pub ids: u64,
    pub stride: usize,
    /// How many, per token.
    pub count: u64,
}

/// Blocks that share one token's keys: few tokens don't fill the GPU otherwise.
pub fn latent_splits(t: usize) -> usize {
    match t {
        1 => 16,
        2..=SHORT => 4,
        _ => 1,
    }
}

/// Values of scratch `latent` needs.
pub fn latent_scratch(heads: usize) -> usize {
    let most = (1..=SHORT).map(|t| t * latent_splits(t)).max().unwrap_or(0);
    most * heads.div_ceil(HEADS_PER_BLOCK) * (HEADS_PER_BLOCK * LATENT + 2 * HEADS_PER_BLOCK)
}

/// Latent attention: out[t][h] = the mean of the selected latents, weighted by softmax(scale * q[t][h] . latent). The
/// latents are f16, or int8 with f16 `scales` (0 without).
#[allow(clippy::too_many_arguments)]
pub fn latent(
    gpu: &Gpu,
    q: u64,
    latents: u64,
    scales: u64,
    s: Selection,
    scale: f32,
    out: u64,
    scratch: u64,
    t: usize,
    heads: usize,
) -> Result<()> {
    ensure!(heads.is_multiple_of(HEADS_PER_BLOCK), "{heads} heads (a multiple of {HEADS_PER_BLOCK})");
    let splits = latent_splits(t);
    // as in the kernel: the blocks of an RTX 20 have too little shared memory for more
    let (r, h) = (LATENT, if gpu.info.compute_capability.0 >= 8 { HEADS_PER_BLOCK } else { HEADS_PER_BLOCK / 2 });
    // queries and sums, a tile of keys, their products, and three values per head and one per key
    let shared = h * r * 4 + KEYS * r * 2 + h * KEYS * 4 + 3 * h * 4 + KEYS * 4;
    let args = args![
        q,
        latents,
        scales,
        s.ids,
        s.stride as i32,
        s.count,
        scale,
        out,
        scratch,
        heads as i32,
        splits as i32
    ];
    let name = if scales == 0 { "glm_mla_f16" } else { "glm_mla_q8" };
    gpu.launch_shared(name, (splits, heads / h, t), 256, shared, args)?;
    if splits > 1 {
        gpu.launch("glm_mla_combine", (heads, t), 256, args![scratch, out, heads as i32, splits as i32])?;
    }
    Ok(())
}

/// The sparse indexer's memory: keys pooled `pool` at a time, and the ones whose pool isn't full yet.
#[derive(Clone, Copy)]
pub struct Pools {
    pub pools: u64,
    pub ring_keys: u64,
    pub ring_gates: u64,
    pub positions: u64,
    pub dim: usize,
    pub pool: usize,
}

/// Pool the keys [t][dim] of tokens `at..at + t`, weighted by their gates.
pub fn index_pool(gpu: &Gpu, p: Pools, keys: u64, gates: u64, at: usize, t: usize) -> Result<()> {
    let end = at + t;
    let (first, last) = (at / p.pool, end / p.pool);
    let (dim, pool, wide) = (p.dim as i32, p.pool as i32, p.dim.div_ceil(128));
    if last > first {
        let (at, first) = (at as i32, first as i32);
        let args = args![keys, gates, p.ring_keys, p.ring_gates, p.positions, p.pools, at, first, dim, pool];
        gpu.launch("glm_idx_pool", (wide, last - first as usize), 128, args)?;
    }
    // also those of a pool that is complete: its last token may be a draft that is taken back
    let kept = at.max(end.saturating_sub(p.pool));
    if end == kept {
        return Ok(());
    }
    let args = args![keys, gates, p.ring_keys, p.ring_gates, at as i32, kept as i32, end as i32, dim, pool];
    gpu.launch("glm_idx_ring_store", (wide, end - kept), 128, args)
}

/// score[t][p] = how much token `at + t` wants pool p, from its queries `q` [t][heads][dim] and their weights.
#[allow(clippy::too_many_arguments)]
pub fn index_score(
    gpu: &Gpu,
    p: Pools,
    q: u64,
    weights: u64,
    score: Rows,
    at: usize,
    t: usize,
    heads: usize,
    scale: f32,
) -> Result<()> {
    ensure!(p.dim <= 128, "indexer keys of {} values (at most 128)", p.dim);
    let pools = (at + t) / p.pool;
    if pools == 0 {
        return Ok(());
    }
    let (at, pool, h, dim) = (at as i32, p.pool as i32, heads as i32, p.dim as i32);
    let args = args![q, weights, p.pools, score.ptr, score.stride as i64, at, pool, h, dim, scale];
    gpu.launch_shared("glm_idx_score", (pools.div_ceil(8), t), 256, heads * p.dim * 4, args)
}

/// The positions in each token's `top` best pools, then those not in a pool yet. The pools come in any order, or in
/// theirs with `ordered`, which makes runs repeatable to the bit.
#[allow(clippy::too_many_arguments)]
pub fn index_select(
    gpu: &Gpu,
    score: Rows,
    s: Selection,
    at: usize,
    t: usize,
    pool: usize,
    top: usize,
    ordered: bool,
) -> Result<()> {
    let (stride, at, pool, top) = (score.stride as i64, at as i32, pool as i32, top as i32);
    let name = if ordered { "glm_idx_select_ordered" } else { "glm_idx_select" };
    gpu.launch(name, t, 256, args![score.ptr, stride, at, pool, top, s.ids, s.stride as i32, s.count])
}
