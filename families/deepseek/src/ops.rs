//! DeepSeek's operations on the GPU: launching the kernels in `kernels/`.
//!
//! Addresses are the caller's: every function trusts its pointers and sizes, which `config.rs` checks when a model
//! opens. `t` is a number of tokens; tensors are row-major, tokens first. Activations go into products with quantized
//! matrices as Q8_K rows.

use anyhow::{Result, ensure};
use monopoly_cuda::{Gpu, Param, args};

/// Hyper-connection streams, and the values per token that mix them.
pub const HYPER: usize = 4;
pub const MIX: usize = 2 * HYPER + HYPER * HYPER;
/// Values of a Q8_K block, and its bytes.
pub const BLOCK: usize = 256;
const BLOCK_BYTES: usize = 292;
/// Experts of one fused launch.
pub const GROUP: usize = 16;
/// What a position scores that a compressed layer has not seen yet.
pub const EMPTY: f32 = -1e30;

const WARP: usize = 32;
const WARPS: usize = 8;

/// Bytes of `n` values as a Q8_K row.
pub const fn q8k(n: usize) -> usize {
    n / BLOCK * BLOCK_BYTES
}

/// Threads that share a row of the expert kernels: one per block, as far as there is a kernel for it.
fn lanes(n: usize) -> Result<usize> {
    ensure!(n.is_multiple_of(BLOCK), "rows of {n} values");
    let lanes = (n / BLOCK).checked_ilog2().map_or(0, |l| 1 << l.min(5));
    ensure!(lanes >= 8, "experts with rows of {n} values");
    Ok(lanes)
}

/// Blocks of 8 warps for `rows` rows, `lanes` threads to each.
fn blocks(rows: usize, lanes: usize) -> usize {
    rows.div_ceil(WARPS * (WARP / lanes))
}

// ---- dense products and norms ----

/// `y` = W `x` for a matrix [n_out][n_in] in f16.
pub fn product_f16(gpu: &Gpu, w: u64, x: u64, y: u64, n_in: usize, n_out: usize) -> Result<()> {
    gpu.launch("ds_f16_matvec", n_out.div_ceil(WARPS), WARP * WARPS, args![w, x, y, n_in as u32, n_out as u32])
}

/// `product_f16` for `t` rows.
pub fn products_f16(gpu: &Gpu, w: u64, x: u64, y: u64, n_in: usize, n_out: usize, t: usize) -> Result<()> {
    let args = args![w, x, y, n_in as u32, n_out as u32];
    gpu.launch("ds_f16_matvec_batched", (n_out.div_ceil(WARPS), t), WARP * WARPS, args)
}

/// `t` rows `y` = W `x` for a Q8_0 matrix [n_out][n_in] and Q8_K rows.
pub fn product_q8(gpu: &Gpu, w: u64, x: u64, y: u64, n_in: usize, n_out: usize, t: usize) -> Result<()> {
    let args = args![w, x, y, (n_in / 32) as u32, n_out as u32];
    gpu.launch("ds_q8_0_matvec", (n_out.div_ceil(WARPS), t), WARP * WARPS, args)
}

/// Two products of one row, with matrices of the same shape.
pub fn product_q8_pair(gpu: &Gpu, w: [u64; 2], x: u64, y: [u64; 2], n_in: usize, n_out: usize) -> Result<()> {
    let args = args![w[0], w[1], x, y[0], y[1], (n_in / 32) as u32, n_out as u32];
    gpu.launch("ds_q8_0_matvec_pair", (n_out.div_ceil(WARPS), 2), WARP * WARPS, args)
}

/// The product of each of `groups` parts of a row, `n_in` values each, with a matrix [rank][n_in] of its own.
pub fn product_q8_grouped(gpu: &Gpu, w: u64, x: u64, y: u64, n_in: usize, rank: usize, groups: usize) -> Result<()> {
    let args = args![w, x, y, (n_in / 32) as u32, rank as u32, groups as u32, (n_in / BLOCK) as u32];
    gpu.launch("ds_q8_0_matvec_grouped", (groups * rank).div_ceil(WARPS), WARP * WARPS, args)
}

pub fn rmsnorm(gpu: &Gpu, x: u64, w: u64, y: u64, t: usize, n: usize, eps: f32) -> Result<()> {
    gpu.launch("ds_rms_norm", t, 256, args![x, w, y, n as u32, eps])
}

/// The norm of one row, without weights.
pub fn rmsnorm_plain(gpu: &Gpu, x: u64, y: u64, n: usize, eps: f32) -> Result<()> {
    gpu.launch("ds_rms_norm_noweight", 1, 1024, args![x, y, n as u32, eps])
}

/// The norm of each of `heads` heads, in place.
pub fn rmsnorm_heads(gpu: &Gpu, x: u64, heads: usize, dim: usize, eps: f32) -> Result<()> {
    gpu.launch("ds_head_rms_norm", heads, 256, args![x, dim as u32, eps])
}

/// `t` rows of `n` values as Q8_K.
pub fn to_q8k(gpu: &Gpu, x: u64, y: u64, n: usize, t: usize) -> Result<()> {
    gpu.launch("ds_quantize_q8k", (n / BLOCK, t), BLOCK, args![x, y, (n / BLOCK) as u32])
}

/// `y` += `x`
pub fn add(gpu: &Gpu, y: u64, x: u64, n: usize) -> Result<()> {
    gpu.launch("ds_add", n.div_ceil(256), 256, args![y, x, n as u32])
}

pub fn fill(gpu: &Gpu, x: u64, value: f32, n: usize) -> Result<()> {
    gpu.launch("ds_fill", n.div_ceil(256), 256, args![x, value, n as u32])
}

// ---- hyper-connections ----

/// The tensors that mix the streams for one block: a matrix [MIX][HYPER * d] in f16, and `MIX` values each.
#[derive(Clone, Copy, Debug)]
pub struct Hyper {
    pub mix: u64,
    pub base: u64,
    pub scale: u64,
}

/// How the mix is normalized.
#[derive(Clone, Copy, Debug)]
pub struct Sinkhorn {
    pub iterations: usize,
    pub eps: f32,
}

/// One value for each of `t` tokens: the inverse of the RMS over all its streams.
pub fn hyper_scale(gpu: &Gpu, streams: u64, y: u64, d: usize, t: usize, eps: f32) -> Result<()> {
    gpu.launch("ds_hc_rms_inv_batched", t, 1024, args![streams, y, (HYPER * d) as u32, eps])
}

/// The mix of each token [t][MIX], from its streams and what `hyper_scale` left.
pub fn hyper_mix(gpu: &Gpu, w: u64, streams: u64, scale: u64, y: u64, d: usize, t: usize) -> Result<()> {
    let args = args![w, streams, scale, y, (HYPER * d) as u32, MIX as u32];
    gpu.launch("ds_hc_mix_normalized_batched", (MIX, t), 256, args)
}

/// Turn mixes into the weights of the streams: into the block, out of it, and from stream to stream.
pub fn hyper_split(gpu: &Gpu, mix: u64, h: &Hyper, y: u64, t: usize, s: Sinkhorn) -> Result<()> {
    gpu.launch("ds_hc_split_sinkhorn_4", t, 32, args![mix, h.base, h.scale, y, s.iterations as u32, s.eps])
}

/// The input of a block [t][d]: the weighted sum of the streams, normed.
#[allow(clippy::too_many_arguments)]
pub fn hyper_enter(gpu: &Gpu, streams: u64, split: u64, w: u64, y: u64, d: usize, t: usize, eps: f32) -> Result<()> {
    let args = args![streams, split, w, y, d as u32, HYPER as u32, MIX as u32, eps];
    gpu.launch("ds_hc_weighted_rms_norm_batched", t, 256, args)
}

/// The streams after a block, `to`, from its output and the streams before it.
pub fn hyper_leave(gpu: &Gpu, x: u64, streams: u64, split: u64, to: u64, d: usize, t: usize) -> Result<()> {
    gpu.launch("ds_hc_post", (8, HYPER, t), 256, args![x, streams, split, to, d as u32, HYPER as u32])
}

/// The weights of one token's streams after the last layer, from `HYPER` values.
pub fn hyper_gate(gpu: &Gpu, x: u64, h: &Hyper, y: u64, eps: f32) -> Result<()> {
    gpu.launch("ds_hc_out_gate", 1, 32, args![x, h.scale, h.base, y, HYPER as u32, eps])
}

/// The weighted sum of one token's streams.
pub fn hyper_sum(gpu: &Gpu, streams: u64, w: u64, y: u64, d: usize) -> Result<()> {
    gpu.launch("ds_hc_weighted_sum", d.div_ceil(256), 256, args![streams, w, y, d as u32, HYPER as u32])
}

// ---- positions, attention and its memory ----

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    /// The last values of each head, those that turn.
    pub dims: usize,
    pub original_context: usize,
    pub base: f32,
    pub scale: f32,
    pub extrapolation: f32,
    pub attention: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// Turn [t][heads][dim] for positions from `at` on, or back.
#[allow(clippy::too_many_arguments)]
pub fn rope(gpu: &Gpu, x: u64, t: usize, heads: usize, dim: usize, at: usize, r: &Rope, back: bool) -> Result<()> {
    let args = args![
        x,
        t as u32,
        heads as u32,
        dim as u32,
        r.dims as u32,
        at as u32,
        r.original_context as u32,
        back as i32,
        r.base,
        r.scale,
        r.extrapolation,
        r.attention,
        r.beta_fast,
        r.beta_slow
    ];
    gpu.launch("ds_rope_tail", (t * heads * (r.dims / 2)).div_ceil(256), 256, args)
}

/// Keep `t` rows as the cache does: all but the last `turned` values rounded to 8 bits, everything to 16.
pub fn keep(gpu: &Gpu, x: u64, y: u64, dim: usize, turned: usize, t: usize) -> Result<()> {
    gpu.launch("ds_kv_round_store", (dim / 64, t), 64, args![x, y, dim as u32, (dim - turned) as u32])
}

/// Rows that attention sees: `n` at `ptr`, which are keys and values in one.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub ptr: u64,
    pub n: usize,
}

/// One token's queries [heads][dim] over the window.
pub fn attention(gpu: &Gpu, q: u64, window: Seen, sinks: u64, y: u64, heads: usize, dim: usize) -> Result<()> {
    let args = args![q, window.ptr, sinks, y, dim as u32, 0u32, window.n as u32];
    gpu.launch_shared("ds_attention_decode", heads, 256, window.n * size_of::<f32>(), args)
}

/// `attention` over the window and compressed rows together; of these only the `allowed` ones, a byte each, if not 0.
#[allow(clippy::too_many_arguments)]
pub fn attention_mixed(
    gpu: &Gpu,
    q: u64,
    window: Seen,
    rows: Seen,
    allowed: u64,
    sinks: u64,
    y: u64,
    heads: usize,
    dim: usize,
) -> Result<()> {
    let args = args![q, window.ptr, window.n as u32, rows.ptr, rows.n as u32, allowed, sinks, y, dim as u32];
    gpu.launch_shared("ds_attention_decode_mixed", heads, 256, (window.n + rows.n) * size_of::<f32>(), args)
}

/// What a compressed layer remembers of the positions that are not in a row yet: `rows` of keys and of scores.
#[derive(Clone, Copy, Debug)]
pub struct Pool {
    pub keys: u64,
    pub scores: u64,
    /// Positions to a row.
    pub ratio: usize,
    /// Values of a row.
    pub dim: usize,
}

impl Pool {
    /// With a ratio of 4 a row also sees the positions of the one before it.
    pub fn overlaps(&self) -> bool {
        self.ratio == 4
    }

    pub fn width(&self) -> usize {
        self.dim * (1 + self.overlaps() as usize)
    }

    pub fn rows(&self) -> usize {
        self.ratio * (1 + self.overlaps() as usize)
    }
}

/// Remember the keys and scores of position `at`; `places` [ratio][width] in f16 is added to the scores.
pub fn pool_store(gpu: &Gpu, keys: u64, scores: u64, places: u64, pool: &Pool, at: usize) -> Result<()> {
    let (width, phase) = (pool.width(), at % pool.ratio);
    let row = if pool.overlaps() { pool.ratio + phase } else { phase };
    let args = args![keys, scores, places, pool.keys, pool.scores, width as u32, row as u32, phase as u32];
    gpu.launch("ds_comp_store", width.div_ceil(256), 256, args)
}

/// Make a row of what is remembered.
pub fn pool_row(gpu: &Gpu, pool: &Pool, norm: u64, y: u64, eps: f32) -> Result<()> {
    let args = args![pool.keys, pool.scores, norm, y, pool.dim as u32, pool.ratio as u32, eps];
    gpu.launch("ds_comp_pool", 1, 256, args)
}

/// The positions of the row just made become those before the next one.
pub fn pool_shift(gpu: &Gpu, pool: &Pool) -> Result<()> {
    let width = pool.width();
    let args = args![pool.keys, pool.scores, width as u32, pool.ratio as u32];
    gpu.launch("ds_comp_shift", width.div_ceil(256), 256, args)
}

/// Round `rows` rows of the indexer's 128 values to 4 bits, in place.
pub fn round_index(gpu: &Gpu, x: u64, rows: usize) -> Result<()> {
    gpu.launch("ds_qat_rows", rows, 128, args![x])
}

/// The indexer's scores of `n` rows for queries [heads][dim] and a weight per head.
#[allow(clippy::too_many_arguments)]
pub fn index_scores(
    gpu: &Gpu,
    q: u64,
    w: u64,
    rows: u64,
    y: u64,
    heads: usize,
    dim: usize,
    n: usize,
) -> Result<()> {
    let scale = 1.0 / (heads as f32 * dim as f32).sqrt();
    gpu.launch("ds_indexer_scores", n, 256, args![q, w, rows, y, heads as u32, dim as u32, scale])
}

/// Allow the `top` rows with the best scores.
pub fn index_mask(gpu: &Gpu, scores: u64, allowed: u64, n: usize, top: usize) -> Result<()> {
    gpu.launch("ds_indexer_topk_mask", 1, 1024, args![scores, allowed, n as u32, top as u32])
}

// ---- experts ----

/// The size of an expert.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub embd: usize,
    pub ff: usize,
    pub clamp: f32,
}

/// The gate and up matrices of the experts of a launch, and the weights of their outputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GateUp {
    gate: [u64; GROUP],
    up: [u64; GROUP],
    weights: [f32; GROUP],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Down {
    down: [u64; GROUP],
}

// SAFETY: both are laid out as the structs in `experts.cu`, without padding
unsafe impl Param for GateUp {}
unsafe impl Param for Down {}

/// The experts that one token uses, up to `GROUP`, added up in this order into `y`. `x` is a Q8_K row, and there is room
/// for a row of `ff` values of each expert in `mid`, and for all of them as Q8_K in `mid_q8k`.
#[allow(clippy::too_many_arguments)]
pub fn experts(
    gpu: &Gpu,
    experts: &[([u64; 3], f32)],
    x: u64,
    mid: u64,
    mid_q8k: u64,
    y: u64,
    s: &Shape,
) -> Result<()> {
    let n = experts.len();
    ensure!((1..=GROUP).contains(&n), "{n} experts in a launch");
    let (mut first, mut second) = (GateUp::default(), Down::default());
    for (i, &([gate, up, down], weight)) in experts.iter().enumerate() {
        (first.gate[i], first.up[i], first.weights[i], second.down[i]) = (gate, up, weight, down);
    }
    let l = lanes(s.embd)?;
    let args = args![first, x, mid, s.embd as u32, s.ff as u32, s.clamp];
    gpu.launch(&format!("ds_gate_up_swiglu_grouped_{l}"), (blocks(s.ff, l), n), WARP * WARPS, args)?;
    to_q8k(gpu, mid, mid_q8k, s.ff, n)?;
    let l = lanes(s.ff)?;
    let args = args![second, mid_q8k, y, s.embd as u32, s.ff as u32, n as u32];
    gpu.launch(&format!("ds_down_sum_grouped_{l}"), blocks(s.embd, l), WARP * WARPS, args)
}

/// The gate and up matrices of one expert for one Q8_K row, times `weight`: `ff` values.
pub fn expert_up(gpu: &Gpu, gate: u64, up: u64, x: u64, y: u64, s: &Shape, weight: f32) -> Result<()> {
    let l = lanes(s.embd)?;
    let args = args![gate, up, x, y, s.embd as u32, s.ff as u32, s.clamp, weight];
    gpu.launch(&format!("ds_gate_up_swiglu_{l}"), blocks(s.ff, l), WARP * WARPS, args)
}

/// `y` += the down matrix of one expert times a Q8_K row.
pub fn expert_down(gpu: &Gpu, down: u64, x: u64, y: u64, s: &Shape) -> Result<()> {
    let l = lanes(s.ff)?;
    let args = args![down, x, y, s.embd as u32, s.ff as u32];
    gpu.launch(&format!("ds_down_accum_{l}"), blocks(s.embd, l), WARP * WARPS, args)
}

/// silu(`gate`) * `up`, with the inputs clamped
pub fn swiglu(gpu: &Gpu, gate: u64, up: u64, y: u64, n: usize, clamp: f32) -> Result<()> {
    gpu.launch("ds_swiglu", n.div_ceil(256), 256, args![gate, up, y, n as u32, clamp])
}

/// `swiglu` of one row, as Q8_K.
pub fn swiglu_q8k(gpu: &Gpu, gate: u64, up: u64, y: u64, n: usize, clamp: f32) -> Result<()> {
    gpu.launch("ds_swiglu_quantize_q8k", n / BLOCK, BLOCK, args![gate, up, y, clamp])
}
