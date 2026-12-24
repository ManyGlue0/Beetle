//! The forward pass: over one token to decode, or over a chunk of a prompt. The arithmetic is the same. With one token
//! some neighbouring kernels are fused, and with many every product is a matmul that reads each weight once per tile of
//! tokens.
//!
//! A block's output is not added to the streams by itself: it stays pending until the next mix, whose first kernel
//! reads and writes the streams anyway.

use std::ops::Range;

use anyhow::Result;
use beetle_core::codecs::{self, Q8_0R};
use beetle_cuda::attention::{Cache, Cells, Places, Prefix};
use beetle_cuda::gated::{self, Conv, DeltaState, Step};
use beetle_cuda::ops::{self, Matrix, Q8, Routed, Rows, SharedExpert};
use beetle_cuda::{DevBuf, Gpu, PerStream, args};
use beetle_runtime::ImageRows;
use beetle_store::Buffered;

use crate::config::Config;
use crate::engine::SHORT;
use crate::offload::{CPU_TOKENS, Offload};
use crate::state::{HeadScratch, LayerState, SCORE_ROWS, Scratch, Slots, State, max_cells};
use crate::weights::{Attention, EngramWeights, Head, Layer, Mix, Mixer, Moe, Weights};

/// Formats that have the fused mix kernels.
const FUSED: [u32; 6] = [8, 12, 13, 14, 23, Q8_0R];

/// Tokens to a block of `qw_hc_down` and `qw_hc_up`, and rows of the matrix to one of the latter, as in `mix.cu`.
const MIXED: usize = 4;
const UP_ROWS: usize = 128;

/// The block output that is not in the streams yet.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pending {
    None,
    /// In `y`.
    Output,
    /// The MoE's, whose experts are not summed yet.
    Experts,
}

#[derive(Clone, Copy)]
pub struct Pass<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    pub weights: &'a Weights,
    pub state: &'a State,
    pub offload: Option<&'a Offload>,
    pub disk: Option<&'a Buffered>,
    pub b: &'a Scratch,
    /// Tokens.
    pub t: usize,
    pub rows: Tokens<'a>,
    /// Embeddings that take the place of the tokens', in a pass over a chunk of a prompt.
    pub images: &'a [ImageRows],
}

/// Which tokens a pass is over.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    /// The next ones of a stream.
    Next {
        stream: usize,
        /// The first one's position, unless the pass is recorded to be replayed at any position.
        first: Option<usize>,
        /// Where to keep the state after each token but the last.
        slots: Option<&'a Slots>,
    },
    /// The next one of several streams each. On the device, for each: its stream and its position (i32).
    OfStreams(&'a DevBuf),
}

/// What an attention layer remembers.
#[derive(Clone, Copy)]
struct Indexed<'a> {
    kv: Cache<'a>,
    ring: &'a PerStream,
    pool: &'a PerStream,
}

/// Address of value `i` of a buffer of 4-byte values.
fn at(buf: &DevBuf, i: usize) -> u64 {
    buf.at(i * 4)
}

impl Pass<'_> {
    fn row_table(&self) -> Option<u64> {
        match self.rows {
            Tokens::OfStreams(table) => Some(table.ptr),
            Tokens::Next { .. } => None,
        }
    }

    /// The stream of all tokens; with a row table, the one the kernels count from.
    fn stream(&self) -> usize {
        match self.rows {
            Tokens::Next { stream, .. } => stream,
            Tokens::OfStreams(_) => 0,
        }
    }

    /// Where the states after each token but the last go, and how many those are.
    fn slots(&self) -> Option<(&Slots, i32)> {
        match self.rows {
            Tokens::Next { slots: Some(slots), .. } if self.t > 1 => Some((slots, self.t as i32 - 1)),
            _ => None,
        }
    }

    /// Decoding, with the fused kernels.
    fn single(&self) -> bool {
        self.b.cap == 1
    }

    /// The layer where the engram enters. The pass is cut there, so that the CPU can gather its rows while the GPU runs
    /// the layers before.
    fn cut(&self) -> usize {
        self.cfg.engram.as_ref().map_or(self.cfg.n_layer, |e| e.layer)
    }

    /// The embeddings of `b.tokens`, in `b.x`.
    fn embed(&self) -> Result<()> {
        let d = self.cfg.n_embd;
        ops::gather_rows(self.gpu, &self.weights.embeddings, self.b.tokens.ptr, self.t, self.b.x.ptr)?;
        let Tokens::Next { first: Some(start), .. } = self.rows else { return Ok(()) };
        for image in self.images {
            if let Some((row, values)) = image.within(start, self.t, d) {
                self.gpu.write(at(&self.b.x, row * d), values)?;
            }
        }
        Ok(())
    }

    /// The embeddings of the tokens and the layers before the engram's.
    pub fn before_engram(&self) -> Result<()> {
        let (b, c) = (self.b, self.cfg);
        self.embed()?;
        let n = self.t * c.hc_dim();
        self.gpu.launch("qw_hc_init", n.div_ceil(256), 256, args![
            b.x.ptr, b.h.ptr, c.n_embd as i32, c.hc as i32, n as i32,
        ])?;
        self.layers(0..self.cut())
    }

    /// The other layers, with the engram rows in `b.engram`. The last one's output is then pending.
    pub fn after_engram(&self) -> Result<()> {
        self.layers(self.cut()..self.cfg.n_layer)
    }

    fn layers(&self, mut layers: Range<usize>) -> Result<()> {
        layers.try_for_each(|l| {
            let pending = if l == 0 { Pending::None } else { Pending::Experts };
            self.layer(l, &self.weights.layers[l], pending)
        })
    }

    /// The logits of the last token.
    pub fn last_logits(&self, logits: u64) -> Result<()> {
        self.mix(&self.weights.mix_out, self.t - 1, 1, Pending::Experts, true)?;
        ops::matvec(self.gpu, &self.weights.output, self.b.x.ptr, self.b.q8.q8(), logits, false)
    }

    /// The logits of every token.
    pub fn all_logits(&self, logits: u64) -> Result<()> {
        self.finish_streams()?;
        self.product(&self.weights.output, logits)
    }

    /// Bring the streams of every token up to date: they are then `b.h`, and `b.q8` is the input of the output matrix.
    pub fn finish_streams(&self) -> Result<()> {
        self.mix(&self.weights.mix_out, 0, self.t, Pending::Experts, true)
    }

    /// The logits of token `i` after `finish_streams`.
    pub fn logits_of(&self, i: usize, logits: u64) -> Result<()> {
        let d = self.cfg.n_embd;
        ops::matvec(self.gpu, &self.weights.output, at(&self.b.x, i * d), self.b.q8.q8().at(i * d), logits, false)
    }

    /// The drafting head's layer over the tokens, in a pass without slots. `residuals`: for each, the streams
    /// after the token before it. The output is then pending.
    pub fn head(&self, head: &Head, residuals: u64) -> Result<()> {
        let (b, c) = (self.b, self.cfg);
        let HeadScratch { input, .. } = b.head.as_ref().expect("the scratch has no room for the drafting head");
        self.embed()?;
        self.gpu.launch("qw_head_input", self.t, 1024, args![
            b.x.ptr, residuals, head.norm_embedding.ptr, head.norm_streams.ptr, input.ptr, c.n_embd as i32,
            c.hc as i32, c.rms_eps,
        ])?;
        let rows = self.t * c.hc;
        b.q8.q8().quantize(self.gpu, input.ptr, rows * head.project.k)?;
        let streams = Rows { ptr: b.h.ptr, stride: c.n_embd };
        ops::matmul(self.gpu, &head.project, b.q8.q8(), streams, rows, Some(&b.parts))?;
        self.layer(c.n_layer, &head.layer, Pending::None)
    }

    /// After `head`: the logits of the first `vocabulary` tokens after the last one.
    pub fn head_logits(&self, head: &Head, vocabulary: usize, logits: u64) -> Result<()> {
        self.mix(&head.mix_out, self.t - 1, 1, Pending::Experts, true)?;
        let output = self.weights.output.rows(0, vocabulary);
        ops::matvec(self.gpu, &output, self.b.x.ptr, self.b.q8.q8(), logits, false)
    }

    /// One layer; its output is then pending.
    fn layer(&self, l: usize, layer: &Layer, mut pending: Pending) -> Result<()> {
        if let Some(w) = &layer.engram {
            self.combine(pending)?;
            pending = Pending::None;
            self.engram(w)?;
        }
        self.mix(&layer.mix_mixer, 0, self.t, pending, true)?;
        match (&layer.mixer, &self.state.layers[l]) {
            (Mixer::DeltaNet(w), LayerState::DeltaNet { conv, s }) => {
                let slots = self.slots().map(|(slots, n)| (slots.layer(self.cfg, l), n));
                let state = DeltaState { conv, heads: s, slots };
                self.step().delta_net(w, self.cfg.delta_shape(), state, &self.b.delta, self.b.x.ptr, self.b.y.ptr)?
            }
            (Mixer::Attention(w), LayerState::Attention { k, v, idx_ring, idx_pool }) => {
                let slots = self.slots().map(|(slots, n)| (slots.layer(self.cfg, l).0, n));
                let window = if l == self.cfg.n_layer { self.state.window } else { 0 };
                let (cells, ring) = if window > 0 { (window, true) } else { (self.state.positions, false) };
                let kv = Cache { k, v, formats: self.state.kv, cells, ring };
                self.attention(w, Indexed { kv, ring: idx_ring, pool: idx_pool }, slots)?
            }
            _ => unreachable!("layer {l} has the state of another kind of layer"),
        }
        // the router quantizes for itself in a pass over a few tokens
        self.mix(&layer.mix_moe, 0, self.t, Pending::Output, !self.routes_at_once(&layer.moe))?;
        self.moe(l, &layer.moe)
    }

    fn product(&self, w: &Matrix, y: u64) -> Result<()> {
        self.step().product(w, y)
    }

    fn products(&self, x: u64, products: &[(&Matrix, u64)]) -> Result<()> {
        self.step().products(x, products)
    }

    // ---- hyper-connections

    /// Add the pending output to the streams.
    fn combine(&self, pending: Pending) -> Result<()> {
        let (b, c) = (self.b, self.cfg);
        if pending == Pending::None {
            return Ok(());
        }
        if pending == Pending::Experts {
            let n = self.t * c.n_embd;
            self.gpu.launch("qw_moe_sum", n.div_ceil(256), 256, args![
                b.experts.ptr, b.shares.ptr, at(&b.experts, n * c.n_expert_used), b.router.ptr, (c.n_expert + 1) as i32,
                c.n_expert as i32, b.y.ptr, c.n_embd as i32, c.n_expert_used as i32, n as i32,
            ])?;
        }
        let n = self.t * c.hc_dim();
        self.gpu.launch("qw_hc_post", n.div_ceil(256), 256, args![
            b.h.ptr, b.y.ptr, b.inject.ptr, c.n_embd as i32, c.hc as i32, n as i32,
        ])
    }

    /// Add the pending output to the streams of `n` tokens from token `first` on, and mix them into the next block's
    /// input: rows 0.. of `b.x`, and with `quantize` of `b.q8` too.
    pub(crate) fn mix(&self, m: &Mix, first: usize, n: usize, pending: Pending, quantize: bool) -> Result<()> {
        let (b, c, gpu) = (self.b, self.cfg, self.gpu);
        let (d, hc, used, q) = (c.n_embd, c.hc, c.n_expert_used, b.q8.q8());
        let h = at(&b.h, first * hc * d);
        let y = if pending == Pending::Output { at(&b.y, first * d) } else { 0 };
        let experts = if pending == Pending::Experts { at(&b.experts, first * used * d) } else { 0 };
        let shared = at(&b.experts, (self.t * used + first) * d);
        let (inject, shares) = (at(&b.inject, first * hc), at(&b.shares, first * used));
        let router = at(&b.router, first * (c.n_expert + 1));
        // where the next inject weights go
        let inject_out = if m.inject { b.inject.ptr } else { 0 };
        let slabs = d / 256;

        // few tokens: spread each over several blocks
        let few = n * slabs < 2 * gpu.info.sm_count;
        let formats = [&m.down, &m.up].iter().all(|w| FUSED.contains(&w.fmt));
        let fused = c.hc_rank == 256 && [1, 2, 4].contains(&hc) && formats;
        if few && fused {
            gpu.launch("qw_hc_norm", (hc, slabs, n), 256, args![
                h, y, inject, experts, shares, shared, router, (c.n_expert + 1) as i32, c.n_expert as i32, used as i32,
                m.norm.ptr, q.values, q.scales, b.parts.ptr, d as i32,
            ])?;
            // the same number of threads for any number of tokens, so that a token's sums do not depend on the others
            let threads = ops::threads_per_row(gpu, m.down.n, m.down.k, 1).clamp(32, 64);
            let (blocks, tokens) = ((m.down.n * threads).div_ceil(256), n.div_ceil(MIXED));
            gpu.launch(&format!("qw_hc_down_{}", m.down.fmt), (blocks, tokens), 256, args![
                q.values, q.scales, m.down.ptr, m.down.n as i32, d as i32, c.hc_rank as i32, hc as i32, b.low.ptr,
                inject_out, threads as i32, b.parts.ptr, slabs as i32, c.rms_eps, n as i32,
            ])?;
            let (xq, xd) = if quantize { (q.values, q.scales) } else { (0, 0) };
            return gpu.launch(&format!("qw_hc_up_{}", m.up.fmt), (d * hc / UP_ROWS, tokens), 256, args![
                b.low.ptr, m.up.ptr, h, m.norm.ptr, b.parts.ptr, slabs as i32, c.rms_eps, b.x.ptr, xq, xd, hc as i32,
                d as i32, c.hc_rank as i32, n as i32,
            ]);
        }
        if few {
            gpu.launch("qw_hc_norm_1", (slabs, n), 256, args![
                h, y, inject, experts, shares, shared, router, (c.n_expert + 1) as i32, c.n_expert as i32, used as i32,
                b.parts.ptr, d as i32, hc as i32,
            ])?;
            gpu.launch("qw_hc_norm_2", (slabs, n), 256, args![
                h, b.parts.ptr, m.norm.ptr, q.values, q.scales, b.inv_rms.ptr, d as i32, hc as i32, c.rms_eps,
            ])?;
        } else {
            gpu.launch("qw_hc_norm_tokens", n, 256, args![
                h, y, inject, experts, shares, shared, router, (c.n_expert + 1) as i32, c.n_expert as i32, used as i32,
                m.norm.ptr, q.values, q.scales, b.inv_rms.ptr, d as i32, hc as i32, c.rms_eps,
            ])?;
        }
        let rows = |buf: &DevBuf, w: &Matrix| Rows { ptr: buf.ptr, stride: w.n };
        ops::matmul(gpu, &m.down, q, rows(&b.low, &m.down), n, Some(&b.parts))?;
        gpu.launch("qw_hc_low", n, c.hc_rank, args![
            b.low.ptr, m.down.n as i32, c.hc_rank as i32, hc as i32, q.values, q.scales, inject_out,
        ])?;
        ops::matmul(gpu, &m.up, q, rows(&b.gate, &m.up), n, Some(&b.parts))?;
        gpu.launch("qw_hc_mean", (slabs, n), 256, args![
            h, b.inv_rms.ptr, m.norm.ptr, b.gate.ptr, b.x.ptr, q.values, q.scales, d as i32, hc as i32,
        ])
    }

    // ---- token mixers

    /// The launches this family shares with others.
    fn step(&self) -> Step<'_> {
        let tokens = match self.rows {
            Tokens::Next { stream, .. } => gated::Tokens::Next { stream },
            Tokens::OfStreams(table) => gated::Tokens::OfStreams(table.ptr),
        };
        let (gpu, t, single) = (self.gpu, self.t, self.single());
        Step { gpu, q8: self.b.q8.q8(), parts: &self.b.parts, t, single, tokens }
    }

    /// `slots`: where the rings after the first tokens go, and how many.
    fn attention(&self, w: &Attention, cache: Indexed, slots: Option<(u64, i32)>) -> Result<()> {
        let (b, c, gpu, t) = (self.b, self.cfg, self.gpu, self.t);
        let (m, i, idx, block) = (&b.attention, &b.index, c.idx_head_dim, c.idx_block);
        let window = if cache.kv.ring { cache.kv.cells as i32 } else { 0 };
        let (stream, step) = (self.stream(), self.step());
        let (position, rope) = (b.position.ptr, self.state.rope.of(stream));
        // with a row table the kernels number the cells over all streams
        let (ring, pool) = (cache.ring.of(stream), cache.pool.of(stream));
        let (n_rot, eps) = (c.n_rot as i32, c.rms_eps);

        // Up to the indexer's budget a token attends to everything before it. The tensor cores then do the whole chunk
        // without a selection.
        let end = match self.rows {
            Tokens::Next { first, .. } => first.map(|first| first + t),
            Tokens::OfStreams(_) => None,
        };
        let everything = end.filter(|end| step.has_prefix() && end / block <= c.idx_top_k / block);

        let mut products = step.attention_in(&w.gated, c.heads(), m);
        products.push((&w.idx_k, i.k));
        if everything.is_none() {
            products.push((&w.idx_q, i.q));
        }
        self.products(b.x.ptr, &products)?;

        if let Some(rows) = self.row_table() {
            return self.attend_rows(w, cache, rows);
        }

        // pool the indexer keys of the blocks that are complete now, and keep those of the unfinished one
        if self.single() {
            gpu.launch_shared("qw_idx_step", 1, idx, idx * 4, args![
                i.k, ring, w.idx_k_norm.ptr, pool, position, block as i32, idx as i32, n_rot, rope, eps, window,
            ])?;
        } else {
            gpu.launch_shared("qw_idx_pool", t / block + 1, idx, idx * 4, args![
                i.k, ring, w.idx_k_norm.ptr, pool, position, t as i32, block as i32, idx as i32, n_rot, rope, eps,
                window,
            ])?;
            if let Some((slots, n)) = slots {
                let args = args![i.k, ring, slots, position, block as i32, idx as i32];
                gpu.launch("qw_ring_slots", (n as usize, block), idx, args)?;
            }
            gpu.launch("qw_idx_store", t, idx, args![i.k, ring, position, t as i32, block as i32, idx as i32])?;
        }
        if everything.is_none() {
            self.select(w, pool, window)?;
        }

        step.remember(&w.gated, c.heads(), cache.kv, Places { position, rope: &self.state.rope }, m)?;
        match everything {
            Some(end) => {
                let prefix = Prefix { position, end: Some(end), window: 0, ends: 0 };
                step.attend_prefix(&w.gated, c.heads(), cache.kv, prefix, m, b.y.ptr)
            },
            None => self.attend(w, cache.kv),
        }
    }

    /// Attention over each token's cells.
    fn attend(&self, w: &Attention, cache: Cache) -> Result<()> {
        let (b, i) = (self.b, &self.b.index);
        let cells = Cells::Listed { list: i.cells, count: i.n_cells, stride: max_cells(self.cfg) };
        self.step().attend(&w.gated, self.cfg.heads(), cache, cells, &b.attention, b.y.ptr)
    }

    fn attend_rows(&self, w: &Attention, cache: Indexed, rows: u64) -> Result<()> {
        let (b, c, gpu, t) = (self.b, self.cfg, self.gpu, self.t);
        let (i, idx, block) = (&b.index, c.idx_head_dim, c.idx_block as i32);
        let (ring, pool) = (cache.ring.all(), cache.pool.all());
        let (rope, rope_stride) = (self.state.rope.all(), self.state.rope.stride() as i32);
        let (positions, n_rot, eps) = (self.state.positions, c.n_rot as i32, c.rms_eps);
        let heads = c.idx_n_head;
        let blocks = positions / c.idx_block;
        gpu.launch_shared("qw_idx_pool_rows", t, idx, idx * 4, args![
            i.k, ring, w.idx_k_norm.ptr, pool, rows, positions as i32, block, idx as i32, n_rot, rope,
            rope_stride, eps,
        ])?;
        gpu.launch("qw_idx_store_rows", t, idx, args![i.k, ring, rows, block, idx as i32])?;
        gpu.launch_shared("qw_norm_rope_rows", (heads, t), idx, idx * 4, args![
            i.q, w.idx_q_norm.ptr, i.q, idx as i32, rows, n_rot, rope, rope_stride, eps,
        ])?;
        gpu.launch("qw_idx_score_rows", (blocks.div_ceil(8), t), 256, args![
            i.q, pool, b.scores.ptr, rows, positions as i32, block, heads as i32, idx as i32,
            1.0 / (idx as f32).sqrt(), blocks as i32,
        ])?;
        gpu.launch("qw_select_rows", t, 1024, args![
            b.scores.ptr, blocks as i32, rows, positions as i32, c.idx_top_k as i32 / block, block, i.cells,
            max_cells(c) as i32, i.n_cells,
        ])?;
        let at = Places { position: b.position.ptr, rope: &self.state.rope };
        self.step().remember(&w.gated, c.heads(), cache.kv, at, &b.attention)?;
        self.attend(w, cache.kv)
    }

    /// The cells each token attends to: score the blocks before it and take the best.
    fn select(&self, w: &Attention, pool: u64, window: i32) -> Result<()> {
        let (b, c, gpu) = (self.b, self.cfg, self.gpu);
        let (i, position) = (&b.index, b.position.ptr);
        let (idx, heads, block) = (c.idx_head_dim, c.idx_n_head, c.idx_block);
        gpu.launch_shared("qw_norm_rope", (heads, self.t), idx, idx * 4, args![
            i.q, w.idx_q_norm.ptr, i.q, idx as i32, position, c.n_rot as i32,
            self.state.rope.of(self.stream()), c.rms_eps,
        ])?;
        let blocks = self.state.positions.div_ceil(block);
        for row in (0..self.t).step_by(SCORE_ROWS) {
            let n = SCORE_ROWS.min(self.t - row);
            gpu.launch("qw_idx_score", ((self.state.positions / block).div_ceil(8), n), 256, args![
                i.q + (row * heads * idx * 4) as u64, pool, b.scores.ptr, position, block as i32, heads as i32,
                idx as i32, 1.0 / (idx as f32).sqrt(), blocks as i32, row as i32, window,
            ])?;
            let cells = i.cells + (row * max_cells(c) * 4) as u64;
            gpu.launch("qw_select", n, 1024, args![
                b.scores.ptr, blocks as i32, position, (c.idx_top_k / block) as i32, block as i32, cells,
                max_cells(c) as i32, i.n_cells + (row * 4) as u64, row as i32, window,
            ])?;
        }
        Ok(())
    }

    // ---- experts

    /// Whether one kernel takes the tokens to their experts, from the activations to the groups.
    fn routes_at_once(&self, w: &Moe) -> bool {
        let fits = w.router.fmt == codecs::F32 && self.cfg.n_embd % 512 == 0 && self.cfg.n_expert <= 256;
        self.single() || (self.t <= SHORT && fits)
    }

    fn moe(&self, l: usize, w: &Moe) -> Result<()> {
        let (b, c, gpu, t, q) = (self.b, self.cfg, self.gpu, self.t, self.b.q8.q8());
        let (d, ff, used) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let (n_expert, router) = (c.n_expert as i32, &w.router);
        let few = !self.single() && self.routes_at_once(w);
        if self.single() {
            gpu.launch("qw_router", router.n.div_ceil(4).max(d.div_ceil(256)), 256, args![
                router.ptr, b.x.ptr, b.router.ptr, router.n as i32, d as i32, q.values, q.scales, b.ids.ptr,
                b.shares.ptr, n_expert, used as i32, b.router_done.ptr,
            ])?;
        } else if few {
            let blocks = router.n.div_ceil(2).max((t * d).div_ceil(256));
            let [entries, tiles, count] = b.groups.parts();
            gpu.launch("qw_router_tokens", blocks, 256, args![
                router.ptr, b.x.ptr, b.router.ptr, router.n as i32, d as i32, t as i32, q.values, q.scales, b.ids.ptr,
                b.shares.ptr, n_expert, used as i32, b.router_done.ptr, entries, tiles, count,
            ])?;
        } else {
            self.products(b.x.ptr, &[(router, b.router.ptr)])?;
            gpu.launch("qw_route", t, 32, args![
                b.router.ptr, router.n as i32, b.ids.ptr, b.shares.ptr, n_expert, used as i32,
            ])?;
        }
        let offload = self.offload.filter(|o| o.kept.holds(l));
        let on_cpu = offload.filter(|o| o.on_cpu(l, t));
        // with some of the experts in slots, the GPU computes those, and the ids are slots then
        let held = on_cpu.and_then(|o| o.kept.slots(l));
        if let Some(offload) = on_cpu {
            offload.start(gpu, l, t, q, b.ids.ptr)?;
            if held.is_none() {
                self.shared_expert(w)?;
                return offload.finish(gpu, l, t, b.experts.ptr);
            }
        }
        let count = held.map_or(c.n_expert, |held| held.count);
        if let Some(disk) = self.disk.filter(|disk| disk.holds(l)) {
            disk.fetch(gpu, l, t, &gpu.read(b.ids.ptr, t * used)?)?;
        }
        // the experts for a pass over a few tokens are in place already
        let offload = offload.filter(|_| t > CPU_TOKENS);
        if let Some(offload) = offload {
            offload.kept.fetch(gpu, l)?;
            offload.kept.refill(gpu, l, (b.ids.ptr, t * used))?;
        }
        let groups = if self.single() {
            None
        } else if few && held.is_none() {
            Some(b.groups.grouped(t, used, c.n_expert, SHORT))
        } else {
            // about as many as an average expert has, so that most take one tile without tiles of mostly padding
            let width = match t * used / count {
                0..=6 => 8,
                7..=12 => 16,
                13..=28 => 32,
                _ => 64,
            };
            Some(b.groups.group(gpu, b.ids.ptr, t, used, count, width)?)
        };
        // One product for every routed slot of every token, then one for each token's shared expert. `own`: every slot
        // has activations of its own, one after the other; otherwise the slots of a token all read the token's.
        let experts = |w: &Matrix, shared: &Matrix, own: bool, y: Rows| match &groups {
            None => {
                let routed = Routed { n: shared.n, ids: b.ids.ptr, slots: used, stride: if own { w.k } else { 0 } };
                ops::experts_and_shared(gpu, w, shared, routed, q, y)
            }
            Some(groups) => {
                let shared_q: Q8 = if own { q.at(t * used * w.k) } else { q };
                let shared_y = Rows { ptr: y.ptr + (t * used * y.stride * 4) as u64, ..y };
                let shared = SharedExpert { w: **shared, q: shared_q, y: shared_y, t };
                let share = if own { 1 } else { used };
                ops::matmul_experts_and_shared(gpu, w, q, y, groups, share, shared, Some(&b.parts))
            }
        };
        for (i, (routed, shared)) in w.gate_up.iter().enumerate() {
            let routed = held.map_or(routed, |held| &held.gate_up[i]);
            experts(routed, shared, false, Rows { ptr: at(&b.gate_up, i * ff), stride: 2 * ff })?;
        }
        offload.map_or(Ok(()), |o| o.kept.fetch_first(gpu, l))?;
        let rows = t * (used + 1);
        gpu.launch("qw_swiglu", (rows * ff).div_ceil(256), 256, args![
            b.gate_up.ptr, q.values, q.scales, rows as i32, ff as i32,
        ])?;
        let down = held.map_or(&w.down, |held| &held.down);
        experts(down, &w.shared_down, true, Rows { ptr: b.experts.ptr, stride: d })?;
        on_cpu.map_or(Ok(()), |o| o.finish(gpu, l, t, b.experts.ptr))?;
        offload.map_or(Ok(()), |o| o.kept.fetch_next(gpu, l))
    }

    /// The shared expert alone, whose outputs follow those of the routed ones.
    fn shared_expert(&self, w: &Moe) -> Result<()> {
        let (b, c, gpu, t, q) = (self.b, self.cfg, self.gpu, self.t, self.b.q8.q8());
        let (d, ff) = (c.n_embd, c.n_ff_exp);
        let product = |w: &Matrix, y: Rows| match self.single() {
            true => ops::matvec(gpu, w, 0, q, y.ptr, false),
            false => ops::matmul(gpu, w, q, y, t, Some(&b.parts)),
        };
        for (i, (_, shared)) in w.gate_up.iter().enumerate() {
            product(shared, Rows { ptr: at(&b.gate_up, i * ff), stride: 2 * ff })?;
        }
        gpu.launch("qw_swiglu", (t * ff).div_ceil(256), 256, args![
            b.gate_up.ptr, q.values, q.scales, t as i32, ff as i32,
        ])?;
        product(&w.shared_down, Rows { ptr: at(&b.experts, t * c.n_expert_used * d), stride: d })
    }

    // ---- engram

    /// Add the n-gram memory to the streams: each stream takes the rows' value as far as its key fits the stream, then
    /// a causal conv of that.
    fn engram(&self, w: &EngramWeights) -> Result<()> {
        let (b, c, gpu) = (self.b, self.cfg, self.gpu);
        let (m, e) = (&b.memory, c.engram.as_ref().expect("the config has no engram"));
        let (d, hc, streams, n) = (c.n_embd, c.hc as i32, self.t * c.hc, self.t * c.hc_dim());
        let state = self.state.engram.as_ref().expect("the state has no engram");
        if !(codecs::is_float(w.key.fmt) && codecs::is_float(w.value.fmt)) {
            b.q8.q8().quantize(gpu, b.engram.ptr, self.t * d)?;
        }
        self.products(b.engram.ptr, &[(&w.key, m.key), (&w.value, m.value)])?;
        let norm = |x: u64, w: &DevBuf, y: u64| {
            gpu.launch("qw_rms", streams, 256, args![x, w.ptr, y, d as i32, hc, c.rms_eps])
        };
        norm(m.key, &w.norm_key, m.key_normed)?;
        norm(b.h.ptr, &w.norm_query, m.query)?;
        gpu.launch("qw_engram_gate", streams, 256, args![m.key_normed, m.query, m.gate, d as i32])?;
        let args = args![m.value, m.gate, m.gated, d as i32, hc, n as i32];
        gpu.launch("qw_engram_value", n.div_ceil(256), 256, args)?;
        norm(m.gated, &w.norm_conv, m.conv_in)?;
        let slots = self.slots().map(|(slots, n)| (slots.engram(), n));
        let conv = Conv { w: &w.conv, channels: c.hc_dim(), kernel: e.conv_kernel, dilation: e.ngram, normed: None };
        self.step().conv(Rows { ptr: m.conv_in, stride: c.hc_dim() }, state, conv, m.conv_out, slots)?;
        gpu.launch("qw_add2", n.div_ceil(256), 256, args![b.h.ptr, m.gated, m.conv_out, n as i32])
    }
}
