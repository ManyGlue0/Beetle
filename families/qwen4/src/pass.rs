//! The forward pass: over one token to decode, or over a chunk of a prompt. The arithmetic is the same. With one token
//! some neighbouring kernels are fused, and with many every product is a matmul that reads each weight once per tile of
//! tokens.
//!
//! A block's output is not added to the streams by itself: it stays pending until the next mix, whose first kernel
//! reads and writes the streams anyway.

use std::ops::Range;

use anyhow::Result;
use monopoly_core::codecs::{self, Q8_0R};
use monopoly_cuda::ops::{self, Matrix, Q8, Routed, Rows, SharedExpert, Weights as Rowset};
use monopoly_cuda::{DevBuf, Gpu, PerStream, args};

use crate::config::Config;
use crate::offload::{CPU_TOKENS, Offload};
use crate::state::{HeadScratch, LayerState, SCORE_ROWS, Scratch, Slots, State, max_cells};
use crate::weights::{Attention, DeltaNet, EngramWeights, Head, Layer, Mix, Mixer, Moe, Weights};

/// Formats that have the fused mix kernels and the fused projection of the DeltaNet.
const FUSED: [u32; 6] = [8, 12, 13, 14, 23, Q8_0R];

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
    pub b: &'a Scratch,
    /// Tokens.
    pub t: usize,
    pub rows: Tokens<'a>,
    /// Embeddings that take the place of the tokens', in a pass over a chunk of a prompt.
    pub images: &'a [ImageRows],
}

/// The embeddings of an image's tokens.
pub struct ImageRows {
    /// The position of the first.
    pub first: usize,
    pub values: Vec<f32>,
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
struct Cache<'a> {
    k: &'a PerStream,
    v: &'a PerStream,
    ring: &'a PerStream,
    pool: &'a PerStream,
    /// The last positions it holds, or 0 for all.
    window: i32,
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
            let from = start.max(image.first);
            let to = (start + self.t).min(image.first + image.values.len() / d);
            if from < to {
                let values = &image.values[(from - image.first) * d..(to - image.first) * d];
                self.gpu.write(at(&self.b.x, (from - start) * d), values)?;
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
                self.delta_net(w, conv, s, slots)?
            }
            (Mixer::Attention(w), LayerState::Attention { k, v, idx_ring, idx_pool }) => {
                let slots = self.slots().map(|(slots, n)| (slots.layer(self.cfg, l).0, n));
                let window = if l == self.cfg.n_layer { self.state.window as i32 } else { 0 };
                self.attention(w, Cache { k, v, ring: idx_ring, pool: idx_pool, window }, slots)?
            }
            _ => unreachable!("layer {l} has the state of another kind of layer"),
        }
        // the router quantizes for itself when decoding
        self.mix(&layer.mix_moe, 0, self.t, Pending::Output, !self.single())?;
        self.moe(l, &layer.moe)
    }

    /// y = W x of every token for a quantized W, from the activations in `b.q8`.
    fn product(&self, w: &Matrix, y: u64) -> Result<()> {
        if self.single() {
            return ops::matvec(self.gpu, w, 0, self.b.q8.q8(), y, false);
        }
        ops::matmul(self.gpu, w, self.b.q8.q8(), Rows { ptr: y, stride: w.n }, self.t, Some(&self.b.parts))
    }

    /// `product` for matrices that read the same `x`, whose quantized form is in `b.q8`. Some can be float.
    fn products(&self, x: u64, products: &[(&Matrix, u64)]) -> Result<()> {
        if self.single() {
            let products: Vec<(Rowset, u64)> = products.iter().map(|&(w, y)| (**w, y)).collect();
            return ops::matvecs(self.gpu, &products, x, self.b.q8.q8());
        }
        products.iter().try_for_each(|&(w, y)| {
            if !codecs::is_float(w.fmt) {
                return self.product(w, y);
            }
            let (x, y) = (Rows { ptr: x, stride: w.k }, Rows { ptr: y, stride: w.n });
            ops::matmul_float(self.gpu, w, x, y, self.t, Some(&self.b.parts))
        })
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
        let fused = c.hc_rank == 256 && 32 % hc == 0 && FUSED.contains(&m.down.fmt) && FUSED.contains(&m.up.fmt);
        if few && fused {
            gpu.launch("qw_hc_norm", (hc, slabs, n), 256, args![
                h, y, inject, experts, shares, shared, router, (c.n_expert + 1) as i32, c.n_expert as i32, used as i32,
                m.norm.ptr, q.values, q.scales, b.parts.ptr, d as i32,
            ])?;
            // the same number of threads for any number of tokens, so that a token's sums do not depend on the others
            let threads = ops::threads_per_row(gpu, m.down.n, m.down.k, 1).clamp(32, 64);
            gpu.launch(&format!("qw_hc_down_{}", m.down.fmt), ((m.down.n * threads).div_ceil(256), n), 256, args![
                q.values, q.scales, m.down.ptr, m.down.n as i32, d as i32, c.hc_rank as i32, hc as i32, b.low.ptr,
                inject_out, threads as i32, b.parts.ptr, slabs as i32, c.rms_eps,
            ])?;
            gpu.launch(&format!("qw_hc_up_{}", m.up.fmt), (d / (32 / hc), n), 256, args![
                b.low.ptr, m.up.ptr, h, m.norm.ptr, b.parts.ptr, slabs as i32, c.rms_eps, b.gate.ptr, b.x.ptr,
                hc as i32, d as i32, c.hc_rank as i32,
            ])?;
            return if quantize { q.quantize(gpu, b.x.ptr, n * d) } else { Ok(()) };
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

    /// The causal conv of the first `channels` values of the rows of `x`, and its state after them. `slots`: where the
    /// states after the first tokens go, and how many.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        x: u64,
        stride: usize,
        state: &PerStream,
        w: &DevBuf,
        y: u64,
        channels: usize,
        kernel: usize,
        dilation: usize,
        slots: Option<(u64, i32)>,
    ) -> Result<()> {
        let (c, k, dil) = (channels as i32, kernel as i32, dilation as i32);
        let blocks = channels.div_ceil(256);
        if let Some(rows) = self.row_table() {
            return self.gpu.launch("qw_conv_rows", (blocks, self.t), 256, args![
                x, stride as i32, state.all(), state.stride() as i32, w.ptr, y, c, c, k, dil, rows,
            ]);
        }
        let state = state.of(self.stream());
        let args = args![x, stride as i32, state, w.ptr, y, c, c, k, dil];
        self.gpu.launch("qw_conv", (blocks, self.t), 256, args)?;
        if let Some((slots, n)) = slots {
            self.gpu.launch("qw_conv_slots", blocks, 256, args![x, stride as i32, state, slots, c, k, dil, n])?;
        }
        self.gpu.launch("qw_conv_state", blocks, 256, args![x, stride as i32, state, c, k, dil, self.t as i32])
    }

    /// `slots`: where the states after the first tokens go (of the heads, of the conv), and how many.
    fn delta_net(
        &self,
        w: &DeltaNet,
        conv: &PerStream,
        s: &PerStream,
        slots: Option<((u64, u64), i32)>,
    ) -> Result<()> {
        let (b, c, gpu, q) = (self.b, self.cfg, self.gpu, self.b.q8.q8());
        let m = &b.delta;
        let (channels, k_heads, v_heads) = (c.ssm_conv_dim(), c.ssm_k_heads as i32, c.ssm_v_heads);
        if self.single() && FUSED.contains(&w.qkvz.fmt) {
            let (n, k) = (w.qkvz.n, w.qkvz.k);
            let threads = ops::threads_per_row(gpu, n, k, 1).clamp(16, 64);
            // beta and alpha are computed in the same launch when their format allows it
            let together = w.beta_alpha.fmt == Q8_0R;
            let n_ba = if together { w.beta_alpha.n } else { 0 };
            let blocks = (n * threads).div_ceil(256) + (n_ba * threads).div_ceil(256);
            gpu.launch(&format!("qw_mv_conv_{}", w.qkvz.fmt), blocks, 256, args![
                w.qkvz.ptr, q.values, q.scales, m.qkvz, n as i32, k as i32, channels as i32,
                conv.of(self.stream()), w.conv.ptr, m.conv, c.ssm_conv as i32, threads as i32, w.beta_alpha.ptr,
                m.beta_alpha, n_ba as i32,
            ])?;
            if !together {
                ops::matvec(gpu, &w.beta_alpha, b.x.ptr, q, m.beta_alpha, false)?;
            }
            gpu.launch("qw_deltanet", (v_heads, 4), 128, args![
                m.conv, m.beta_alpha, w.dt_bias.ptr, w.a.ptr, s.of(self.stream()), m.out, k_heads, v_heads as i32,
                c.rms_eps,
            ])?;
        } else {
            self.products(b.x.ptr, &[(&w.qkvz, m.qkvz), (&w.beta_alpha, m.beta_alpha)])?;
            let conv_slots = slots.map(|((_, conv), n)| (conv, n));
            self.conv(m.qkvz, w.qkvz.n, conv, &w.conv, m.conv, channels, c.ssm_conv, 1, conv_slots)?;
            gpu.launch("qw_l2norm_qk", (2 * c.ssm_k_heads, self.t), 128, args![
                m.conv, channels as i32, k_heads, c.rms_eps,
            ])?;
            if let Some(rows) = self.row_table() {
                gpu.launch("qw_deltanet_rows", (v_heads, 4, self.t), 128, args![
                    m.conv, channels as i32, m.beta_alpha, w.beta_alpha.n as i32, w.dt_bias.ptr, w.a.ptr, s.all(),
                    s.stride() as i64, m.out, k_heads, v_heads as i32, rows,
                ])?;
            } else {
                let (slots, n) = slots.map_or((0, 0), |((heads, _), n)| (heads, n));
                gpu.launch("qw_deltanet_seq", (v_heads, 4), 128, args![
                    m.conv, channels as i32, m.beta_alpha, w.beta_alpha.n as i32, w.dt_bias.ptr, w.a.ptr,
                    s.of(self.stream()), m.out, k_heads, v_heads as i32, self.t as i32, slots, n,
                ])?;
            }
        }
        // the output's norm and gate, quantized for the output projection
        gpu.launch("qw_delta_out", (v_heads, self.t), 128, args![
            m.out, m.qkvz + (channels * 4) as u64, w.qkvz.n as i32, w.norm.ptr, q.values, q.scales, c.rms_eps,
        ])?;
        self.product(&w.out, b.y.ptr)
    }

    /// `slots`: where the rings after the first tokens go, and how many.
    fn attention(&self, w: &Attention, cache: Cache, slots: Option<(u64, i32)>) -> Result<()> {
        let (b, c, gpu, t) = (self.b, self.cfg, self.gpu, self.t);
        let (m, hd, idx, block) = (&b.attention, c.head_dim, c.idx_head_dim, c.idx_block);
        let (stream, window) = (self.stream(), cache.window);
        let (position, rope) = (b.position.ptr, self.state.rope.of(stream));
        // with a row table the kernels number the cells over all streams
        let (k, v) = (cache.k.of(stream), cache.v.of(stream));
        let (ring, pool) = (cache.ring.of(stream), cache.pool.of(stream));
        let (n_head, n_kv, n_rot, eps) = (c.n_head, c.n_head_kv, c.n_rot as i32, c.rms_eps);

        // Up to the indexer's budget a token attends to everything before it. The tensor cores then do the whole chunk
        // without a selection.
        let group = n_head / n_kv;
        let end = match self.rows {
            Tokens::Next { first, .. } => first.map(|first| first + t),
            Tokens::OfStreams(_) => None,
        };
        let everything = end.filter(|end| {
            !self.single() && end / block <= c.idx_top_k / block && gpu.info.compute_capability.0 >= 8
        });

        let mut products = vec![(&w.q, m.q_gate), (&w.k, m.k), (&w.v, m.v), (&w.idx_k, m.idx_k)];
        if everything.is_none() {
            products.push((&w.idx_q, m.idx_q));
        }
        self.products(b.x.ptr, &products)?;

        if let Some(rows) = self.row_table() {
            return self.attend_rows(w, cache, rows);
        }

        // pool the indexer keys of the blocks that are complete now, and keep those of the unfinished one
        if self.single() {
            gpu.launch_shared("qw_idx_step", 1, idx, idx * 4, args![
                m.idx_k, ring, w.idx_k_norm.ptr, pool, position, block as i32, idx as i32, n_rot, rope, eps, window,
            ])?;
        } else {
            gpu.launch_shared("qw_idx_pool", t / block + 1, idx, idx * 4, args![
                m.idx_k, ring, w.idx_k_norm.ptr, pool, position, t as i32, block as i32, idx as i32, n_rot, rope, eps,
                window,
            ])?;
            if let Some((slots, n)) = slots {
                let args = args![m.idx_k, ring, slots, position, block as i32, idx as i32];
                gpu.launch("qw_ring_slots", (n as usize, block), idx, args)?;
            }
            gpu.launch("qw_idx_store", t, idx, args![m.idx_k, ring, position, t as i32, block as i32, idx as i32])?;
        }
        if everything.is_none() {
            self.select(w, pool, window)?;
        }

        let (kf, vf) = (self.state.kv.keys as i32, self.state.kv.values as i32);
        gpu.launch_shared("qw_attn_prep", (n_head + n_kv, t), hd, hd * 4, args![
            m.q_gate, m.k, m.v, w.q_norm.ptr, w.k_norm.ptr, m.q, k, v, kf, vf, position, n_head as i32, n_kv as i32,
            hd as i32, n_rot, rope, eps, window,
        ])?;
        let Some(cells) = everything else { return self.attend(w, k, v) };
        let (chunks, scale) = (b.cell_chunks, 1.0 / (hd as f32).sqrt());
        let width = cells.div_ceil(chunks).next_multiple_of(16).max(128);
        let grid = (t.div_ceil(64 / group), n_kv, cells.div_ceil(width));
        gpu.launch(&format!("qw_attn_prefix_{group}"), grid, 128, args![
            m.q, k, v, kf, vf, position, m.partial, m.partial_sums, t as i32, n_kv as i32, chunks as i32,
            width as i32, scale,
        ])?;
        gpu.launch("qw_attn_prefix_combine", (n_head, t), hd, args![
            m.partial, m.partial_sums, m.q_gate, m.out, position, n_head as i32, chunks as i32, width as i32,
            hd as i32,
        ])?;
        self.attention_out(w)
    }

    /// Attention over each token's cells.
    fn attend(&self, w: &Attention, k: u64, v: u64) -> Result<()> {
        let (b, c, t) = (self.b, self.cfg, self.t);
        let (m, hd, chunks) = (&b.attention, c.head_dim, b.cell_chunks);
        let (n_head, n_kv, stride) = (c.n_head, c.n_head_kv, max_cells(c) as i32);
        let (kf, vf) = (self.state.kv.keys as i32, self.state.kv.values as i32);
        self.gpu.launch(&format!("qw_attn_split_{}", n_head / n_kv), (n_kv, chunks, t), 256, args![
            m.q, k, v, kf, vf, m.cells, m.n_cells, m.partial, m.partial_sums, 0i32, n_kv as i32,
            1.0 / (hd as f32).sqrt(), stride,
        ])?;
        self.gpu.launch("qw_attn_combine", (n_head, t), hd, args![
            m.partial, m.partial_sums, m.q_gate, m.out, n_head as i32, n_kv as i32, chunks as i32, hd as i32,
            m.cells, m.n_cells, 0i32, stride,
        ])?;
        self.attention_out(w)
    }

    fn attention_out(&self, w: &Attention) -> Result<()> {
        let (b, out) = (self.b, self.b.attention.out);
        if !codecs::is_float(w.out.fmt) {
            b.q8.q8().quantize(self.gpu, out, self.t * w.out.k)?;
        }
        self.products(out, &[(&w.out, b.y.ptr)])
    }

    /// The rest of `attention` for one token of each stream in the table `rows`.
    fn attend_rows(&self, w: &Attention, cache: Cache, rows: u64) -> Result<()> {
        let (b, c, gpu, t) = (self.b, self.cfg, self.gpu, self.t);
        let (m, hd, idx, block) = (&b.attention, c.head_dim, c.idx_head_dim, c.idx_block as i32);
        let (ring, pool, k, v) = (cache.ring.all(), cache.pool.all(), cache.k.all(), cache.v.all());
        let (rope, rope_stride) = (self.state.rope.all(), self.state.rope.stride() as i32);
        let (positions, n_rot, eps) = (self.state.positions, c.n_rot as i32, c.rms_eps);
        let (n_head, n_kv, heads) = (c.n_head, c.n_head_kv, c.idx_n_head);
        let blocks = positions / c.idx_block;
        gpu.launch_shared("qw_idx_pool_rows", t, idx, idx * 4, args![
            m.idx_k, ring, w.idx_k_norm.ptr, pool, rows, positions as i32, block, idx as i32, n_rot, rope,
            rope_stride, eps,
        ])?;
        gpu.launch("qw_idx_store_rows", t, idx, args![m.idx_k, ring, rows, block, idx as i32])?;
        gpu.launch_shared("qw_norm_rope_rows", (heads, t), idx, idx * 4, args![
            m.idx_q, w.idx_q_norm.ptr, m.idx_q, idx as i32, rows, n_rot, rope, rope_stride, eps,
        ])?;
        gpu.launch("qw_idx_score_rows", (blocks.div_ceil(8), t), 256, args![
            m.idx_q, pool, b.scores.ptr, rows, positions as i32, block, heads as i32, idx as i32,
            1.0 / (idx as f32).sqrt(), blocks as i32,
        ])?;
        gpu.launch("qw_select_rows", t, 1024, args![
            b.scores.ptr, blocks as i32, rows, positions as i32, c.idx_top_k as i32 / block, block, m.cells,
            max_cells(c) as i32, m.n_cells,
        ])?;
        gpu.launch_shared("qw_attn_prep_rows", (n_head + n_kv, t), hd, hd * 4, args![
            m.q_gate, m.k, m.v, w.q_norm.ptr, w.k_norm.ptr, m.q, k, v, self.state.kv.keys as i32,
            self.state.kv.values as i32, rows, positions as i32, n_head as i32, n_kv as i32, hd as i32, n_rot, rope,
            rope_stride, eps,
        ])?;
        self.attend(w, k, v)
    }

    /// The cells each token attends to: score the blocks before it and take the best.
    fn select(&self, w: &Attention, pool: u64, window: i32) -> Result<()> {
        let (b, c, gpu) = (self.b, self.cfg, self.gpu);
        let (m, position) = (&b.attention, b.position.ptr);
        let (idx, heads, block) = (c.idx_head_dim, c.idx_n_head, c.idx_block);
        gpu.launch_shared("qw_norm_rope", (heads, self.t), idx, idx * 4, args![
            m.idx_q, w.idx_q_norm.ptr, m.idx_q, idx as i32, position, c.n_rot as i32,
            self.state.rope.of(self.stream()), c.rms_eps,
        ])?;
        let blocks = self.state.positions.div_ceil(block);
        for row in (0..self.t).step_by(SCORE_ROWS) {
            let n = SCORE_ROWS.min(self.t - row);
            gpu.launch("qw_idx_score", ((self.state.positions / block).div_ceil(8), n), 256, args![
                m.idx_q + (row * heads * idx * 4) as u64, pool, b.scores.ptr, position, block as i32, heads as i32,
                idx as i32, 1.0 / (idx as f32).sqrt(), blocks as i32, row as i32, window,
            ])?;
            let cells = m.cells + (row * max_cells(c) * 4) as u64;
            gpu.launch("qw_select", n, 1024, args![
                b.scores.ptr, blocks as i32, position, (c.idx_top_k / block) as i32, block as i32, cells,
                max_cells(c) as i32, m.n_cells + (row * 4) as u64, row as i32, window,
            ])?;
        }
        Ok(())
    }

    // ---- experts

    fn moe(&self, l: usize, w: &Moe) -> Result<()> {
        let (b, c, gpu, t, q) = (self.b, self.cfg, self.gpu, self.t, self.b.q8.q8());
        let (d, ff, used) = (c.n_embd, c.n_ff_exp, c.n_expert_used);
        let (n_expert, router) = (c.n_expert as i32, &w.router);
        if self.single() {
            gpu.launch("qw_router", router.n.div_ceil(4).max(d.div_ceil(256)), 256, args![
                router.ptr, b.x.ptr, b.router.ptr, router.n as i32, d as i32, q.values, q.scales, b.ids.ptr,
                b.shares.ptr, n_expert, used as i32, b.router_done.ptr,
            ])?;
        } else {
            self.products(b.x.ptr, &[(router, b.router.ptr)])?;
            gpu.launch("qw_route", t, 32, args![
                b.router.ptr, router.n as i32, b.ids.ptr, b.shares.ptr, n_expert, used as i32,
            ])?;
        }
        let offload = self.offload.filter(|o| o.holds(l));
        if let Some(offload) = offload.filter(|o| o.on_cpu(l, t)) {
            offload.compute(gpu, l, t, q, b.ids.ptr, b.experts.ptr)?;
            return self.shared_expert(w);
        }
        // the experts for a pass over a few tokens are in place already
        let offload = offload.filter(|_| t > CPU_TOKENS);
        if let Some(offload) = offload {
            offload.fetch(gpu, l)?;
        }
        let groups = if self.single() {
            None
        } else {
            // about as many as an average expert has, so that most take one tile without tiles of mostly padding
            let width = match t * used / c.n_expert {
                0..=6 => 8,
                7..=12 => 16,
                13..=28 => 32,
                _ => 64,
            };
            Some(b.groups.group(gpu, b.ids.ptr, t, used, c.n_expert, width)?)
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
            experts(routed, shared, false, Rows { ptr: at(&b.gate_up, i * ff), stride: 2 * ff })?;
        }
        let rows = t * (used + 1);
        gpu.launch("qw_swiglu", (rows * ff).div_ceil(256), 256, args![
            b.gate_up.ptr, q.values, q.scales, rows as i32, ff as i32,
        ])?;
        experts(&w.down, &w.shared_down, true, Rows { ptr: b.experts.ptr, stride: d })?;
        offload.map_or(Ok(()), |o| o.fetch_next(gpu, l))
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
        self.conv(m.conv_in, c.hc_dim(), state, &w.conv, m.conv_out, c.hc_dim(), e.conv_kernel, e.ngram, slots)?;
        gpu.launch("qw_add2", n.div_ceil(256), 256, args![b.h.ptr, m.gated, m.conv_out, n as i32])
    }
}
