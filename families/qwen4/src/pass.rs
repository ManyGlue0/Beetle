//! The forward pass: over one token to decode, or over a chunk of a prompt. The arithmetic is the same. With one token
//! some neighbouring kernels are fused, and with many every product is a matmul that reads each weight once per tile of
//! tokens.
//!
//! A block's output is not added to the streams by itself: it stays pending until the next mix, whose first kernel
//! reads and writes the streams anyway.

use anyhow::Result;
use monopoly_core::codecs::{self, Q8_0R};
use monopoly_cuda::ops::{self, Matrix, Q8, Routed, Rows, SharedExpert, Weights as Rowset};
use monopoly_cuda::{DevBuf, Gpu, args};

use crate::config::Config;
use crate::state::{LayerState, SCORE_ROWS, Scratch, State, max_cells};
use crate::weights::{Attention, DeltaNet, EngramWeights, Mix, Mixer, Moe, Weights};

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
    pub b: &'a Scratch,
    /// Tokens.
    pub t: usize,
    /// The first token's position, unless the pass is recorded to be replayed at any position.
    pub first: Option<usize>,
}

/// Address of value `i` of a buffer of 4-byte values.
fn at(buf: &DevBuf, i: usize) -> u64 {
    buf.at(i * 4)
}

impl Pass<'_> {
    /// Decoding, with the fused kernels.
    fn single(&self) -> bool {
        self.b.cap == 1
    }

    /// The layer where the engram enters. The pass is cut there, so that the CPU can gather its rows while the GPU runs
    /// the layers before.
    fn cut(&self) -> usize {
        self.cfg.engram.as_ref().map_or(self.cfg.n_layer, |e| e.layer)
    }

    /// The embeddings of `b.tokens` and the layers before the engram's.
    pub fn head(&self) -> Result<Pending> {
        let (b, c) = (self.b, self.cfg);
        ops::gather_rows(self.gpu, &self.weights.embeddings, b.tokens.ptr, self.t, b.x.ptr)?;
        let n = self.t * c.hc_dim();
        self.gpu.launch("qw_hc_init", n.div_ceil(256), 256, args![
            b.x.ptr, b.h.ptr, c.n_embd as i32, c.hc as i32, n as i32,
        ])?;
        (0..self.cut()).try_fold(Pending::None, |pending, l| self.layer(l, pending))
    }

    /// The other layers, with the engram rows in `b.engram`.
    pub fn tail(&self, pending: Pending) -> Result<Pending> {
        (self.cut()..self.cfg.n_layer).try_fold(pending, |pending, l| self.layer(l, pending))
    }

    /// The logits of the last token.
    pub fn last_logits(&self, pending: Pending, logits: u64) -> Result<()> {
        self.mix(&self.weights.mix_out, self.t - 1, 1, pending, true)?;
        ops::matvec(self.gpu, &self.weights.output, self.b.x.ptr, self.b.q8.q8(), logits, false)
    }

    /// The logits of every token.
    pub fn all_logits(&self, pending: Pending, logits: u64) -> Result<()> {
        self.mix(&self.weights.mix_out, 0, self.t, pending, true)?;
        self.product(&self.weights.output, logits)
    }

    fn layer(&self, l: usize, mut pending: Pending) -> Result<Pending> {
        let layer = &self.weights.layers[l];
        if let Some(w) = &layer.engram {
            self.combine(pending)?;
            pending = Pending::None;
            self.engram(w)?;
        }
        self.mix(&layer.mix_mixer, 0, self.t, pending, true)?;
        match (&layer.mixer, &self.state.layers[l]) {
            (Mixer::DeltaNet(w), LayerState::DeltaNet { conv, s }) => self.delta_net(w, conv, s)?,
            (Mixer::Attention(w), LayerState::Attention { k, v, idx_ring, idx_pool }) => {
                self.attention(w, k, v, idx_ring, idx_pool)?
            }
            _ => unreachable!("layer {l} has the state of another kind of layer"),
        }
        // the router quantizes for itself when decoding
        self.mix(&layer.mix_moe, 0, self.t, Pending::Output, !self.single())?;
        self.moe(&layer.moe)?;
        Ok(Pending::Experts)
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

    /// The causal conv of the first `channels` values of the rows of `x`, and its state after them.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        x: u64,
        stride: usize,
        state: &DevBuf,
        w: &DevBuf,
        y: u64,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<()> {
        let (c, k, dil) = (channels as i32, kernel as i32, dilation as i32);
        let blocks = channels.div_ceil(256);
        let args = args![x, stride as i32, state.ptr, w.ptr, y, c, c, k, dil];
        self.gpu.launch("qw_conv", (blocks, self.t), 256, args)?;
        self.gpu.launch("qw_conv_state", blocks, 256, args![x, stride as i32, state.ptr, c, k, dil, self.t as i32])
    }

    fn delta_net(&self, w: &DeltaNet, conv: &DevBuf, s: &DevBuf) -> Result<()> {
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
                w.qkvz.ptr, q.values, q.scales, m.qkvz, n as i32, k as i32, channels as i32, conv.ptr, w.conv.ptr,
                m.conv, c.ssm_conv as i32, threads as i32, w.beta_alpha.ptr, m.beta_alpha, n_ba as i32,
            ])?;
            if !together {
                ops::matvec(gpu, &w.beta_alpha, b.x.ptr, q, m.beta_alpha, false)?;
            }
            gpu.launch("qw_deltanet", (v_heads, 4), 128, args![
                m.conv, m.beta_alpha, w.dt_bias.ptr, w.a.ptr, s.ptr, m.out, k_heads, v_heads as i32, c.rms_eps,
            ])?;
        } else {
            self.products(b.x.ptr, &[(&w.qkvz, m.qkvz), (&w.beta_alpha, m.beta_alpha)])?;
            self.conv(m.qkvz, w.qkvz.n, conv, &w.conv, m.conv, channels, c.ssm_conv, 1)?;
            gpu.launch("qw_l2norm_qk", (2 * c.ssm_k_heads, self.t), 128, args![
                m.conv, channels as i32, k_heads, c.rms_eps,
            ])?;
            gpu.launch("qw_deltanet_seq", (v_heads, 4), 128, args![
                m.conv, channels as i32, m.beta_alpha, w.beta_alpha.n as i32, w.dt_bias.ptr, w.a.ptr, s.ptr, m.out,
                k_heads, v_heads as i32, self.t as i32, 0u64, 0i32,
            ])?;
        }
        // the output's norm and gate, quantized for the output projection
        gpu.launch("qw_delta_out", (v_heads, self.t), 128, args![
            m.out, m.qkvz + (channels * 4) as u64, w.qkvz.n as i32, w.norm.ptr, q.values, q.scales, c.rms_eps,
        ])?;
        self.product(&w.out, b.y.ptr)
    }

    fn attention(&self, w: &Attention, k: &DevBuf, v: &DevBuf, ring: &DevBuf, pool: &DevBuf) -> Result<()> {
        let (b, c, gpu, t) = (self.b, self.cfg, self.gpu, self.t);
        let (m, hd, idx, block) = (&b.attention, c.head_dim, c.idx_head_dim, c.idx_block);
        let (position, rope) = (b.position.ptr, self.state.rope.ptr);
        let (n_head, n_kv, n_rot, eps) = (c.n_head, c.n_head_kv, c.n_rot as i32, c.rms_eps);
        // the kernels can keep a cache of only the last positions, which is for the drafting head
        let window = 0i32;

        // Up to the indexer's budget a token attends to everything before it. The tensor cores then do the whole chunk
        // without a selection.
        let group = n_head / n_kv;
        let everything = self.first.map(|first| first + t).filter(|end| {
            !self.single() && end / block <= c.idx_top_k / block && gpu.info.compute_capability.0 >= 8
        });

        let mut products = vec![(&w.q, m.q_gate), (&w.k, m.k), (&w.v, m.v), (&w.idx_k, m.idx_k)];
        if everything.is_none() {
            products.push((&w.idx_q, m.idx_q));
        }
        self.products(b.x.ptr, &products)?;

        // pool the indexer keys of the blocks that are complete now, and keep those of the unfinished one
        if self.single() {
            gpu.launch_shared("qw_idx_step", 1, idx, idx * 4, args![
                m.idx_k, ring.ptr, w.idx_k_norm.ptr, pool.ptr, position, block as i32, idx as i32, n_rot, rope, eps,
                window,
            ])?;
        } else {
            gpu.launch_shared("qw_idx_pool", t / block + 1, idx, idx * 4, args![
                m.idx_k, ring.ptr, w.idx_k_norm.ptr, pool.ptr, position, t as i32, block as i32, idx as i32, n_rot,
                rope, eps, window,
            ])?;
            gpu.launch("qw_idx_store", t, idx, args![m.idx_k, ring.ptr, position, t as i32, block as i32, idx as i32])?;
        }
        if everything.is_none() {
            self.select(w, pool, window)?;
        }

        let (kf, vf) = (self.state.kv.keys as i32, self.state.kv.values as i32);
        gpu.launch_shared("qw_attn_prep", (n_head + n_kv, t), hd, hd * 4, args![
            m.q_gate, m.k, m.v, w.q_norm.ptr, w.k_norm.ptr, m.q, k.ptr, v.ptr, kf, vf, position, n_head as i32,
            n_kv as i32, hd as i32, n_rot, rope, eps, window,
        ])?;
        let scale = 1.0 / (hd as f32).sqrt();
        let chunks = b.cell_chunks;
        if let Some(cells) = everything {
            let width = cells.div_ceil(chunks).next_multiple_of(16).max(128);
            let grid = (t.div_ceil(64 / group), n_kv, cells.div_ceil(width));
            gpu.launch(&format!("qw_attn_prefix_{group}"), grid, 128, args![
                m.q, k.ptr, v.ptr, kf, vf, position, m.partial, m.partial_sums, t as i32, n_kv as i32, chunks as i32,
                width as i32, scale,
            ])?;
            gpu.launch("qw_attn_prefix_combine", (n_head, t), hd, args![
                m.partial, m.partial_sums, m.q_gate, m.out, position, n_head as i32, chunks as i32, width as i32,
                hd as i32,
            ])?;
        } else {
            let stride = max_cells(c) as i32;
            gpu.launch(&format!("qw_attn_split_{group}"), (n_kv, chunks, t), 256, args![
                m.q, k.ptr, v.ptr, kf, vf, m.cells, m.n_cells, m.partial, m.partial_sums, 0i32, n_kv as i32, scale,
                stride,
            ])?;
            gpu.launch("qw_attn_combine", (n_head, t), hd, args![
                m.partial, m.partial_sums, m.q_gate, m.out, n_head as i32, n_kv as i32, chunks as i32, hd as i32,
                m.cells, m.n_cells, 0i32, stride,
            ])?;
        }
        if !codecs::is_float(w.out.fmt) {
            b.q8.q8().quantize(gpu, m.out, t * w.out.k)?;
        }
        self.products(m.out, &[(&w.out, b.y.ptr)])
    }

    /// The cells each token attends to: score the blocks before it and take the best.
    fn select(&self, w: &Attention, pool: &DevBuf, window: i32) -> Result<()> {
        let (b, c, gpu) = (self.b, self.cfg, self.gpu);
        let (m, position) = (&b.attention, b.position.ptr);
        let (idx, heads, block) = (c.idx_head_dim, c.idx_n_head, c.idx_block);
        gpu.launch_shared("qw_norm_rope", (heads, self.t), idx, idx * 4, args![
            m.idx_q, w.idx_q_norm.ptr, m.idx_q, idx as i32, position, c.n_rot as i32, self.state.rope.ptr, c.rms_eps,
        ])?;
        let blocks = self.state.positions.div_ceil(block);
        for row in (0..self.t).step_by(SCORE_ROWS) {
            let n = SCORE_ROWS.min(self.t - row);
            gpu.launch("qw_idx_score", ((self.state.positions / block).div_ceil(8), n), 256, args![
                m.idx_q + (row * heads * idx * 4) as u64, pool.ptr, b.scores.ptr, position, block as i32, heads as i32,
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

    fn moe(&self, w: &Moe) -> Result<()> {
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
        experts(&w.down, &w.shared_down, true, Rows { ptr: b.experts.ptr, stride: d })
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
        self.conv(m.conv_in, c.hc_dim(), state, &w.conv, m.conv_out, c.hc_dim(), e.conv_kernel, e.ngram)?;
        gpu.launch("qw_add2", n.div_ceil(256), 256, args![b.h.ptr, m.gated, m.conv_out, n as i32])
    }
}
