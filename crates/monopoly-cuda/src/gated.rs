//! The token mixers of the hybrid models: the gated DeltaNet, a linear attention with a recurrent state, and the gated
//! attention, which multiplies its output by a gate (`delta.cu`, `delta_step.cu`, `attention.cu`,
//! `attention_prefix.cu`). A family launches them through a `Step`, with weights, state and scratch of its own.

use anyhow::{Result, ensure};
use monopoly_core::codecs::{self, Q8_0R};

use crate::kv::KvFormats;
use crate::ops::{self, Matrix, Q8, Rows, Weights};
use crate::{DevBuf, Gpu, PerStream, args};

/// Values per head of a DeltaNet: keys and values both.
pub const DELTA_HEAD: usize = 128;
/// Values per head of the attention.
pub const ATTENTION_HEAD: usize = 256;

/// Formats that have the fused projection and conv of the DeltaNet.
const FUSED: [u32; 6] = [8, 12, 13, 14, 23, Q8_0R];

/// One launch of a pass: some tokens, and what every product needs.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    pub gpu: &'a Gpu,
    /// The quantized input of the products, written before them.
    pub q8: Q8,
    /// Partial sums of products that are split along K.
    pub parts: &'a DevBuf,
    /// Tokens.
    pub t: usize,
    /// Decoding, with the fused kernels.
    pub single: bool,
    pub tokens: Tokens,
}

#[derive(Clone, Copy)]
pub enum Tokens {
    /// The next ones of one stream.
    Next { stream: usize },
    /// The next one of several streams each. On the device, for each: its stream and its position (i32).
    OfStreams(u64),
}

pub struct DeltaNet {
    /// Queries, keys and values, followed by the output gate unless that is on its own.
    pub qkv: Matrix,
    pub z: Option<Matrix>,
    pub beta_alpha: Matrix,
    pub conv: DevBuf,
    pub dt_bias: DevBuf,
    pub a: DevBuf,
    pub norm: DevBuf,
    pub out: Matrix,
}

/// Sizes of a DeltaNet.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub k_heads: usize,
    pub v_heads: usize,
    /// Tokens the conv spans.
    pub conv: usize,
    pub eps: f32,
    pub gate: Gate,
}

/// The function on the DeltaNet's output gate.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Gate {
    Sigmoid = 0,
    Silu = 1,
}

impl DeltaShape {
    /// Values of the output.
    pub fn values(&self) -> usize {
        self.v_heads * DELTA_HEAD
    }

    /// Values that go through the conv: queries, keys and values.
    pub fn channels(&self) -> usize {
        2 * self.k_heads * DELTA_HEAD + self.values()
    }

    /// Bytes a stream's conv remembers, and its heads.
    pub fn state_bytes(&self) -> (usize, usize) {
        ((self.conv - 1) * self.channels() * 4, self.v_heads * DELTA_HEAD * DELTA_HEAD * 4)
    }

    /// Values per token of each part of `DeltaScratch`.
    pub fn scratch(&self) -> [usize; 4] {
        [self.channels() + self.values(), 2 * self.v_heads, self.channels(), self.values()]
    }
}

/// Buffers between the kernels; row t belongs to token t.
pub struct DeltaScratch {
    pub qkvz: u64,
    pub beta_alpha: u64,
    pub conv: u64,
    pub out: u64,
}

/// What the streams remember of a DeltaNet, and where to keep it after each token but the last, if wanted: the heads',
/// the conv's, and for how many tokens.
#[derive(Clone, Copy)]
pub struct DeltaState<'a> {
    pub conv: &'a PerStream,
    pub heads: &'a PerStream,
    pub slots: Option<((u64, u64), i32)>,
}

/// A causal conv of its own per channel.
#[derive(Clone, Copy)]
pub struct Conv<'a> {
    pub w: &'a DevBuf,
    pub channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

/// Weights that every gated attention has.
pub struct Attention {
    /// Queries and the output gate, head by head.
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub out: Matrix,
}

#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub queries: usize,
    /// Heads of keys and values.
    pub kv: usize,
    pub n_rot: usize,
    pub eps: f32,
}

impl Heads {
    /// Query heads per KV head.
    fn group(&self) -> usize {
        self.queries / self.kv
    }

    /// Whether the kernels are there for it.
    pub fn check(&self) -> Result<()> {
        let supported = self.queries % self.kv == 0 && [1, 2, 4, 6, 8].contains(&self.group());
        ensure!(supported, "{} query heads over {} KV heads are not supported", self.queries, self.kv);
        Ok(())
    }

    /// Chunks the cells are split into per KV head, in a scratch for `cap` tokens: for one, two blocks per SM.
    pub fn chunks(&self, gpu: &Gpu, cap: usize) -> usize {
        if cap == 1 { (2 * gpu.info.sm_count / self.kv).clamp(1, 64) } else { 8 }
    }

    /// Values per token of each part of `AttentionScratch`.
    pub fn scratch(&self, chunks: usize) -> [usize; 7] {
        let (q, kv) = (self.queries * ATTENTION_HEAD, self.kv * ATTENTION_HEAD);
        [2 * q, kv, kv, q, q, q * chunks, 2 * self.queries * chunks]
    }
}

pub struct AttentionScratch {
    /// Queries with the output gate.
    pub q_gate: u64,
    pub k: u64,
    pub v: u64,
    pub q: u64,
    pub out: u64,
    /// Per chunk of cells: the partial output, and its largest score with its sum of weights.
    pub partial: u64,
    pub partial_sums: u64,
    pub chunks: usize,
}

/// The keys and values an attention layer remembers.
#[derive(Clone, Copy)]
pub struct Cache<'a> {
    pub k: &'a PerStream,
    pub v: &'a PerStream,
    pub formats: KvFormats,
    /// Cells of a stream.
    pub positions: usize,
    /// The last positions it holds, or 0 for all.
    pub window: i32,
}

/// Where the tokens are: the first one's position on the device (not read with `Tokens::OfStreams`), and each
/// stream's rope table (`rope_table`).
#[derive(Clone, Copy)]
pub struct Places<'a> {
    pub position: u64,
    pub rope: &'a PerStream,
}

/// The cells each token attends to.
#[derive(Clone, Copy)]
pub enum Cells {
    /// `count[t]` cells listed at `list[t * stride]` (i32).
    Listed { list: u64, count: u64, stride: usize },
    /// Everything up to the token itself: `spans[t]` is the number of cells and the first one (`Step::spans`).
    All { spans: u64 },
}

impl Step<'_> {
    /// The stream of all tokens; with a row table, the one the kernels count from.
    fn stream(&self) -> usize {
        match self.tokens {
            Tokens::Next { stream } => stream,
            Tokens::OfStreams(_) => 0,
        }
    }

    /// y = W x of every token for a quantized W, from the activations in `q8`.
    pub fn product(&self, w: &Matrix, y: u64) -> Result<()> {
        if self.single {
            return ops::matvec(self.gpu, w, 0, self.q8, y, false);
        }
        ops::matmul(self.gpu, w, self.q8, Rows { ptr: y, stride: w.n }, self.t, Some(self.parts))
    }

    /// `product` for matrices that read the same `x`, whose quantized form is in `q8`. Some can be float.
    pub fn products(&self, x: u64, products: &[(&Matrix, u64)]) -> Result<()> {
        if self.single {
            let products: Vec<(Weights, u64)> = products.iter().map(|&(w, y)| (**w, y)).collect();
            return ops::matvecs(self.gpu, &products, x, self.q8);
        }
        products.iter().try_for_each(|&(w, y)| {
            if !codecs::is_float(w.fmt) {
                return self.product(w, y);
            }
            let (x, y) = (Rows { ptr: x, stride: w.k }, Rows { ptr: y, stride: w.n });
            ops::matmul_float(self.gpu, w, x, y, self.t, Some(self.parts))
        })
    }

    /// The conv of the first values of the rows of `x`, and its state after them. `slots`: where the states after the
    /// first tokens go, and how many.
    pub fn conv(&self, x: Rows, state: &PerStream, conv: Conv, y: u64, slots: Option<(u64, i32)>) -> Result<()> {
        let (c, k, dil) = (conv.channels as i32, conv.kernel as i32, conv.dilation as i32);
        let (w, blocks, stride) = (conv.w.ptr, conv.channels.div_ceil(256), x.stride as i32);
        if let Tokens::OfStreams(rows) = self.tokens {
            return self.gpu.launch("qw_conv_rows", (blocks, self.t), 256, args![
                x.ptr, stride, state.all(), state.stride() as i32, w, y, c, c, k, dil, rows,
            ]);
        }
        let state = state.of(self.stream());
        self.gpu.launch("qw_conv", (blocks, self.t), 256, args![x.ptr, stride, state, w, y, c, c, k, dil])?;
        if let Some((slots, n)) = slots {
            self.gpu.launch("qw_conv_slots", blocks, 256, args![x.ptr, stride, state, slots, c, k, dil, n])?;
        }
        self.gpu.launch("qw_conv_state", blocks, 256, args![x.ptr, stride, state, c, k, dil, self.t as i32])
    }

    /// A DeltaNet over the rows at `x`, whose quantized form is in `q8`; its output at `y`.
    pub fn delta_net(
        &self,
        w: &DeltaNet,
        shape: DeltaShape,
        state: DeltaState,
        m: &DeltaScratch,
        x: u64,
        y: u64,
    ) -> Result<()> {
        let (gpu, q) = (self.gpu, self.q8);
        let (channels, eps) = (shape.channels(), shape.eps);
        let (k_heads, v_heads) = (shape.k_heads as i32, shape.v_heads as i32);
        // a gate of its own goes after the other rows
        let gate_at = if w.z.is_some() { self.t * channels } else { channels };
        let gate = Rows {
            ptr: m.qkvz + (gate_at * 4) as u64,
            stride: w.z.as_ref().map_or(w.qkv.n, |z| z.n),
        };
        let mut products: Vec<(&Matrix, u64)> = w.z.iter().map(|z| (z, gate.ptr)).collect();
        if self.single && FUSED.contains(&w.qkv.fmt) {
            let (n, k) = (w.qkv.n, w.qkv.k);
            let threads = ops::threads_per_row(gpu, n, k, 1).clamp(16, 64);
            // beta and alpha are computed in the same launch when their format allows it
            let together = w.beta_alpha.fmt == Q8_0R;
            let n_ba = if together { w.beta_alpha.n } else { 0 };
            let blocks = (n * threads).div_ceil(256) + (n_ba * threads).div_ceil(256);
            gpu.launch(&format!("qw_mv_conv_{}", w.qkv.fmt), blocks, 256, args![
                w.qkv.ptr, q.values, q.scales, m.qkvz, n as i32, k as i32, channels as i32,
                state.conv.of(self.stream()), w.conv.ptr, m.conv, shape.conv as i32, threads as i32, w.beta_alpha.ptr,
                m.beta_alpha, n_ba as i32,
            ])?;
            if !together {
                products.push((&w.beta_alpha, m.beta_alpha));
            }
            if !products.is_empty() {
                self.products(x, &products)?;
            }
            gpu.launch("qw_deltanet", (shape.v_heads, 4), 128, args![
                m.conv, m.beta_alpha, w.dt_bias.ptr, w.a.ptr, state.heads.of(self.stream()), m.out, k_heads, v_heads,
                eps,
            ])?;
        } else {
            products.extend([(&w.qkv, m.qkvz), (&w.beta_alpha, m.beta_alpha)]);
            self.products(x, &products)?;
            let conv = Conv { w: &w.conv, channels, kernel: shape.conv, dilation: 1 };
            let rows = Rows { ptr: m.qkvz, stride: w.qkv.n };
            self.conv(rows, state.conv, conv, m.conv, state.slots.map(|((_, conv), n)| (conv, n)))?;
            gpu.launch("qw_l2norm_qk", (2 * shape.k_heads, self.t), 128, args![m.conv, channels as i32, k_heads, eps])?;
            if let Tokens::OfStreams(rows) = self.tokens {
                gpu.launch("qw_deltanet_rows", (shape.v_heads, 4, self.t), 128, args![
                    m.conv, channels as i32, m.beta_alpha, w.beta_alpha.n as i32, w.dt_bias.ptr, w.a.ptr,
                    state.heads.all(), state.heads.stride() as i64, m.out, k_heads, v_heads, rows,
                ])?;
            } else {
                let (slots, n) = state.slots.map_or((0, 0), |((heads, _), n)| (heads, n));
                gpu.launch("qw_deltanet_seq", (shape.v_heads, 4), 128, args![
                    m.conv, channels as i32, m.beta_alpha, w.beta_alpha.n as i32, w.dt_bias.ptr, w.a.ptr,
                    state.heads.of(self.stream()), m.out, k_heads, v_heads, self.t as i32, slots, n,
                ])?;
            }
        }
        // the output's norm and gate, quantized for the output projection
        gpu.launch("qw_delta_out", (shape.v_heads, self.t), 128, args![
            m.out, gate.ptr, gate.stride as i32, w.norm.ptr, q.values, q.scales, eps, shape.gate as i32,
        ])?;
        self.product(&w.out, y)
    }

    /// Rotate the queries, and add the keys and values to the cache. The products are in `m` already.
    pub fn remember(&self, w: &Attention, h: Heads, cache: Cache, at: Places, m: &AttentionScratch) -> Result<()> {
        let (hd, grid) = (ATTENTION_HEAD, (h.queries + h.kv, self.t));
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let (heads, kv, n_rot) = (h.queries as i32, h.kv as i32, h.n_rot as i32);
        if let Tokens::OfStreams(rows) = self.tokens {
            return self.gpu.launch_shared("qw_attn_prep_rows", grid, hd, hd * 4, args![
                m.q_gate, m.k, m.v, w.q_norm.ptr, w.k_norm.ptr, m.q, cache.k.all(), cache.v.all(), kf, vf, rows,
                cache.positions as i32, heads, kv, hd as i32, n_rot, at.rope.all(), at.rope.stride() as i32, h.eps,
            ]);
        }
        let s = self.stream();
        self.gpu.launch_shared("qw_attn_prep", grid, hd, hd * 4, args![
            m.q_gate, m.k, m.v, w.q_norm.ptr, w.k_norm.ptr, m.q, cache.k.of(s), cache.v.of(s), kf, vf, at.position,
            heads, kv, hd as i32, n_rot, at.rope.of(s), h.eps, cache.window,
        ])
    }

    /// Whether the tensor cores can do a chunk whose tokens all attend to everything before them (`attend_prefix`).
    pub fn has_prefix(&self) -> bool {
        !self.single && matches!(self.tokens, Tokens::Next { .. }) && self.gpu.info.compute_capability.0 >= 8
    }

    /// Attention of the next tokens of a stream over everything before each, up to cell `end`; the output at `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_prefix(
        &self,
        w: &Attention,
        h: Heads,
        cache: Cache,
        position: u64,
        end: usize,
        m: &AttentionScratch,
        y: u64,
    ) -> Result<()> {
        let (gpu, t, hd, group) = (self.gpu, self.t, ATTENTION_HEAD, h.group());
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let width = end.div_ceil(m.chunks).next_multiple_of(16).max(128);
        let grid = (t.div_ceil(64 / group), h.kv, end.div_ceil(width));
        gpu.launch(&format!("qw_attn_prefix_{group}"), grid, 128, args![
            m.q, cache.k.of(self.stream()), cache.v.of(self.stream()), kf, vf, position, m.partial, m.partial_sums,
            t as i32, h.kv as i32, m.chunks as i32, width as i32, 1.0 / (hd as f32).sqrt(),
        ])?;
        gpu.launch("qw_attn_prefix_combine", (h.queries, t), hd, args![
            m.partial, m.partial_sums, m.q_gate, m.out, position, h.queries as i32, m.chunks as i32, width as i32,
            hd as i32,
        ])?;
        self.attention_out(w, h, m, y)
    }

    /// Write what `Cells::All` needs for the tokens of a pass: once, whatever the number of layers.
    pub fn spans(&self, position: u64, positions: usize, spans: u64) -> Result<()> {
        let rows = match self.tokens {
            Tokens::Next { .. } => 0u64,
            Tokens::OfStreams(rows) => rows,
        };
        self.gpu.launch("qw_attn_spans", self.t.div_ceil(256), 256, args![
            position, rows, positions as i32, self.t as i32, spans,
        ])
    }

    /// Attention over each token's cells; the output at `y`.
    pub fn attend(
        &self,
        w: &Attention,
        h: Heads,
        cache: Cache,
        cells: Cells,
        m: &AttentionScratch,
        y: u64,
    ) -> Result<()> {
        // with a row table the cells are numbered over all streams
        let (k, v) = (cache.k.of(self.stream()), cache.v.of(self.stream()));
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let (hd, chunks, heads, kv) = (ATTENTION_HEAD, m.chunks, h.queries as i32, h.kv as i32);
        let (list, count, stride) = match cells {
            Cells::Listed { list, count, stride } => (list, count, stride as i32),
            Cells::All { spans } => (0, spans, 0),
        };
        self.gpu.launch(&format!("qw_attn_split_{}", h.group()), (h.kv, chunks, self.t), 256, args![
            m.q, k, v, kf, vf, list, count, m.partial, m.partial_sums, kv, 1.0 / (hd as f32).sqrt(), stride,
        ])?;
        self.gpu.launch("qw_attn_combine", (h.queries, self.t), hd, args![
            m.partial, m.partial_sums, m.q_gate, m.out, heads, kv, chunks as i32, hd as i32, list, count,
        ])?;
        self.attention_out(w, h, m, y)
    }

    fn attention_out(&self, w: &Attention, h: Heads, m: &AttentionScratch, y: u64) -> Result<()> {
        if !codecs::is_float(w.out.fmt) {
            self.q8.quantize(self.gpu, m.out, self.t * h.queries * ATTENTION_HEAD)?;
        }
        self.products(m.out, &[(&w.out, y)])
    }
}

/// What the kernels' `mrope_pos` reads: the frequency of each rotated pair as ggml computes it, then as integers the
/// position (0 time, 1 height, 2 width) each pair turns with, then a header that says there are no images.
pub fn rope_table(base: f32, n_rot: usize, sections: [u32; 4]) -> Result<Vec<f32>> {
    let scale = base.powf(-2.0 / n_rot as f32);
    let pairs = n_rot / 2;
    // not powi, which rounds differently
    let mut table: Vec<f32> = (0..pairs).map(|p| scale.powf(p as f32)).collect();
    let plain = sections.iter().all(|&s| s == 0);
    for p in 0..pairs {
        let section = p % 3;
        // a pair outside the three sections would turn text differently from plain rope
        ensure!(plain || p < 3 * sections[section] as usize, "rope sections {sections:?} do not cover pair {p}");
        table.push(f32::from_bits(if plain { 0 } else { section as u32 }));
    }
    table.extend([0.0; 4]);
    Ok(table)
}
