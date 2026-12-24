//! The gated DeltaNet of the hybrid models, a linear attention with a recurrent state (`delta.cu`, `delta_step.cu`),
//! and the `Step` that a family launches it and attention through, with weights, state and scratch of its own.

use anyhow::Result;
use beetle_core::codecs::Q8_0R;

use crate::ops::{self, Matrix, Q8, Rows, Weights};
use crate::{DevBuf, Gpu, PerStream, args};

/// Values per head of a DeltaNet: keys and values both.
pub const DELTA_HEAD: usize = 128;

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
    /// Heads of queries, and then as many of keys, that the output starts with and that are normalized, and the
    /// epsilon.
    pub normed: Option<(usize, f32)>,
}

impl Step<'_> {
    /// The stream of all tokens; with a row table, the one the kernels count from.
    pub fn stream(&self) -> usize {
        match self.tokens {
            Tokens::Next { stream } => stream,
            Tokens::OfStreams(_) => 0,
        }
    }

    /// y = W x of every token for a quantized W, from the activations in `q8`.
    pub fn product(&self, w: &Matrix, y: u64) -> Result<()> {
        let y = Rows { ptr: y, stride: w.n };
        self.product_of(w, y)?;
        self.change(&[(w, y)])
    }

    /// `product` without what adapters add.
    fn product_of(&self, w: &Weights, y: Rows) -> Result<()> {
        if self.single {
            return ops::matvec(self.gpu, w, 0, self.q8, y.ptr, false);
        }
        ops::matmul(self.gpu, w, self.q8, y, self.t, Some(self.parts))
    }

    /// `product` for matrices that read the same `x`, whose quantized form is in `q8`. Some can be float.
    pub fn products(&self, x: u64, all: &[(&Matrix, u64)]) -> Result<()> {
        let rows: Vec<_> = all.iter().map(|&(w, ptr)| (w, Rows { ptr, stride: w.n })).collect();
        self.products_to(x, &rows)
    }

    /// The same with rows that are further apart than they are long, so that those of several matrices can alternate.
    pub fn products_to(&self, x: u64, all: &[(&Matrix, Rows)]) -> Result<()> {
        if self.single {
            let products: Vec<(Weights, u64)> = all.iter().map(|&(w, y)| (**w, y.ptr)).collect();
            ops::matvecs(self.gpu, &products, x, self.q8)?;
            return self.change(all);
        }
        let products: Vec<(Weights, Rows)> = all.iter().map(|&(w, y)| (**w, y)).collect();
        ops::products(self.gpu, &products, x, self.q8, self.t, Some(self.parts))?;
        self.change(all)
    }

    /// The conv of the first values of the rows of `x`, and its state after them. `slots`: where the states after the
    /// first tokens go, and how many.
    pub fn conv(&self, x: Rows, state: &PerStream, conv: Conv, y: u64, slots: Option<(u64, i32)>) -> Result<()> {
        let (heads, eps) = conv.normed.unwrap_or_default();
        let (c, k, dil) = (conv.channels as i32, conv.kernel as i32, conv.dilation as i32);
        let (w, blocks, stride) = (conv.w.ptr, conv.channels.div_ceil(256), x.stride as i32);
        let norm = || match heads {
            0 => Ok(()),
            _ => self.gpu.launch("qw_l2norm_qk", (2 * heads, self.t), 128, args![y, c, heads as i32, eps]),
        };
        if let Tokens::OfStreams(rows) = self.tokens {
            self.gpu.launch("qw_conv_rows", (blocks, self.t), 256, args![
                x.ptr, stride, state.all(), state.stride() as i32, w, y, c, c, k, dil, rows,
            ])?;
            return norm();
        }
        let state = state.of(self.stream());
        if self.t <= ops::SHORT && conv.channels % 256 == 0 && heads % 2 == 0 {
            let (slots, n) = slots.unwrap_or_default();
            return self.gpu.launch("qw_conv_tokens", blocks, 256, args![
                x.ptr, stride, state, w, y, c, c, k, dil, self.t as i32, slots, n, heads as i32, eps,
            ]);
        }
        self.gpu.launch("qw_conv", (blocks, self.t), 256, args![x.ptr, stride, state, w, y, c, c, k, dil])?;
        if let Some((slots, n)) = slots {
            self.gpu.launch("qw_conv_slots", blocks, 256, args![x.ptr, stride, state, slots, c, k, dil, n])?;
        }
        self.gpu.launch("qw_conv_state", blocks, 256, args![x.ptr, stride, state, c, k, dil, self.t as i32])?;
        norm()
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
        let changed = [&w.qkv, &w.beta_alpha].iter().any(|w| !w.changes.is_empty());
        if self.single && FUSED.contains(&w.qkv.fmt) && !changed {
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
            let normed = Some((shape.k_heads, eps));
            let conv = Conv { w: &w.conv, channels, kernel: shape.conv, dilation: 1, normed };
            let rows = Rows { ptr: m.qkvz, stride: w.qkv.n };
            self.conv(rows, state.conv, conv, m.conv, state.slots.map(|((_, conv), n)| (conv, n)))?;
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
}
