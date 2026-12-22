//! The forward pass: over one token to decode, over a chunk of a prompt, or over a token of several streams each. The
//! arithmetic is the same. With one token some neighbouring kernels are fused, and with many every product is a matmul
//! that reads each weight once per tile of tokens.
//!
//! A block's output is not added to the sums by itself: it stays pending in `y` until the next norm, whose kernel reads
//! and writes the sums anyway.

use anyhow::Result;
use monopoly_cuda::gated::{self, Attention, Cache, Cells, DeltaState, Places, Step};
use monopoly_cuda::ops;
use monopoly_cuda::{DevBuf, Gpu, args};

use crate::config::Config;
use crate::state::{LayerState, Scratch, State};
use crate::weights::{FeedForward, Layer, Mixer, Weights};

#[derive(Clone, Copy)]
pub struct Pass<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    pub weights: &'a Weights,
    pub state: &'a State,
    pub b: &'a Scratch,
    /// Tokens.
    pub t: usize,
    pub rows: Tokens<'a>,
}

/// Which tokens a pass is over.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    /// The next ones of a stream. `first`: the first one's position, unless the pass is recorded to be replayed at any
    /// position.
    Next { stream: usize, first: Option<usize> },
    /// The next one of several streams each. On the device, for each: its stream and its position (i32).
    OfStreams(&'a DevBuf),
}

/// Address of value `i` of a buffer of 4-byte values.
fn at(buf: &DevBuf, i: usize) -> u64 {
    buf.at(i * 4)
}

impl Pass<'_> {
    /// The launches this family shares with others.
    fn step(&self) -> Step<'_> {
        let tokens = match self.rows {
            Tokens::Next { stream, .. } => gated::Tokens::Next { stream },
            Tokens::OfStreams(table) => gated::Tokens::OfStreams(table.ptr),
        };
        Step { gpu: self.gpu, q8: self.b.q8.q8(), parts: &self.b.parts, t: self.t, single: self.b.cap == 1, tokens }
    }

    /// The cell after the last token's, if the tensor cores can do the attention of this pass.
    fn prefix(&self) -> Option<usize> {
        match self.rows {
            Tokens::Next { first: Some(first), .. } if self.step().has_prefix() => Some(first + self.t),
            _ => None,
        }
    }

    /// The tokens in `b.tokens` through all layers. The last output is then pending.
    pub fn layers(&self) -> Result<()> {
        let b = self.b;
        ops::gather_rows(self.gpu, self.weights.embeddings(), b.tokens.ptr, self.t, b.h.ptr)?;
        if self.prefix().is_none() {
            self.step().spans(b.position.ptr, self.state.positions, b.spans.ptr)?;
        }
        let mut layers = self.weights.layers.iter().zip(&self.state.layers).enumerate();
        layers.try_for_each(|(l, (layer, state))| self.layer(layer, state, l > 0))
    }

    /// The logits of the last token.
    pub fn last_logits(&self, logits: u64) -> Result<()> {
        self.norm(&self.weights.norm, self.t - 1, 1, true)?;
        ops::matvec(self.gpu, &self.weights.output, self.b.x.ptr, self.b.q8.q8(), logits, false)
    }

    /// The logits of every token.
    pub fn all_logits(&self, logits: u64) -> Result<()> {
        self.norm(&self.weights.norm, 0, self.t, true)?;
        self.step().product(&self.weights.output, logits)
    }

    /// Bring the sums of `n` tokens from token `first` on up to date, and make their norm the input of the next
    /// products: rows 0.. of `b.x` and `b.q8`.
    fn norm(&self, w: &DevBuf, first: usize, n: usize, pending: bool) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        let (q, y) = (b.q8.q8(), if pending { at(&b.y, first * d) } else { 0 });
        self.gpu.launch("q35_norm", n, 1024, args![
            at(&b.h, first * d), y, w.ptr, b.x.ptr, q.values, q.scales, d as i32, self.cfg.rms_eps,
        ])
    }

    fn layer(&self, layer: &Layer, state: &LayerState, pending: bool) -> Result<()> {
        let b = self.b;
        self.norm(&layer.norm_mixer, 0, self.t, pending)?;
        match (&layer.mixer, state) {
            (Mixer::DeltaNet(w), LayerState::DeltaNet { conv, heads }) => {
                let state = DeltaState { conv, heads, slots: None };
                self.step().delta_net(w, self.cfg.delta, state, &b.delta, b.x.ptr, b.y.ptr)?
            }
            (Mixer::Attention(w), LayerState::Attention { k, v }) => {
                let positions = self.state.positions;
                self.attention(w, Cache { k, v, formats: self.state.kv, positions, window: 0 })?
            }
            _ => unreachable!("a layer has the state of another kind of layer"),
        }
        self.norm(&layer.norm_ff, 0, self.t, true)?;
        self.feed_forward(&layer.ff)
    }

    fn attention(&self, w: &Attention, cache: Cache) -> Result<()> {
        let (b, h, step) = (self.b, self.cfg.heads, self.step());
        let (m, position) = (&b.attention, b.position.ptr);
        step.products(b.x.ptr, &[(&w.q, m.q_gate), (&w.k, m.k), (&w.v, m.v)])?;
        step.remember(w, h, cache, Places { position, rope: &self.state.rope }, m)?;
        match self.prefix() {
            Some(end) => step.attend_prefix(w, h, cache, position, end, m, b.y.ptr),
            None => step.attend(w, h, cache, Cells::All { spans: b.spans.ptr }, m, b.y.ptr),
        }
    }

    fn feed_forward(&self, w: &FeedForward) -> Result<()> {
        let (b, n, step) = (self.b, self.cfg.n_ff, self.step());
        let gate = b.ff.gate_up;
        // in one matrix every row has both
        let (up, stride) = if w.gate_up.len() == 1 { (n, 2 * n) } else { (self.t * n, n) };
        let up = gate + (up * 4) as u64;
        let products: Vec<_> = w.gate_up.iter().zip([gate, up]).collect();
        step.products(b.x.ptr, &products)?;
        let q = b.q8.q8();
        self.gpu.launch("q35_swiglu", (n.div_ceil(256), self.t), 256, args![
            gate, up, stride as i32, b.ff.inner, q.values, q.scales, n as i32,
        ])?;
        step.products(b.ff.inner, &[(&w.down, b.y.ptr)])
    }
}
