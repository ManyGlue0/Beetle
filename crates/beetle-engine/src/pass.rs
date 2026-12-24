//! The forward pass: over one token to decode, over a chunk of a prompt, or over a token of several streams each. The
//! arithmetic is the same. With one token some neighbouring kernels are fused, and with many every product is a matmul
//! that reads each weight once per tile of tokens.
//!
//! A block's output is not added to the sums by itself: it stays pending in `y` until the next norm, whose kernel reads
//! and writes the sums anyway.

use anyhow::{Result, bail};
use beetle_core::codecs;
use beetle_cpu::Gating;
use beetle_cuda::attention::{Attention, Cache, Cells, Heads, Places, Prefix, Sets};
use beetle_cuda::gated::{self, Step};
use beetle_cuda::ops::{self, Matrix, Rows};
use beetle_cuda::shortconv::{self, ShortConv};
use beetle_cuda::{DevBuf, Gpu, args, attention};
use beetle_runtime::ImageRows;
use beetle_store::Buffered;

use crate::load::{Embed, FeedForward, Soften};
use crate::network::{Memory, Network};
use crate::offload::{Input, Offload};
use crate::state::{Kept, Scratch, Slots, State};

/// Up to so many tokens, a norm is spread over more threads than one block has.
const FEW: usize = 8;

pub struct Pass<'a, N> {
    pub gpu: &'a Gpu,
    pub net: &'a N,
    pub state: &'a State,
    pub b: &'a Scratch,
    /// Tokens.
    pub t: usize,
    /// Values of the sums.
    pub width: usize,
    pub rows: Tokens<'a>,
    /// Of the norms.
    pub eps: f32,
    /// The embedding of the only token, if it is not that in `b.tokens`; or 0.
    pub row: u64,
    /// The images of the stream; only those among the tokens matter.
    pub images: &'a [ImageRows],
    /// The layers whose feed-forward blocks stay in RAM.
    pub offload: Option<&'a Offload>,
    /// The experts that stay on the disk.
    pub disk: Option<&'a Buffered>,
    /// Which tokens see each other, if they do not only see those before them.
    pub sets: Option<&'a Seen>,
    /// Where there is a window: how far each token sees (`Prefix::ends`), if not only up to itself; or 0.
    pub ends: u64,
    /// The first layer it goes through; the sums before it are complete.
    pub from: usize,
}

/// What the tokens of a prompt that is read both ways attend to where there is no window.
pub enum Seen {
    /// The table that `Sets::own` is, and the number of tokens that all read.
    Sets { own: DevBuf, shared: usize },
    /// For GPUs that cannot do that: `Sets::cells`.
    Listed { list: DevBuf, count: DevBuf, shared: usize },
}

impl Seen {
    /// Tokens that all read.
    fn shared(&self) -> usize {
        let (Self::Sets { shared, .. } | Self::Listed { shared, .. }) = self;
        *shared
    }
}

/// From how many drafts and the token before them on that is faster than each token's own attention.
const TOGETHER: usize = 2;

/// Which tokens a pass is over.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    /// The next ones of a stream. `first`: the first one's position, unless the pass is recorded to be replayed at any
    /// position. `slots`: keep the states after each token but the last.
    Next { stream: usize, first: Option<usize>, slots: Option<&'a Slots> },
    /// The next one of several streams each. On the device, for each: its stream and its position (i32).
    OfStreams(&'a DevBuf),
}

/// What to do with a block's output before the sums are read.
#[derive(Clone, Copy)]
pub enum After<'a> {
    /// There is none.
    Nothing,
    /// h += y.
    Add,
    /// h = (h + y / rms(y) * w) * scale.
    AddNormed { w: &'a DevBuf, eps: f32, scale: f32 },
}

/// Address of value `i` of a buffer of 4-byte values.
fn at(buf: &DevBuf, i: usize) -> u64 {
    buf.at(i * 4)
}

impl<N: Network> Pass<'_, N> {
    /// The launches that are shared by layers of all kinds.
    pub fn step(&self) -> Step<'_> {
        let tokens = match self.rows {
            Tokens::Next { stream, .. } => gated::Tokens::Next { stream },
            Tokens::OfStreams(table) => gated::Tokens::OfStreams(table.ptr),
        };
        Step { gpu: self.gpu, q8: self.b.q8.q8(), parts: &self.b.parts, t: self.t, single: self.b.cap == 1, tokens }
    }

    /// Whether the tokens' attention over what is before each is done for all of them at once, on the tensor cores, and
    /// then the position after the last one, if it is known.
    pub fn prefix(&self) -> Option<Option<usize>> {
        match self.rows {
            _ if !self.step().has_prefix() => None,
            Tokens::Next { first: Some(first), .. } => Some(Some(first + self.t)),
            Tokens::Next { slots: Some(_), .. } if self.t >= TOGETHER => Some(None),
            _ => None,
        }
    }

    /// Where layer `l` keeps what it changes after each token but the last, and how many times, if that is wanted.
    pub fn slots(&self, l: usize) -> Option<(&[DevBuf], i32)> {
        let Tokens::Next { slots: Some(slots), .. } = self.rows else { return None };
        let count = |l: usize| self.state.layers[l].iter().filter(|k| matches!(k.memory, Memory::Changing(_))).count();
        let first: usize = (0..l).map(count).sum();
        (self.t > 1 && count(l) > 0).then(|| (&slots.pieces[first..first + count(l)], self.t as i32 - 1))
    }

    /// The embeddings of `b.tokens`, in `b.h`.
    pub fn embed(&self) -> Result<()> {
        let (b, trunk) = (self.b, self.net.trunk());
        let d = trunk.output.k;
        if self.row != 0 {
            return self.gpu.copy(b.h.ptr, self.row, d * size_of::<f32>());
        }
        ops::gather_rows(self.gpu, trunk.embeddings(), b.tokens.ptr, self.t, b.h.ptr)?;
        if let Embed::Scale(scale) = trunk.embed {
            let n = self.t * d;
            self.gpu.launch("bt_scale", n.div_ceil(256), 256, args![b.h.ptr, n as i64, scale])?;
        }
        let Tokens::Next { first: Some(start), .. } = self.rows else { return self.after_embed() };
        let mut images = self.images.iter().filter_map(|image| image.within(start, self.t, d));
        images.try_for_each(|(row, values)| self.gpu.write(at(&b.h, row * d), values))?;
        self.after_embed()
    }

    fn after_embed(&self) -> Result<()> {
        let (b, trunk) = (self.b, self.net.trunk());
        match trunk.embed {
            Embed::Nothing | Embed::Scale(_) => Ok(()),
            Embed::Norm => {
                self.gpu.launch("bt_unit", self.t, 1024, args![b.h.ptr, trunk.output.k as i32, trunk.eps])
            }
        }
    }

    fn soften(&self, logits: u64, rows: usize) -> Result<()> {
        let trunk = self.net.trunk();
        if let Some(Soften { scale, cap }) = trunk.logits {
            let n = rows * trunk.output.n;
            self.gpu.launch("bt_soften", n.div_ceil(256), 256, args![logits, n as i64, scale, cap])?;
        }
        let Some(never) = &trunk.never else { return Ok(()) };
        let count = never.bytes / size_of::<i32>();
        self.gpu.launch("bt_never", rows, 32, args![logits, trunk.output.n as i32, never.ptr, count as i32])
    }

    /// The tokens in `b.tokens` through all layers. The last output is then pending.
    pub fn layers(&self) -> Result<()> {
        self.layers_until(self.state.layers.len())
    }

    /// The same up to layer `end`, which is the first one left out.
    pub fn layers_until(&self, end: usize) -> Result<()> {
        self.embed()?;
        self.net.embedded(self)?;
        self.spans()?;
        (0..end).try_for_each(|l| self.net.layer(self, l))
    }

    /// Take the last token on through the layers from `to.from` on, in another pass with room of its own.
    pub fn last_goes_on(&self, to: &Pass<N>) -> Result<()> {
        self.add(self.before(to.from))?;
        let (last, d) = (self.t - 1, self.width);
        self.gpu.copy(to.b.h.ptr, at(&self.b.h, last * d), d * 4)?;
        self.net.goes_on(self, last, to)?;
        to.spans()?;
        (to.from..self.state.layers.len()).try_for_each(|l| self.net.layer(to, l))
    }

    /// Start layer `l`: `norm` after the output before it, and what the drafter reads there.
    pub fn enter(&self, l: usize, w: &DevBuf) -> Result<()> {
        self.norm(w, 0, self.t, self.before(l))?;
        let (b, d) = (self.b, self.width);
        let Some(i) = b.tapped.iter().position(|&layer| layer == l) else { return Ok(()) };
        let q = b.taps.q8();
        self.gpu.launch("bt_tap", (d.div_ceil(256), self.t), 256, args![
            b.h.ptr, q.values, q.scales, d as i32, i as i32, b.tapped.len() as i32,
        ])
    }

    /// The cells each token attends to, where that is a table.
    pub fn spans(&self) -> Result<()> {
        if self.prefix().is_some() {
            return Ok(());
        }
        self.b.windows.iter().try_for_each(|&window| {
            let (cells, ring) = self.state.rooms.cells(window);
            let ends = if window == 0 { 0 } else { self.ends };
            self.step().spans_until(self.b.position.ptr, window, (cells, ring), ends, self.b.spans(window))
        })
    }

    /// Attention over `b.x`, with its output in `b.y`. `kept`: the keys and values, of this layer or of the one whose
    /// it reads; `rope`: the number of its table; `scratch`: room for `Heads::scratch`.
    pub fn attention(&self, w: &Attention, h: Heads, kept: &[Kept], rope: usize, scratch: &[u64]) -> Result<()> {
        let [k, v] = kept else { unreachable!("attention remembers keys and values") };
        let Memory::Rows { window, .. } = k.memory else { unreachable!("keys are rows") };
        let (b, step, (cells, ring)) = (self.b, self.step(), self.state.rooms.cells(window));
        let m = &attention::Scratch::new(scratch, attention::chunks(self.gpu, h.kv, b.cap));
        let cache = Cache { k: &k.all, v: &v.all, formats: self.state.kv, cells, ring };
        let position = b.position.ptr;
        step.products(b.x.ptr, &step.attention_in(w, h, m))?;
        step.remember(w, h, cache, Places { position, rope: &self.state.ropes[rope].all }, m)?;
        match self.sets.filter(|_| window == 0) {
            Some(&Seen::Sets { ref own, shared }) => {
                return step.attend_sets(w, h, cache, Sets { position, own: own.ptr, shared }, m, b.y.ptr);
            }
            Some(Seen::Listed { list, count, .. }) => {
                let cells = Cells::Listed { list: list.ptr, count: count.ptr, stride: self.t };
                return step.attend(w, h, cache, cells, m, b.y.ptr);
            }
            None => {}
        }
        match self.prefix() {
            Some(end) => {
                let ends = if window == 0 { 0 } else { self.ends };
                step.attend_prefix(w, h, cache, Prefix { position, end, window, ends }, m, b.y.ptr)
            }
            None => step.attend(w, h, cache, Cells::Spans(b.spans(window)), m, b.y.ptr),
        }
    }

    /// A short convolution over `b.x`, with its output in `b.y`. `kept`: the layer's rows; `scratch`: room for
    /// `ShortConv::scratch`.
    pub fn short_conv(&self, w: &ShortConv, kept: &[Kept], scratch: &[u64]) -> Result<()> {
        let (b, &[ref kept]) = (self.b, kept) else { unreachable!("a short convolution has one memory") };
        let (cells, ring, _) = self.state.rooms.of(kept.memory).expect("it is kept by position");
        let &[product, out] = scratch else { unreachable!("a short convolution has two buffers") };
        let rows = shortconv::Rows { all: &kept.all, cells, ring };
        self.step().short_conv(w, rows, b.position.ptr, [product, out], b.x.ptr, b.y.ptr)
    }

    /// A short convolution over `b.x` for a prompt that is read whole, with as many tokens after each as before it.
    /// Those that all read do not read the others.
    pub fn centred_conv(&self, w: &ShortConv, scratch: &[u64]) -> Result<()> {
        let &[product, out] = scratch else { unreachable!("a short convolution has two buffers") };
        let apart = self.sets.map_or(0, Seen::shared);
        self.step().centred_conv(w, apart, [product, out], self.b.x.ptr, self.b.y.ptr)
    }

    /// How the output before layer `l` is added.
    pub fn before(&self, l: usize) -> After<'_> {
        if l == self.from { After::Nothing } else { self.net.after(l - 1) }
    }

    /// How the last layer's is.
    fn last(&self) -> After<'_> {
        self.before(self.state.layers.len())
    }

    /// The trunk's normed output at every token: `b.x`, and `b.q8` is the input of the output matrix.
    pub fn finish(&self) -> Result<()> {
        self.norm(&self.net.trunk().norm, 0, self.t, self.last())
    }

    /// The logits of token `i` after `finish`.
    pub fn logits_of(&self, i: usize, logits: u64) -> Result<()> {
        let output = &self.net.trunk().output;
        Step { q8: self.b.q8.q8().at(i * output.k), t: 1, single: true, ..self.step() }.product(output, logits)?;
        self.soften(logits, 1)
    }

    /// After `finish`: make the input of the output matrix that of only some tokens, which are given in order.
    pub fn gather(&self, tokens: &[usize]) -> Result<()> {
        let (q, k) = (self.b.q8.q8(), self.net.trunk().output.k);
        debug_assert!(tokens.is_sorted_by(|a, b| a < b));
        // a row never takes the place of one that is still to move
        tokens.iter().enumerate().filter(|(i, at)| i != *at).try_for_each(|(i, &at)| {
            let (from, to) = (q.at(at * k), q.at(i * k));
            self.gpu.copy(to.values, from.values, k)?;
            self.gpu.copy(to.scales, from.scales, k / 32 * 4)
        })
    }

    /// The logits of rows `first..first + n` after `gather`.
    pub fn gathered(&self, first: usize, n: usize, logits: u64) -> Result<()> {
        let output = &self.net.trunk().output;
        let single = n == 1;
        Step { q8: self.b.q8.q8().at(first * output.k), t: n, single, ..self.step() }.product(output, logits)?;
        self.soften(logits, n)
    }

    /// The logits of the last token.
    pub fn last_logits(&self, logits: u64) -> Result<()> {
        let trunk = self.net.trunk();
        self.norm(&trunk.norm, self.t - 1, 1, self.last())?;
        Step { t: 1, single: true, ..self.step() }.product(&trunk.output, logits)?;
        self.soften(logits, 1)
    }

    /// The logits of every token, and `finish`.
    pub fn all_logits(&self, logits: u64) -> Result<()> {
        self.finish()?;
        self.step().product(&self.net.trunk().output, logits)?;
        self.soften(logits, self.t)
    }

    /// Bring the sums of `n` tokens from token `first` on up to date, and make their norm the input of the next
    /// products: rows 0.. of `b.x` and `b.q8`.
    pub fn norm(&self, w: &DevBuf, first: usize, n: usize, after: After) -> Result<()> {
        let b = self.b;
        let (d, eps) = (self.width, self.eps);
        let (h, q) = (at(&b.h, first * d), b.q8.q8());
        let y = match after {
            After::Nothing => 0,
            _ => at(&b.y, first * d),
        };
        if let (true, After::AddNormed { w: after, eps: after_eps, scale }) = (n > FEW, after) {
            return self.gpu.launch("bt_norm_both", n, 1024, args![
                h, y, after.ptr, after_eps, scale, w.ptr, b.x.ptr, q.values, q.scales, d as i32, eps,
            ]);
        }
        if n > FEW {
            return self.gpu.launch("bt_norm", n, 1024, args![
                h, y, w.ptr, b.x.ptr, q.values, q.scales, d as i32, eps,
            ]);
        }
        let (grid, mut parts) = ((d.div_ceil(256), n), b.parts.ptr);
        if let After::AddNormed { w, eps, scale } = after {
            self.gpu.launch("bt_norm_sum", grid, 256, args![y, 0u64, parts, d as i32])?;
            self.gpu.launch("bt_norm_add", grid, 256, args![h, y, w.ptr, parts, d as i32, eps, scale])?;
            parts = at(&b.parts, grid.0 * n);
        } else {
            self.gpu.launch("bt_norm_sum", grid, 256, args![h, y, parts, d as i32])?;
        }
        self.gpu.launch("bt_norm_scale", grid, 256, args![
            h, parts, w.ptr, b.x.ptr, q.values, q.scales, d as i32, eps,
        ])
    }

    /// Bring the sums up to date without a norm.
    pub fn add(&self, after: After) -> Result<()> {
        let (b, d) = (self.b, self.width);
        match after {
            After::Nothing => Ok(()),
            After::Add => self.gpu.launch("bt_norm_sum", (d.div_ceil(256), self.t), 256, args![
                b.h.ptr, b.y.ptr, b.parts.ptr, d as i32,
            ]),
            After::AddNormed { w, eps, scale } => self.gpu.launch("bt_add_normed", self.t, 1024, args![
                b.h.ptr, b.y.ptr, w.ptr, d as i32, eps, scale,
            ]),
        }
    }

    /// Products of something else than the input of a block: rows of floats at `x`. They take the place of what was
    /// rounded for the last products.
    pub fn products_of(&self, x: u64, products: &[(&Matrix, u64)]) -> Result<()> {
        if products.iter().any(|(w, _)| !codecs::is_float(w.fmt) || !w.changes.is_empty()) {
            self.b.q8.q8().quantize(self.gpu, x, self.t * products[0].0.k)?;
        }
        self.step().products(x, products)
    }

    /// z = act(gate) * up for rows of `n` values, `gate.stride` and `up.stride` apart; also as the input of the next
    /// products. A function without a gate only reads up.
    pub fn gated(&self, act: Gating, gate: Rows, up: Rows, z: u64, n: usize, rows: usize) -> Result<()> {
        let q = self.b.q8.q8();
        let (act, limit) = match act {
            Gating::Silu => (0, 0.0),
            Gating::Gelu => (1, 0.0),
            Gating::Square { limit } => (2, limit),
            Gating::Soft { .. } => bail!("there is no kernel for {act:?}"),
        };
        self.gpu.launch("bt_gated", (n.div_ceil(256), rows), 256, args![
            gate.ptr, gate.stride as i32, up.ptr, up.stride as i32, act, limit, z, q.values, q.scales, n as i32,
        ])
    }

    /// A feed-forward block over `b.x`, with its output in `b.y`. `scratch`: room for [2, 1] times the inner width, or
    /// [1, 1] without a gate.
    pub fn feed_forward(&self, w: &FeedForward, scratch: &[u64]) -> Result<()> {
        self.feed_forward_to(w, scratch, self.b.y.ptr)
    }

    /// The same with its output elsewhere.
    pub fn feed_forward_to(&self, w: &FeedForward, scratch: &[u64], y: u64) -> Result<()> {
        if let (Some(l), Some(offload)) = (w.home, self.offload) {
            let x = Input { floats: self.b.x.ptr, q8: self.b.q8.q8(), route: None };
            let on_gpu = |_: Option<&_>, freed: &dyn Fn() -> Result<()>| self.dense(w, freed, scratch, y);
            return offload.run(self.gpu, (l, self.t), (x, y), on_gpu)?.wait(self.gpu);
        }
        self.dense(w, &|| Ok(()), scratch, y)
    }

    /// The same with the weights in VRAM. `freed` is called when all but the last product is queued.
    fn dense(&self, w: &FeedForward, freed: &dyn Fn() -> Result<()>, scratch: &[u64], y: u64) -> Result<()> {
        let (n, step) = (w.down.k, self.step());
        let &[gate, inner] = scratch else { unreachable!("a feed-forward block has two buffers") };
        // in one matrix every row has both
        let (up, stride) = match w.gate_up.len() {
            _ if !w.gating.is_gated() => (0, n),
            1 => (n, 2 * n),
            _ => (self.t * n, n),
        };
        let up = gate + (up * 4) as u64;
        let products: Vec<_> = w.gate_up.iter().zip([gate, up]).collect();
        step.products(self.b.x.ptr, &products)?;
        freed()?;
        self.gated(w.gating, Rows { ptr: gate, stride }, Rows { ptr: up, stride }, inner, n, self.t)?;
        step.products(inner, &[(&w.down, y)])
    }
}
