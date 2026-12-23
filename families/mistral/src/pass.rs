//! Tokens through a layer.
//!
//! The residual is three streams. A block reads a mix of them and writes to all, so what the engine calls the sums,
//! `b.h`, is here only the mix that is read next. The experts read theirs before the layer's attention has written, so
//! they come first, and their output waits for that of the shared expert.

use anyhow::Result;
use monopoly_cuda::attention::{self, Cache, Cells, Places, Prefix};
use monopoly_cuda::gated::Conv;
use monopoly_cuda::ops::Rows;
use monopoly_cuda::{DevBuf, args, gated};
use monopoly_engine::{After, Kept, Pass, Tokens};

use crate::config::{INDEX, KEYS, SCORED, STREAMS, UPDATES, VALUES};
use crate::model::Model;
use crate::weights::{DeltaNet, Feed, Head, Indexed, Layer, Mixing, Routed, Turn};

const F32: usize = size_of::<f32>();

/// What every list of the scratch starts with, as a layer needs it from one of its parts to the next.
struct Common {
    /// The streams, one after the other in a row for each token.
    streams: u64,
    /// What the experts read.
    second: u64,
    /// What they say.
    routed: u64,
    /// Sums of squares of `b.h` and `second`.
    squares: u64,
}

impl Common {
    const PARTS: usize = 4;

    fn of(p: &Pass<Model>) -> Self {
        let [streams, second, routed, squares, ..] = *p.b.list(0) else { unreachable!("every list starts so") };
        Self { streams, second, routed, squares }
    }
}

/// The parts of list `i` that are its own.
fn list<'a>(p: &Pass<'a, Model>, i: usize) -> &'a [u64] {
    &p.b.list(i)[Common::PARTS..]
}

/// Where the state of a DeltaNet's conv and of its heads after each token goes, and for how many tokens.
type Copies<'a> = Option<(&'a [DevBuf], i32)>;

impl Model {
    pub(crate) fn through(&self, p: &Pass<Self>, l: usize) -> Result<()> {
        let (w, layer) = (&self.weights, &self.weights.layers[l]);
        let experts = |l: usize| w.layers[l].feed.as_ref().is_some_and(|feed| feed.routed.is_some());
        let common = Common::of(p);
        let output = |more: bool| Some((p.b.y.ptr, if more { common.routed } else { 0 }));
        turn(p, &w.enter[l], if l == 0 { None } else { output(experts(l - 1)) }, experts(l))?;
        if let Some(routed) = layer.feed.as_ref().and_then(|feed| feed.routed.as_ref()) {
            let norm = routed.norm.as_ref().expect("checked when it was loaded");
            scale(p, common.second, common.squares + self.squares(p.t), norm)?;
            self.routed(p, routed, common.routed)?;
        }
        scale(p, p.b.h.ptr, common.squares, &layer.norm)?;
        self.mix(p, layer, &p.state.layers[l], p.slots(l))?;
        if let (Some(feed), Some(between)) = (&layer.feed, &w.between[l]) {
            turn(p, between, output(false), false)?;
            scale(p, p.b.h.ptr, common.squares, &feed.norm)?;
            p.feed_forward(&feed.block, list(p, 2))?;
        }
        if l + 1 == w.layers.len() {
            turn(p, &w.leave, output(experts(l)), false)?;
        }
        Ok(())
    }

    /// Bytes of the sums of squares of the first of two mixes.
    fn squares(&self, t: usize) -> u64 {
        (t * self.cfg.n_embd.div_ceil(256) * F32) as u64
    }

    /// A DeltaNet or attention over `b.x`, with its output in `b.y`.
    fn mix(&self, p: &Pass<Self>, layer: &Layer, kept: &[Kept], slots: Copies) -> Result<()> {
        match &layer.mixing {
            Mixing::DeltaNet(w) => self.delta_net(p, w, kept, slots),
            Mixing::Attention(w) => self.indexed(p, w, kept),
        }
    }

    fn delta_net(&self, p: &Pass<Self>, w: &DeltaNet, kept: &[Kept], slots: Copies) -> Result<()> {
        let (gpu, b, t, step, c) = (p.gpu, p.b, p.t, p.step(), &self.cfg);
        let &[rows, conv, grams, out] = list(p, 0) else { unreachable!("four buffers") };
        let [of_conv, of_heads] = kept else { unreachable!("the conv's and the heads'") };
        let (h, channels, stride) = (c.delta_heads, c.channels(), c.delta_row());
        let at = |value: usize| rows + (value * F32) as u64;
        let products: Vec<_> = w.products.iter().map(|(w, i)| (w, Rows { ptr: at(*i), stride })).collect();
        step.products_to(b.x.ptr, &products)?;
        let of = Conv { w: &w.conv, channels, kernel: c.conv, dilation: 1 };
        let conv_slots = slots.map(|(pieces, n)| (pieces[0].ptr, n));
        step.conv(Rows { ptr: rows, stride }, &of_conv.all, of, conv, conv_slots)?;
        gpu.launch("ms_delta_norm", (h, t), KEYS, args![conv, channels as i32, grams, 1e-6f32])?;
        let gate = channels;
        let raw = gate + h * VALUES;
        let (tokens, table, state) = match step.tokens {
            gated::Tokens::Next { stream } => (1, 0, of_heads.all.of(stream)),
            gated::Tokens::OfStreams(table) => (t, table, of_heads.all.all()),
        };
        let (heads_slots, n) = slots.map_or((0, 0), |(pieces, n)| (pieces[1].ptr, n));
        gpu.launch("ms_delta", (h, VALUES / 32, tokens), KEYS, args![
            conv, channels as i32, grams, at(raw), stride as i32, w.dt_bias.ptr, w.a.ptr, c.decay_min.unwrap_or(0.0),
            state, of_heads.all.stride() as i64, table, out, t as i32, heads_slots, n,
        ])?;
        let q = b.q8.q8();
        gpu.launch("ms_delta_out", (h, t), VALUES, args![
            out, at(gate), stride as i32, w.norm.ptr, q.values, q.scales, c.rms_eps,
        ])?;
        step.product(&w.out, b.y.ptr)
    }

    /// Attention to the positions that score highest. As long as there are no more than those, it is to all of them.
    fn indexed(&self, p: &Pass<Self>, w: &Indexed, kept: &[Kept]) -> Result<()> {
        let (gpu, b, t, step, c) = (p.gpu, p.b, p.t, p.step(), &self.cfg);
        let &[keys, _, queries, weights, picked, count, ref parts @ ..] = list(p, 1) else {
            unreachable!("six buffers and those of attention")
        };
        let [k, v, index] = kept else { unreachable!("keys, values, and the indexer's keys") };
        let (h, cells) = (c.heads, p.state.rooms.positions);
        let m = attention::Scratch::new(parts, attention::chunks(gpu, h.kv, b.cap));
        let cache = Cache { k: &k.all, v: &v.all, formats: p.state.kv, cells, ring: false };
        let position = b.position.ptr;
        // where the chunk ends, if that is known: a recorded pass always picks
        let end = if let Tokens::Next { first: Some(first), .. } = p.rows { Some(first + t) } else { None };
        let picks = end.is_none_or(|end| end > c.picked);

        let mut products = step.attention_in(&w.attention, h, &m);
        products.push((&w.keys, keys));
        if picks {
            products.push((&w.weights, weights));
        }
        step.products(b.x.ptr, &products)?;
        let (table, index) = match step.tokens {
            gated::Tokens::Next { stream } => (0, index.all.of(stream)),
            gated::Tokens::OfStreams(table) => (table, index.all.all()),
        };
        let [norm, bias] = &w.norm_keys;
        gpu.launch("ms_index_keys", t, INDEX, args![
            keys, norm.ptr, bias.ptr, c.norm_eps, index, position, table, cells as i32,
        ])?;
        step.remember(&w.attention, h, cache, Places { position, rope: &p.state.ropes[0].all }, &m)?;
        if !picks {
            return match p.prefix() {
                Some(end) => {
                    let prefix = Prefix { position, end, window: 0, ends: 0 };
                    step.attend_prefix(&w.attention, h, cache, prefix, &m, b.y.ptr)
                }
                None => step.attend(&w.attention, h, cache, Cells::Spans(b.spans(0)), &m, b.y.ptr),
            };
        }

        let ([norm, bias], q) = (&w.norm_queries, b.q8.q8());
        gpu.launch("ms_layer_norm", t, 1024, args![
            b.x.ptr, norm.ptr, bias.ptr, c.norm_eps, q.values, q.scales, c.n_embd as i32,
        ])?;
        step.product(&w.queries, queries)?;
        let (heads, scores) = (c.index_heads, p.state.by_position.ptr);
        let factor = 1.0 / ((heads * INDEX) as f32).sqrt();
        // for one token as many pieces as fill the GPU
        let pieces = |n: usize| (2 * gpu.info.sm_count).div_ceil(n).max(4);
        for first in (0..t).step_by(SCORED) {
            let n = SCORED.min(t - first);
            let row = |buffer: u64, values: usize| buffer + (first * values * F32) as u64;
            gpu.launch("ms_index_scores", (pieces(n), n), 256, args![
                row(queries, heads * INDEX), row(weights, heads), heads as i32, factor, index, position, table,
                cells as i32, first as i32, scores, cells as i32,
            ])?;
            gpu.launch("ms_index_pick", n, 1024, args![
                scores, cells as i32, position, table, cells as i32, first as i32, c.picked as i32,
                row(picked, c.picked), row(count, 1),
            ])?;
        }
        let cells = Cells::Listed { list: picked, count, stride: c.picked };
        step.attend(&w.attention, h, cache, cells, &m, b.y.ptr)
    }

    /// The experts that a router picks, over `b.x`, with what they say at `y`.
    fn routed(&self, p: &Pass<Self>, w: &Routed, y: u64) -> Result<()> {
        let (gpu, b, t, step, d) = (p.gpu, p.b, p.t, p.step(), self.cfg.latent);
        let &[latent, sum, normed, ref scratch @ ..] = list(p, 3) else { unreachable!("three buffers and theirs") };
        step.products(b.x.ptr, &[(&w.experts.router, scratch[0]), (&w.down, latent)])?;
        p.pick(&w.experts, scratch)?;
        let q = b.q8.q8();
        q.quantize(gpu, latent, t * d)?;
        p.picked(&w.experts, scratch, latent, sum)?;
        gpu.launch("mp_norm", t, 256, args![
            sum, 0u64, w.norm_sum.ptr, normed, q.values, q.scales, d as i32, self.cfg.rms_eps,
        ])?;
        step.product(&w.up, y)
    }
}

/// Add the output of the block before, at (`y`, and more of it or 0), to the streams, or start them with the embeddings
/// in `b.h` if there is none. `b.h` is then what the next block reads, and with `second` there is what the experts do.
fn turn(p: &Pass<Model>, w: &Turn, output: Option<(u64, u64)>, second: bool) -> Result<()> {
    let (common, d, (y, more)) = (Common::of(p), p.width, output.unwrap_or_default());
    debug_assert_eq!(w.0.bytes, STREAMS * (STREAMS + 3) * F32);
    p.gpu.launch("ms_turn", (d.div_ceil(256), p.t), 256, args![
        p.b.h.ptr, y, more, common.streams, w.0.ptr, if second { common.second } else { 0 }, common.squares, d as i32,
    ])
}

/// The norm of the rows at `h`, whose sums of squares are at `squares`, as the input of the next products.
fn scale(p: &Pass<Model>, h: u64, squares: u64, w: &DevBuf) -> Result<()> {
    let (b, d) = (p.b, p.width);
    let q = b.q8.q8();
    p.gpu.launch("mp_norm_scale", (d.div_ceil(256), p.t), 256, args![
        h, squares, w.ptr, b.x.ptr, q.values, q.scales, d as i32, p.eps,
    ])
}

impl monopoly_engine::Head<Model> for Head {
    fn pass(&self, p: &Pass<Model>, before: u64, states: u64) -> Result<()> {
        let (b, model, routed) = (p.b, p.net, Common::of(p).routed);
        let (d, q) = (model.cfg.n_embd, b.q8.q8());
        p.embed()?;
        p.gpu.launch("mp_head_input", (2, p.t), 1024, args![
            b.h.ptr, before, states, self.norm_embedding.ptr, self.norm_state.ptr, q.values, q.scales, d as i32, p.eps,
        ])?;
        p.step().product(&self.project, b.h.ptr)?;
        p.spans()?;
        let Layer { norm, mixing: _, feed: Some(Feed { norm: norm_ff, block, routed: Some(experts) }) } = &self.layer
        else {
            unreachable!("a layer that drafts has experts")
        };
        if let Some(norm) = &experts.norm {
            p.norm(norm, 0, p.t, After::Nothing)?;
            model.routed(p, experts, routed)?;
        }
        p.norm(norm, 0, p.t, After::Nothing)?;
        model.mix(p, &self.layer, &p.state.drafter[..3], None)?;
        let mut output = After::Add;
        if experts.norm.is_none() {
            p.norm(norm_ff, 0, p.t, output)?;
            model.routed(p, experts, routed)?;
            output = After::Nothing;
        }
        p.norm(norm_ff, 0, p.t, output)?;
        p.feed_forward(block, list(p, 2))?;
        let n = p.t * d;
        p.gpu.launch("ms_add", n.div_ceil(256), 256, args![b.y.ptr, routed, n as i64])
    }

    fn logits(&self, p: &Pass<Model>, vocabulary: usize, logits: u64) -> Result<()> {
        p.norm(&self.norm, p.t - 1, 1, After::Add)?;
        let output = p.net.weights.trunk.output.rows(0, vocabulary);
        monopoly_cuda::ops::matvec(p.gpu, &output, p.b.x.ptr, p.b.q8.q8(), logits, false)
    }
}

const _: () = assert!(UPDATES == 3 && STREAMS == 3, "the kernels are written for three");
