//! One pass of tokens through the layers.
//!
//! The tokens of a pass come in parts: consecutive tokens of one stream, a single one of each when several streams
//! generate, or a long piece of a prompt. All of them go through a layer before the next one, so that each expert is
//! read from the disk once. Every token goes through the same arithmetic in either case, but for the order in which
//! attention adds up the window.

use anyhow::{Result, ensure};
use beetle_core::{Gguf, codecs};
use beetle_cuda::Gpu;
use beetle_store::Store;

use crate::config::Config;
use crate::ops::{self, HYPER, Seen, q8k};
use crate::state::{ATTENTION, Memory, Rows, Scratch, State};
use crate::weights::{Attention, Compressor, EMBEDDINGS, Layer, Router, Weights};

const F32: usize = size_of::<f32>();
/// Up to this many tokens a pass reads experts of the next layer ahead of need, `GUESSES` for each token.
pub const SHORT: usize = 8;
const GUESSES: usize = 3;
/// Experts to take from the store at a time.
const ARRIVALS: usize = 16;
/// The least sum that a token's expert weights are divided by.
const LEAST: f32 = 1.0 / 16384.0;

/// Consecutive tokens of a stream.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub stream: usize,
    /// The position of the first one.
    pub at: usize,
    /// The row of the first one in the pass. The parts are in the order of their rows, without gaps.
    pub row: usize,
    pub n: usize,
}

/// The experts of a token and their weights, best first.
type Route = Vec<(u16, f32)>;

pub struct Pass<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    pub model: &'a Gguf,
    pub weights: &'a Weights,
    pub state: &'a State,
    pub b: &'a Scratch,
    pub parts: &'a [Part],
    /// See `Options::margin`.
    pub margin: f32,
}

/// Where row `row` of a buffer with `n` values per row starts.
fn row(buffer: u64, row: usize, n: usize) -> u64 {
    buffer + (row * n * F32) as u64
}

/// The same for rows in Q8_K.
fn row_q8k(buffer: u64, row: usize, n: usize) -> u64 {
    buffer + (row * q8k(n)) as u64
}

/// Every expert of some tokens once.
fn distinct(routes: &[Route]) -> Vec<u16> {
    let mut ids: Vec<u16> = routes.iter().flatten().map(|&(e, _)| e).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

impl Pass<'_> {
    /// The tokens of all parts.
    fn total(&self) -> usize {
        self.parts.last().map_or(0, |p| p.row + p.n)
    }

    /// Read `tokens`, those of all parts, through the layers. The streams after them are then in `b.streams[0]`.
    pub fn run(&self, store: &mut Store, tokens: &[u32]) -> Result<()> {
        let t = self.total();
        ensure!(tokens.len() == t && (1..=self.b.most).contains(&t), "a pass of {} tokens", tokens.len());
        self.embed(tokens)?;
        // some layers choose by the token alone
        for (l, layer) in self.weights.layers.iter().enumerate() {
            if let Some(fixed) = layer.router.fixed.as_ref().filter(|_| t <= SHORT) {
                let ids: Vec<u16> = tokens.iter().flat_map(|&t| self.fixed(fixed, t)).copied().collect();
                store.read_early(l, &ids)?;
            }
        }
        for l in 0..self.cfg.n_layer {
            self.attention(l)?;
            self.experts(store, l, tokens)?;
        }
        store.advance(t);
        Ok(())
    }

    /// The streams after row `r` of `run`: `HYPER` embeddings.
    pub fn after(&self, r: usize) -> u64 {
        row(self.b.streams[0].ptr, r, HYPER * self.cfg.n_embd)
    }

    /// The logits after some tokens, given the address of the streams after each; a row each at `to`.
    pub fn logits(&self, after: &[u64], to: u64) -> Result<()> {
        let (gpu, c, w, b) = (self.gpu, self.cfg, self.weights, self.b);
        let (d, flat) = (c.n_embd, b.streams[1].ptr);
        for (i, &streams) in after.iter().enumerate() {
            ops::rmsnorm_plain(gpu, streams, flat, HYPER * d, c.rms_eps)?;
            ops::product_f16(gpu, w.hyper.mix, flat, b.mix.ptr, HYPER * d, HYPER)?;
            ops::hyper_gate(gpu, b.mix.ptr, &w.hyper, b.split.ptr, c.hyper.eps)?;
            ops::hyper_sum(gpu, streams, b.split.ptr, b.output.ptr, d)?;
            ops::rmsnorm(gpu, b.output.ptr, w.norm, b.input.ptr, 1, d, c.rms_eps)?;
            ops::to_q8k(gpu, b.input.ptr, b.input_q8k.ptr, d, 1)?;
            ops::product_q8(gpu, w.output, b.input_q8k.ptr, row(to, i, c.n_vocab), d, c.n_vocab, 1)?;
        }
        Ok(())
    }

    /// All streams start as the embedding.
    fn embed(&self, tokens: &[u32]) -> Result<()> {
        let table = self.model.require(EMBEDDINGS)?;
        let (data, size, d) = (self.model.data(table), table.row_bytes(), self.cfg.n_embd);
        ensure!(tokens.iter().all(|&t| (t as usize) < table.n_rows()), "a token is outside the vocabulary");
        let ranges: Vec<_> = tokens.iter().map(|&t| (t as usize * size, size)).collect();
        // rows that are not in RAM are read at the same time
        self.model.prefetch(table, &ranges);
        let mut values = Vec::with_capacity(tokens.len() * HYPER * d);
        for (start, size) in ranges {
            let first = values.len();
            codecs::dequant_row_into(table.ty.id(), &data[start..start + size], d, &mut values);
            for _ in 1..HYPER {
                values.extend_from_within(first..first + d);
            }
        }
        self.gpu.write(self.b.streams[0].ptr, &values)
    }

    /// The input of a part of a layer, 0 for attention and 1 for the experts: what is in the streams, normed.
    fn enter(&self, layer: &Layer, part: usize) -> Result<()> {
        let (gpu, c, b, t) = (self.gpu, self.cfg, self.b, self.total());
        let (d, streams, hyper) = (c.n_embd, b.streams[part].ptr, &layer.hyper[part]);
        let norm = [layer.attention_norm, layer.dense_norm][part];
        ops::hyper_scale(gpu, streams, b.scale.ptr, d, t, c.rms_eps)?;
        ops::hyper_mix(gpu, hyper.mix, streams, b.scale.ptr, b.mix.ptr, d, t)?;
        ops::hyper_split(gpu, b.mix.ptr, hyper, b.split.ptr, t, c.hyper)?;
        ops::hyper_enter(gpu, streams, b.split.ptr, norm, b.input.ptr, d, t, c.rms_eps)?;
        ops::to_q8k(gpu, b.input.ptr, b.input_q8k.ptr, d, t)
    }

    /// Bring the output of the part entered last into the streams.
    fn leave(&self, part: usize) -> Result<()> {
        let b = self.b;
        let [from, to] = [b.streams[part].ptr, b.streams[1 - part].ptr];
        ops::hyper_leave(self.gpu, b.output.ptr, from, b.split.ptr, to, self.cfg.n_embd, self.total())
    }

    fn attention(&self, l: usize) -> Result<()> {
        let (gpu, c, b, t) = (self.gpu, self.cfg, self.b, self.total());
        let (layer, memory) = (&self.weights.layers[l], &self.state.layers[l]);
        let (w, rope) = (&layer.attention, &c.ropes[l]);
        self.enter(layer, 0)?;
        ops::product_q8(gpu, w.kv, b.input_q8k.ptr, b.rows.ptr, c.n_embd, c.head, t)?;
        ops::rmsnorm(gpu, b.rows.ptr, w.kv_norm, b.rows.ptr, t, c.head, c.rms_eps)?;
        for part in self.parts {
            let (rows, window) = (row(b.rows.ptr, part.row, c.head), memory.window.of(part.stream));
            ops::rope(gpu, rows, part.n, 1, c.head, part.at, rope, false)?;
            let place = |at: usize| row(window, at % c.window, c.head);
            let past = part.at.min(c.window);
            if part.n == 1 {
                ops::keep(gpu, rows, place(part.at), c.head, rope.dims, 1)?;
            } else {
                // the window before the part in the order of its positions, and then the part
                self.around(part.at - past, past, |at, i, n| {
                    gpu.copy(row(b.past.ptr, i, c.head), place(at), n * c.head * F32)
                })?;
                ops::keep(gpu, rows, row(b.past.ptr, past, c.head), c.head, rope.dims, part.n)?;
            }
            self.compress(l, part)?;
            for first in (0..part.n).step_by(ATTENTION) {
                self.attend(l, part, first, ATTENTION.min(part.n - first))?;
            }
            if part.n > 1 {
                let end = part.at + part.n;
                let kept = end.min(c.window);
                self.around(end - kept, kept, |at, i, n| {
                    gpu.copy(place(at), row(b.past.ptr, past + part.n - kept + i, c.head), n * c.head * F32)
                })?;
            }
        }
        self.leave(0)
    }

    /// Call `each` with position, index and number of the positions from `at` on that are next to each other in the
    /// window.
    fn around(&self, at: usize, n: usize, each: impl Fn(usize, usize, usize) -> Result<()>) -> Result<()> {
        let mut i = 0;
        while i < n {
            let run = (self.cfg.window - (at + i) % self.cfg.window).min(n - i);
            each(at + i, i, run)?;
            i += run;
        }
        Ok(())
    }

    /// Tokens `first..first + n` of a part, up to `ATTENTION`, whose rows are in the window or in `b.past`.
    fn attend(&self, l: usize, part: &Part, first: usize, n: usize) -> Result<()> {
        let (gpu, c, b) = (self.gpu, self.cfg, self.b);
        let (d, eps, r, heads) = (c.n_embd, c.rms_eps, self.weights.ranks, c.heads());
        let (w, memory, rope) = (&self.weights.layers[l].attention, &self.state.layers[l], &c.ropes[l]);
        let (x, at) = (part.row + first, part.at + first);
        ops::product_q8(gpu, w.q_down, row_q8k(b.input_q8k.ptr, x, d), b.rank[0].ptr, d, r.q, n)?;
        ops::rmsnorm(gpu, b.rank[0].ptr, w.q_norm, b.rank[1].ptr, n, r.q, eps)?;
        ops::to_q8k(gpu, b.rank[1].ptr, b.rank_q8k.ptr, r.q, n)?;
        ops::product_q8(gpu, w.q_up, b.rank_q8k.ptr, b.queries.ptr, r.q, heads, n)?;
        ops::rmsnorm_heads(gpu, b.queries.ptr, n * c.n_head, c.head, eps)?;
        ops::rope(gpu, b.queries.ptr, n, c.n_head, c.head, at, rope, false)?;
        self.prepare_index(l, x, at, n)?;
        for i in 0..n {
            let at = at + i;
            let seen = (at + 1).min(c.window);
            let window = if part.n == 1 {
                memory.window.of(part.stream)
            } else {
                // the last `seen` rows up to this token's
                row(b.past.ptr, part.at.min(c.window) + first + i + 1 - seen, c.head)
            };
            let window = Seen { ptr: window, n: seen };
            let (q, y) = (row(b.queries.ptr, i, heads), row(b.heads.ptr, i, heads));
            match &memory.compressed {
                Some(rows) => {
                    let done = Seen { ptr: rows.done.of(part.stream), n: (at + 1) / c.ratios[l] };
                    let allowed = self.choose(l, part.stream, i, done.n)?;
                    ops::attention_mixed(gpu, q, window, done, allowed, w.sinks, y, c.n_head, c.head)?;
                }
                None => ops::attention(gpu, q, window, w.sinks, y, c.n_head, c.head)?,
            }
        }
        ops::rope(gpu, b.heads.ptr, n, c.n_head, c.head, at, rope, true)?;
        ops::to_q8k(gpu, b.heads.ptr, b.heads_q8k.ptr, heads, n)?;
        let low = r.out * r.groups;
        for i in 0..n {
            let (x, y) = (row_q8k(b.heads_q8k.ptr, i, heads), row(b.low.ptr, i, low));
            ops::product_q8_grouped(gpu, w.out_down, x, y, heads / r.groups, r.out, r.groups)?;
        }
        ops::to_q8k(gpu, b.low.ptr, b.low_q8k.ptr, low, n)?;
        ops::product_q8(gpu, w.out_up, b.low_q8k.ptr, row(b.output.ptr, x, d), low, d, n)
    }

    /// Whether the indexer chooses from `rows` compressed rows, or all of them are seen.
    fn indexed(&self, l: usize, rows: usize) -> bool {
        self.weights.layers[l].attention.index.is_some() && rows > self.cfg.idx_top
    }

    /// The indexer's queries for `n` tokens from row `x` of the pass on, whose first position is `at`.
    fn prepare_index(&self, l: usize, x: usize, at: usize, n: usize) -> Result<()> {
        let (gpu, c, b) = (self.gpu, self.cfg, self.b);
        let Some(w) = &self.weights.layers[l].attention.index else { return Ok(()) };
        if !self.indexed(l, (at + n) / c.ratios[l]) {
            return Ok(());
        }
        let (rank, q, values) = (self.weights.ranks.q, b.index_queries.ptr, c.idx_heads * c.idx_dim);
        ops::products_f16(gpu, w.q, b.rank[1].ptr, q, rank, values, n)?;
        ops::rope(gpu, q, n, c.idx_heads, c.idx_dim, at, &c.ropes[l], false)?;
        ops::round_index(gpu, q, n * c.idx_heads)?;
        ops::products_f16(gpu, w.heads, row(b.input.ptr, x, c.n_embd), b.index_heads.ptr, c.n_embd, c.idx_heads, n)
    }

    /// Which of `n` compressed rows token `i` of those last prepared sees: the address of a byte for each, or 0 for
    /// all.
    fn choose(&self, l: usize, stream: usize, i: usize, n: usize) -> Result<u64> {
        let (gpu, c, b) = (self.gpu, self.cfg, self.b);
        let Some(index) = self.state.layers[l].index.as_ref().filter(|_| self.indexed(l, n)) else { return Ok(0) };
        let q = row(b.index_queries.ptr, i, c.idx_heads * c.idx_dim);
        let weights = row(b.index_heads.ptr, i, c.idx_heads);
        let (rows, scores) = (index.done.of(stream), b.index_scores.ptr);
        ops::index_scores(gpu, q, weights, rows, scores, c.idx_heads, c.idx_dim, n)?;
        ops::index_mask(gpu, scores, b.allowed.ptr, n, c.idx_top)?;
        Ok(b.allowed.ptr)
    }

    /// Remember a part's positions for the compressed rows, and make those that they complete.
    fn compress(&self, l: usize, part: &Part) -> Result<()> {
        let Memory { compressed, index, .. } = &self.state.layers[l];
        let Attention { compressor, index: indexer, .. } = &self.weights.layers[l].attention;
        if let (Some(rows), Some(w)) = (compressed, compressor) {
            let keep = |x| ops::keep(self.gpu, x, x, self.cfg.head, self.cfg.ropes[l].dims, 1);
            self.collect(l, part, rows, w, self.cfg.head, keep)?;
        }
        if let (Some(rows), Some(w)) = (index, indexer) {
            self.collect(l, part, rows, &w.rows, self.cfg.idx_dim, |x| ops::round_index(self.gpu, x, 1))?;
        }
        Ok(())
    }

    fn collect(
        &self,
        l: usize,
        part: &Part,
        rows: &Rows,
        w: &Compressor,
        dim: usize,
        keep: impl Fn(u64) -> Result<()>,
    ) -> Result<()> {
        let (gpu, c, b, pool) = (self.gpu, self.cfg, self.b, rows.pool(part.stream));
        let (keys, scores, width) = (b.keys.ptr, b.key_scores.ptr, pool.width());
        for i in 0..part.n {
            if i % ATTENTION == 0 {
                let (x, n) = (row(b.input.ptr, part.row + i, c.n_embd), ATTENTION.min(part.n - i));
                ops::products_f16(gpu, w.keys, x, keys, c.n_embd, width, n)?;
                ops::products_f16(gpu, w.scores, x, scores, c.n_embd, width, n)?;
            }
            let (at, i) = (part.at + i, i % ATTENTION);
            ops::pool_store(gpu, row(keys, i, width), row(scores, i, width), w.places, &pool, at)?;
            if (at + 1).is_multiple_of(pool.ratio) {
                let to = rows.row(part.stream, at / pool.ratio);
                ops::pool_row(gpu, &pool, w.norm, to, c.rms_eps)?;
                ops::rope(gpu, to, 1, 1, dim, at + 1 - pool.ratio, &c.ropes[l], false)?;
                keep(to)?;
                if pool.overlaps() {
                    ops::pool_shift(gpu, &pool)?;
                }
            }
        }
        Ok(())
    }

    /// The experts of token `token` in a layer that chooses by it.
    fn fixed<'f>(&self, table: &'f [u16], token: u32) -> &'f [u16] {
        let k = self.cfg.n_expert_used;
        &table[token as usize * k..][..k]
    }

    fn experts(&self, store: &mut Store, l: usize, tokens: &[u32]) -> Result<()> {
        let (gpu, c, b, t) = (self.gpu, self.cfg, self.b, self.total());
        let (d, n) = (c.n_embd, c.n_expert);
        let layer = &self.weights.layers[l];
        self.enter(layer, 1)?;
        // the next layer's choice is likely close to what it would make of this layer's input
        let next = self.weights.layers.get(l + 1).map(|next| &next.router);
        let next = next.filter(|next| t <= SHORT && next.fixed.is_none());
        ops::products_f16(gpu, layer.router.scores, b.input.ptr, b.scores.ptr, d, n, t)?;
        if let Some(next) = next {
            ops::products_f16(gpu, next.scores, b.input.ptr, row(b.scores.ptr, t, n), d, n, t)?;
        }
        let scores = gpu.read::<f32>(b.scores.ptr, t * n * (1 + next.is_some() as usize))?;
        let (own, guess) = scores.split_at(t * n);
        let routes = self.route(&layer.router, own, tokens, |e| store.has(l, e));
        store.picked(l, routes.iter().map(|route| route.iter().map(|&(e, _)| e)))?;

        // as many tokens at a time as there is room for their experts, which is all of them unless memory is short
        let most = (store.capacity()[0].0 / 2).max(c.n_expert_used);
        let mut start = 0;
        while start < t {
            let mut end = start + 1;
            let mut seen = vec![false; n];
            let mut fresh = |e: u16| !std::mem::replace(&mut seen[e as usize], true);
            let mut add = |route: &Route| route.iter().filter(|&&(e, _)| fresh(e)).count();
            let mut held = add(&routes[start]);
            while end < t && (most >= n || held + c.n_expert_used <= most) {
                held += add(&routes[end]);
                end += 1;
            }
            let mut fetch = store.fetch(l, &distinct(&routes[start..end]))?;
            if start == 0 {
                if let Some(next) = next {
                    let mut guess = self.route(next, guess, tokens, |_| true);
                    guess.iter_mut().for_each(|route| route.truncate(GUESSES));
                    store.read_early(l + 1, &distinct(&guess))?;
                }
                // the GPU has this to do while the disk works
                self.shared(layer)?;
            }
            // a token's experts are added up at once, in the order of its choice, as soon as all are there
            let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (row, route) in routes[start..end].iter().enumerate() {
                route.iter().for_each(|&(e, _)| users[e as usize].push(start + row));
            }
            let mut missing: Vec<usize> = routes[start..end].iter().map(Vec::len).collect();
            let mut places = vec![[0u64; 3]; n];
            loop {
                let ready = store.next(gpu, &mut fetch, ARRIVALS)?;
                if ready.is_empty() {
                    break;
                }
                ready.iter().for_each(|&(e, place)| places[e as usize] = place);
                for &r in ready.iter().flat_map(|&(e, _)| &users[e as usize]) {
                    missing[r - start] -= 1;
                    if missing[r - start] == 0 {
                        let experts: Vec<_> = routes[r].iter().map(|&(e, w)| (places[e as usize], w)).collect();
                        let (x, y) = (row_q8k(b.input_q8k.ptr, r, d), row(b.output.ptr, r, d));
                        ops::experts(gpu, &experts, x, b.experts.ptr, b.experts_q8k.ptr, y, &layer.shape)?;
                    }
                }
            }
            store.done(gpu, l, distinct(&routes[start..end]))?;
            start = end;
        }
        ops::add(gpu, b.output.ptr, b.shared.ptr, t * d)?;
        self.leave(1)
    }

    /// The expert that every token uses.
    fn shared(&self, layer: &Layer) -> Result<()> {
        let (gpu, c, b, t) = (self.gpu, self.cfg, self.b, self.total());
        let ([gate, up, down], x, (d, ff)) = (layer.shared, b.input_q8k.ptr, (c.n_embd, c.n_ff));
        if t == 1 {
            ops::product_q8_pair(gpu, [gate, up], x, [b.gate.ptr, b.up.ptr], d, ff)?;
            ops::swiglu_q8k(gpu, b.gate.ptr, b.up.ptr, b.between.ptr, ff, layer.shape.clamp)?;
        } else {
            ops::product_q8(gpu, gate, x, b.gate.ptr, d, ff, t)?;
            ops::product_q8(gpu, up, x, b.up.ptr, d, ff, t)?;
            ops::swiglu(gpu, b.gate.ptr, b.up.ptr, b.gate.ptr, t * ff, layer.shape.clamp)?;
            ops::to_q8k(gpu, b.gate.ptr, b.between.ptr, ff, t)?;
        }
        ops::product_q8(gpu, down, b.between.ptr, b.shared.ptr, ff, d, t)
    }

    /// Choose each token's experts, or take those that its layer has for it.
    fn route(&self, router: &Router, scores: &[f32], tokens: &[u32], in_memory: impl Fn(u16) -> bool) -> Vec<Route> {
        let (c, k) = (self.cfg, self.cfg.n_expert_used);
        let margin = if self.total() <= SHORT { self.margin } else { 0.0 };
        let choose = |(logits, &token): (&[f32], &u32)| {
            let weights: Vec<f32> = logits.iter().map(|&x| softplus(x).sqrt()).collect();
            let score = |e: u16| weights[e as usize] + router.bias[e as usize];
            // of two with the same score, the first one
            let better = |a: &u16, b: &u16| score(*b).total_cmp(&score(*a)).then(a.cmp(b));
            let order = if let Some(table) = &router.fixed {
                self.fixed(table, token).to_vec()
            } else {
                let mut order: Vec<u16> = (0..c.n_expert as u16).collect();
                if margin > 0.0 {
                    order.sort_by(better);
                    let (chosen, rest) = order.split_at_mut(k);
                    let mut spare = rest.iter().copied().filter(|&e| in_memory(e)).peekable();
                    // the best two always stay
                    for e in chosen.iter_mut().skip(2).filter(|e| !in_memory(**e)) {
                        if let Some(other) = spare.next_if(|&other| score(other) >= score(*e) - margin) {
                            *e = other;
                        }
                    }
                } else if k < order.len() {
                    order.select_nth_unstable_by(k - 1, better);
                }
                order.truncate(k);
                order.sort_by(better);
                order
            };
            let sum = order.iter().map(|&e| weights[e as usize]).sum::<f32>().max(LEAST);
            order.iter().map(|&e| (e, weights[e as usize] / sum * c.expert_scale)).collect()
        };
        scores.chunks(c.n_expert).zip(tokens).map(choose).collect()
    }
}

fn softplus(x: f32) -> f32 {
    match x {
        x if x > 20.0 => x,
        x if x < -20.0 => x.exp(),
        x => x.exp().ln_1p(),
    }
}

