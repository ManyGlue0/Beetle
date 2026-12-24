//! One pass of tokens through the layers.
//!
//! The tokens of a pass come in parts: consecutive tokens of one stream. Few tokens go through the layers together. The
//! parts of a long prompt go through a layer's attention one after the other, and then through its experts together, so
//! that each expert is read from the disk once.

use anyhow::{Result, ensure};
use beetle_core::{Gguf, codecs};
use beetle_cuda::{Gpu, PerStream};
use beetle_cuda::ops::{Rows, Weights as Matrix};
use beetle_store::{Fetch, Store};

use crate::config::{Config, DELTA};
use crate::ops::{self, BATCH, BATCH_TOKENS, Experts, HYPER, LATENT, MIX, NOWHERE, SHORT, Save};
use crate::state::{ATTENTION, Memory, Scratch, State};
use crate::weights::{Delta, Dense, EMBEDDINGS, Head, Hyper, Latent, Layer, Mixer, Router, Weights};

const F32: usize = size_of::<f32>();
/// Experts of the next layer to read ahead of need, for each token of a short pass.
const GUESSES: usize = 3;

/// Consecutive tokens of a stream.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub stream: usize,
    /// The position of the first one.
    pub at: usize,
    /// The row of the first one in the pass. The parts are in the order of their rows, without gaps.
    pub row: usize,
    /// At most a chunk.
    pub n: usize,
    /// Save the recurrent state after the first token, to be able to take back the second.
    pub save: bool,
}

/// Parts that go through every operation together: their first row and number of rows.
struct Span<'a> {
    row: usize,
    t: usize,
    parts: &'a [Part],
}

/// How experts are chosen and added up.
#[derive(Clone, Copy, Debug, Default)]
pub struct Routing {
    /// In a short pass, an expert that would have to be read gives way to one in memory whose score is lower by no more
    /// than this. 0 leaves the choice to the model.
    pub margin: f32,
    /// Add up in the same order every time, so that runs repeat to the bit.
    pub ordered: bool,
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
    pub routing: Routing,
    pub parts: &'a [Part],
}

impl<'a> Pass<'a> {
    /// The tokens of all parts.
    pub fn rows(&self) -> usize {
        self.parts.last().map_or(0, |p| p.row + p.n)
    }

    fn spans(&self) -> Vec<Span<'a>> {
        let span = |parts: &'a [Part]| {
            let (first, last) = (parts[0], parts[parts.len() - 1]);
            Span { row: first.row, t: last.row + last.n - first.row, parts }
        };
        if self.rows() <= SHORT { vec![span(self.parts)] } else { self.parts.chunks(1).map(span).collect() }
    }

    /// Where row `row` of a buffer with `n` values per row starts.
    fn row(buffer: u64, row: usize, n: usize) -> u64 {
        buffer + (row * n * F32) as u64
    }

    fn product(&self, w: &Matrix, x: u64, y: u64, t: usize) -> Result<()> {
        ops::product(self.gpu, w, Rows { ptr: x, stride: w.k }, Rows { ptr: y, stride: w.n }, t, false)
    }

    fn norm(&self, x: u64, w: u64, y: u64, t: usize, n: usize) -> Result<()> {
        ops::rmsnorm(self.gpu, x, w, y, t, n, self.cfg.rms_eps)
    }

    /// The embeddings of `tokens` as rows at `to`.
    fn embed(&self, tokens: &[u32], to: u64) -> Result<()> {
        let table = self.model.require(EMBEDDINGS)?;
        let (data, size, d) = (self.model.data(table), table.row_bytes(), self.cfg.n_embd);
        ensure!(tokens.iter().all(|&t| (t as usize) < table.n_rows()), "a token is outside the vocabulary");
        let ranges: Vec<_> = tokens.iter().map(|&t| (t as usize * size, size)).collect();
        // rows that are not in RAM are read at the same time
        self.model.prefetch(table, &ranges);
        let mut values = Vec::with_capacity(tokens.len() * d);
        for (start, size) in ranges {
            codecs::dequant_row_into(table.ty.id(), &data[start..start + size], d, &mut values);
        }
        self.gpu.write(to, &values)
    }

    /// Read `tokens`, those of all parts, through the trunk. The normed states after them are then in `b.output`.
    pub fn trunk(&self, store: &mut Store, tokens: &[u32]) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        ensure!(tokens.len() == self.rows() && tokens.len() <= b.most, "a pass of {} tokens", tokens.len());
        let spans = self.spans();
        let streams = |row| Self::row(b.streams.ptr, row, HYPER * d);
        for span in &spans {
            self.embed(&tokens[span.row..span.row + span.t], b.x.ptr)?;
            ops::hyper_expand(self.gpu, b.x.ptr, streams(span.row), span.t, d)?;
        }
        for l in 0..self.cfg.n_layer {
            self.layer(store, l, &spans)?;
        }
        store.advance(tokens.len());
        for span in &spans {
            ops::hyper_mean(self.gpu, streams(span.row), b.x.ptr, span.t, d)?;
            self.norm(b.x.ptr, self.weights.norm, Self::row(b.output.ptr, span.row, d), span.t, d)?;
        }
        Ok(())
    }

    /// The layer that drafts reads the state after each token, a row of `b.output`, with the token that follows it, one
    /// of `next`. The states it leaves are in `b.streams`, a row of `n_embd` values each.
    pub fn draft(&self, store: &mut Store, head: &Head, next: &[u32]) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        ensure!(next.len() == self.rows() && next.len() <= b.most, "a pass of {} tokens", next.len());
        let spans = self.spans();
        for span in &spans {
            let (embeddings, states) = (b.wide[0].ptr, b.wide[1].ptr);
            self.embed(&next[span.row..span.row + span.t], embeddings)?;
            self.norm(embeddings, head.embedding_norm, embeddings, span.t, d)?;
            self.norm(Self::row(b.output.ptr, span.row, d), head.state_norm, states, span.t, d)?;
            let rows = |ptr| Rows { ptr, stride: d };
            // the trunk is done with the streams, so there is room for the input of this layer
            let to = rows(Self::row(b.streams.ptr, span.row, d));
            ops::product(self.gpu, &head.from_embedding, rows(embeddings), to, span.t, false)?;
            ops::product(self.gpu, &head.from_state, rows(states), to, span.t, true)?;
        }
        self.layer(store, self.cfg.n_layer, &spans)
    }

    fn layer(&self, store: &mut Store, l: usize, spans: &[Span]) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        let layer = self.weights.layer(l);
        let input = |row| Self::row(b.input.ptr, row, d);
        let output = |row| Self::row(b.output.ptr, row, d);
        let total = self.rows();
        let mut routes: Vec<Route> = Vec::new();
        let mut known = vec![false; self.cfg.n_expert];
        let mut fetch = None;
        for (i, span) in spans.iter().enumerate() {
            let &Span { row, t, parts } = span;
            self.enter(layer, 0, span)?;
            for part in parts {
                let (x, y) = (input(part.row), output(part.row));
                match &layer.mixer {
                    Mixer::Delta(w) => self.delta(&self.state.layers[l], w, part, x, y)?,
                    Mixer::Latent(w) => self.latent(&self.state.layers[l], w, part, x, y)?,
                }
            }
            self.leave(layer, span)?;
            self.enter(layer, 1, span)?;
            let Some(router) = &layer.router else {
                self.dense(&layer.dense, input(row), output(row), t)?;
                self.leave(layer, span)?;
                continue;
            };
            // the next layer's choice is likely close to what it would make of this layer's input
            let next = self.weights.layers.get(l + 1).and_then(|next| next.router.as_ref());
            let next = next.filter(|_| total <= SHORT && l < self.cfg.n_layer);
            let scores = self.scores(router, next, input(row), t)?;
            let (own, guess) = scores.split_at(t * self.cfg.n_expert);
            let own = self.route(router, own, |e| store.has(l, e));
            let fresh = |routes: &[Route]| {
                let mut ids: Vec<u16> = routes.iter().flatten().map(|&(e, _)| e).collect();
                ids.sort_unstable();
                ids.dedup();
                ids
            };
            store.picked(l, own.iter().map(|route| route.iter().map(|&(e, _)| e)))?;
            let mut ids = fresh(&own);
            routes.extend(own);
            if i + 1 == spans.len() {
                fetch = Some(store.fetch(l, &fresh(&routes))?);
            } else {
                // read them while the GPU works on the other spans
                ids.retain(|&e| !std::mem::replace(&mut known[e as usize], true));
                store.read_early(l, &ids)?;
            }
            if let Some(next) = next {
                let mut guess = self.route(next, guess, |_| true);
                guess.iter_mut().for_each(|route| route.truncate(GUESSES));
                store.read_early(l + 1, &fresh(&guess))?;
            }
            self.dense(&layer.dense, input(row), output(row), t)?;
        }
        if let (Some(router), Some(fetch)) = (&layer.router, fetch) {
            self.experts(store, l, router, &routes, fetch)?;
            for span in spans {
                self.leave(layer, span)?;
            }
        }
        Ok(())
    }

    /// The input of part `part` of a layer: what is in the streams, normed.
    fn enter(&self, layer: &Layer, part: usize, &Span { row, t, .. }: &Span) -> Result<()> {
        let (b, c, d) = (self.b, self.cfg, self.cfg.n_embd);
        let (norm, input) = ([layer.mixer_norm, layer.dense_norm][part], Self::row(b.input.ptr, row, d));
        let Some(hyper) = &layer.hyper else {
            return self.norm(Self::row(b.streams.ptr, row, d), norm, input, t, d);
        };
        let Hyper { mix, learned } = &hyper[part];
        let streams = Self::row(b.streams.ptr, row, HYPER * d);
        self.norm(streams, 0, b.flat.ptr, t, HYPER * d)?;
        self.product(mix, b.flat.ptr, b.mixes.ptr, t)?;
        let (to, x) = (Self::row(b.mix.ptr, row, MIX), b.x.ptr);
        ops::hyper_pre(self.gpu, streams, b.mixes.ptr, *learned, to, x, t, d, c.hyper_eps, c.hyper_iterations)?;
        self.norm(x, norm, input, t, d)
    }

    /// Add the output of the part entered last to the streams.
    fn leave(&self, layer: &Layer, &Span { row, t, .. }: &Span) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        let output = Self::row(b.output.ptr, row, d);
        if layer.hyper.is_none() {
            return ops::axpy(self.gpu, Self::row(b.streams.ptr, row, d), output, 1.0, t * d);
        }
        let streams = Self::row(b.streams.ptr, row, HYPER * d);
        ops::hyper_post(self.gpu, streams, output, Self::row(b.mix.ptr, row, MIX), t, d)
    }

    fn delta(&self, memory: &Memory, w: &Delta, part: &Part, x: u64, y: u64) -> Result<()> {
        let Memory::Delta { state, conv, before } = memory else { unreachable!("a layer's memory is of its kind") };
        let (gpu, c, b, t, s) = (self.gpu, self.cfg, self.b, part.n, part.stream);
        let (heads, n) = (c.n_head, c.delta());
        let before = before.as_ref().filter(|_| part.save).map(|(state, conv)| (state.of(s), conv.of(s)));
        let [q, k, v, gate] = [0, 1, 2, 3].map(|i| b.wide[i].ptr);
        let [low, beta, _] = [0, 1, 2].map(|i| b.small[i].ptr);
        for (i, (weights, to)) in [(&w.q, q), (&w.k, k), (&w.v, v)].into_iter().enumerate() {
            self.product(weights, x, to, t)?;
            let place = |all| Self::row(all, i, n * (c.conv - 1));
            let save = before.map_or(NOWHERE, |(_, conv)| Save { token: 0, to: place(conv) });
            ops::conv(gpu, to, place(conv.of(s)), w.conv[i], to, t, n, c.conv, save)?;
        }
        ops::l2norm(gpu, q, q, t * heads, DELTA, 1e-6, 1.0 / (DELTA as f32).sqrt())?;
        ops::l2norm(gpu, k, k, t * heads, DELTA, 1e-6, 1.0)?;
        let low_rank = |[down, up]: &[Matrix; 2], to| {
            self.product(down, x, low, t)?;
            self.product(up, low, to, t)
        };
        low_rank(&w.keep, gate)?;
        ops::delta_gate(gpu, gate, w.keep_bias, w.keep_scale, gate, t * n, DELTA, heads, c.gate_low)?;
        self.product(&w.beta, x, beta, t)?;
        let save = before.map_or(NOWHERE, |(state, _)| Save { token: 0, to: state });
        ops::delta(gpu, state.of(s), ops::Delta { q, k, v, gate, beta }, v, t, heads, save)?;
        low_rank(&w.gate, gate)?;
        ops::rmsnorm_gated(gpu, v, w.norm, gate, v, t * heads, DELTA, c.rms_eps)?;
        self.product(&w.out, v, y, t)
    }

    fn latent(&self, memory: &Memory, w: &Latent, part: &Part, x: u64, y: u64) -> Result<()> {
        let Memory::Latent { latents, scales, pools, ring_keys, ring_gates } = memory else {
            unreachable!("a layer's memory is of its kind")
        };
        let (gpu, c, b, s) = (self.gpu, self.cfg, self.b, part.stream);
        let (at, t, heads) = (part.at, part.n, c.n_head);
        ensure!(at + t <= self.state.shape.positions, "position {} is past the context", at + t);
        let [low, q_low, latent] = [0, 1, 2].map(|i| b.small[i].ptr);
        let [q, keys, wanted, values] = [0, 1, 2, 3].map(|i| b.wide[i].ptr);
        self.product(&w.q_down, x, low, t)?;
        self.norm(low, w.q_norm, q_low, t, c.q_rank)?;
        self.product(&w.q_up, q_low, q, t)?;

        self.product(&w.latent, x, latent, t)?;
        self.norm(latent, w.latent_norm, latent, t, LATENT)?;
        // as many bytes per position in each
        let place = |all: &PerStream| all.of(s) + (at * (all.part / self.state.shape.positions)) as u64;
        match scales {
            Some(scales) => ops::to_q8(gpu, latent, place(latents), place(scales), t * LATENT)?,
            None => ops::to_f16(gpu, latent, place(latents), t * LATENT)?,
        }

        let i = &w.index;
        let gates = Self::row(keys, t, c.idx_dim);
        self.product(&i.k, x, keys, t)?;
        ops::layernorm(gpu, keys, i.k_norm, i.k_bias, keys, t, c.idx_dim, 1e-6)?;
        self.product(&i.gate, x, gates, t)?;
        let index = ops::Pools {
            pools: pools.of(s),
            ring_keys: ring_keys.of(s),
            ring_gates: ring_gates.of(s),
            positions: i.positions,
            dim: c.idx_dim,
            pool: c.idx_pool,
        };
        ops::index_pool(gpu, index, keys, gates, at, t)?;
        // up to that many pools, every position is attended to
        let top = c.idx_top / c.idx_pool;
        let choose = (at + t) / c.idx_pool > top;
        let pool_weights = low;
        if choose {
            self.product(&i.q, q_low, wanted, t)?;
            self.product(&i.heads, x, pool_weights, t)?;
        }
        let head_rows = |ptr, first, n: usize| Rows { ptr: Self::row(ptr, first, heads * n), stride: heads * n };
        for first in (0..t).step_by(ATTENTION) {
            let (at, n) = (at + first, ATTENTION.min(t - first));
            let scores = Rows { ptr: b.pool_scores.ptr, stride: self.state.shape.positions / c.idx_pool + 1 };
            if choose {
                let wanted = Self::row(wanted, first, c.idx_heads * c.idx_dim);
                let pool_weights = Self::row(pool_weights, first, c.idx_heads);
                let scale = 1.0 / (c.idx_dim as f32).sqrt();
                ops::index_score(gpu, index, wanted, pool_weights, scores, at, n, c.idx_heads, scale)?;
            }
            let stride = Scratch::stride(c);
            let chosen = ops::Selection {
                ids: Self::row(b.selected.ptr, first, stride),
                stride,
                count: Self::row(b.counts.ptr, first, 1),
            };
            ops::index_select(gpu, scores, chosen, at, n, c.idx_pool, top, self.routing.ordered)?;
            let (queries, attended) = (head_rows(b.queries.ptr, 0, LATENT), head_rows(b.attended.ptr, 0, LATENT));
            ops::product_heads(gpu, &w.k_up, heads, head_rows(q, first, c.head_k), c.head_k, queries, LATENT, n)?;
            let (scales, scale) = (scales.as_ref().map_or(0, |all| all.of(s)), 1.0 / (c.head_k as f32).sqrt());
            let (to, partial) = (attended.ptr, b.partial.ptr);
            ops::latent(gpu, queries.ptr, latents.of(s), scales, chosen, scale, to, partial, n, heads)?;
            let values = head_rows(values, first, c.head_v);
            ops::product_heads(gpu, &w.v_up, heads, attended, LATENT, values, c.head_v, n)?;
        }
        self.product(&w.out, values, y, t)
    }

    fn dense(&self, w: &Dense, x: u64, y: u64, t: usize) -> Result<()> {
        let (gate, up) = (self.b.wide[0].ptr, self.b.wide[1].ptr);
        self.product(&w.gate, x, gate, t)?;
        self.product(&w.up, x, up, t)?;
        ops::swiglu(self.gpu, gate, up, gate, t * w.gate.n, w.clamp)?;
        self.product(&w.down, gate, y, t)
    }

    /// What a layer's router, and the next one's after it, say to `t` rows of `x`. This waits for the GPU.
    fn scores(&self, router: &Router, next: Option<&Router>, x: u64, t: usize) -> Result<Vec<f32>> {
        let (to, n) = (self.b.scores.ptr, self.cfg.n_expert);
        self.product(&router.scores, x, to, t)?;
        if let Some(next) = next {
            self.product(&next.scores, x, Self::row(to, t, n), t)?;
        }
        self.gpu.read(to, t * n * (1 + next.is_some() as usize))
    }

    /// Choose each token's experts.
    fn route(&self, router: &Router, scores: &[f32], in_memory: impl Fn(u16) -> bool) -> Vec<Route> {
        let (c, k) = (self.cfg, self.cfg.n_expert_used);
        let margin = if self.rows() <= SHORT { self.routing.margin } else { 0.0 };
        let choose = |logits: &[f32]| {
            let weights: Vec<f32> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
            let score = |e: u16| weights[e as usize] + router.bias[e as usize];
            let better = |a: &u16, b: &u16| score(*b).total_cmp(&score(*a));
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
            let sum = if c.expert_norm { order.iter().map(|&e| weights[e as usize]).sum::<f32>() + 1e-20 } else { 1.0 };
            order.iter().map(|&e| (e, weights[e as usize] / sum * c.expert_scale)).collect()
        };
        scores.chunks(c.n_expert).map(choose).collect()
    }

    /// Add the routed experts to `b.output`, in the order they get into VRAM. `routes` are those of all rows.
    fn experts(
        &self,
        store: &mut Store,
        l: usize,
        router: &Router,
        routes: &[Route],
        mut fetch: Fetch,
    ) -> Result<()> {
        let (gpu, b, d, ordered) = (self.gpu, self.b, self.cfg.n_embd, self.routing.ordered);
        let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.cfg.n_expert];
        for (row, route) in routes.iter().enumerate() {
            route.iter().for_each(|&(e, weight)| groups[e as usize].push((row, weight)));
        }
        if routes.len() <= if ordered { BATCH_TOKENS } else { SHORT } {
            loop {
                let mut ready = store.next(gpu, &mut fetch, BATCH)?;
                while ordered && !ready.is_empty() {
                    let more = store.next(gpu, &mut fetch, BATCH)?;
                    if more.is_empty() {
                        ready.sort_unstable();
                        break;
                    }
                    ready.extend(more);
                }
                if ready.is_empty() {
                    return Ok(());
                }
                for rows in (0..routes.len()).step_by(BATCH_TOKENS) {
                    self.fused(router, &ready, &groups, rows, BATCH_TOKENS.min(routes.len() - rows))?;
                }
                store.done(gpu, l, ready.iter().map(|&(e, _)| e))?;
            }
        }

        // the rows of all experts in one table, and where each expert's start
        let rows: Vec<(usize, f32)> = groups.iter().flatten().copied().collect();
        let mut starts = Vec::with_capacity(groups.len());
        groups.iter().fold(0, |start, group| {
            starts.push(start);
            start + group.len()
        });
        gpu.write(b.ids.ptr, &rows.iter().map(|&(row, _)| row as i32).collect::<Vec<_>>())?;
        gpu.write(b.weights.ptr, &rows.iter().map(|&(_, weight)| weight).collect::<Vec<_>>())?;
        let apart = b.apart.as_ref().filter(|_| ordered);
        let (total, bytes) = (routes.len(), routes.len() * d * F32);
        let (sum, sum_ids) = match apart {
            Some(apart) => {
                // instead of its token's row, one for the token and the expert's rank
                ensure!(total <= b.chunk, "{total} tokens are too many to add up in order");
                gpu.clear_at(apart.ptr, self.cfg.n_expert_used * bytes)?;
                let rank = |e: usize, row: usize| routes[row].iter().position(|&(other, _)| other as usize == e);
                let place = |(e, &(row, _)): (usize, &(usize, f32))| (rank(e, row).unwrap_or(0) * total + row) as i32;
                let each = groups.iter().enumerate().flat_map(|(e, group)| group.iter().map(move |row| (e, row)));
                gpu.write(b.selected.ptr, &each.map(place).collect::<Vec<_>>())?;
                (apart.ptr, b.selected.ptr)
            }
            None => (b.output.ptr, b.ids.ptr),
        };
        loop {
            let ready = store.next(gpu, &mut fetch, 1)?;
            let Some(&(e, places)) = ready.first() else { break };
            let (start, n) = (starts[e as usize], groups[e as usize].len());
            for first in (start..start + n).step_by(b.chunk) {
                let n = b.chunk.min(start + n - first);
                self.expert(router, places, n, Self::row(b.ids.ptr, first, 1))?;
                let (ids, weights) = (Self::row(sum_ids, first, 1), Self::row(b.weights.ptr, first, 1));
                ops::scatter_add(gpu, sum, ids, weights, b.expert_out.ptr, n, d)?;
            }
            store.done(gpu, l, [e])?;
        }
        if apart.is_some() {
            for rank in 1..self.cfg.n_expert_used {
                ops::axpy(gpu, sum, Self::row(sum, rank * total, d), 1.0, total * d)?;
            }
            ops::axpy(gpu, b.output.ptr, sum, 1.0, total * d)?;
        }
        Ok(())
    }

    /// The experts in VRAM for `t` rows from `row` on, all in one launch.
    fn fused(
        &self,
        router: &Router,
        ready: &[(u16, [u64; 3])],
        groups: &[Vec<(usize, f32)>],
        row: usize,
        t: usize,
    ) -> Result<()> {
        let (b, d) = (self.b, self.cfg.n_embd);
        let (x, y) = (Self::row(b.input.ptr, row, d), Self::row(b.output.ptr, row, d));
        let mut batch = Experts::default();
        let run = |batch: &Experts| {
            ops::experts(self.gpu, batch, router.shape, x, b.expert_gate.ptr, y, t, router.clamp)
        };
        for &(e, places) in ready {
            let mut weights = [0.0; BATCH_TOKENS];
            let mut any = false;
            for &(r, weight) in groups[e as usize].iter().filter(|(r, _)| (row..row + t).contains(r)) {
                (weights[r - row], any) = (weight, true);
            }
            if !any {
                continue;
            }
            if batch.is_full() {
                run(&batch)?;
                batch = Experts::default();
            }
            batch.push(places, weights);
        }
        if batch.n > 0 { run(&batch) } else { Ok(()) }
    }

    /// One expert for the `n` rows in the table at `ids`.
    fn expert(&self, router: &Router, [gate, up, down]: [u64; 3], n: usize, ids: u64) -> Result<()> {
        let (gpu, b, s) = (self.gpu, self.b, router.shape);
        let first = |ptr| Matrix { ptr, fmt: s.gate_up, n: s.ff, k: s.embd };
        ops::gather(gpu, b.input.ptr, ids, b.expert_in.ptr, n, s.embd)?;
        self.product(&first(gate), b.expert_in.ptr, b.expert_gate.ptr, n)?;
        self.product(&first(up), b.expert_in.ptr, b.expert_up.ptr, n)?;
        ops::swiglu(gpu, b.expert_gate.ptr, b.expert_up.ptr, b.expert_gate.ptr, n * s.ff, router.clamp)?;
        self.product(&Matrix { ptr: down, fmt: s.down, n: s.embd, k: s.ff }, b.expert_gate.ptr, b.expert_out.ptr, n)
    }
}
