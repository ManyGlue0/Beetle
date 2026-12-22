//! The way forward. What is computed on the way stays in the room, where the way back finds it.

use anyhow::Result;
use monopoly_cuda::args;

use super::Trainer;
use super::ops::{Clip, Heads, Matrix, Plain, Product};
use super::order::Visit;
use super::room::{BF16, F32, GROUP, LOGITS, SINK};
use crate::config::{CHOSEN, EXPERT, HEAD, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, TAPS, WIDTH};

/// The matrices of a layer's attention.
pub struct Attention {
    pub q: Matrix,
    pub r: Matrix,
    pub gate: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub out: Matrix,
    pub sink: Matrix,
    /// What makes the taps for keys and values, in the layers without a window.
    pub taps: Option<[Matrix; 2]>,
}

/// The attention's inputs for queries, keys and values: some visits use one for all three.
pub struct Inputs {
    /// Before and after the gates.
    pub a: [u64; 3],
    pub gated: [u64; 3],
    /// Weights of the norms.
    pub norms: [u64; 3],
    /// How many there are after the norm, and which of them each uses.
    pub count: usize,
    pub normed: [usize; 3],
}

impl Trainer {
    pub fn attention(&self, layer: usize) -> Attention {
        let w = &self.weights.layers[layer];
        let relative = HEADS * RELATIVE;
        let (r, gate) = match &w.queries[..] {
            [all] => (Matrix::of(all, QUERIES, relative), Matrix::of(all, QUERIES + relative, QUERIES)),
            each => (Matrix::of(&each[1], 0, relative), Matrix::of(&each[2], 0, QUERIES)),
        };
        let small = if w.small_f32 { Plain::F32 } else { Plain::BF16 };
        let taps = |m: &monopoly_cuda::DevBuf| Matrix::plain(m.ptr, small, HEADS_KV * TAPS, WIDTH);
        Attention {
            q: Matrix::of(&w.queries[0], 0, QUERIES),
            r,
            gate,
            k: Matrix::of(&w.k, 0, KV),
            v: Matrix::of(&w.v, 0, KV),
            out: Matrix::of(&w.out, 0, WIDTH),
            sink: Matrix::plain(w.sink.ptr, small, HEADS, WIDTH),
            taps: w.k_taps.as_ref().zip(w.v_taps.as_ref()).map(|(k, v)| [taps(k), taps(v)]),
        }
    }

    pub fn inputs(&self, v: &Visit) -> Inputs {
        let (w, room) = (&self.weights.layers[v.layer], &self.room);
        let sliding = self.cfg.sliding[v.layer];
        let one = sliding || v.layer == 0;
        let a = [0, 1, 2].map(|j| self.nth(room.a, if one { 0 } else { j }));
        let gated = if v.earlier.is_some() { [0, 1, 2].map(|j| self.nth(room.gated, j)) } else { a };
        let n = &w.norms;
        let norms = [&n.q, &n.k, &n.v].map(|own| own.as_ref().or(n.all.as_ref()).map_or(0, |b| b.ptr));
        let shared = sliding && v.earlier.is_none();
        let (count, normed) = if shared { (1, [0; 3]) } else { (3, [0, 1, 2]) };
        Inputs { a, gated, norms, count, normed }
    }

    /// Where a value per tap for keys and values starts among those of the sink.
    pub fn taps(&self, sink: u64, layer: usize) -> [u64; 2] {
        if self.cfg.sliding[layer] {
            return [0; 2];
        }
        [0, 1].map(|i| sink + ((HEADS + i * HEADS_KV * TAPS) * F32) as u64)
    }

    /// The gates of a looped layer: the low rank, how much to add, and how much to forget.
    pub fn gates(&self, layer: usize, j: usize) -> [Matrix; 3] {
        let w = self.weights.layers[layer].looped.as_ref().expect("a looped layer has gates");
        let rank = self.cfg.gate_rank;
        [
            Matrix::plain(w.down[j].ptr, Plain::F16, rank, 2 * WIDTH),
            Matrix::plain(w.gain[j].ptr, Plain::F16, WIDTH, rank),
            Matrix::plain(w.forget[j].ptr, Plain::F16, WIDTH, rank),
        ]
    }

    /// How queries, keys and relative positions are normed.
    pub fn clips(&self, layer: usize) -> [Clip; 3] {
        let (w, cfg) = (&self.weights.layers[layer], &self.cfg);
        let scales = if cfg.sliding[layer] { 0 } else { self.room.scales };
        [
            Clip { weights: w.q_clip.ptr, limit: cfg.clip_qk, scales, heads: HEADS, n: HEAD },
            Clip { weights: 0, limit: cfg.clip_qk, scales: 0, heads: HEADS_KV, n: HEAD },
            Clip { weights: w.relative_clip.ptr, limit: cfg.clip_relative, scales, heads: HEADS, n: RELATIVE },
        ]
    }

    /// Kept rows by number.
    pub fn rows(&self, all: &[usize]) -> Vec<u64> {
        all.iter().map(|&n| self.row(n)).collect()
    }

    /// The query with which a looped layer looks at the pass before.
    pub fn earlier_query(&self, layer: usize) -> u64 {
        self.weights.layers[layer].looped.as_ref().expect("a looped layer has a query").query.ptr
    }

    /// The embeddings, then every visit.
    pub fn forward(&self) -> Result<()> {
        let (room, w) = (&self.room, &self.weights);
        let args = args![room.tokens, w.embeddings.ptr(), w.embeddings_format as i32, WIDTH as i32, room.g1];
        self.gpu.launch("tr_embed", self.t, 128, args)?;
        self.norm(room.g1, w.embeddings_norm.ptr, self.row(0), self.t, WIDTH)?;
        self.order.visits.iter().try_for_each(|v| self.visit(v, false))
    }

    /// One visit. `again`: on the way back, when its output and the experts it chose are there already.
    pub fn visit(&self, v: &Visit, again: bool) -> Result<()> {
        let (room, w, t) = (&self.room, &self.weights.layers[v.layer], self.t);
        let (n, x) = (t * WIDTH, self.row(v.input));
        let sliding = self.cfg.sliding[v.layer];
        let m = self.attention(v.layer);
        let inputs = self.inputs(v);

        if let Some(earlier) = &v.earlier {
            self.mix(&self.rows(earlier), self.earlier_query(v.layer), 4, room.message)?;
        }
        match &w.attention_query {
            Some(query) if v.layer > 0 => {
                let mut rows = self.rows(&v.blocks);
                rows.push(x);
                self.mix(&rows, query.ptr, if sliding { 1 } else { 3 }, room.a)?;
            }
            _ => self.copy(x, room.a)?,
        }
        if v.earlier.is_some() {
            for j in 0..3 {
                self.gate(v.layer, j, inputs.a[j], inputs.gated[j])?;
            }
        }
        for j in 0..inputs.count {
            let to = self.nth(room.normed, j);
            self.norm(inputs.gated[j], inputs.norms[j], to, t, WIDTH)?;
            self.convert((to, WIDTH), (self.nth_b(room.normed_b, j), WIDTH), t, WIDTH)?;
        }

        let [for_q, for_k, for_v] = inputs.normed.map(|j| self.nth_b(room.normed_b, j));
        self.times(for_q, &m.q, room.q, QUERIES)?;
        self.adapt(v.layer, 0, for_q, room.q)?;
        self.times(for_q, &m.r, room.r, HEADS * RELATIVE)?;
        self.times(for_q, &m.gate, room.gate, QUERIES)?;
        self.times(for_q, &m.sink, room.sink, SINK)?;
        self.times(for_k, &m.k, room.k, KV)?;
        self.adapt(v.layer, 1, for_k, room.k)?;
        self.times(for_v, &m.v, room.v, KV)?;
        self.adapt(v.layer, 2, for_v, room.v)?;
        let taps = self.taps(room.sink, v.layer);
        if let Some([k, v]) = &m.taps {
            self.times(for_k, k, taps[0], SINK)?;
            self.times(for_v, v, taps[1], SINK)?;
        }
        self.conv(room.k, w.k_conv.ptr, (taps[0], HEADS_KV), room.k_conv, KV)?;
        self.conv(room.v, w.v_conv.ptr, (taps[1], HEADS_KV), room.v_conv, KV)?;
        let [clip_q, clip_k, clip_r] = self.clips(v.layer);
        self.clip(&clip_q, room.q, room.q_normed)?;
        self.clip(&clip_k, room.k_conv, room.k_normed)?;
        self.norm(room.v_conv, 0, room.v_normed, t * HEADS_KV, HEAD)?;
        self.clip(&clip_r, room.r, room.r_normed)?;
        self.convert((room.q_normed, QUERIES), (room.q_b, QUERIES), t, QUERIES)?;
        self.convert((room.k_normed, KV), (room.k_b, KV), t, KV)?;
        self.convert((room.v_normed, KV), (room.v_b, KV), t, KV)?;

        for z in 0..HEADS_KV {
            self.probabilities(v.layer, z)?;
            self.product(&Product {
                turned: (false, true),
                a: room.shares,
                b: room.v_b + (z * HEAD * BF16) as u64,
                c: room.o + (z * GROUP * HEAD * F32) as u64,
                m: t,
                n: HEAD,
                k: t,
                lda: t,
                ldb: KV,
                ldc: QUERIES,
                scale: 1.0,
                keep: 0.0,
                heads: Heads { count: GROUP, steps: [t * t, 0, HEAD], mode: 2, window: self.window(v.layer), parts: 1 },
            })?;
        }
        let n_gate = t * QUERIES;
        let args = args![room.o, room.gate, room.o_gated, n_gate as i64];
        self.gpu.launch("tr_gate_f", n_gate.div_ceil(256), 256, args)?;
        self.convert((room.o_gated, QUERIES), (room.o_b, QUERIES), t, QUERIES)?;
        self.times(room.o_b, &m.out, room.projected, WIDTH)?;
        self.adapt(v.layer, 3, room.o_b, room.projected)?;
        self.conv(room.projected, w.attention_conv.ptr, (0, 1), room.attended, WIDTH)?;

        if v.starts {
            self.copy(room.attended, room.middle)?;
        } else {
            self.copy(x, room.middle)?;
            self.add(room.middle, room.attended, n)?;
        }
        let mut rows = self.rows(&v.blocks);
        if v.starts {
            rows.push(x);
        }
        rows.push(room.middle);
        self.mix(&rows, w.experts_query.ptr, 1, room.f)?;
        if v.earlier.is_some() {
            self.gate(v.layer, 3, room.f, room.f_gated)?;
        }
        self.norm(self.experts_input(v), w.experts_norm.ptr, room.f_normed, t, WIDTH)?;
        self.experts_forward(v, again)?;
        if again {
            return Ok(());
        }
        let out = self.row(v.output);
        self.conv(room.y, w.experts_conv.ptr, (0, 1), out, WIDTH)?;
        self.add(out, room.middle, n)
    }

    /// What goes into the norm before the experts.
    pub fn experts_input(&self, v: &Visit) -> u64 {
        if v.earlier.is_some() { self.room.f_gated } else { self.room.f }
    }

    /// Scores and probabilities of the query heads that use head `z` of the keys.
    pub fn probabilities(&self, layer: usize, z: usize) -> Result<()> {
        let (room, t) = (&self.room, self.t);
        let window = self.window(layer);
        self.product(&Product {
            turned: (false, false),
            a: room.q_b + (z * GROUP * HEAD * BF16) as u64,
            b: room.k_b + (z * HEAD * BF16) as u64,
            c: room.scores,
            m: t,
            n: t,
            k: HEAD,
            lda: QUERIES,
            ldb: KV,
            ldc: t,
            scale: 1.0 / (HEAD as f32).sqrt(),
            keep: 0.0,
            heads: Heads { count: GROUP, steps: [HEAD, 0, t * t], mode: 1, window, parts: 1 },
        })?;
        let (first, heads, tokens) = ((z * GROUP) as i32, HEADS as i32, t as i32);
        let (window, distances) = (window as i32, self.cfg.distances as i32);
        let bias = self.weights.layers[layer].relative_bias.ptr;
        let args = args![room.r_normed, bias, first, heads, window, distances, tokens, room.bias];
        self.gpu.launch("tr_relbias", (t, GROUP), 128, args)?;
        self.gpu.launch("tr_attn_soft", (t.div_ceil(8), GROUP), 256, args![
            room.scores, room.bias, room.sink, SINK as i32, window, distances, tokens, heads, room.shares,
            room.sink_shares, first,
        ])
    }

    /// Gate `j` of a looped layer: forget some of the input, and add some of the message.
    fn gate(&self, layer: usize, j: usize, x: u64, out: u64) -> Result<()> {
        let (room, t, rank) = (&self.room, self.t, self.cfg.gate_rank);
        let [down, gain, forget] = self.gates(layer, j);
        let message = self.nth(room.message, j);
        let (to_forget, to_gain) = (self.nth(room.forget, j), self.nth(room.gain, j));
        let low = room.low + (j * self.longest * rank * F32) as u64;
        self.norm(x, 0, room.g1, t, WIDTH)?;
        self.convert((room.g1, WIDTH), (room.both, 2 * WIDTH), t, WIDTH)?;
        self.norm(message, 0, room.g1, t, WIDTH)?;
        self.convert((room.g1, WIDTH), (room.both + (WIDTH * BF16) as u64, 2 * WIDTH), t, WIDTH)?;
        self.times(room.both, &down, low, rank)?;
        self.convert((low, rank), (room.low_b, rank), t, rank)?;
        self.times(room.low_b, &forget, to_forget, WIDTH)?;
        self.times(room.low_b, &gain, to_gain, WIDTH)?;
        let n = t * WIDTH;
        self.gpu.launch("tr_ctrl_f", n.div_ceil(256), 256, args![x, message, to_forget, to_gain, out, n as i64])
    }

    /// Which experts each token chose in a visit.
    pub fn chosen(&self, v: &Visit) -> u64 {
        self.room.chosen + (v.slot * self.longest * CHOSEN * 4) as u64
    }

    fn experts_forward(&self, v: &Visit, again: bool) -> Result<()> {
        let (room, cfg, t) = (&self.room, &self.cfg, self.t);
        let w = &self.weights.layers[v.layer];
        let (width, experts, used, half) = (WIDTH as i32, cfg.n_expert as i32, CHOSEN as i32, EXPERT as i32);
        self.gpu.launch("tr_router_f", t, 256, args![room.f_normed, w.router.ptr, room.router, width, experts])?;
        let (chosen, n) = (self.chosen(v), self.n_choices());
        let bias = w.router_bias.as_ref().map_or(0, |b| b.ptr);
        self.gpu.launch("tr_topk", t.div_ceil(8), 256, args![
            room.router, bias, chosen, room.expert_shares, experts, used, cfg.expert_scale, again as i32, t as i32,
        ])?;
        let args = args![chosen, n as i32, experts, room.sorted, room.unsorted, room.starts, room.tiles];
        self.gpu.launch("tr_route_sort", 1, 1024, args)?;
        let args = args![room.f_normed, room.sorted, used, n as i32, width, room.e_in];
        self.gpu.launch("tr_gather", (n * WIDTH).div_ceil(256), 256, args)?;
        let gate_up = Matrix::experts(&w.experts.gate_up, &w.experts.gate_up_scale, 2 * EXPERT);
        self.experts(room.e_in, &gate_up, false, room.e_up)?;
        let args = args![room.e_up, half, room.e_act, cfg.act_gate, cfg.act_linear, n as i64];
        self.gpu.launch("tr_situ_f", (n * EXPERT).div_ceil(256), 256, args)?;
        if again {
            // the way back does not need the experts' results
            return Ok(());
        }
        let down = Matrix::experts(&w.experts.down, &w.experts.down_scale, WIDTH);
        self.experts(room.e_act, &down, false, room.e_out)?;
        let args = args![room.e_out, room.unsorted, room.expert_shares, room.y, width, used];
        self.gpu.launch("tr_moe_comb", t, 256, args)
    }

    /// The parts of the output matrix: the first row and the number of rows of each.
    pub fn output_parts(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let all = self.cfg.n_tokens;
        (0..all).step_by(LOGITS).map(move |first| (first, LOGITS.min(all - first)))
    }

    /// The loss of what `forward` leaves.
    pub fn output(&self) -> Result<f32> {
        let (room, w, t) = (&self.room, &self.weights, self.t);
        self.mix(&self.rows(&self.order.last), w.output_query.ptr, 1, room.mixed)?;
        self.norm(room.mixed, w.output_norm.ptr, room.out, t, WIDTH)?;
        self.convert((room.out, WIDTH), (room.out_b, WIDTH), t, WIDTH)?;
        self.fill(room.highest, t, f32::NEG_INFINITY)?;
        self.fill(room.sum, t, 0.0)?;
        self.fill(room.wanted, t, 0.0)?;
        for (first, n) in self.output_parts() {
            self.times(room.out_b, &Matrix::of(&w.output, first, n), room.logits, LOGITS)?;
            self.gpu.launch("tr_ce1", t, 256, args![
                room.logits, LOGITS as i32, n as i32, first as i32, self.cfg.soft_cap, room.targets, room.highest,
                room.sum, room.wanted,
            ])?;
        }
        let read = |from| self.gpu.read::<f32>(from, t);
        let (highest, sum, wanted) = (read(room.highest)?, read(room.sum)?, read(room.wanted)?);
        let counts = read(room.counts)?;
        let of = |i: usize| counts[i] as f64 * (sum[i].ln() as f64 + highest[i] as f64 - wanted[i] as f64);
        Ok((0..t).filter(|&i| counts[i] > 0.0).map(of).sum::<f64>() as f32)
    }
}
