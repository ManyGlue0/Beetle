//! The way back: from the loss to the gradients of the adapter.

use anyhow::Result;
use monopoly_cuda::args;

use super::Trainer;
use super::ops::{Heads, Matrix, Product};
use super::order::Visit;
use super::room::{BF16, F32, GROUP, LOGITS, PARTS_KV, SINK};
use crate::config::{CHOSEN, EXPERT, HEAD, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, TAPS, WIDTH};

impl Trainer {
    /// After `forward`: adds to the gradients of the adapter. Returns the loss.
    pub fn backward(&self) -> Result<f32> {
        let zero = |rows: &[usize]| {
            rows.iter().try_for_each(|&row| self.fill(self.gradient(row), self.longest * WIDTH, 0.0))
        };
        zero(&self.order.fresh)?;
        let loss = self.output_back()?;
        for (v, fresh) in self.order.visits.iter().zip(&self.order.fresh_at).rev() {
            self.visit(v, true)?;
            zero(fresh)?;
            self.visit_back(v)?;
        }
        Ok(loss)
    }

    fn gradients(&self, all: &[usize]) -> Vec<u64> {
        all.iter().map(|&n| self.gradient(n)).collect()
    }

    fn output_back(&self) -> Result<f32> {
        let (room, w, t) = (&self.room, &self.weights, self.t);
        let loss = self.output()?;
        self.fill(room.g1, t * WIDTH, 0.0)?;
        for (first, n) in self.output_parts() {
            let m = Matrix::of(&w.output, first, n);
            self.times(room.out_b, &m, room.logits, LOGITS)?;
            self.gpu.launch("tr_ce2", t, 256, args![
                room.logits, LOGITS as i32, n as i32, first as i32, self.cfg.soft_cap, room.targets, room.highest,
                room.sum, room.counts, room.g_logits, LOGITS as i32,
            ])?;
            self.matrix(&m, true, room.g_logits, LOGITS, (room.g1, WIDTH), None, 1.0)?;
        }
        self.norm_back(room.mixed, w.output_norm.ptr, (room.g1, WIDTH), room.g2, (t, WIDTH), false)?;
        let last = &self.order.last;
        self.mix_back(&self.rows(last), w.output_query.ptr, 1, room.g2, &self.gradients(last))?;
        Ok(loss)
    }

    /// One visit, right after it ran again: adds to the gradients of what it read and of the adapter.
    fn visit_back(&self, v: &Visit) -> Result<()> {
        let (room, w, t) = (&self.room, &self.weights.layers[v.layer], self.t);
        let n = t * WIDTH;
        let (x, g_x, g_out) = (self.row(v.input), self.gradient(v.input), self.gradient(v.output));

        // the experts: `g3` is what their mix gets
        self.conv_back(w.experts_conv.ptr, (0, 1), g_out, room.g2, WIDTH)?;
        self.experts_back(v, room.g2, room.g3)?;
        let input = self.experts_input(v);
        self.norm_back(input, w.experts_norm.ptr, (room.g3, WIDTH), room.g2, (t, WIDTH), false)?;
        if v.earlier.is_some() {
            self.fill(room.g_message, 4 * self.longest * WIDTH, 0.0)?;
            self.fill(room.g3, n, 0.0)?;
            self.gate_back(v.layer, 3, room.f, room.g2, room.g3)?;
        } else {
            self.copy(room.g2, room.g3)?;
        }
        // `g1` is what the middle gets: from the output directly, and from the mix
        self.copy(g_out, room.g1)?;
        let (mut rows, mut gradients) = (self.rows(&v.blocks), self.gradients(&v.blocks));
        if v.starts {
            rows.push(x);
            gradients.push(g_x);
        }
        rows.push(room.middle);
        gradients.push(room.g1);
        self.mix_back(&rows, w.experts_query.ptr, 1, room.g3, &gradients)?;
        if !v.starts {
            self.add(g_x, room.g1, n)?;
        }

        let g_a = self.attention_back(v)?;

        match &w.attention_query {
            Some(query) if v.layer > 0 => {
                let (mut rows, mut gradients) = (self.rows(&v.blocks), self.gradients(&v.blocks));
                rows.push(x);
                gradients.push(g_x);
                let count = if self.cfg.sliding[v.layer] { 1 } else { 3 };
                self.mix_back(&rows, query.ptr, count, g_a, &gradients)?;
            }
            _ => self.add(g_x, g_a, n)?,
        }
        if let Some(earlier) = &v.earlier {
            let gradients = self.gradients(earlier);
            self.mix_back(&self.rows(earlier), self.earlier_query(v.layer), 4, room.g_message, &gradients)?;
        }
        Ok(())
    }

    /// From the gradient of what the attention adds, in `g1`, to that of its inputs before the gates, whose address
    /// it returns.
    fn attention_back(&self, v: &Visit) -> Result<u64> {
        let (room, w, t) = (&self.room, &self.weights.layers[v.layer], self.t);
        let sliding = self.cfg.sliding[v.layer];
        let m = self.attention(v.layer);
        self.conv_back(w.attention_conv.ptr, (0, 1), room.g1, room.g2, WIDTH)?;
        let g = self.as_bf16(room.g2, WIDTH, WIDTH)?;
        self.back(g, &m.out, room.g_o_gated, false)?;
        self.adapt_back(v.layer, 3, room.o_b, g, room.g_o_gated)?;
        let n = t * QUERIES;
        let args = args![room.o, room.gate, room.g_o_gated, room.g_o, room.g_gate, n as i64];
        self.gpu.launch("tr_gate_b", n.div_ceil(256), 256, args)?;
        self.convert((room.g_o, QUERIES), (room.g_o_b, QUERIES), t, QUERIES)?;
        for z in 0..HEADS_KV {
            self.head_back(v.layer, z)?;
        }

        // `g_o_gated` now has the gradient of the queries after their norm
        let [clip_q, clip_k, clip_r] = self.clips(v.layer);
        self.clip_back(&clip_q, room.q, room.g_o_gated, room.g_q)?;
        self.clip_back(&clip_r, room.r, room.g_r_normed, room.g_r)?;
        self.clip_back(&clip_k, room.k_conv, room.g_k, room.g_k_conv)?;
        self.norm_back(room.v_conv, 0, (room.g_v, HEAD), room.g_v_conv, (t * HEADS_KV, HEAD), false)?;
        let (taps, g_taps) = (self.taps(room.sink, v.layer), self.taps(room.g_sink, v.layer));
        self.conv_back(w.k_conv.ptr, (taps[0], HEADS_KV), room.g_k_conv, room.g_k, KV)?;
        self.conv_back(w.v_conv.ptr, (taps[1], HEADS_KV), room.g_v_conv, room.g_v, KV)?;
        if !sliding {
            let (kv, sink, heads) = (KV as i32, SINK as i32, HEADS_KV as i32);
            for (x, g, to) in [(room.k, room.g_k_conv, g_taps[0]), (room.v, room.g_v_conv, g_taps[1])] {
                self.gpu.launch("tr_conv_bdyn", (t, HEADS_KV), 128, args![x, kv, g, kv, to, sink, heads, kv])?;
            }
        }

        let inputs = self.inputs(v);
        let [x_q, x_k, x_v] = inputs.normed.map(|j| self.nth_b(room.normed_b, j));
        let [to_q, to_k, to_v] = inputs.normed.map(|j| self.nth(room.g_normed, j));
        // with one input for all three, their gradients add up
        let shared = inputs.count == 1;
        let relative = HEADS * RELATIVE;
        let g = self.as_bf16(room.g_q, QUERIES, QUERIES)?;
        self.back(g, &m.q, to_q, false)?;
        self.adapt_back(v.layer, 0, x_q, g, to_q)?;
        self.back(self.as_bf16(room.g_r, relative, relative)?, &m.r, to_q, true)?;
        self.back(self.as_bf16(room.g_gate, QUERIES, QUERIES)?, &m.gate, to_q, true)?;
        self.back(self.as_bf16(room.g_sink, SINK, HEADS)?, &m.sink, to_q, true)?;
        let g = self.as_bf16(room.g_k, KV, KV)?;
        self.back(g, &m.k, to_k, shared)?;
        self.adapt_back(v.layer, 1, x_k, g, to_k)?;
        let g = self.as_bf16(room.g_v, KV, KV)?;
        self.back(g, &m.v, to_v, shared)?;
        self.adapt_back(v.layer, 2, x_v, g, to_v)?;
        if let Some(matrices) = &m.taps {
            for ((m, g), to) in matrices.iter().zip(g_taps).zip([to_k, to_v]) {
                self.back(self.as_bf16(g, SINK, HEADS_KV * TAPS)?, m, to, true)?;
            }
        }

        for j in 0..inputs.count {
            let from = (self.nth(room.g_normed, j), WIDTH);
            let to = self.nth(room.g_gated, j);
            self.norm_back(inputs.gated[j], inputs.norms[j], from, to, (t, WIDTH), false)?;
        }
        let g_a = if v.earlier.is_some() {
            self.fill(room.g_a, 3 * self.longest * WIDTH, 0.0)?;
            for j in 0..3 {
                self.gate_back(v.layer, j, inputs.a[j], self.nth(room.g_gated, j), self.nth(room.g_a, j))?;
            }
            room.g_a
        } else {
            room.g_gated
        };
        // sliding layers and the first one mix one input for all three
        if sliding || v.layer == 0 {
            for j in 1..inputs.count {
                self.add(g_a, self.nth(g_a, j), t * WIDTH)?;
            }
        }
        Ok(g_a)
    }

    /// The query heads that use head `z` of keys and values. Their probabilities are computed again.
    fn head_back(&self, layer: usize, z: usize) -> Result<()> {
        let (room, t) = (&self.room, self.t);
        let window = self.window(layer);
        self.probabilities(layer, z)?;
        let of_queries = |base: u64| base + (z * GROUP * HEAD * BF16) as u64;
        let of_keys = |base: u64| base + (z * HEAD * BF16) as u64;
        let scale = 1.0 / (HEAD as f32).sqrt();
        // the gradient of the probabilities: g_o v^T
        let to_shares = Product {
            turned: (false, false),
            a: of_queries(room.g_o_b),
            b: of_keys(room.v_b),
            c: room.scores,
            m: t,
            n: t,
            k: HEAD,
            lda: QUERIES,
            ldb: KV,
            ldc: t,
            scale: 1.0,
            keep: 0.0,
            heads: Heads { count: GROUP, steps: [HEAD, 0, t * t], mode: 1, window, parts: 1 },
        };
        self.product(&to_shares)?;
        // that of the values: P^T g_o, in parts
        let transposed = Product {
            turned: (true, true),
            a: room.shares,
            b: of_queries(room.g_o_b),
            c: room.parts,
            n: HEAD,
            k: t,
            lda: t,
            ldb: QUERIES,
            ldc: HEAD,
            heads: Heads { steps: [t * t, HEAD, t * HEAD], mode: 3, parts: PARTS_KV, ..to_shares.heads },
            ..to_shares
        };
        let of_head = |base: u64| (base + (z * HEAD * F32) as u64, KV);
        self.product(&transposed)?;
        self.sum_parts(GROUP * PARTS_KV, HEAD, of_head(room.g_v), 0.0)?;

        let (first, heads, tokens) = ((z * GROUP) as i32, HEADS as i32, t as i32);
        let (seen, distances) = (window as i32, self.cfg.distances as i32);
        let bias = self.weights.layers[layer].relative_bias.ptr;
        let grid = (t.div_ceil(8), GROUP);
        self.gpu.launch("tr_attn_soft_b", grid, 256, args![
            room.shares, room.scores, room.sink_shares, seen, distances, tokens, heads, room.bias, room.g_sink,
            SINK as i32, first,
        ])?;
        let args = args![room.bias, bias, first, heads, seen, distances, tokens, room.g_r_normed];
        self.gpu.launch("tr_relbias_b", grid, 256, args)?;
        // `shares` now has the gradient of the scores, from which queries and keys get theirs
        self.product(&Product {
            turned: (false, true),
            b: of_keys(room.k_b),
            c: room.g_o_gated + (z * GROUP * HEAD * F32) as u64,
            ldb: KV,
            ldc: QUERIES,
            scale,
            heads: Heads { steps: [t * t, 0, HEAD], mode: 2, parts: 1, ..transposed.heads },
            ..transposed
        })?;
        self.product(&Product { b: of_queries(room.q_b), scale, ..transposed })?;
        self.sum_parts(GROUP * PARTS_KV, HEAD, of_head(room.g_k), 0.0)
    }

    /// Gate `j` of a looped layer: adds to the gradients of its input and of the message.
    fn gate_back(&self, layer: usize, j: usize, x: u64, g_out: u64, g_x: u64) -> Result<()> {
        let (room, t, rank) = (&self.room, self.t, self.cfg.gate_rank);
        let [down, gain, forget] = self.gates(layer, j);
        let (message, g_message) = (self.nth(room.message, j), self.nth(room.g_message, j));
        let n = t * WIDTH;
        self.gpu.launch("tr_ctrl_b", n.div_ceil(256), 256, args![
            x, message, self.nth(room.forget, j), self.nth(room.gain, j), g_out, g_x, g_message, room.g_forget,
            room.g_gain, n as i64,
        ])?;
        self.back(self.as_bf16(room.g_forget, WIDTH, WIDTH)?, &forget, room.g_low, false)?;
        self.back(self.as_bf16(room.g_gain, WIDTH, WIDTH)?, &gain, room.g_low, true)?;
        self.back(self.as_bf16(room.g_low, rank, rank)?, &down, room.g_both, false)?;
        let of_message = room.g_both + (WIDTH * F32) as u64;
        self.norm_back(x, 0, (room.g_both, 2 * WIDTH), g_x, (t, WIDTH), true)?;
        self.norm_back(message, 0, (of_message, 2 * WIDTH), g_message, (t, WIDTH), true)
    }

    /// From the gradient of the experts' sum to that of their normed input.
    fn experts_back(&self, v: &Visit, g_y: u64, g_x: u64) -> Result<()> {
        let (room, cfg, t) = (&self.room, &self.cfg, self.t);
        let w = &self.weights.layers[v.layer];
        let (width, experts, used, half) = (WIDTH as i32, cfg.n_expert as i32, CHOSEN as i32, EXPERT as i32);
        let n = self.n_choices();
        // each expert gets the whole gradient of the sum; its share comes in with the activations
        let args = args![g_y, room.sorted, used, n as i32, width, room.g_e_out];
        self.gpu.launch("tr_gather", (n * WIDTH).div_ceil(256), 256, args)?;
        let down = Matrix::experts(&w.experts.down, &w.experts.down_scale, WIDTH);
        self.experts(room.g_e_out, &down, true, room.g_e_act)?;
        let args = args![room.g_e_act, room.e_act, room.sorted, room.g_shares, half, n as i32];
        self.gpu.launch("tr_moe_gw", n.div_ceil(8), 256, args)?;
        self.gpu.launch("tr_situ_b", (n * EXPERT).div_ceil(256), 256, args![
            room.e_up, room.g_e_act, room.sorted, room.expert_shares, half, room.g_e_up, cfg.act_gate,
            cfg.act_linear, n as i64,
        ])?;
        let gate_up = Matrix::experts(&w.experts.gate_up, &w.experts.gate_up_scale, 2 * EXPERT);
        self.experts(room.g_e_up, &gate_up, true, room.g_e_in)?;
        self.fill(g_x, t * WIDTH, 0.0)?;
        self.gpu.launch("tr_moe_gsum", t, 256, args![room.g_e_in, room.unsorted, g_x, width, used])?;
        self.gpu.launch("tr_topk_b", t, 128, args![
            room.router, self.chosen(v), room.g_shares, room.g_router, experts, used, cfg.expert_scale, t as i32,
        ])?;
        self.gpu.launch("tr_router_b", t, 256, args![room.g_router, w.router.ptr, g_x, width, experts])
    }
}
