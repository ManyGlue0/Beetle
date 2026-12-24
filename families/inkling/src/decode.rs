//! The forward pass over one token. Its kernels do several small steps each, because launching one costs more than most
//! of the arithmetic.

use anyhow::{Context, Result, ensure};
use beetle_core::codecs::Q8_0;
use beetle_cuda::ops::Q8;
use beetle_cuda::{DevBuf, Gpu, args};

use crate::args::*;
use crate::config::{CHOSEN, Config, EXPERT, HEADS, HEADS_KV, QUERIES, RELATIVE, TAPS, Visit, WIDTH};
use crate::format::Format;
use crate::lora::Target;
use crate::offload::Convolved;
use crate::state::{Scratch, State};
use crate::weights::{Experts, Layer, Loop, Scale, Table, Weights};

/// Bytes of the stream.
pub(crate) const ROW: usize = WIDTH * size_of::<f32>();

#[derive(Clone, Copy)]
pub struct Step<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    pub weights: &'a Weights,
    pub state: &'a State,
    pub b: &'a Scratch,
    pub stream: usize,
    /// On the GPU: the token and its position, i32.
    pub token: u64,
}

/// Bend the logits of a token towards the limit they never pass.
pub(crate) fn soft_cap(gpu: &Gpu, c: &Config, logits: u64) -> Result<()> {
    gpu.launch("ink_softcap", c.n_tokens.div_ceil(256), 256, args![logits, c.n_tokens as i32, c.soft_cap])
}

/// Where the starts of the blocks before a layer are.
#[derive(Default)]
pub(crate) struct Blocks {
    pub seen: Vec<u64>,
    /// `seen` when the loop started.
    before_loop: usize,
    /// Those of the last pass.
    pub last_pass: Vec<u64>,
    /// How many have been kept in all.
    kept: usize,
}

/// Buffers of the bookkeeping: the stream, itself at the start of the loop and at the end of the last pass, and at the
/// starts of blocks, `bytes` each.
pub(crate) struct Kept<'a> {
    pub x: u64,
    pub before_loop: u64,
    pub last_pass: u64,
    pub blocks: &'a DevBuf,
    pub bytes: usize,
}

impl Blocks {
    /// Before a visit: keep the stream (`copy` from, to) where something later needs it. If the layer starts a block,
    /// where its start is now. It counts as seen after the layer's attention.
    pub fn enter(
        &mut self,
        c: &Config,
        visit: Visit,
        at: &Kept,
        copy: impl Fn(u64, u64) -> Result<()>,
    ) -> Result<Option<u64>> {
        if visit.layer == c.looped.start {
            if visit.pass == 0 {
                copy(at.x, at.before_loop)?;
                self.before_loop = self.seen.len();
            } else {
                // each pass starts from the same stream. What the last one made is in its blocks and its end
                self.last_pass = self.seen.split_off(self.before_loop).split_off(1);
                copy(at.x, at.last_pass)?;
                copy(at.before_loop, at.x)?;
            }
        }
        if !visit.layer.is_multiple_of(c.block) {
            return Ok(None);
        }
        let start = at.blocks.at(self.kept * at.bytes);
        ensure!(start + at.bytes as u64 <= at.blocks.at(at.blocks.bytes), "more blocks than there is room for");
        self.kept += 1;
        copy(at.x, start)?;
        Ok(Some(start))
    }
}

impl Step<'_> {
    /// From the token to its logits. Can be recorded.
    pub fn run(&self) -> Result<()> {
        self.embed()?;
        let mut blocks = Blocks::default();
        for visit in self.cfg.visits() {
            self.layer(visit, &mut blocks).with_context(|| format!("layer {}", visit.layer))?;
        }
        self.head(&blocks)
    }

    fn embed(&self) -> Result<()> {
        let (w, x, eps) = (self.weights, self.b.x.ptr, self.cfg.rms_eps);
        let (rows, norm) = (w.embeddings.ptr(), w.embeddings_norm.ptr);
        if w.embeddings_format == Q8_0 {
            return self.gpu.launch("ink_embed", 1, 256, args![rows, self.token, norm, x, WIDTH as i32, eps]);
        }
        let args = args![rows, w.embeddings_format as i32, self.token, norm, x, WIDTH as i32, eps];
        self.gpu.launch("ink_embed_gen", 1, 256, args)
    }

    fn layer(&self, visit: Visit, blocks: &mut Blocks) -> Result<()> {
        let (b, w) = (self.b, &self.weights.layers[visit.layer]);
        let (before_loop, last_pass) = (b.before_loop.ptr, b.last_pass.ptr);
        let kept = Kept { x: b.x.ptr, before_loop, last_pass, blocks: &b.blocks, bytes: ROW };
        let start = blocks.enter(self.cfg, visit, &kept, |from, to| self.copy(from, to))?;
        let looped = match visit.pass {
            0 => None,
            _ => Some(w.looped.as_ref().context("no weights for a second pass")?),
        };
        if let Some(l) = looped {
            self.mix(&blocks.last_pass, last_pass, l.query.ptr, 4, b.messages.ptr, None)?;
        }
        self.attention(visit, w, looped, &blocks.seen)?;
        // the attention's output is added to the stream, or starts a new one
        blocks.seen.extend(start);
        let convs = self.state.caches[visit.slot].convs(self.stream);
        let out = b.attention_out.ptr;
        self.convolve(b.projected.ptr, w.attention_conv.ptr, convs.attention, out, start.is_none())?;
        self.experts(visit.layer, looped, &blocks.seen, convs.experts)
    }

    /// Up to the projection of its output.
    fn attention(&self, visit: Visit, w: &Layer, looped: Option<&Loop>, blocks: &[u64]) -> Result<()> {
        let (b, c, cache) = (self.b, self.cfg, &self.state.caches[visit.slot]);
        let sliding = c.sliding[visit.layer];
        let row = |j: usize| (j * ROW) as u64;
        let ptr = |norm: &Option<DevBuf>| norm.as_ref().map(|n| n.ptr).context("a norm is missing");
        let norms = match sliding {
            true => [ptr(&w.norms.all)?; 3],
            false => [ptr(&w.norms.q)?, ptr(&w.norms.k)?, ptr(&w.norms.v)?],
        };
        // the inputs of queries, keys and values, which differ only without a window or in the loop
        let inputs = if sliding { 1 } else { 3 };
        let normed = |j: usize| b.normed.at(j * ROW);
        let quantized = |j: usize| b.normed_q8.q8().at(j * WIDTH);
        let query = w.attention_query.as_ref().map(|q| q.ptr);
        match (looped, query) {
            (None, Some(query)) => {
                let normed = Some((&norms[..inputs], normed(0), quantized(0)));
                self.mix(blocks, b.x.ptr, query, inputs, b.mixed.ptr, normed)?;
            }
            (None, None) => {
                let all: Vec<_> = (0..inputs).map(|j| (b.x.ptr, norms[j], normed(j), quantized(j))).collect();
                self.normalize(&all)?;
            }
            (Some(l), query) => {
                let query = query.context("a looped layer has nothing to look for in earlier blocks")?;
                self.mix(blocks, b.x.ptr, query, inputs, b.mixed.ptr, None)?;
                let mixed = |j: usize| b.mixed.ptr + if sliding { 0 } else { row(j) };
                let gated = |j: usize| b.gated.ptr + row(j);
                self.gate(l, &[0, 1, 2].map(|j| (j, mixed(j), gated(j))))?;
                self.normalize(&[0, 1, 2].map(|j| (gated(j), norms[j], normed(j), quantized(j))))?;
            }
        }
        let [q, k, v] = if sliding && looped.is_none() { [0; 3] } else { [0, 1, 2] };

        let mut products = Vec::with_capacity(5);
        let mut at = 0;
        for table in &w.queries {
            products.push((table, quantized(q), b.queries.at(at * 4)));
            at += table.rows;
        }
        products.push((&w.k, quantized(k), b.k.ptr));
        products.push((&w.v, quantized(v), b.v.ptr));
        self.products(&products, WIDTH)?;
        if let Some(adapter) = &self.weights.adapter {
            let all = [
                (Target::Queries, quantized(q), b.queries.ptr, 0),
                (Target::Keys, quantized(k), b.k.ptr, 0),
                (Target::Values, quantized(v), b.v.ptr, 0),
            ];
            adapter.add(self.gpu, visit.layer, 1, &all, WIDTH)?;
        }
        let taps_at = |i: usize| b.sink.at((HEADS + i * HEADS_KV * TAPS) * 4);
        let mut small = vec![(w.sink.ptr, normed(q), b.sink.ptr, HEADS)];
        let mut taps = [0; 2];
        if let (false, Some(kt), Some(vt)) = (sliding, &w.k_taps, &w.v_taps) {
            taps = [taps_at(0), taps_at(1)];
            let rows = HEADS_KV * TAPS;
            small.extend([(kt.ptr, normed(k), taps[0], rows), (vt.ptr, normed(v), taps[1], rows)]);
        }
        self.small_products(&small, w.small_f32)?;

        let relative = b.queries.at(QUERIES * 4);
        let gate = b.queries.at((QUERIES + HEADS * RELATIVE) * 4);
        let (keys, values) = (cache.k.of(self.stream), cache.v.of(self.stream));
        let convs = cache.convs(self.stream);
        let (positions, kv) = (cache.positions as i32, cache.kv.code());
        self.gpu.launch(
            "ink_attn_prep2",
            64,
            128,
            args![
                b.queries.ptr, b.k.ptr, b.v.ptr, relative, w.q_clip.ptr, w.relative_clip.ptr, w.k_conv.ptr,
                w.v_conv.ptr, convs.k, convs.v, taps[0], taps[1], self.token, keys, values, positions,
                i32::from(!sliding), c.clip_qk, c.clip_relative, c.log_scale_floor, c.log_scale_alpha, c.rms_eps,
                0i32, 0i32, kv,
            ],
        )?;
        let attended = b.attended_q8.q8();
        let window = if sliding { c.window as i32 } else { 0 };
        let stride = (2 * QUERIES + HEADS * RELATIVE) as i32;
        self.gpu.launch(
            "ink_attn_mma",
            (HEADS_KV, b.splits),
            128,
            args![
                b.queries.ptr, relative, b.sink.ptr, keys, values, w.relative_bias.ptr, gate, b.attended.ptr,
                attended.values, attended.scales, self.token, positions, window, c.distances as i32, b.parts.ptr,
                b.parts_done.ptr, stride, 0i32, kv, 0u64, 0u64, 0u64,
            ],
        )?;
        self.products(&[(&w.out, attended, b.projected.ptr)], QUERIES)?;
        match &self.weights.adapter {
            Some(a) => a.add(self.gpu, visit.layer, 1, &[(Target::Output, attended, b.projected.ptr, 0)], QUERIES),
            None => Ok(()),
        }
    }

    /// From the stream to the stream, with the experts' output added.
    fn experts(&self, layer: usize, looped: Option<&Loop>, blocks: &[u64], conv: u64) -> Result<()> {
        let (b, c, gpu, w) = (self.b, self.cfg, self.gpu, &self.weights.layers[layer]);
        let (query, norm) = (w.experts_query.ptr, w.experts_norm.ptr);
        let (normed, x) = (b.experts_in.ptr, b.experts_in_q8.q8());
        match looped {
            None => self.mix(blocks, b.x.ptr, query, 1, b.experts_mixed.ptr, Some((&[norm], normed, x)))?,
            Some(l) => {
                self.mix(blocks, b.x.ptr, query, 1, b.experts_mixed.ptr, None)?;
                self.gate(l, &[(3, b.experts_mixed.ptr, b.experts_gated.ptr)])?;
                self.normalize(&[(b.experts_gated.ptr, norm, normed, x)])?;
            }
        }
        let bias = w.router_bias.as_ref().map_or(0, |b| b.ptr);
        let (chosen, shares) = (b.chosen.ptr, b.shares.ptr);
        let args = args![
            normed, w.router.ptr, bias, b.scores.ptr, chosen, shares, b.counter.ptr, WIDTH as i32, c.n_expert as i32,
            CHOSEN as i32, c.expert_scale,
        ];
        gpu.launch("ink_router4", c.n_expert, 192, args)?;

        let (taps, out) = (w.experts_conv.ptr, b.experts_out.ptr);
        let offload = self.weights.offload.as_ref().filter(|o| o.holds(layer));
        let held = offload.and_then(|o| o.slots(layer));
        if let Some(offload) = offload {
            if held.is_none() {
                let sum = offload.compute_one(gpu, layer, x, chosen, shares)?;
                return self.convolve(sum, taps, conv, out, true);
            }
            offload.start(gpu, layer, 1, x, chosen, shares)?;
        }
        let Experts { gate_up, down, gate_up_scale, down_scale } = &w.experts;
        let all = || (expert_weights(gate_up, gate_up_scale), expert_weights(down, down_scale));
        let (w_gate_up, w_down) = held.map_or_else(all, |held| (held.gate_up, held.down));
        if gate_up.format.is_fused() && down.format.is_fused() {
            let args = args![
                w_gate_up, w_down, x.values, x.scales, chosen, shares, b.expert_parts.ptr, taps, conv, b.x.ptr, out,
                b.barrier.ptr, c.act_gate, c.act_linear, 0u64,
            ];
            gpu.launch("ink_moe8", b.expert_blocks, 256, args)?;
        } else {
            let (hidden, scales) = (b.hidden.ptr, b.hidden_scales.ptr);
            let (kernel, threads) = gate_up_kernel(gate_up.format);
            let args = args![w_gate_up, x.values, x.scales, chosen, hidden, scales, c.act_gate, c.act_linear];
            gpu.launch(&kernel, (EXPERT / 16, CHOSEN), threads, args)?;
            let args = args![w_down, hidden, scales, chosen, shares, taps, conv, b.x.ptr, out];
            gpu.launch(&down_kernel(down.format), WIDTH / 8, 256, args)?;
        }
        let at = Convolved { taps, state: conv, x: b.x.ptr, inputs: 0, copy: out, streams: 0, stride: 0 };
        offload.map_or(Ok(()), |offload| offload.add_late(gpu, 1, at))
    }

    fn head(&self, blocks: &Blocks) -> Result<()> {
        let (b, w, c) = (self.b, self.weights, self.cfg);
        let x = b.experts_in_q8.q8();
        let normed = (&[w.output_norm.ptr][..], b.experts_in.ptr, x);
        self.mix(&blocks.seen, b.x.ptr, w.output_query.ptr, 1, b.experts_mixed.ptr, Some(normed))?;
        self.products(&[(&w.output, x, b.logits.ptr)], WIDTH)?;
        soft_cap(self.gpu, c, b.logits.ptr)
    }

    fn copy(&self, from: u64, to: u64) -> Result<()> {
        self.gpu.launch("ink_copy", WIDTH.div_ceil(256), 256, args![from, to, WIDTH as i32])
    }

    /// Attention over the starts of earlier blocks and the stream `x`, with `rows` queries. Then, if `normed`, each
    /// row normalized (weights, output) and quantized.
    fn mix(
        &self,
        blocks: &[u64],
        x: u64,
        query: u64,
        rows: usize,
        out: u64,
        normed: Option<(&[u64], u64, Q8)>,
    ) -> Result<()> {
        let (kernel, a) = mix(self.cfg, blocks, x, query, rows, out, normed)?;
        self.gpu.launch(kernel, 1, 768, args![a])
    }

    /// Normalize vectors and quantize the results: input, weights, output, its quantized copy.
    fn normalize(&self, vectors: &[(u64, u64, u64, Q8)]) -> Result<()> {
        let a = normalize(vectors);
        self.gpu.launch("ink_rmsnorm_q2", vectors.len(), 768, args![a, WIDTH as i32, self.cfg.rms_eps])
    }

    /// Let the messages of the earlier passes into inputs of a looped layer: which of its four, input, output.
    fn gate(&self, w: &Loop, inputs: &[(usize, u64, u64)]) -> Result<()> {
        let rank = self.cfg.gate_rank;
        let b = self.b;
        let a = controls(w, inputs, |which| b.messages.at(which * ROW), |j| b.gates.at(j * rank * 4));
        let args = args![a, WIDTH as i32, rank as i32];
        self.gpu.launch("ink_ctrl_down2", (rank, inputs.len()), 192, args)?;
        self.gpu.launch("ink_ctrl_up_h", (WIDTH / 8, inputs.len()), 256, args)
    }

    /// Matrices times vectors of `width` values: matrix, input, output.
    fn products(&self, all: &[(&Table, Q8, u64)], width: usize) -> Result<()> {
        let blocks = all.iter().map(|(w, ..)| w.rows).sum::<usize>().div_ceil(8);
        let (n, width) = (all.len() as i32, width as i32);
        if all.len() <= 4 && all.iter().all(|(w, ..)| w.format == Format::Q8) {
            let mut a = ProductsQ8 { n, width, ..ProductsQ8::default() };
            for (p, &(w, x, out)) in a.products.iter_mut().zip(all) {
                let Q8 { values, scales } = x;
                let (weights, weight_scales) = (w.values(), w.scales());
                *p = ProductQ8 { weights, weight_scales, values, scales, out, rows: w.rows as i32 };
            }
            return self.gpu.launch("ink_mv_q8q", blocks, 256, args![a]);
        }
        let mut a = Products { n, width, ..Products::default() };
        ensure!(all.len() <= a.products.len(), "{} products are more than the kernel does", all.len());
        for (p, &(w, x, out)) in a.products.iter_mut().zip(all) {
            let Q8 { values, scales } = x;
            let (weights, weight_scales, format) = (w.values(), w.scales(), w.format.code());
            *p = Product { weights, weight_scales, values, scales, out, rows: w.rows as i32, format };
        }
        self.gpu.launch("ink_mv_gen", blocks, 256, args![a])
    }

    /// Small float matrices times streams: matrix, input, output, rows.
    fn small_products(&self, all: &[(u64, u64, u64, usize)], f32_weights: bool) -> Result<()> {
        let a = floats(all, f32_weights);
        self.gpu.launch("ink_mv_bf16", all.iter().map(|p| p.3).sum::<usize>(), 288, args![a])
    }

    /// The short convolution after a part of a layer. Its output is added to the stream, or takes its place.
    fn convolve(&self, x: u64, taps: u64, state: u64, out: u64, add: bool) -> Result<()> {
        let n = WIDTH as i32;
        let args = args![x, 1i32, n, taps, state, self.b.x.ptr, out, i32::from(add), n];
        self.gpu.launch("ink_conv_res", WIDTH.div_ceil(256), 256, args)
    }
}

/// The kernel and the arguments of attention over the starts of earlier blocks: see `Step::mix`.
pub(crate) fn mix(
    c: &Config,
    blocks: &[u64],
    x: u64,
    query: u64,
    rows: usize,
    out: u64,
    normed: Option<(&[u64], u64, Q8)>,
) -> Result<(&'static str, Mix)> {
    ensure!(blocks.len() < 6, "{} blocks are more than the kernels mix", blocks.len());
    let kernel = match rows {
        1 => "ink_mix6_1",
        3 => "ink_mix6_3",
        _ => "ink_mix6_4",
    };
    let mut a = Mix { query, out, rows: rows as i32, width: WIDTH as i32, eps: c.rms_eps, ..Mix::default() };
    a.states[..blocks.len()].copy_from_slice(blocks);
    a.states[blocks.len()] = x;
    a.n_states = blocks.len() as i32 + 1;
    if let Some((norms, out, q)) = normed {
        a.norms[..norms.len()].copy_from_slice(norms);
        a.normed = out;
        a.quantized(q);
    }
    Ok((kernel, a))
}

pub(crate) fn normalize(vectors: &[(u64, u64, u64, Q8)]) -> Normalize {
    let mut a = Normalize::default();
    for (j, &(x, weights, out, q)) in vectors.iter().enumerate() {
        (a.x[j], a.weights[j], a.out[j]) = (x, weights, out);
        (a.values[j], a.scales[j]) = (q.values, q.scales);
    }
    a
}

/// `scratch`: where the values between the two halves of an input's gate go.
pub(crate) fn controls(
    w: &Loop,
    inputs: &[(usize, u64, u64)],
    message: impl Fn(usize) -> u64,
    scratch: impl Fn(usize) -> u64,
) -> Controls {
    let mut a = Controls { n: inputs.len() as i32, ..Controls::default() };
    for (j, &(which, x, out)) in inputs.iter().enumerate() {
        (a.x[j], a.message[j], a.out[j], a.scratch[j]) = (x, message(which), out, scratch(j));
        (a.down[j], a.gain[j], a.forget[j]) = (w.down[which].ptr, w.gain[which].ptr, w.forget[which].ptr);
    }
    a
}

pub(crate) fn floats(all: &[(u64, u64, u64, usize)], f32_weights: bool) -> ProductsFloat {
    let mut a = ProductsFloat { n: all.len() as i32, width: WIDTH as i32, ..ProductsFloat::default() };
    for (p, &(weights, x, out, rows)) in a.products.iter_mut().zip(all) {
        *p = ProductFloat { weights, x, out, rows: rows as i32, f32_weights: f32_weights.into() };
    }
    a
}

pub(crate) fn expert_weights(table: &Table, scale: &Option<Scale>) -> ExpertWeights {
    ExpertWeights {
        values: table.values(),
        scales: table.scales(),
        factors: scale.as_ref().map_or(0, |s| s.on_gpu.ptr),
        format: table.format.code(),
        range: 0,
    }
}

/// The kernel for the first matrices of the experts, and the threads of its blocks.
fn gate_up_kernel(format: Format) -> (String, usize) {
    match format {
        Format::Q8 | Format::Nvfp4 => ("ink_moe_gate_up7".into(), 256),
        Format::Split(id @ (16..=19 | 21..=23 | 29)) => (format!("ink_moe_gate_up_sp{id}"), 128),
        _ => ("ink_moe_gate_up_gen".into(), 256),
    }
}

fn down_kernel(format: Format) -> String {
    match format {
        Format::Q8 => "ink_moe_down7".into(),
        Format::Nvfp4 => "ink_moe_down_nv".into(),
        Format::Split(id @ (6 | 7 | 20 | 39 | 42)) => format!("ink_moe_down_sp{id}"),
        _ => "ink_moe_down_gen".into(),
    }
}
