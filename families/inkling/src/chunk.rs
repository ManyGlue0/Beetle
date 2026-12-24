//! The forward pass over several tokens at once: a part of a prompt, tokens to check after a draft, or one token each
//! of several streams.

use anyhow::{Context, Result, ensure};
use beetle_core::codecs::Q8_0;
use beetle_cuda::ops::{Q8, Q8Buf};
use beetle_cuda::{DevBuf, Gpu, args};

use crate::args::*;
use crate::config::{CHOSEN, Config, EXPERT, HEAD, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, TAPS, Visit, WIDTH};
use crate::decode::{Blocks, Kept, ROW, expert_weights};
use crate::format::Format;
use crate::lora::Target;
use crate::offload::{CPU_TOKENS, Convolved};
use crate::state::{CHUNK, Cache, Scratch, State};
use crate::weights::{Experts, Layer, Loop, Table, Weights};

const F32: usize = size_of::<f32>();
/// Up to this many tokens, the attention and the gates of the loop use the kernels of a decoded token.
const SHORT: usize = 16;
/// Up to this many, the experts do too. Also the most streams.
pub const FEW: usize = 8;
/// Values of the parts `ink_sgemm` cuts its sums into.
const SUM_PARTS: usize = 8 << 20;
/// Values of a row of queries, relative positions and gates, and of a row of the sink's logits and the taps.
const QUERY_ROW: usize = 2 * QUERIES + HEADS * RELATIVE;
const SINK_ROW: usize = HEADS + 2 * HEADS_KV * TAPS;

/// Room for a chunk on its way through the layers: rows of what `state::Scratch` has for one token.
pub struct Room {
    /// The tokens, and an unused value followed by the position of the first (i32).
    pub tokens: DevBuf,
    pub first: DevBuf,
    pub x: DevBuf,
    before_loop: DevBuf,
    last_pass: DevBuf,
    blocks: DevBuf,
    mixed: DevBuf,
    gated: DevBuf,
    normed: DevBuf,
    normed_q8: Q8Buf,
    messages: DevBuf,
    gates: DevBuf,
    queries: DevBuf,
    sink: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attended: DevBuf,
    attended_q8: Q8Buf,
    parts: DevBuf,
    parts_done: DevBuf,
    projected: DevBuf,
    experts_mixed: DevBuf,
    experts_gated: DevBuf,
    /// The input of the experts, and at the end that of the output matrix.
    pub experts_in: DevBuf,
    pub experts_in_q8: Q8Buf,
    scores: DevBuf,
    chosen: DevBuf,
    shares: DevBuf,
    /// The rows sorted by expert, the way back, and the tiles of up to 64 rows of an expert with their count.
    sorted: DevBuf,
    places: DevBuf,
    tiles: DevBuf,
    n_tiles: DevBuf,
    hidden: Q8Buf,
    expert_parts: DevBuf,
    experts_out: DevBuf,
    sum_parts: DevBuf,
    gain: DevBuf,
    forget: DevBuf,
    norms_x: DevBuf,
    norms_message: DevBuf,
    /// For the kernel that does all of the experts' work for a few tokens.
    few_hidden: DevBuf,
    few_hidden_q8: DevBuf,
    few_hidden_scales: DevBuf,
    barrier: DevBuf,
    expert_blocks: usize,
    splits: usize,
    sms: usize,
}

impl Room {
    pub fn new(gpu: &Gpu, c: &Config, one: &Scratch) -> Result<Self> {
        let f = |values: usize| gpu.alloc(values * F32);
        let rows = |values: usize| f(CHUNK * values);
        let q8 = |values: usize| Q8Buf::new(gpu, CHUNK * values);
        let blocks = c.visits().iter().filter(|v| v.layer.is_multiple_of(c.block)).count();
        Ok(Self {
            tokens: rows(1)?,
            first: f(4)?,
            x: rows(WIDTH)?,
            before_loop: rows(WIDTH)?,
            last_pass: rows(WIDTH)?,
            blocks: rows(blocks * WIDTH)?,
            mixed: rows(3 * WIDTH)?,
            gated: rows(3 * WIDTH)?,
            normed: rows(3 * WIDTH)?,
            normed_q8: q8(3 * WIDTH)?,
            messages: rows(4 * WIDTH)?,
            gates: rows(4 * c.gate_rank)?,
            queries: rows(QUERY_ROW)?,
            sink: rows(SINK_ROW)?,
            k: rows(KV)?,
            v: rows(KV)?,
            attended: rows(QUERIES)?,
            attended_q8: q8(QUERIES)?,
            parts: f(SHORT * HEADS * one.splits * (2 + HEAD))?,
            parts_done: f(SHORT * HEADS_KV)?,
            projected: rows(WIDTH)?,
            experts_mixed: rows(WIDTH)?,
            experts_gated: rows(WIDTH)?,
            experts_in: rows(WIDTH)?,
            experts_in_q8: q8(WIDTH)?,
            scores: rows(c.n_expert)?,
            chosen: rows(CHOSEN)?,
            shares: rows(CHOSEN)?,
            sorted: rows(CHOSEN)?,
            places: rows(CHOSEN)?,
            tiles: gpu.alloc((CHUNK * CHOSEN / 64 + c.n_expert) * 16)?,
            n_tiles: f(1)?,
            hidden: q8(CHOSEN * EXPERT)?,
            expert_parts: rows(CHOSEN * WIDTH)?,
            experts_out: rows(WIDTH)?,
            sum_parts: f(SUM_PARTS)?,
            gain: rows(WIDTH)?,
            forget: rows(WIDTH)?,
            norms_x: rows(1)?,
            norms_message: rows(1)?,
            few_hidden: f(FEW * CHOSEN * EXPERT)?,
            few_hidden_q8: gpu.alloc(FEW * CHOSEN * EXPERT)?,
            few_hidden_scales: f(FEW * CHOSEN * EXPERT / 16)?,
            barrier: f(2)?,
            expert_blocks: one.expert_blocks,
            splits: one.splits,
            sms: gpu.info.sm_count as usize,
        })
    }

    /// Memory that is free once a chunk is through the layers.
    pub fn spare(&self) -> Spare {
        let (wide, narrow) = (self.hidden.q8(), self.normed_q8.q8());
        Spare { rows: self.mixed.ptr, keys_values: self.queries.ptr, wide, narrow }
    }

    /// Set the tokens of the next chunk and the position of the first.
    pub fn set(&self, gpu: &Gpu, tokens: &[u32], position: usize) -> Result<()> {
        ensure!(tokens.len() <= CHUNK, "{} tokens are more than a chunk", tokens.len());
        let tokens: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        gpu.write(self.tokens.ptr, &tokens)?;
        gpu.write(self.first.ptr, &[0i32, position as i32, 0, 0])
    }
}

/// `CHUNK` rows each.
pub struct Spare {
    /// Of `WIDTH` floats.
    pub rows: u64,
    /// Of twice `KV` floats.
    pub keys_values: u64,
    /// Of four times `WIDTH` values as q8, and of `WIDTH`.
    pub wide: Q8,
    pub narrow: Q8,
}

const _: () = assert!(QUERY_ROW >= 2 * KV && CHOSEN * EXPERT >= 4 * WIDTH);

/// The inputs of a layer's four convolutions, kept to move their states on later: for keys, values, the attention's
/// output and the experts'.
#[derive(Clone, Copy)]
pub struct History {
    pub at: u64,
    /// Rows there is room for.
    pub rows: usize,
}

impl History {
    /// Bytes of a visit's inputs.
    pub fn bytes(rows: usize) -> usize {
        rows * 2 * (KV + WIDTH) * F32
    }

    pub fn of(&self, slot: usize) -> [u64; 4] {
        let at = |values: usize| self.at + (slot * Self::bytes(self.rows) + self.rows * values * F32) as u64;
        [at(0), at(KV), at(2 * KV), at(2 * KV + WIDTH)]
    }
}

/// Copies of the stream for a drafter.
#[derive(Clone, Copy)]
pub struct Taps {
    /// Before these visits. The fourth is the input of the output matrix.
    pub visits: [usize; 3],
    /// Four times `CHUNK` rows.
    pub to: u64,
}

#[derive(Clone, Copy)]
pub struct Chunk<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    pub weights: &'a Weights,
    pub state: &'a State,
    pub b: &'a Room,
    /// Tokens, already set in `b`.
    pub n: usize,
    pub stream: usize,
    /// On the GPU, the stream and the position (i32) of each token, all of different streams. Then `stream` and the
    /// position in `b` are not used.
    pub streams: Option<u64>,
    /// Leave the states of the convolutions as they are, and keep their inputs.
    pub history: Option<History>,
    pub taps: Option<Taps>,
}

/// Where a visit's state is, and how far apart those of the streams are if the tokens are of several.
struct Memory<'a> {
    cache: &'a Cache,
    k: u64,
    v: u64,
    /// For keys, values, the attention's output and the experts'.
    convs: [u64; 4],
    k_stride: u64,
    v_stride: u64,
    conv_stride: i32,
}

impl Chunk<'_> {
    /// Up to the input of the output matrix. Can be recorded.
    pub fn run(&self) -> Result<()> {
        ensure!(self.n > 0 && self.n <= CHUNK, "{} tokens in a chunk", self.n);
        ensure!(self.streams.is_none() || self.n <= FEW, "{} streams are more than {FEW}", self.n);
        self.embed()?;
        self.layers()
    }

    pub fn embed(&self) -> Result<()> {
        embed(self.gpu, self.cfg, self.weights, self.b.tokens.ptr, self.n, self.b.x.ptr)
    }

    /// Everything after the embeddings, which are in `b.x`.
    pub fn layers(&self) -> Result<()> {
        let (b, w) = (self.b, self.weights);
        let mut blocks = Blocks::default();
        for (i, visit) in self.cfg.visits().into_iter().enumerate() {
            if let Some(taps) = self.taps
                && let Some(j) = taps.visits.iter().position(|&v| v == i)
            {
                self.copy(b.x.ptr, taps.to + (j * CHUNK * ROW) as u64)?;
            }
            self.layer(visit, &mut blocks).with_context(|| format!("layer {}", visit.layer))?;
        }
        let normed = (&[w.output_norm.ptr][..], b.experts_in.ptr, b.experts_in_q8.q8());
        self.mix(&blocks.seen, b.x.ptr, w.output_query.ptr, 1, b.experts_mixed.ptr, Some(normed))?;
        match self.taps {
            Some(taps) => self.copy(b.experts_in.ptr, taps.to + (3 * CHUNK * ROW) as u64),
            None => Ok(()),
        }
    }

    /// The logits of `n` tokens from the one at `first` on, before the soft cap.
    pub fn head(&self, first: usize, n: usize, logits: u64) -> Result<()> {
        let x = self.b.experts_in_q8.q8().at(first * WIDTH);
        products(self.gpu, n, &[(&self.weights.output, x, logits, self.cfg.n_vocab)], WIDTH)
    }

    /// Bytes of a chunk's streams.
    fn bytes(&self) -> usize {
        self.n * ROW
    }

    fn copy(&self, from: u64, to: u64) -> Result<()> {
        self.gpu.copy(to, from, self.bytes())
    }

    fn memory(&self, slot: usize) -> Memory<'_> {
        let cache = &self.state.caches[slot];
        let (stream, apart) = if self.streams.is_some() { (0, 1) } else { (self.stream, 0) };
        let convs = cache.convs(stream);
        Memory {
            cache,
            k: cache.k.of(stream),
            v: cache.v.of(stream),
            convs: [convs.k, convs.v, convs.attention, convs.experts],
            k_stride: apart * cache.k.part as u64,
            v_stride: apart * cache.v.part as u64,
            conv_stride: apart as i32 * cache.convs.stride() as i32,
        }
    }

    fn layer(&self, visit: Visit, blocks: &mut Blocks) -> Result<()> {
        let (b, w) = (self.b, &self.weights.layers[visit.layer]);
        let (before_loop, last_pass) = (b.before_loop.ptr, b.last_pass.ptr);
        let kept = Kept { x: b.x.ptr, before_loop, last_pass, blocks: &b.blocks, bytes: CHUNK * ROW };
        let start = blocks.enter(self.cfg, visit, &kept, |from, to| self.copy(from, to))?;
        let looped = match visit.pass {
            0 => None,
            _ => Some(w.looped.as_ref().context("no weights for a second pass")?),
        };
        if let Some(l) = looped {
            self.mix(&blocks.last_pass, last_pass, l.query.ptr, 4, b.messages.ptr, None)?;
        }
        let memory = self.memory(visit.slot);
        let history = self.history.map(|h| h.of(visit.slot));
        let projected = history.map_or(b.projected.ptr, |h| h[2]);
        self.attention(visit, w, looped, &blocks.seen, &memory, history, projected)?;
        blocks.seen.extend(start);
        let keep = history.map(|h| h[2]);
        self.convolve(projected, w.attention_conv.ptr, memory.convs[2], start.is_none(), keep, &memory)?;
        self.experts(visit.layer, looped, &blocks.seen, &memory, history.map(|h| h[3]))
    }

    /// Up to the projection of its output.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        visit: Visit,
        w: &Layer,
        looped: Option<&Loop>,
        blocks: &[u64],
        m: &Memory,
        history: Option<[u64; 4]>,
        projected: u64,
    ) -> Result<()> {
        let (b, c, n) = (self.b, self.cfg, self.n);
        let sliding = c.sliding[visit.layer];
        let row = |j: usize| (j * self.bytes()) as u64;
        let ptr = |norm: &Option<DevBuf>| norm.as_ref().map(|n| n.ptr).context("a norm is missing");
        let norms = match sliding {
            true => [ptr(&w.norms.all)?; 3],
            false => [ptr(&w.norms.q)?, ptr(&w.norms.k)?, ptr(&w.norms.v)?],
        };
        // the inputs of queries, keys and values, which differ only without a window or in the loop
        let inputs = if sliding { 1 } else { 3 };
        let normed = |j: usize| b.normed.ptr + row(j);
        let quantized = |j: usize| b.normed_q8.q8().at(j * n * WIDTH);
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

        // the inputs of the convolutions go straight to where they are kept
        let (keys, values) = history.map_or((b.k.ptr, b.v.ptr), |h| (h[0], h[1]));
        let mut products = Vec::with_capacity(5);
        let mut at = 0;
        for table in &w.queries {
            products.push((table, quantized(q), b.queries.at(at * F32), QUERY_ROW));
            at += table.rows;
        }
        products.push((&w.k, quantized(k), keys, KV));
        products.push((&w.v, quantized(v), values, KV));
        self.products(&products, WIDTH)?;
        if let Some(adapter) = &self.weights.adapter {
            let all = [
                (Target::Queries, quantized(q), b.queries.ptr, QUERY_ROW),
                (Target::Keys, quantized(k), keys, KV),
                (Target::Values, quantized(v), values, KV),
            ];
            adapter.add(self.gpu, visit.layer, n, &all, WIDTH)?;
        }
        let taps_at = |i: usize| b.sink.at((HEADS + i * HEADS_KV * TAPS) * F32);
        let mut small = vec![(w.sink.ptr, normed(q), b.sink.ptr, HEADS)];
        if let (false, Some(kt), Some(vt)) = (sliding, &w.k_taps, &w.v_taps) {
            let rows = HEADS_KV * TAPS;
            small.extend([(kt.ptr, normed(k), taps_at(0), rows), (vt.ptr, normed(v), taps_at(1), rows)]);
        }
        self.small_products(&small, w.small_f32)?;

        let (positions, kv) = (m.cache.positions as i32, m.cache.kv.code());
        let (stride, sink_stride, full) = (QUERY_ROW as i32, SINK_ROW as i32, i32::from(!sliding));
        let table = self.streams.unwrap_or(0);
        self.gpu.launch(
            "ink_attn_prep_b",
            (64, n),
            128,
            args![
                b.queries.ptr, stride, QUERIES as i32, keys, values, w.q_clip.ptr, w.relative_clip.ptr, w.k_conv.ptr,
                w.v_conv.ptr, m.convs[0], m.convs[1], taps_at(0), sink_stride, full, b.first.ptr, m.k, m.v, positions,
                full, c.clip_qk, c.clip_relative, c.log_scale_floor, c.log_scale_alpha, c.rms_eps, 0i32, 0i32, kv,
                table, m.k_stride, m.v_stride, m.conv_stride,
            ],
        )?;
        self.advance(keys, m.convs[0], KV, history.map(|h| h[0]), m)?;
        self.advance(values, m.convs[1], KV, history.map(|h| h[1]), m)?;

        let attended = b.attended_q8.q8();
        let window = if sliding { c.window as i32 } else { 0 };
        let distances = c.distances as i32;
        let relative = b.queries.at(QUERIES * F32);
        let gate_at = QUERIES + HEADS * RELATIVE;
        let gate = b.queries.at(gate_at * F32);
        if n <= SHORT {
            // one kernel reads the cache once for up to 5 consecutive tokens, the other takes one of each stream
            let chain = self.streams.is_none() && n > 1;
            let (parts, done) = (b.parts.ptr, b.parts_done.ptr);
            let mut args = args![
                b.queries.ptr, relative, b.sink.ptr, m.k, m.v, w.relative_bias.ptr, gate, b.attended.ptr,
                attended.values, attended.scales, b.first.ptr, positions, window, distances, parts, done, stride,
                sink_stride, kv,
            ]
            .to_vec();
            if chain {
                let tokens = n as i32;
                args.extend(args![tokens]);
                self.gpu.launch("ink_attn_chain", (HEADS_KV, b.splits, n.div_ceil(5)), 128, &args)?;
            } else {
                args.extend(args![table, m.k_stride, m.v_stride]);
                self.gpu.launch("ink_attn_mma", (HEADS_KV, b.splits, n), 128, &args)?;
            }
        } else {
            self.gpu.launch(
                "ink_attn_prefill",
                (n.div_ceil(64), HEADS),
                128,
                args![
                    b.queries.ptr, stride, QUERIES as i32, gate_at as i32, b.sink.ptr, sink_stride, m.k, m.v, positions,
                    window, distances, w.relative_bias.ptr, b.first.ptr, n as i32, b.attended.ptr, attended.values,
                    attended.scales, kv,
                ],
            )?;
        }
        self.products(&[(&w.out, attended, projected, WIDTH)], QUERIES)?;
        match &self.weights.adapter {
            Some(a) => a.add(self.gpu, visit.layer, n, &[(Target::Output, attended, projected, WIDTH)], QUERIES),
            None => Ok(()),
        }
    }

    /// From the streams to the streams, with the experts' output added.
    fn experts(
        &self,
        layer: usize,
        looped: Option<&Loop>,
        blocks: &[u64],
        m: &Memory,
        history: Option<u64>,
    ) -> Result<()> {
        let (b, c, gpu, n, w) = (self.b, self.cfg, self.gpu, self.n, &self.weights.layers[layer]);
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
        let (scores, chosen, shares) = (b.scores.ptr, b.chosen.ptr, b.shares.ptr);
        if n <= SHORT {
            let args = args![normed, w.router.ptr, scores, c.n_expert as i32];
            gpu.launch("ink_router_b", (c.n_expert, n), 192, args)?;
        } else {
            let router = Floats { at: w.router.ptr, stride: WIDTH, f16: false };
            let x = Floats { at: normed, stride: WIDTH, f16: false };
            self.float_product(x, router, scores, 0, false, (c.n_expert, WIDTH))?;
        }
        let bias = w.router_bias.as_ref().map_or(0, |b| b.ptr);
        let args = args![scores, bias, chosen, shares, c.n_expert as i32, CHOSEN as i32, c.expert_scale];
        gpu.launch("ink_topk_b", n, 32, args)?;

        let (taps, conv, table) = (w.experts_conv.ptr, m.convs[3], self.streams.unwrap_or(0));
        let offload = self.weights.offload.as_ref().filter(|o| o.holds(layer));
        let on_cpu = offload.filter(|_| n <= CPU_TOKENS);
        let held = on_cpu.and_then(|o| o.slots(layer));
        if let Some(offload) = on_cpu {
            if held.is_none() {
                let sums = offload.compute(gpu, layer, n, x, chosen, shares)?;
                return self.convolve(sums, taps, conv, true, history, m);
            }
            offload.start(gpu, layer, n, x, chosen, shares)?;
        }
        let Experts { gate_up, down, gate_up_scale, down_scale } = &w.experts;
        let all = || (expert_weights(gate_up, gate_up_scale), expert_weights(down, down_scale));
        let (w_gate_up, w_down) = held.map_or_else(all, |held| (held.gate_up, held.down));
        let (hidden, tokens, parts) = (b.hidden.q8(), n as i32, b.expert_parts.ptr);
        let kept = history.unwrap_or(0);
        let late = || {
            let (x, stride) = (b.x.ptr, m.conv_stride);
            let at = Convolved { taps, state: conv, x, inputs: kept, copy: 0, streams: table, stride };
            on_cpu.map_or(Ok(()), |offload| offload.add_late(gpu, n, at))
        };
        if n <= FEW && gate_up.format.is_fused() && down.format.is_fused() {
            let kernel = if n <= 4 { "ink_moe8b4" } else { "ink_moe8b8" };
            let (floats, q8, scales) = (b.few_hidden.ptr, b.few_hidden_q8.ptr, b.few_hidden_scales.ptr);
            let args = args![
                w_gate_up, w_down, x.values, x.scales, chosen, shares, tokens, floats, q8, scales, parts, taps, conv,
                b.x.ptr, kept, b.barrier.ptr, c.act_gate, c.act_linear, 0u64, table, m.conv_stride,
            ];
            gpu.launch(kernel, b.expert_blocks, 256, args)?;
            return late();
        }
        if n <= FEW {
            // each expert is read once for all its tokens
            let union = b.sorted.ptr;
            gpu.launch("ink_moe_union_genb", 1, 64, args![chosen, tokens, union])?;
            let args =
                args![w_gate_up, x.values, x.scales, union, hidden.values, hidden.scales, c.act_gate, c.act_linear];
            gpu.launch(&few_gate_up_kernel(gate_up.format), (EXPERT / 16, CHOSEN * n), 256, args)?;
            let args = args![w_down, hidden.values, hidden.scales, union, parts];
            gpu.launch(&few_down_kernel(down.format), (WIDTH / 64, CHOSEN * n), 256, args)?;
            let args =
                args![w_down, parts, chosen, shares, tokens, taps, conv, b.x.ptr, kept, table, m.conv_stride];
            gpu.launch("ink_moe_sum_genb", WIDTH / 8, 256, args)?;
            return late();
        }
        let (sorted, places, tiles, n_tiles) = (b.sorted.ptr, b.places.ptr, b.tiles.ptr, b.n_tiles.ptr);
        let rows = n * CHOSEN;
        gpu.launch("ink_moe_route", 1, 1024, args![chosen, rows as i32, sorted, places, tiles, n_tiles])?;
        let most = rows / 64 + held.map_or(c.n_expert, |held| held.count);
        let run = |w_gate_up: ExpertWeights, w_down: ExpertWeights| {
            let args = args![
                w_gate_up, x.values, x.scales, sorted, tiles, n_tiles, hidden.values, hidden.scales, c.act_gate,
                c.act_linear,
            ];
            gpu.launch("ink_moe_gate_up_g", (EXPERT / 32, most), 128, args)?;
            let args = args![w_down, hidden.values, hidden.scales, tiles, n_tiles, parts];
            gpu.launch("ink_moe_down_g", (WIDTH / 64, most), 128, args)
        };
        match offload.filter(|_| on_cpu.is_none()) {
            None => run(w_gate_up, w_down)?,
            Some(offload) => offload.in_groups(gpu, (c, layer, &w.experts), (chosen, rows), run)?,
        }
        let out = b.experts_out.ptr;
        let args = args![parts, places, chosen, shares, w_down.factors, out, WIDTH as i32];
        gpu.launch("ink_moe_combine", (WIDTH.div_ceil(256), n), 256, args)?;
        on_cpu.map_or(Ok(()), |offload| offload.add(gpu, n, out))?;
        self.convolve(out, taps, conv, true, history, m)
    }

    /// `decode::Step::mix` for every token.
    fn mix(
        &self,
        blocks: &[u64],
        x: u64,
        query: u64,
        rows: usize,
        out: u64,
        normed: Option<(&[u64], u64, Q8)>,
    ) -> Result<()> {
        let (kernel, a) = crate::decode::mix(self.cfg, blocks, x, query, rows, out, normed)?;
        self.gpu.launch(kernel, (1, self.n), 768, args![a])
    }

    fn normalize(&self, vectors: &[(u64, u64, u64, Q8)]) -> Result<()> {
        normalize(self.gpu, self.cfg, self.n, vectors)
    }

    /// Let the messages of the earlier passes into inputs of a looped layer: which of its four, input, output.
    fn gate(&self, w: &Loop, inputs: &[(usize, u64, u64)]) -> Result<()> {
        let (b, gpu, n, rank) = (self.b, self.gpu, self.n, self.cfg.gate_rank);
        let message = |which: usize| b.messages.ptr + (which * self.bytes()) as u64;
        if n <= SHORT {
            let a = crate::decode::controls(w, inputs, message, |j| b.gates.at(j * n * rank * F32));
            let args = args![a, WIDTH as i32, rank as i32];
            gpu.launch("ink_ctrl_down2", (rank, inputs.len(), n), 192, args)?;
            return gpu.launch("ink_ctrl_up_h", (WIDTH / 8, inputs.len(), n), 256, args);
        }
        let (width, values) = (WIDTH as i32, n * WIDTH);
        let row = |at: u64| Floats { at, stride: WIDTH, f16: false };
        let half = |at: u64| Floats { at, stride: rank, f16: true };
        for &(which, x, out) in inputs {
            let message = message(which);
            for (rows, norms) in [(x, &b.norms_x), (message, &b.norms_message)] {
                gpu.launch("ink_rowrms", n, 256, args![rows, width, width, norms.ptr, 1e-6f32])?;
            }
            // the input's half of the matrix, then the message's
            let down = |half: usize| Floats { at: w.down[which].at(half * WIDTH * 2), stride: 2 * WIDTH, f16: true };
            let gates = b.gates.ptr;
            self.float_product(row(x), down(0), gates, b.norms_x.ptr, false, (rank, WIDTH))?;
            self.float_product(row(message), down(1), gates, b.norms_message.ptr, true, (rank, WIDTH))?;
            let gates = Floats { at: gates, stride: rank, f16: false };
            self.float_product(gates, half(w.gain[which].ptr), b.gain.ptr, 0, false, (WIDTH, rank))?;
            self.float_product(gates, half(w.forget[which].ptr), b.forget.ptr, 0, false, (WIDTH, rank))?;
            let args = args![b.gain.ptr, b.forget.ptr, x, message, out, values as i32];
            gpu.launch("ink_ctrl_combine", values.div_ceil(256), 256, args)?;
        }
        Ok(())
    }

    /// Matrices times every token's vector of `width` values: matrix, input, output, values between output rows.
    fn products(&self, all: &[(&Table, Q8, u64, usize)], width: usize) -> Result<()> {
        products(self.gpu, self.n, all, width)
    }

    /// Small float matrices times streams: matrix, input, output, rows.
    fn small_products(&self, all: &[(u64, u64, u64, usize)], f32_weights: bool) -> Result<()> {
        let a = crate::decode::floats(all, f32_weights);
        let blocks = all.iter().map(|p| p.3).sum::<usize>().div_ceil(8);
        self.gpu.launch("ink_mv_bf16b", (blocks, self.n), 256, args![a, SINK_ROW as i32])
    }

    /// `out` = x · weights, `size` = its values per token and those it sums over. The rows are scaled by those at
    /// `scales` if not 0. `out` has no space between rows.
    fn float_product(
        &self,
        x: Floats,
        weights: Floats,
        out: u64,
        scales: u64,
        add: bool,
        size: (usize, usize),
    ) -> Result<()> {
        let (gpu, n, (values, over)) = (self.gpu, self.n, size);
        // the sums are cut into parts until there are about 2 blocks per SM. The parts are added in a fixed order
        let tiles = values.div_ceil(64) * n.div_ceil(64);
        let most = (over / 16).min((2 * self.b.sms).div_ceil(tiles)).min(SUM_PARTS / (n * values)).max(1);
        let parts = (1..=most).rev().find(|&p| (over / 16).is_multiple_of(p)).unwrap_or(1);
        let (at, add) = (self.b.sum_parts.ptr, i32::from(add));
        let (n_i, values_i, over) = (n as i32, values as i32, over as i32);
        let args = args![
            x.at, x.stride as i32, weights.at, weights.stride as i32, i32::from(weights.f16), out, values_i, scales,
            add,
            n_i, values_i, over, at,
        ];
        gpu.launch("ink_sgemm", (values.div_ceil(64), n.div_ceil(64), parts), 256, args)?;
        if parts > 1 {
            let args = args![at, parts as i32, out, values_i, scales, add, n_i, values_i];
            gpu.launch("ink_sgemm_reduce", (n * values).div_ceil(256), 256, args)?;
        }
        Ok(())
    }

    /// The short convolution after a part of a layer. Its output is added to the streams, or takes their place.
    fn convolve(&self, x: u64, taps: u64, state: u64, add: bool, history: Option<u64>, m: &Memory) -> Result<()> {
        let table = self.streams.unwrap_or(0);
        let args = args![x, taps, state, self.b.x.ptr, i32::from(add), WIDTH as i32, table, m.conv_stride];
        self.gpu.launch("ink_conv_res_b", (WIDTH.div_ceil(256), self.n), 256, args)?;
        self.advance(x, state, WIDTH, history, m)
    }

    /// Move the state of a convolution on past its inputs `x`, or keep those in `history`.
    fn advance(&self, x: u64, state: u64, width: usize, history: Option<u64>, m: &Memory) -> Result<()> {
        let blocks = width.div_ceil(256);
        if let Some(table) = self.streams {
            let args = args![x, table, state, m.conv_stride, width as i32];
            return self.gpu.launch("ink_conv_state_m", (blocks, self.n), 256, args);
        }
        match history {
            None => self.gpu.launch("ink_conv_state_b", blocks, 256, args![x, self.n as i32, state, width as i32]),
            // already there
            Some(to) if to == x => Ok(()),
            Some(to) => self.gpu.copy(to, x, self.n * width * F32),
        }
    }
}

/// The normalized embeddings of the `n` tokens (i32) at `tokens`.
pub fn embed(gpu: &Gpu, c: &Config, w: &Weights, tokens: u64, n: usize, out: u64) -> Result<()> {
    let (rows, norm, width) = (w.embeddings.ptr(), w.embeddings_norm.ptr, WIDTH as i32);
    if w.embeddings_format == Q8_0 {
        return gpu.launch("ink_embed_b", n, 256, args![rows, tokens, norm, out, width, c.rms_eps]);
    }
    let args = args![rows, w.embeddings_format as i32, tokens, norm, out, width, c.rms_eps];
    gpu.launch("ink_embed_gen", n, 256, args)
}

/// Normalize `n` rows of streams: input, norm, output, the output as q8.
pub fn normalize(gpu: &Gpu, c: &Config, n: usize, vectors: &[(u64, u64, u64, Q8)]) -> Result<()> {
    let a = crate::decode::normalize(vectors);
    gpu.launch("ink_rmsnorm_q2", (vectors.len(), n), 768, args![a, WIDTH as i32, c.rms_eps])
}

/// Matrices times `n` vectors of `width` values: matrix, input, output, values between output rows.
pub fn products(gpu: &Gpu, n: usize, all: &[(&Table, Q8, u64, usize)], width: usize) -> Result<()> {
    products_of(gpu, n, &all.iter().map(|&(w, x, out, stride)| (w, w.rows, x, out, stride)).collect::<Vec<_>>(), width)
}

/// The same with only the first so many rows of each matrix.
pub fn products_of(
    gpu: &Gpu,
    n: usize,
    all: &[(&Table, usize, Q8, u64, usize)],
    width: usize,
) -> Result<()> {
    let tiles = all.iter().map(|(_, rows, ..)| rows.div_ceil(64)).sum::<usize>();
    let (count, vectors, width) = (all.len() as i32, n as i32, width as i32);
    let grid = (tiles, n.div_ceil(64));
    if all.len() <= 4 && all.iter().all(|(w, ..)| w.format == Format::Q8) {
        let mut products = [ProductQ8Rows::default(); 4];
        for (p, &(w, rows, x, out, stride)) in products.iter_mut().zip(all) {
            let Q8 { values, scales } = x;
            let (weights, weight_scales, rows) = (w.values(), w.scales(), rows as i32);
            *p = ProductQ8Rows { weights, weight_scales, values, scales, out, rows, stride: stride as i32 };
        }
        if n <= FEW {
            // every row of a matrix is read once for all tokens
            let blocks = all.iter().map(|(_, rows, ..)| rows).sum::<usize>().div_ceil(8);
            let a = ProductsQ8Few { products, n: count, width };
            return gpu.launch(&format!("ink_mv_q8_{n}"), blocks, 256, args![a]);
        }
        let a = ProductsQ8Rows { products, n: count, vectors, width };
        return gpu.launch("ink_gemm_q8", grid, 128, args![a]);
    }
    let mut a = ProductsRows { n: count, vectors, width, ..ProductsRows::default() };
    ensure!(all.len() <= a.products.len(), "{} products are more than the kernel does", all.len());
    for (p, &(w, rows, x, out, stride)) in a.products.iter_mut().zip(all) {
        let Q8 { values, scales } = x;
        let (weights, weight_scales, format) = (w.values(), w.scales(), w.format.code());
        let (rows, stride) = (rows as i32, stride as i32);
        *p = ProductRows { weights, weight_scales, values, scales, out, rows, stride, format, unused: 0 };
    }
    gpu.launch("ink_gemm_gen", grid, 128, args![a])
}

/// Rows of floats, `stride` values apart.
#[derive(Clone, Copy)]
struct Floats {
    at: u64,
    stride: usize,
    f16: bool,
}

/// The kernels of the experts for a few tokens.
fn few_gate_up_kernel(format: Format) -> String {
    match format {
        Format::Split(id @ (16..=19 | 21..=23 | 29)) => format!("ink_moe_gate_up_genb_sp{id}"),
        _ => "ink_moe_gate_up_genb".into(),
    }
}

fn few_down_kernel(format: Format) -> String {
    match format {
        Format::Nvfp4 => "ink_moe_down_genb_nv".into(),
        Format::Split(id @ (6 | 7 | 20 | 39 | 42)) => format!("ink_moe_down_genb_sp{id}"),
        _ => "ink_moe_down_genb".into(),
    }
}
