//! The memory that training takes beside the model, all in one allocation.

use crate::Config;
use crate::config::{CHOSEN, EXPERT, HEAD, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, WIDTH};

/// Bytes of an F32 and of a BF16.
pub const F32: usize = 4;
pub const BF16: usize = 2;
/// Tokens whose logits are computed together.
pub const LOGITS: usize = 8192;
/// Query heads per head of keys and values.
pub const GROUP: usize = HEADS / HEADS_KV;
/// Parts in which a sum over all tokens is computed: for the gradients of keys and values, and for matrices with few
/// rows.
pub const PARTS_KV: usize = 4;
pub const PARTS_FEW: usize = 8;
/// Values per token for the sink and the convolutions' own taps: the sink's heads, then the taps.
pub const SINK: usize = 128;

/// Addresses. A row is a token's; the values are F32 unless noted.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// The input and output of every visit, and their gradients.
    pub rows: u64,
    pub gradients: u64,
    /// I32: the tokens, what should follow them (or -1), and which experts each visit chose.
    pub tokens: u64,
    pub targets: u64,
    pub chosen: u64,
    /// How much each token counts, and how much its queries are scaled.
    pub counts: u64,
    pub scales: u64,

    // The way forward. Three rows are those for queries, keys and values; a fourth is for the experts.
    /// The attention's inputs, after the gates, after the norms, and those as BF16.
    pub a: u64,
    pub gated: u64,
    pub normed: u64,
    pub normed_b: u64,
    /// What the gates take from the pass before.
    pub message: u64,
    /// Inside the gates: both inputs (BF16), the low rank, that as BF16, and what both sides say.
    pub both: u64,
    pub low: u64,
    pub low_b: u64,
    pub forget: u64,
    pub gain: u64,
    /// Queries, relative positions, the output's gate, and the sink with the taps.
    pub q: u64,
    pub r: u64,
    pub gate: u64,
    pub sink: u64,
    /// Keys and values, after their convolutions, and after their norms.
    pub k: u64,
    pub v: u64,
    pub k_conv: u64,
    pub v_conv: u64,
    pub q_normed: u64,
    pub k_normed: u64,
    pub v_normed: u64,
    pub r_normed: u64,
    pub q_b: u64,
    pub k_b: u64,
    pub v_b: u64,
    /// For one head of keys: scores, probabilities (BF16), the sink's probabilities, and the bias per distance.
    pub scores: u64,
    pub shares: u64,
    pub sink_shares: u64,
    pub bias: u64,
    pub parts: u64,
    /// The attention's result, after the gate, that as BF16, after the projection, and after the convolution.
    pub o: u64,
    pub o_gated: u64,
    pub o_b: u64,
    pub projected: u64,
    pub attended: u64,
    /// Between attention and experts; the experts' input, after the gate, and after the norm.
    pub middle: u64,
    pub f: u64,
    pub f_gated: u64,
    pub f_normed: u64,
    pub router: u64,
    pub expert_shares: u64,
    /// The order of tokens and choices by expert, its inverse, where each expert starts, and tiles of 64 rows.
    pub sorted: u64,
    pub unsorted: u64,
    pub starts: u64,
    pub tiles: u64,
    /// In the order by expert: inputs (BF16), what comes out of the first matrix, the activations (BF16), and results.
    pub e_in: u64,
    pub e_up: u64,
    pub e_act: u64,
    pub e_out: u64,
    pub y: u64,
    /// The adapter's products with A, that of the current matrix as BF16, and A and B as BF16.
    pub lora: u64,
    pub lora_b: u64,
    pub lora_ma: u64,
    pub lora_mb: u64,

    // The way back.
    /// BF16, for whatever comes next.
    pub any_b: u64,
    pub g1: u64,
    pub g2: u64,
    pub g3: u64,
    pub g_a: u64,
    pub g_gated: u64,
    pub g_normed: u64,
    pub g_message: u64,
    pub g_q: u64,
    pub g_r: u64,
    pub g_r_normed: u64,
    pub g_gate: u64,
    pub g_sink: u64,
    pub g_k_conv: u64,
    pub g_v_conv: u64,
    pub g_k: u64,
    pub g_v: u64,
    pub g_o: u64,
    pub g_o_b: u64,
    pub g_o_gated: u64,
    /// The experts': results (BF16), activations, what comes out of the first matrix (BF16), inputs, shares, router.
    pub g_e_out: u64,
    pub g_e_act: u64,
    pub g_e_up: u64,
    pub g_e_in: u64,
    pub g_shares: u64,
    pub g_router: u64,
    pub g_forget: u64,
    pub g_gain: u64,
    pub g_low: u64,
    pub g_both: u64,
    pub g_lora: u64,
    pub g_lora_b: u64,

    // The output.
    pub mixed: u64,
    pub out: u64,
    pub out_b: u64,
    pub logits: u64,
    pub g_logits: u64,
    /// Over the logits so far: the highest, the sum of the exponentials, and the target's.
    pub highest: u64,
    pub sum: u64,
    pub wanted: u64,
}

/// Tokens are a multiple of this.
pub const STEP: usize = 64;

impl Room {
    /// For sequences of up to `t` tokens, from the address `base`: `places` gradients of rows, an adapter of rank
    /// `rank`. Also returns the bytes it takes.
    pub fn new(cfg: &Config, t: usize, rank: usize, places: usize, base: u64) -> (Self, usize) {
        let mut end = 0usize;
        let mut take = |bytes: usize| {
            let at = base + end as u64;
            end += bytes.next_multiple_of(256);
            at
        };
        let visits = cfg.visits().len();
        let row = t * WIDTH * F32;
        let (kv, queries, relative) = (t * KV * F32, t * QUERIES * F32, t * HEADS * RELATIVE * F32);
        let low = t * cfg.gate_rank * F32;
        let experts = t * CHOSEN;
        // each of these is done with before the other needs the memory
        let e_in = take((experts * WIDTH * BF16).max(experts * EXPERT * F32));
        let e_out = take(experts * WIDTH * F32);
        let g_e_out = take(experts * WIDTH.max(2 * EXPERT) * BF16);
        let room = Self {
            rows: take((visits + 1) * row),
            gradients: take(places * row),
            tokens: take(t * 4),
            targets: take(t * 4),
            chosen: take(visits * experts * 4),
            counts: take(t * F32),
            scales: take(t * F32),
            a: take(3 * row),
            gated: take(3 * row),
            normed: take(3 * row),
            normed_b: take(3 * row / 2),
            message: take(4 * row),
            both: take(2 * row / 2),
            low: take(4 * low),
            low_b: take(low / 2),
            forget: take(4 * row),
            gain: take(4 * row),
            q: take(queries),
            r: take(relative),
            gate: take(queries),
            sink: take(t * SINK * F32),
            k: take(kv),
            v: take(kv),
            k_conv: take(kv),
            v_conv: take(kv),
            q_normed: take(queries),
            k_normed: take(kv),
            v_normed: take(kv),
            r_normed: take(relative),
            q_b: take(queries / 2),
            k_b: take(kv / 2),
            v_b: take(kv / 2),
            scores: take(GROUP * t * t * F32),
            shares: take(GROUP * t * t * BF16),
            sink_shares: take(HEADS * t * F32),
            bias: take(GROUP * t * cfg.distances * F32),
            parts: take((GROUP * PARTS_KV * HEAD).max(PARTS_FEW * 64) * t * F32),
            o: take(queries),
            o_gated: take(queries),
            o_b: take(queries / 2),
            projected: take(row),
            attended: take(row),
            middle: take(row),
            f: take(row),
            f_gated: take(row),
            f_normed: take(row),
            router: take(t * cfg.n_expert * F32),
            expert_shares: take(experts * F32),
            sorted: take(experts * 4),
            unsorted: take(experts * 4),
            starts: take((cfg.n_expert + 2) * 4),
            tiles: take(tiles(cfg, t) * 8),
            e_in,
            e_up: take(experts * 2 * EXPERT * F32),
            e_act: take(experts * EXPERT * BF16),
            e_out,
            y: take(row),
            lora: take(4 * t * rank * F32),
            lora_b: take(t * rank * BF16),
            lora_ma: take(rank * QUERIES.max(WIDTH) * BF16),
            lora_mb: take(rank * QUERIES.max(WIDTH) * BF16),
            any_b: take(t * QUERIES.max(2 * WIDTH).max(HEADS * RELATIVE) * BF16),
            g1: take(row),
            g2: take(row),
            g3: take(row),
            g_a: take(3 * row),
            g_gated: take(3 * row),
            g_normed: take(3 * row),
            g_message: take(4 * row),
            g_q: take(queries),
            g_r: take(relative),
            g_r_normed: take(relative),
            g_gate: take(queries),
            g_sink: take(t * SINK * F32),
            g_k_conv: take(kv),
            g_v_conv: take(kv),
            g_k: take(kv),
            g_v: take(kv),
            g_o: take(queries),
            g_o_b: take(queries / 2),
            g_o_gated: take(queries),
            g_e_out,
            g_e_act: e_in,
            g_e_up: g_e_out,
            g_e_in: e_out,
            g_shares: take(experts * F32),
            g_router: take(t * cfg.n_expert * F32),
            g_forget: take(row),
            g_gain: take(row),
            g_low: take(low),
            g_both: take(2 * row),
            g_lora: take(t * rank * F32),
            g_lora_b: take(t * rank * BF16),
            mixed: take(row),
            out: take(row),
            out_b: take(row / 2),
            logits: take(t * LOGITS * F32),
            g_logits: take(t * LOGITS * BF16),
            highest: take(t * F32),
            sum: take(t * F32),
            wanted: take(t * F32),
        };
        (room, end)
    }
}

/// The most tiles of 64 rows that the experts of `t` tokens can need.
pub fn tiles(cfg: &Config, t: usize) -> usize {
    (t * CHOSEN).div_ceil(64) + cfg.n_expert
}
