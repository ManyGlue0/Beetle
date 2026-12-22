//! What the streams remember on the GPU, and the scratch of a decoded token.

use anyhow::{Result, ensure};
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{DevBuf, Gpu, PerStream};

use crate::config::{CHOSEN, Config, EXPERT, HEAD, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, TAPS, WIDTH};
use crate::kv::KvFormats;

const F32: usize = size_of::<f32>();
/// Most tokens of a prompt processed at once.
pub const CHUNK: usize = 2048;
/// Most parts the attention of a decoded token is cut into, per KV head.
const SPLITS: usize = 64;

/// Bytes of the inputs that the convolutions of a visit keep.
const CONVS: usize = (TAPS - 1) * 2 * (KV + WIDTH) * F32;

/// What one visit of a layer remembers.
pub struct Cache {
    pub k: PerStream,
    pub v: PerStream,
    /// The last inputs of the short convolutions (`Convs`).
    pub convs: PerStream,
    /// Positions there is room for: all, or a ring with a window.
    pub positions: usize,
    pub kv: KvFormats,
}

/// Where a visit's convolutions keep their last inputs, F32.
pub struct Convs {
    pub k: u64,
    pub v: u64,
    pub attention: u64,
    pub experts: u64,
}

impl Cache {
    pub fn convs(&self, stream: usize) -> Convs {
        let at = |values: usize| self.convs.of(stream) + ((TAPS - 1) * values * F32) as u64;
        Convs { k: at(0), v: at(KV), attention: at(2 * KV), experts: at(2 * KV + WIDTH) }
    }
}

/// The state of every stream, by the visits' slots.
pub struct State {
    pub caches: Vec<Cache>,
    pub streams: usize,
    pub positions: usize,
}

impl State {
    /// `kv` is for the layers that see everything. The others keep little, as F16.
    pub fn new(gpu: &Gpu, c: &Config, kv: KvFormats, positions: usize, streams: usize) -> Result<Self> {
        let mut visits = c.visits();
        visits.sort_by_key(|v| v.slot);
        let cache = |layer: usize| -> Result<Cache> {
            let (positions, kv) = shape(c, layer, kv, positions);
            let part = |bytes| PerStream::new(gpu, streams, bytes);
            Ok(Cache {
                k: part(positions * HEADS_KV * kv.keys.row_bytes())?,
                v: part(positions * HEADS_KV * kv.values.row_bytes())?,
                convs: part(CONVS)?,
                positions,
                kv,
            })
        };
        Ok(Self { caches: visits.iter().map(|v| cache(v.layer)).collect::<Result<_>>()?, streams, positions })
    }

    /// Bytes of a stream, with the copy of its convolutions' inputs.
    pub fn bytes_per_stream(c: &Config, kv: KvFormats, positions: usize) -> usize {
        let of = |layer: usize| {
            let (positions, kv) = shape(c, layer, kv, positions);
            positions * HEADS_KV * kv.row_bytes() + 2 * CONVS
        };
        c.visits().iter().map(|v| of(v.layer)).sum()
    }

    /// How many tokens can be read after one before something it looks back at is overwritten.
    pub fn stays(&self, c: &Config) -> usize {
        let ring = self.caches.iter().map(|cache| cache.positions).min().unwrap_or(0);
        if ring < self.positions { ring - c.window } else { self.positions }
    }
}

/// The positions and formats of a layer's cache.
fn shape(c: &Config, layer: usize, kv: KvFormats, positions: usize) -> (usize, KvFormats) {
    // a chunk is written before its tokens look back
    if c.sliding[layer] { (positions.min(c.window + CHUNK), KvFormats::F16) } else { (positions, kv) }
}

/// Room for one token on its way through the layers. F32 unless said otherwise.
pub struct Scratch {
    pub x: DevBuf,
    /// Inputs of the attention for its queries, keys and values: mixed, let through the loop's gates, normalized.
    pub mixed: DevBuf,
    pub gated: DevBuf,
    pub normed: DevBuf,
    pub normed_q8: Q8Buf,
    /// What a looped layer takes from the earlier passes, for its queries, keys, values and experts.
    pub messages: DevBuf,
    pub gates: DevBuf,
    /// Queries, relative positions and the gate of the output, one after the other.
    pub queries: DevBuf,
    /// The sink's logits, then the taps of the convolutions of keys and values.
    pub sink: DevBuf,
    pub k: DevBuf,
    pub v: DevBuf,
    pub attended: DevBuf,
    pub attended_q8: Q8Buf,
    /// What the splits of the attention found, and how many are done.
    pub parts: DevBuf,
    pub parts_done: DevBuf,
    pub projected: DevBuf,
    pub attention_out: DevBuf,
    pub experts_mixed: DevBuf,
    pub experts_gated: DevBuf,
    pub experts_in: DevBuf,
    pub experts_in_q8: Q8Buf,
    /// The router's logits, its choice (i32) with the weights, and a counter for its blocks.
    pub scores: DevBuf,
    pub chosen: DevBuf,
    pub shares: DevBuf,
    pub counter: DevBuf,
    /// q8 with a scale per 16 values.
    pub hidden: DevBuf,
    pub hidden_scales: DevBuf,
    pub expert_parts: DevBuf,
    pub barrier: DevBuf,
    pub experts_out: DevBuf,
    /// The stream at the start of the loop, and at the end of the last pass.
    pub before_loop: DevBuf,
    pub last_pass: DevBuf,
    /// The stream at each start of a block.
    pub blocks: DevBuf,
    pub logits: DevBuf,
    /// Blocks of the kernel that does all of the experts' work, which wait for each other.
    pub expert_blocks: usize,
    pub splits: usize,
}

impl Scratch {
    pub fn new(gpu: &Gpu, c: &Config) -> Result<Self> {
        let f = |values: usize| gpu.alloc(values * F32);
        // as many blocks as run at once, but such that each of their 8 warps gets the same share of the rows
        let fit = gpu.blocks_at_once("ink_moe8", 256)?;
        ensure!(fit > 0, "the experts' kernel does not fit on this GPU");
        let even = |b: &usize| (4 * EXPERT).is_multiple_of(8 * b) && WIDTH.is_multiple_of(8 * b);
        let expert_blocks = (fit.div_ceil(2)..=fit).rev().find(even).unwrap_or(fit);
        // one wave of blocks
        let splits = (gpu.blocks_at_once("ink_attn_mma", 128)? / HEADS_KV).clamp(4, SPLITS);
        let blocks = c.visits().iter().filter(|v| v.layer.is_multiple_of(c.block)).count();
        Ok(Self {
            x: f(WIDTH)?,
            mixed: f(3 * WIDTH)?,
            gated: f(3 * WIDTH)?,
            normed: f(3 * WIDTH)?,
            normed_q8: Q8Buf::new(gpu, 3 * WIDTH)?,
            messages: f(4 * WIDTH)?,
            gates: f(4 * c.gate_rank)?,
            queries: f(2 * QUERIES + HEADS * RELATIVE)?,
            sink: f(HEADS + 2 * HEADS_KV * TAPS)?,
            k: f(KV)?,
            v: f(KV)?,
            attended: f(QUERIES)?,
            attended_q8: Q8Buf::new(gpu, QUERIES)?,
            parts: f(HEADS * SPLITS * (2 + HEAD))?,
            parts_done: f(HEADS_KV)?,
            projected: f(WIDTH)?,
            attention_out: f(WIDTH)?,
            experts_mixed: f(WIDTH)?,
            experts_gated: f(WIDTH)?,
            experts_in: f(WIDTH)?,
            experts_in_q8: Q8Buf::new(gpu, WIDTH)?,
            scores: f(c.n_expert)?,
            chosen: f(CHOSEN)?,
            shares: f(CHOSEN)?,
            counter: f(1)?,
            hidden: gpu.alloc(CHOSEN * EXPERT)?,
            hidden_scales: f(CHOSEN * EXPERT / 16)?,
            expert_parts: f(CHOSEN * WIDTH)?,
            barrier: f(2)?,
            experts_out: f(WIDTH)?,
            before_loop: f(WIDTH)?,
            last_pass: f(WIDTH)?,
            blocks: f(blocks * WIDTH)?,
            logits: f(c.n_vocab)?,
            expert_blocks,
            splits,
        })
    }
}
