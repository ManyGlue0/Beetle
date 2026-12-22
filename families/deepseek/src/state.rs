//! What the layers remember of each stream, and the buffers a pass works in.

use anyhow::Result;
use monopoly_cuda::{DevBuf, Gpu, PerStream};

use crate::config::{Config, INDEXED};
use crate::ops::{self, EMPTY, HYPER, MIX, Pool, q8k};
use crate::weights::Ranks;

const F32: usize = size_of::<f32>();

/// Rows made of `ratio` positions each, and the positions that are not in one yet.
pub struct Rows {
    /// Rows past the end of a stream are overwritten when they are reached.
    pub done: PerStream,
    keys: PerStream,
    scores: PerStream,
    ratio: usize,
    dim: usize,
}

impl Rows {
    fn new(gpu: &Gpu, streams: usize, positions: usize, ratio: usize, dim: usize) -> Result<Self> {
        let buffer = |values: usize| PerStream::new(gpu, streams, values * F32);
        let shape = Pool { keys: 0, scores: 0, ratio, dim };
        let pending = shape.rows() * shape.width();
        let done = buffer(positions / ratio * dim)?;
        Ok(Self { done, keys: buffer(pending)?, scores: buffer(pending)?, ratio, dim })
    }

    /// Values per stream: those that stay, and those that later tokens change.
    fn values(positions: usize, ratio: usize, dim: usize) -> [usize; 2] {
        let shape = Pool { keys: 0, scores: 0, ratio, dim };
        [positions / ratio * dim, 2 * shape.rows() * shape.width()]
    }

    pub fn pool(&self, stream: usize) -> Pool {
        Pool { keys: self.keys.of(stream), scores: self.scores.of(stream), ratio: self.ratio, dim: self.dim }
    }

    /// The address of a stream's row `n`.
    pub fn row(&self, stream: usize, n: usize) -> u64 {
        self.done.of(stream) + (n * self.dim * F32) as u64
    }

    fn clear(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        ops::fill(gpu, self.keys.of(stream), 0.0, self.keys.part / F32)?;
        ops::fill(gpu, self.scores.of(stream), EMPTY, self.scores.part / F32)
    }
}

pub struct Memory {
    /// The rows of the last positions, that of position `p` at `p` modulo their number.
    pub window: PerStream,
    pub compressed: Option<Rows>,
    pub index: Option<Rows>,
}

#[derive(Clone, Copy)]
pub struct Shape {
    /// Per stream.
    pub positions: usize,
    pub streams: usize,
}

pub struct State {
    pub shape: Shape,
    /// The hyper-connection streams after the last token, which the logits come from [HYPER][d].
    pub last: PerStream,
    pub layers: Vec<Memory>,
}

impl State {
    pub fn new(gpu: &Gpu, c: &Config, shape: Shape) -> Result<Self> {
        let Shape { positions, streams } = shape;
        let layer = |&ratio: &usize| {
            let rows = |dim| Rows::new(gpu, streams, positions, ratio, dim).map(Some);
            Ok(Memory {
                window: PerStream::new(gpu, streams, c.window * c.head * F32)?,
                compressed: if ratio > 0 { rows(c.head)? } else { None },
                index: if ratio == INDEXED { rows(c.idx_dim)? } else { None },
            })
        };
        let last = PerStream::new(gpu, streams, HYPER * c.n_embd * F32)?;
        let state = Self { shape, last, layers: c.ratios.iter().map(layer).collect::<Result<_>>()? };
        for stream in 0..streams {
            state.clear(gpu, stream)?;
        }
        Ok(state)
    }

    /// Per stream: bytes that stay, and bytes that later tokens change.
    fn bytes_of(c: &Config, positions: usize) -> [usize; 2] {
        let mut sum = [0, HYPER * c.n_embd * F32];
        for &ratio in &c.ratios {
            sum[1] += c.window * c.head * F32;
            let dims = [(ratio > 0, c.head), (ratio == INDEXED, c.idx_dim)];
            for (_, dim) in dims.into_iter().filter(|&(there, _)| there) {
                let [stay, change] = Rows::values(positions, ratio, dim);
                sum[0] += stay * F32;
                sum[1] += change * F32;
            }
        }
        sum
    }

    /// VRAM for all streams.
    pub fn bytes(c: &Config, s: Shape) -> usize {
        s.streams * Self::bytes_of(c, s.positions).iter().sum::<usize>()
    }

    /// RAM for a copy of what `changing` gives.
    pub fn copy_bytes(c: &Config) -> usize {
        Self::bytes_of(c, 0)[1]
    }

    /// The pieces of a stream's state that later tokens change: an address and a number of bytes each.
    pub fn changing(&self, stream: usize) -> Vec<(u64, usize)> {
        let pieces = self.layers.iter().flat_map(|layer| {
            let rows = layer.compressed.iter().chain(&layer.index);
            [&layer.window].into_iter().chain(rows.flat_map(|r| [&r.keys, &r.scores]))
        });
        [&self.last].into_iter().chain(pieces).map(|p| (p.of(stream), p.part)).collect()
    }

    /// Forget a stream.
    pub fn clear(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        // windows need nothing: attention sees only the positions there are
        self.layers.iter().flat_map(|l| l.compressed.iter().chain(&l.index)).try_for_each(|r| r.clear(gpu, stream))
    }
}

/// Tokens whose attention is computed at once, as far as its kernels allow.
pub const ATTENTION: usize = 64;

/// The buffers of a pass. In comments, `d` is the size of an embedding.
pub struct Scratch {
    /// Most tokens of a pass.
    pub most: usize,

    // a row for every token of a pass
    /// Hyper-connection streams [HYPER][d], before and after the part of a layer that runs.
    pub streams: [DevBuf; 2],
    pub scale: DevBuf,
    pub mix: DevBuf,
    pub split: DevBuf,
    /// The normed input of a layer's part [d], also as Q8_K, and its output.
    pub input: DevBuf,
    pub input_q8k: DevBuf,
    pub output: DevBuf,
    /// The shared expert's gate and up activations, their product as Q8_K, and its output [d].
    pub gate: DevBuf,
    pub up: DevBuf,
    pub between: DevBuf,
    pub shared: DevBuf,
    /// Two rows for the rows of attention, and before the second the window as it was.
    pub rows: DevBuf,
    pub past: DevBuf,
    /// The scores of the experts of a layer and of the next.
    pub scores: DevBuf,

    // a row for each of `ATTENTION` tokens
    pub rank: [DevBuf; 2],
    pub rank_q8k: DevBuf,
    pub queries: DevBuf,
    pub heads: DevBuf,
    pub heads_q8k: DevBuf,
    pub low: DevBuf,
    pub low_q8k: DevBuf,
    pub keys: DevBuf,
    pub key_scores: DevBuf,
    pub index_queries: DevBuf,
    pub index_heads: DevBuf,

    // for one token
    pub index_scores: DevBuf,
    pub allowed: DevBuf,
    /// The activations of its experts [experts][ff], and as Q8_K.
    pub experts: DevBuf,
    pub experts_q8k: DevBuf,
}

impl Scratch {
    pub fn new(gpu: &Gpu, c: &Config, ranks: Ranks, positions: usize, most: usize) -> Result<Self> {
        let mut sizes = Self::sizes(c, ranks, positions, most).into_iter();
        let mut next = || gpu.alloc(sizes.next().expect("a size for every buffer"));
        Ok(Self {
            most,
            streams: [next()?, next()?],
            scale: next()?,
            mix: next()?,
            split: next()?,
            input: next()?,
            input_q8k: next()?,
            output: next()?,
            gate: next()?,
            up: next()?,
            between: next()?,
            shared: next()?,
            rows: next()?,
            past: next()?,
            scores: next()?,
            rank: [next()?, next()?],
            rank_q8k: next()?,
            queries: next()?,
            heads: next()?,
            heads_q8k: next()?,
            low: next()?,
            low_q8k: next()?,
            keys: next()?,
            key_scores: next()?,
            index_queries: next()?,
            index_heads: next()?,
            index_scores: next()?,
            allowed: next()?,
            experts: next()?,
            experts_q8k: next()?,
        })
    }

    /// The bytes of each buffer, in the order above.
    fn sizes(c: &Config, r: Ranks, positions: usize, most: usize) -> [usize; 31] {
        let (t, few) = (most, most.min(ATTENTION));
        let (d, heads, low) = (c.n_embd * F32, c.heads(), r.out * r.groups);
        let row = c.head * F32;
        // a row of attention and one of the indexer's, both with the overlap of a ratio of 4
        let width = 2 * c.head.max(c.idx_dim) * F32;
        let rows = positions / INDEXED + 1;
        [
            t * HYPER * d,
            t * HYPER * d,
            t * F32,
            t * MIX * F32,
            t * MIX * F32,
            t * d,
            t * q8k(c.n_embd),
            t * d,
            t * c.n_ff * F32,
            t * c.n_ff * F32,
            t * q8k(c.n_ff),
            t * d,
            t * row,
            (c.window + t) * row,
            2 * t * c.n_expert * F32,
            few * r.q * F32,
            few * r.q * F32,
            few * q8k(r.q),
            few * heads * F32,
            few * heads * F32,
            few * q8k(heads),
            few * low * F32,
            few * q8k(low),
            few * width,
            few * width,
            few * c.idx_heads * c.idx_dim * F32,
            few * c.idx_heads * F32,
            rows * F32,
            rows,
            c.n_expert_used * c.n_ff * F32,
            c.n_expert_used * q8k(c.n_ff),
        ]
    }

    /// The VRAM `new` takes.
    pub fn bytes(c: &Config, ranks: Ranks, positions: usize, most: usize) -> usize {
        Self::sizes(c, ranks, positions, most).iter().sum()
    }
}
