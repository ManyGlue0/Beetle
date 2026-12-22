//! What the layers remember of each stream, and the buffers a pass works in.

use anyhow::Result;
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::{Config, DELTA, SMALL};
use crate::ops::{self, HYPER, LATENT, MIX, SHORT};

const F32: usize = size_of::<f32>();

/// A buffer with a part for every stream.
pub struct PerStream {
    buf: DevBuf,
    pub part: usize,
}

impl PerStream {
    fn new(gpu: &Gpu, streams: usize, part: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(streams * part)?, part })
    }

    pub fn of(&self, stream: usize) -> u64 {
        self.buf.at(stream * self.part)
    }
}

/// How latent attention keeps its latents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LatentFormat {
    #[default]
    F16,
    /// int8 with an f16 scale for every 32 values: about half the memory.
    Q8,
}

impl LatentFormat {
    /// Bytes per position of the latents, and of their scales.
    fn bytes(self) -> (usize, usize) {
        match self {
            Self::F16 => (LATENT * 2, 0),
            Self::Q8 => (LATENT, LATENT / 32 * 2),
        }
    }
}

pub enum Memory {
    /// Linear attention: a matrix per head, and the last inputs of the convolutions.
    Delta {
        state: PerStream,
        conv: PerStream,
        /// Both as they were before a draft.
        before: Option<(PerStream, PerStream)>,
    },
    /// Latent attention: a latent per position, and the indexer's pooled keys. Positions past the end of a stream are
    /// overwritten when they are reached, so going back needs nothing but the rings.
    Latent {
        latents: PerStream,
        scales: Option<PerStream>,
        pools: PerStream,
        ring_keys: PerStream,
        ring_gates: PerStream,
    },
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub latents: LatentFormat,
    /// Per stream, a multiple of the indexer's pools.
    pub positions: usize,
    pub streams: usize,
    /// The layer that drafts too.
    pub head: bool,
}

pub struct State {
    pub shape: Shape,
    pub layers: Vec<Memory>,
    /// Up to `SHORT` normed states after the last tokens: of all that the layer that drafts has not read yet, or
    /// without it of the last one.
    pub waiting: PerStream,
}

impl State {
    pub fn new(gpu: &Gpu, c: &Config, shape: Shape) -> Result<Self> {
        let Shape { latents, positions, streams, head } = shape;
        let buffer = |part| PerStream::new(gpu, streams, part);
        let ring = c.idx_pool * c.idx_dim * F32;
        let recurrent = || anyhow::Ok((buffer(Self::matrices(c))?, buffer(Self::convolutions(c))?));
        let layer = |l: usize| {
            Ok(if c.is_recurrent[l] {
                let (state, conv) = recurrent()?;
                Memory::Delta { state, conv, before: if head { Some(recurrent()?) } else { None } }
            } else {
                let (values, scales) = latents.bytes();
                Memory::Latent {
                    latents: buffer(positions * values)?,
                    scales: if scales > 0 { Some(buffer(positions * scales)?) } else { None },
                    pools: buffer((positions / c.idx_pool + 1) * c.idx_dim * F32)?,
                    ring_keys: buffer(ring)?,
                    ring_gates: buffer(ring)?,
                }
            })
        };
        Ok(Self {
            shape,
            layers: (0..c.n_layer + head as usize).map(layer).collect::<Result<_>>()?,
            waiting: buffer(SHORT * c.n_embd * F32)?,
        })
    }

    fn matrices(c: &Config) -> usize {
        c.n_head * DELTA * DELTA * F32
    }

    fn convolutions(c: &Config) -> usize {
        3 * c.delta() * (c.conv - 1) * F32
    }

    /// VRAM for all streams.
    pub fn bytes(c: &Config, s: Shape) -> usize {
        let layers = &c.is_recurrent[..c.n_layer + s.head as usize];
        let recurrent = layers.iter().filter(|&&r| r).count();
        let copies = 1 + s.head as usize;
        let (values, scales) = s.latents.bytes();
        let pools = (s.positions / c.idx_pool + 1 + 2 * c.idx_pool) * c.idx_dim * F32;
        let latent = s.positions * (values + scales) + pools;
        s.streams
            * (recurrent * copies * (Self::matrices(c) + Self::convolutions(c))
                + (layers.len() - recurrent) * latent
                + SHORT * c.n_embd * F32)
    }

    /// RAM for a copy of what `changing` gives.
    pub fn copy_bytes(c: &Config, head: bool) -> usize {
        let layers = &c.is_recurrent[..c.n_layer + head as usize];
        let recurrent = layers.iter().filter(|&&r| r).count();
        recurrent * (Self::matrices(c) + Self::convolutions(c))
            + (layers.len() - recurrent) * 2 * c.idx_pool * c.idx_dim * F32
            + SHORT * c.n_embd * F32
    }

    /// The pieces of a stream's state that later tokens change: an address and a number of bytes each.
    pub fn changing(&self, stream: usize) -> Vec<(u64, usize)> {
        let pieces = self.layers.iter().flat_map(|layer| match layer {
            Memory::Delta { state, conv, .. } => [state, conv],
            Memory::Latent { ring_keys, ring_gates, .. } => [ring_keys, ring_gates],
        });
        pieces.chain([&self.waiting]).map(|p| (p.of(stream), p.part)).collect()
    }

    /// Take back the token after the one whose state was saved.
    pub fn take_back(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        for layer in &self.layers {
            if let Memory::Delta { state, conv, before: Some((state_before, conv_before)) } = layer {
                gpu.copy(state.of(stream), state_before.of(stream), state.part)?;
                gpu.copy(conv.of(stream), conv_before.of(stream), conv.part)?;
            }
        }
        Ok(())
    }
}

/// Tokens whose attention over the latents is computed at once.
pub const ATTENTION: usize = 256;

/// The buffers of a pass. A long prompt goes through each layer as a whole (so that the layer's experts are read once)
/// and through most of its operations in chunks. In comments, the tokens' values are [most] or [chunk] rows.
pub struct Scratch {
    /// Most tokens of a pass, and of a chunk.
    pub most: usize,
    pub chunk: usize,

    // for every token of a pass
    /// Hyper-connection streams.
    pub streams: DevBuf,
    /// The normed input of a layer's part, and its output.
    pub input: DevBuf,
    pub output: DevBuf,
    pub mix: DevBuf,
    /// The rows each expert gets, one expert after the other, and their weights.
    pub ids: DevBuf,
    pub weights: DevBuf,

    // for a chunk
    pub x: DevBuf,
    pub flat: DevBuf,
    pub mixes: DevBuf,
    pub wide: [DevBuf; 4],
    pub small: [DevBuf; 3],
    pub selected: DevBuf,
    pub counts: DevBuf,
    pub scores: DevBuf,
    /// An expert's rows, between its matrices, and its output.
    pub expert_in: DevBuf,
    pub expert_gate: DevBuf,
    pub expert_up: DevBuf,
    pub expert_out: DevBuf,

    // for `ATTENTION` tokens
    pub queries: DevBuf,
    pub attended: DevBuf,
    pub partial: DevBuf,
    pub pool_scores: DevBuf,

    /// Each token's experts apart, [experts][chunk], to add them up in the same order every time.
    pub apart: Option<DevBuf>,
}

impl Scratch {
    pub fn new(gpu: &Gpu, c: &Config, positions: usize, most: usize, chunk: usize, ordered: bool) -> Result<Self> {
        // the short passes need their room too
        let (most, chunk) = (most.max(SHORT), chunk.max(SHORT));
        let sizes = Sizes::new(c, chunk);
        let alloc = |values: usize| gpu.alloc(values * F32);
        let Sizes { d, few, .. } = sizes;
        Ok(Self {
            most,
            chunk,
            streams: alloc(most * HYPER * d)?,
            input: alloc(most * d)?,
            output: alloc(most * d)?,
            mix: alloc(most * MIX)?,
            ids: alloc(most * c.n_expert_used)?,
            weights: alloc(most * c.n_expert_used)?,
            x: alloc(chunk * d)?,
            flat: alloc(chunk * HYPER * d)?,
            mixes: alloc(chunk * MIX)?,
            wide: [alloc(sizes.wide)?, alloc(sizes.wide)?, alloc(sizes.wide)?, alloc(sizes.wide)?],
            small: [alloc(chunk * SMALL)?, alloc(chunk * SMALL)?, alloc(chunk * SMALL)?],
            selected: alloc(chunk * Self::stride(c))?,
            counts: alloc(chunk)?,
            scores: alloc(sizes.scores)?,
            expert_in: alloc(chunk * d)?,
            expert_gate: alloc(sizes.between)?,
            expert_up: alloc(chunk * c.n_ff_exp)?,
            expert_out: alloc(chunk * d)?,
            queries: alloc(few * c.n_head * LATENT)?,
            attended: alloc(few * c.n_head * LATENT)?,
            partial: alloc(ops::latent_scratch(c.n_head))?,
            pool_scores: alloc(few * (positions / c.idx_pool + 1))?,
            apart: if ordered { Some(alloc(c.n_expert_used * chunk * d)?) } else { None },
        })
    }

    /// Positions a token can attend to: the chosen ones and those not pooled yet.
    pub fn stride(c: &Config) -> usize {
        c.idx_top + c.idx_pool
    }

    /// The VRAM `new` takes.
    pub fn bytes(c: &Config, positions: usize, most: usize, chunk: usize, ordered: bool) -> usize {
        let (most, chunk) = (most.max(SHORT), chunk.max(SHORT));
        let s = Sizes::new(c, chunk);
        let per_token = (HYPER + 2) * s.d + MIX + 2 * c.n_expert_used;
        let per_chunk = (3 + HYPER) * s.d + MIX + 3 * SMALL + Self::stride(c) + 1 + c.n_ff_exp;
        let attention = s.few * (2 * c.n_head * LATENT + positions / c.idx_pool + 1) + ops::latent_scratch(c.n_head);
        let apart = if ordered { c.n_expert_used * chunk * s.d } else { 0 };
        F32 * (most * per_token + chunk * per_chunk + 4 * s.wide + s.scores + s.between + attention + apart)
    }
}

/// Values of the buffers whose size is not simply a number per token.
struct Sizes {
    d: usize,
    few: usize,
    wide: usize,
    scores: usize,
    between: usize,
}

impl Sizes {
    fn new(c: &Config, chunk: usize) -> Self {
        Self {
            d: c.n_embd,
            few: chunk.min(ATTENTION),
            wide: chunk * c.wide(),
            // a short pass also scores the experts of the layer after
            scores: chunk.max(2 * SHORT) * c.n_expert,
            // the fused kernels keep all experts' activations at once
            between: chunk.max(ops::BATCH * ops::BATCH_TOKENS) * c.n_ff_exp,
        }
    }
}
