//! Drafters: small models that guess the next tokens, for the model to check all at once. They look at what the model
//! made of the tokens it has read, its stream at four places (`Taps`), and guess a block of tokens in one go.
//!
//! What both kinds have in common is here: layers that attend to the block and to a memory of the tokens before it.

mod dflash2;
mod dspark;
mod safetensors;

use std::path::Path;

use anyhow::{Result, ensure};
use beetle_cuda::ops::{Q8, Q8Buf};
use beetle_cuda::{DevBuf, Gpu, PerStream, args};

use crate::chunk::{Room, Taps, products, products_of};
use crate::config::{Config, HEAD, HEADS_KV, KV, WIDTH};
use crate::decode::ROW;
use crate::state::CHUNK;
use crate::weights::{Table, Weights};
use dflash2::DFlash2;
use dspark::DSpark;

/// Most tokens guessed at once. With the token before them they are a block.
pub const MAX_DRAFT: usize = 7;
const BLOCK: usize = MAX_DRAFT + 1;
/// Values of the rows with which the drafters weigh the last token.
const RANK: usize = 256;
const F32: usize = size_of::<f32>();

/// What a drafter works with.
#[derive(Clone, Copy)]
pub struct Bench<'a> {
    pub gpu: &'a Gpu,
    pub cfg: &'a Config,
    /// The model's, for its embeddings and its output matrix.
    pub weights: &'a Weights,
    /// Whose memory is borrowed, and whose tokens a guess goes to.
    pub room: &'a Room,
    pub stream: usize,
    /// How many of the first tokens to choose guesses among.
    pub vocabulary: usize,
    /// The address of two i32, of which the second is the position of the first token.
    pub first: u64,
}

pub struct Drafter {
    kind: Kind,
    block: Block,
    visits: [usize; 3],
}

enum Kind {
    DSpark(DSpark),
    DFlash2(DFlash2),
}

/// The numbers that differ between drafters.
struct Shape {
    /// The visits before which the model's stream is copied; the last is the end.
    taps: Vec<usize>,
    heads: usize,
    hidden: usize,
    /// How far each layer looks back, None for all.
    windows: Vec<Option<usize>>,
    eps: f32,
    rope_base: f32,
    softcap: f32,
}

/// The VRAM a drafter takes.
pub struct Size {
    weights: usize,
    windows: Vec<Option<usize>>,
}

impl Size {
    pub fn of(path: &Path) -> Result<Self> {
        if is_dspark(path) { dspark::size(path) } else { dflash2::size(path) }
    }

    /// With room for `context` tokens in each stream.
    pub fn bytes(&self, context: usize, streams: usize) -> usize {
        let rings: usize = self.windows.iter().map(|&w| positions(w, context) * 2 * KV * 2).sum();
        // the copies of the stream, and the scratch of a block, of which the logits are the most
        self.weights + streams * rings + 4 * CHUNK * ROW + (12 << 20)
    }
}

fn is_dspark(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// The positions a layer remembers: with a window, a ring that a chunk and a block fit in besides.
fn positions(window: Option<usize>, context: usize) -> usize {
    window.map_or(context, |w| context.min(w + CHUNK + BLOCK))
}

impl Drafter {
    /// `path`: a DSpark GGUF, or the folder or the safetensors file of a DFlash2.
    pub fn load(gpu: &Gpu, path: &Path, cfg: &Config, context: usize, streams: usize) -> Result<Self> {
        let (kind, shape) = if is_dspark(path) {
            let (d, shape) = DSpark::load(gpu, path, cfg, streams)?;
            (Kind::DSpark(d), shape)
        } else {
            let (d, shape) = DFlash2::load(gpu, path, cfg)?;
            (Kind::DFlash2(d), shape)
        };
        let end = cfg.visits().len();
        let &[a, b, c, last] = &shape.taps[..] else { anyhow::bail!("the drafter does not look at 4 layers") };
        ensure!(last == end && a < b && b < c && c < end, "the drafter looks at layers this model does not have");
        let block = Block::new(gpu, cfg, shape, context, streams)?;
        Ok(Self { kind, block, visits: [a, b, c] })
    }

    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::DSpark(_) => "DSpark",
            Kind::DFlash2(_) => "DFlash2",
        }
    }

    /// What a chunk has to copy for `remember`.
    pub fn taps(&self) -> Taps {
        Taps { visits: self.visits, to: self.block.taps.ptr }
    }

    /// The address of the token (i32) that the next guess follows.
    pub fn last_token(&self) -> u64 {
        self.block.tokens.ptr
    }

    /// How many tokens can be read after one before something that a guess there looks at is overwritten.
    pub fn stays(&self) -> usize {
        let ring = |r: &Ring| {
            r.window.filter(|_| r.positions < self.block.context).map(|w| r.positions - w - MAX_DRAFT)
        };
        self.block.rings.iter().filter_map(ring).min().unwrap_or(self.block.context)
    }

    /// Take in `n` tokens in a row that the model has read, from their copies (`taps`) in the rows from `row` on. Can
    /// be recorded.
    pub fn remember(&self, on: &Bench, row: usize, n: usize) -> Result<()> {
        ensure!(n > 0 && row + n <= CHUNK, "{n} rows from {row} on are more than a chunk");
        match &self.kind {
            Kind::DSpark(d) => d.remember(on, &self.block, row, n),
            Kind::DFlash2(d) => d.remember(on, &self.block, row, n),
        }
    }

    /// Guess `k` tokens after `last_token`, which is at the position in `on` and which the model has not read. It and
    /// the guesses become the tokens of the room, for the model to check. How likely each is, if those before it are
    /// right, goes to `chances` (f32). Can be recorded.
    pub fn guess(&self, on: &Bench, k: usize, chances: u64) -> Result<()> {
        ensure!((1..=MAX_DRAFT).contains(&k), "a draft has 1 to {MAX_DRAFT} tokens");
        match &self.kind {
            Kind::DSpark(d) => d.guess(on, &self.block, k, chances)?,
            Kind::DFlash2(d) => d.guess(on, &self.block, k, chances)?,
        }
        on.gpu.copy(on.room.tokens.ptr, self.block.tokens.ptr, (k + 1) * size_of::<i32>())
    }

    /// Keep what a stream remembers and later tokens change, or go back to it.
    pub fn save(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        match &self.kind {
            Kind::DSpark(d) => d.save(gpu, stream),
            Kind::DFlash2(_) => Ok(()),
        }
    }

    pub fn restore(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        match &self.kind {
            Kind::DSpark(d) => d.restore(gpu, stream),
            Kind::DFlash2(_) => Ok(()),
        }
    }
}

/// The keys and values that a layer remembers, F16.
struct Ring {
    k: PerStream,
    v: PerStream,
    positions: usize,
    window: Option<usize>,
}

/// The matrices of a layer that both kinds have.
struct Layer {
    q: Table,
    /// Keys, then values.
    kv: Table,
    out: Table,
    q_norm: DevBuf,
    k_norm: DevBuf,
    /// Gate, then up.
    gate_up: Table,
    down: Table,
}

/// The memory of the layers, and room for a block on its way through them.
struct Block {
    shape: Shape,
    context: usize,
    rings: Vec<Ring>,
    /// Copies of the model's stream: four times `CHUNK` rows.
    taps: DevBuf,
    /// The token before the block's guesses, and the guesses (i32).
    tokens: DevBuf,
    x: DevBuf,
    normed: DevBuf,
    normed_q8: Q8Buf,
    queries: DevBuf,
    keys_values: DevBuf,
    attended: Q8Buf,
    out: DevBuf,
    gate_up: DevBuf,
    hidden: Q8Buf,
    /// After the last norm.
    last: DevBuf,
    last_q8: Q8Buf,
    logits: DevBuf,
}

impl Block {
    fn new(gpu: &Gpu, c: &Config, shape: Shape, context: usize, streams: usize) -> Result<Self> {
        let rows = |values: usize| gpu.alloc(BLOCK * values * F32);
        let q8 = |values: usize| Q8Buf::new(gpu, BLOCK * values);
        let ring = |&window: &Option<usize>| -> Result<Ring> {
            let positions = positions(window, context);
            let part = || PerStream::new(gpu, streams, positions * KV * 2);
            Ok(Ring { k: part()?, v: part()?, positions, window })
        };
        Ok(Self {
            rings: shape.windows.iter().map(ring).collect::<Result<_>>()?,
            taps: gpu.alloc(4 * CHUNK * ROW)?,
            tokens: gpu.alloc(BLOCK * size_of::<i32>())?,
            x: rows(WIDTH)?,
            normed: rows(WIDTH)?,
            normed_q8: q8(WIDTH)?,
            queries: rows(shape.heads * HEAD)?,
            keys_values: rows(2 * KV)?,
            attended: q8(shape.heads * HEAD)?,
            out: rows(WIDTH)?,
            gate_up: rows(2 * shape.hidden)?,
            hidden: q8(shape.hidden)?,
            last: rows(WIDTH)?,
            last_q8: q8(WIDTH)?,
            logits: rows(c.n_vocab)?,
            shape,
            context,
        })
    }

    /// Put keys and values of `n` tokens, twice `KV` floats each, into a layer's memory.
    fn remember(&self, on: &Bench, layer: usize, k_norm: &DevBuf, keys_values: u64, n: usize) -> Result<()> {
        let (ring, s, stride) = (&self.rings[layer], &self.shape, (2 * KV) as i32);
        let (k, v, positions) = (ring.k.of(on.stream), ring.v.of(on.stream), ring.positions as i32);
        let (norm, first) = (k_norm.ptr, on.first);
        let args =
            args![0u64, 0i32, keys_values, stride, 0i32, 0u64, norm, first, s.eps, s.rope_base, k, v, positions];
        on.gpu.launch("ink_ds_qk_rope", (2 * HEADS_KV, n), 128, args)
    }

    /// The attention of `t` rows to each other and to what is before them, from `x` to `self.out`.
    fn attend(&self, on: &Bench, layer: usize, l: &Layer, x: Q8, t: usize, window: i32) -> Result<()> {
        let (gpu, ring, s, heads) = (on.gpu, &self.rings[layer], &self.shape, self.shape.heads);
        let (queries, keys_values) = (self.queries.ptr, self.keys_values.ptr);
        products(gpu, t, &[(&l.q, x, queries, heads * HEAD), (&l.kv, x, keys_values, 2 * KV)], WIDTH)?;
        let (stride, kv_stride, heads_i) = ((heads * HEAD) as i32, (2 * KV) as i32, heads as i32);
        let (k, v, positions) = (ring.k.of(on.stream), ring.v.of(on.stream), ring.positions as i32);
        let args = args![
            queries, stride, keys_values, kv_stride, heads_i, l.q_norm.ptr, l.k_norm.ptr, on.first, s.eps,
            s.rope_base, k,
            v, positions,
        ];
        gpu.launch("ink_ds_qk_rope", (heads + 2 * HEADS_KV, t), 128, args)?;
        let Q8 { values, scales } = self.attended.q8();
        let args = args![queries, stride, heads_i, k, v, positions, on.first, t as i32, window, values, scales];
        gpu.launch("ink_ds_attn", (heads, t), 128, args)?;
        products(gpu, t, &[(&l.out, self.attended.q8(), self.out.ptr, WIDTH)], heads * HEAD)
    }

    /// The rest of a layer, from `x` to `self.out`.
    fn feed_forward(&self, on: &Bench, l: &Layer, x: Q8, t: usize) -> Result<()> {
        let hidden = self.shape.hidden;
        products(on.gpu, t, &[(&l.gate_up, x, self.gate_up.ptr, 2 * hidden)], WIDTH)?;
        let Q8 { values, scales } = self.hidden.q8();
        let args = args![self.gate_up.ptr, hidden as i32, values, scales];
        on.gpu.launch("ink_ds_swiglu_q8", (hidden / 256, t), 256, args)?;
        products(on.gpu, t, &[(&l.down, self.hidden.q8(), self.out.ptr, WIDTH)], hidden)
    }

    /// The model's logits for the block's `t` rows but the first, which is the last token's own, before the soft cap.
    fn head(&self, on: &Bench, norm: &DevBuf, t: usize) -> Result<()> {
        let last = self.last_q8.q8();
        crate::chunk::normalize(on.gpu, on.cfg, t, &[(self.x.ptr, norm.ptr, self.last.ptr, last)])?;
        let stride = on.cfg.n_vocab;
        let to = self.logits.at(stride * F32);
        products_of(on.gpu, t - 1, &[(&on.weights.output, on.vocabulary, last.at(WIDTH), to, stride)], WIDTH)
    }

    /// Normalize the block's stream for a layer.
    fn normalize(&self, on: &Bench, norm: &DevBuf, t: usize) -> Result<()> {
        let to = (self.x.ptr, norm.ptr, self.normed.ptr, self.normed_q8.q8());
        crate::chunk::normalize(on.gpu, on.cfg, t, &[to])
    }
}
