//! What a pass reads and writes on the GPU besides the weights: the state of the streams and the scratch.

use anyhow::Result;
use monopoly_cuda::gated::rope_table;
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{DevBuf, Gpu, PerStream};

use crate::network::{Config, Memory, Rope, Shape};

const F32: usize = size_of::<f32>();
/// Numbers that say where in an image a position is.
const PLACE: usize = 3;

/// Something that is remembered of each stream.
pub struct Kept {
    pub memory: Memory,
    pub all: PerStream,
}

/// Each stream's table for the rotations of `rope`.
pub struct Turns {
    pub rope: Rope,
    pub all: PerStream,
}

/// The state of every stream: a sequence of its own each.
pub struct State {
    pub layers: Vec<Vec<Kept>>,
    pub drafter: Vec<Kept>,
    /// The rope tables (`rope_table`), followed by room for a (t, h, w) position per cell where images need that.
    pub ropes: Vec<Turns>,
    pub kv: KvFormats,
    /// Positions of each stream.
    pub positions: usize,
}

impl Memory {
    /// Bytes for a stream of so many positions.
    fn bytes(self, positions: usize) -> usize {
        match self {
            Self::Changing(bytes) => bytes,
            Self::Rows(bytes) => positions * bytes,
        }
    }
}

impl Rope {
    fn has_places(&self) -> bool {
        self.sections.iter().any(|&s| s != 0)
    }
}

impl State {
    pub(crate) fn new(
        gpu: &Gpu,
        shape: &Shape,
        drafter: &[Memory],
        kv: KvFormats,
        positions: usize,
        streams: usize,
    ) -> Result<Self> {
        let keep = |memory: &Memory| {
            let all = PerStream::new(gpu, streams, memory.bytes(positions))?;
            Ok(Kept { memory: *memory, all })
        };
        let layer = |memories: &Vec<Memory>| memories.iter().map(keep).collect::<Result<Vec<_>>>();
        let rope = |rope: &Rope| {
            let mut table = rope_table(rope.base, rope.n_rot, rope.sections)?;
            let places = if rope.has_places() { PLACE * positions } else { 0 };
            table.resize(table.len() + places, 0.0);
            let all = PerStream::new(gpu, streams, table.len() * F32)?;
            (0..streams).try_for_each(|s| gpu.write(all.of(s), &table))?;
            Ok(Turns { rope: *rope, all })
        };
        Ok(Self {
            layers: shape.layers.iter().map(layer).collect::<Result<_>>()?,
            drafter: drafter.iter().map(keep).collect::<Result<_>>()?,
            ropes: shape.ropes.iter().map(rope).collect::<Result<_>>()?,
            kv,
            positions,
        })
    }

    /// The pieces of a stream's state that every token changes, as (address, bytes): the model's own. The rest is per
    /// position, and what the first positions hold stays valid whatever follows them.
    pub fn changing(&self, stream: usize) -> Vec<(u64, usize)> {
        pieces(self.layers.iter().flatten(), stream)
    }

    /// And the drafter's.
    pub fn changing_of_drafter(&self, stream: usize) -> Vec<(u64, usize)> {
        pieces(self.drafter.iter(), stream)
    }

    /// VRAM for a stream of so many positions.
    pub(crate) fn bytes(shape: &Shape, drafter: &[Memory], positions: usize) -> usize {
        let memories = shape.layers.iter().flatten().chain(drafter);
        let places = shape.ropes.iter().filter(|rope| rope.has_places()).count() * PLACE * F32;
        memories.map(|m| m.bytes(positions)).sum::<usize>() + places * positions
    }

    /// Bytes of a stream's state that every token changes.
    pub(crate) fn changing_bytes<'a>(memories: impl IntoIterator<Item = &'a Memory>) -> usize {
        let changing = |m: &Memory| if let Memory::Changing(bytes) = *m { bytes } else { 0 };
        memories.into_iter().map(changing).sum()
    }
}

fn pieces<'a>(kept: impl Iterator<Item = &'a Kept>, stream: usize) -> Vec<(u64, usize)> {
    kept.filter(|k| matches!(k.memory, Memory::Changing(_))).map(|k| (k.all.of(stream), k.all.part)).collect()
}

/// What `State::changing` was after each token of a short pass but the last, so that drafts can be taken back.
pub struct Slots {
    /// For each piece, its states one after the other.
    pub pieces: Vec<DevBuf>,
    pub count: usize,
}

impl Slots {
    pub(crate) fn new(gpu: &Gpu, state: &State, count: usize) -> Result<Self> {
        let sizes = state.changing(0).into_iter();
        let pieces = sizes.map(|(_, bytes)| gpu.alloc(count * bytes)).collect::<Result<_>>()?;
        Ok(Self { pieces, count })
    }
}

/// Room for the values between the kernels of a pass over up to `cap` tokens; row t of a buffer belongs to token t.
pub struct Scratch {
    pub cap: usize,
    /// The tokens (i32) and the position of the first.
    pub tokens: DevBuf,
    pub position: DevBuf,
    /// The sums over the blocks so far; a block's input, which is their norm, and its output.
    pub h: DevBuf,
    pub x: DevBuf,
    pub y: DevBuf,
    /// The input of the product at hand, quantized.
    pub q8: Q8Buf,
    /// Partial sums of products that are split along K.
    pub parts: DevBuf,
    /// The cells each token attends to, for `Cells::All`.
    pub spans: DevBuf,
    /// The lists of `Config::scratch`, all in the same place.
    lists: Vec<Vec<u64>>,
    sm_count: usize,
    _region: DevBuf,
}

/// Chunks of cells in a scratch for one token at most, for when there is no GPU to ask yet.
const MOST_CHUNKS: usize = 64;

/// Chunks the cells are split into per KV head, in a scratch for `cap` tokens: for one, two blocks per SM.
fn chunks(cap: usize, sm_count: usize, kv: usize) -> usize {
    if cap == 1 { (2 * sm_count / kv).clamp(1, MOST_CHUNKS) } else { 8 }
}

/// Bytes of parts for `cap` tokens.
fn total(cap: usize, parts: &[usize]) -> usize {
    parts.iter().map(|&n| (cap * n * F32).next_multiple_of(256)).sum()
}

impl Scratch {
    /// For chunks of up to `cap` tokens. A scratch for one token is for decoding: passes over it use the kernels that
    /// are fused for that.
    pub fn new(gpu: &Gpu, cfg: &impl Config, shape: &Shape, cap: usize) -> Result<Self> {
        let f = |per_token: usize| gpu.alloc(cap * per_token * F32);
        let sm_count = gpu.info.sm_count;
        let lists = cfg.scratch(&|kv| chunks(cap, sm_count, kv));
        let region = gpu.alloc(lists.iter().map(|parts| total(cap, parts)).max().unwrap_or(0))?;
        let at = |parts: &Vec<usize>| (0..parts.len()).map(|i| region.at(total(cap, &parts[..i]))).collect();
        Ok(Self {
            cap,
            tokens: f(1)?,
            position: gpu.alloc(size_of::<i32>())?,
            h: f(shape.width)?,
            x: f(shape.width)?,
            y: f(shape.width)?,
            q8: Q8Buf::new(gpu, cap * shape.widest)?,
            parts: f(shape.parts)?,
            spans: f(2)?,
            lists: lists.iter().map(at).collect(),
            sm_count,
            _region: region,
        })
    }

    /// The parts of list `i` of `Config::scratch`.
    pub fn list(&self, i: usize) -> &[u64] {
        &self.lists[i]
    }

    /// Chunks of cells of an attention over so many KV heads.
    pub fn chunks(&self, kv: usize) -> usize {
        chunks(self.cap, self.sm_count, kv)
    }

    /// About how much VRAM that takes.
    pub(crate) fn bytes(cfg: &impl Config, shape: &Shape, cap: usize) -> usize {
        let lists = cfg.scratch(&|_| if cap == 1 { MOST_CHUNKS } else { 8 });
        let region = lists.iter().map(|parts| total(cap, parts)).max().unwrap_or(0);
        region + cap * ((3 * shape.width + shape.parts + 3) * F32 + shape.widest * 9 / 8)
    }
}
