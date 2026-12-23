//! What a pass reads and writes on the GPU besides the weights: the state of the streams and the scratch.

use anyhow::Result;
use monopoly_core::{Gguf, codecs};
use monopoly_cuda::attention::{self, SPAN, rope_table};
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{DevBuf, Gpu, PerStream};

use crate::network::{Config, DrafterShape, Memory, Rope, Shape};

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
    /// The rope tables (`rope_table`), the drafter's last, followed by room for a (t, h, w) position per cell where
    /// images need that.
    pub ropes: Vec<Turns>,
    pub kv: KvFormats,
    pub rooms: Rooms,
    /// Room of `Config::by_position` bytes for each position, which layers use one after the other.
    pub by_position: DevBuf,
}

/// How many positions there is room for.
#[derive(Clone, Copy, Debug)]
pub struct Rooms {
    /// Of each stream.
    pub positions: usize,
    /// More than a window has: a pass writes all of its tokens before the first one looks back.
    pub margin: usize,
}

/// Positions that a stream can go back by, whatever has been written.
const BACK: usize = 64;

impl Rooms {
    /// For passes over up to `tokens`.
    pub fn new(positions: usize, tokens: usize) -> Self {
        Self { positions, margin: tokens + BACK }
    }

    /// The cells for a window (0: none), and whether they are a ring.
    pub fn cells(self, window: usize) -> (usize, bool) {
        let ring = window + self.margin;
        if window == 0 || ring >= self.positions { (self.positions, false) } else { (ring, true) }
    }

    /// The cells for something that is kept by position, whether they are a ring, and how many of the last positions
    /// are needed; nothing if it changes with every token.
    pub fn of(self, memory: Memory) -> Option<(usize, bool, usize)> {
        match memory {
            Memory::Changing(_) => None,
            Memory::Rows { window, .. } => {
                let (cells, ring) = self.cells(window);
                Some((cells, ring, window))
            }
            Memory::Last { reach, .. } => {
                let cells = reach + BACK;
                Some(if cells < self.positions { (cells, true, reach) } else { (self.positions, false, reach) })
            }
        }
    }

    /// Bytes for a stream.
    fn bytes(self, memory: Memory) -> usize {
        let (Memory::Changing(bytes) | Memory::Rows { bytes, .. } | Memory::Last { bytes, .. }) = memory;
        self.of(memory).map_or(1, |(cells, ..)| cells) * bytes
    }

    /// Whether what follows can undo what was there, so that going back takes a copy.
    fn overwritten(self, memory: Memory) -> bool {
        self.of(memory).is_none_or(|(_, ring, _)| ring)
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
        model: &Gguf,
        shape: &Shape,
        drafter: Option<&DrafterShape>,
        kv: KvFormats,
        rooms: Rooms,
        streams: usize,
        by_position: usize,
    ) -> Result<Self> {
        let keep = |memory: &Memory| {
            let all = PerStream::new(gpu, streams, rooms.bytes(*memory))?;
            Ok(Kept { memory: *memory, all })
        };
        let layer = |memories: &Vec<Memory>| memories.iter().map(keep).collect::<Result<Vec<_>>>();
        let rope = |rope: &Rope| {
            let factors = match rope.factors {
                Some(name) => {
                    let t = model.require(name)?;
                    codecs::dequant_row(t.ty.id(), model.data(t), t.row_len())
                }
                None => Vec::new(),
            };
            let mut table = rope_table(rope.base, rope.n_rot, rope.sections, rope.neighbours, &factors)?;
            let places = if rope.has_places() { PLACE * rooms.positions } else { 0 };
            table.resize(table.len() + places, 0.0);
            let all = PerStream::new(gpu, streams, table.len() * F32)?;
            (0..streams).try_for_each(|s| gpu.write(all.of(s), &table))?;
            Ok(Turns { rope: *rope, all })
        };
        Ok(Self {
            layers: shape.layers.iter().map(layer).collect::<Result<_>>()?,
            drafter: drafter.iter().flat_map(|d| &d.memory).map(keep).collect::<Result<_>>()?,
            ropes: shape.ropes.iter().chain(drafter.iter().flat_map(|d| &d.ropes)).map(rope).collect::<Result<_>>()?,
            kv,
            rooms,
            by_position: gpu.alloc((by_position * rooms.positions).max(1))?,
        })
    }

    /// The pieces of a stream's state that every token of the model changes, as (address, bytes).
    pub fn changing(&self, stream: usize) -> Vec<(u64, usize)> {
        pieces(self.layers.iter().flatten().filter(|k| matches!(k.memory, Memory::Changing(_))), stream)
    }

    /// The same, of the drafter too.
    pub fn all_changing(&self, stream: usize) -> Vec<(u64, usize)> {
        pieces(self.all().filter(|k| matches!(k.memory, Memory::Changing(_))), stream)
    }

    /// Those that a copy has to have: the rest is per position, and what the first positions hold stays valid whatever
    /// follows them.
    pub fn overwritten(&self, stream: usize) -> Vec<(u64, usize)> {
        pieces(self.all().filter(|k| self.rooms.overwritten(k.memory)), stream)
    }

    fn all(&self) -> impl Iterator<Item = &Kept> {
        self.layers.iter().flatten().chain(&self.drafter)
    }

    /// Whether a stream that has had `written` tokens can go back to the first `n` of them.
    pub fn holds(&self, written: usize, n: usize) -> bool {
        n == written
            || self.all().all(|k| {
                self.rooms.of(k.memory).is_some_and(|(cells, ring, needed)| !ring || n + cells >= written + needed)
            })
    }

    /// VRAM for a stream, and for the copy of it.
    pub(crate) fn bytes(shape: &Shape, drafter: &[Memory], rooms: Rooms) -> usize {
        let memories = || shape.layers.iter().flatten().chain(drafter);
        let copied = memories().filter(|&&m| rooms.overwritten(m)).map(|&m| rooms.bytes(m)).sum::<usize>();
        let places = shape.ropes.iter().filter(|rope| rope.has_places()).count() * PLACE * F32;
        memories().map(|&m| rooms.bytes(m)).sum::<usize>() + copied + places * rooms.positions
    }

    /// Bytes of a stream's state that every token changes.
    pub(crate) fn changing_bytes<'a>(memories: impl IntoIterator<Item = &'a Memory>) -> usize {
        let changing = |m: &Memory| if let Memory::Changing(bytes) = *m { bytes } else { 0 };
        memories.into_iter().map(changing).sum()
    }
}

fn pieces<'a>(kept: impl Iterator<Item = &'a Kept>, stream: usize) -> Vec<(u64, usize)> {
    kept.map(|k| (k.all.of(stream), k.all.part)).collect()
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
    /// Room for `Pass::ends`.
    pub(crate) ends: DevBuf,
    /// The sums over the blocks so far; a block's input, which is their norm, and its output.
    pub h: DevBuf,
    pub x: DevBuf,
    pub y: DevBuf,
    /// The input of the product at hand, quantized.
    pub q8: Q8Buf,
    /// Partial sums of products that are split along K.
    pub parts: DevBuf,
    /// The cells each token attends to (`Cells::Spans`), for each of `windows`.
    spans: DevBuf,
    pub(crate) windows: Vec<usize>,
    /// The lists of `Config::scratch`, all in the same place.
    lists: Vec<Vec<u64>>,
    /// How many of them are the model's: the drafter's follow.
    own_lists: usize,
    /// The inputs of the layers `tapped`, side by side in a row for each token, quantized.
    pub taps: Q8Buf,
    pub(crate) tapped: Vec<usize>,
    _region: DevBuf,
}

/// Bytes of parts for `cap` tokens.
fn total(cap: usize, parts: &[usize]) -> usize {
    parts.iter().map(|&n| (cap * n * F32).next_multiple_of(256)).sum()
}

/// The sizes of a scratch, per token.
pub(crate) struct Room {
    pub width: usize,
    /// The widest input of a product, and the widest output of one that is split along its input.
    pub widest: usize,
    pub parts: usize,
    pub windows: Vec<usize>,
    pub lists: Vec<Vec<usize>>,
    pub own_lists: usize,
    pub tapped: Vec<usize>,
}

impl Room {
    /// For the passes of a model over up to `cap` tokens and what its drafter does with them. `chunks` as for
    /// `Config::scratch`.
    fn of(
        cfg: &impl Config,
        shape: &Shape,
        drafter: Option<&DrafterShape>,
        chunks: &dyn Fn(usize) -> usize,
        cap: usize,
    ) -> Self {
        let mut lists = cfg.scratch(chunks);
        let own_lists = lists.len();
        lists.extend(drafter.iter().filter(|d| cap == 1 || !d.single).flat_map(|d| d.scratch.clone()));
        Self {
            width: shape.width,
            widest: shape.widest,
            parts: shape.parts,
            windows: shape.windows(),
            lists,
            own_lists,
            tapped: drafter.map_or(Vec::new(), |d| d.taps.clone()),
        }
    }

    fn region(&self, cap: usize) -> usize {
        self.lists.iter().map(|parts| total(cap, parts)).max().unwrap_or(0)
    }

    /// About how much VRAM a scratch for `cap` tokens takes.
    pub fn bytes(&self, cap: usize) -> usize {
        let quantized = self.widest + self.tapped.len() * self.width;
        let floats = 3 * self.width + self.parts + 1;
        self.region(cap) + cap * (floats * F32 + self.windows.len() * SPAN + quantized * 9 / 8)
    }
}

impl Scratch {
    /// For chunks of up to `cap` tokens. A scratch for one token is for decoding: passes over it use the kernels that
    /// are fused for that.
    pub fn new(
        gpu: &Gpu,
        cfg: &impl Config,
        shape: &Shape,
        drafter: Option<&DrafterShape>,
        cap: usize,
    ) -> Result<Self> {
        Self::with(gpu, Room::of(cfg, shape, drafter, &|kv| attention::chunks(gpu, kv, cap), cap), cap)
    }

    pub(crate) fn with(gpu: &Gpu, room: Room, cap: usize) -> Result<Self> {
        let f = |per_token: usize| gpu.alloc(cap * per_token * F32);
        let region = gpu.alloc(room.region(cap))?;
        let at = |parts: &Vec<usize>| (0..parts.len()).map(|i| region.at(total(cap, &parts[..i]))).collect();
        Ok(Self {
            cap,
            tokens: f(1)?,
            position: gpu.alloc(size_of::<i32>())?,
            ends: f(1)?,
            h: f(room.width)?,
            x: f(room.width)?,
            y: f(room.width)?,
            q8: Q8Buf::new(gpu, cap * room.widest)?,
            parts: f(room.parts)?,
            spans: gpu.alloc((room.windows.len() * cap * SPAN).max(1))?,
            windows: room.windows,
            lists: room.lists.iter().map(at).collect(),
            own_lists: room.own_lists,
            taps: Q8Buf::new(gpu, (cap * room.tapped.len() * room.width).max(1))?,
            tapped: room.tapped,
            _region: region,
        })
    }

    /// The parts of list `i` of `Config::scratch`.
    pub fn list(&self, i: usize) -> &[u64] {
        &self.lists[i]
    }

    /// The parts of list `i` of `DrafterShape::scratch`.
    pub fn drafter_list(&self, i: usize) -> &[u64] {
        &self.lists[self.own_lists + i]
    }

    /// The cells each token attends to with one of the model's windows.
    pub fn spans(&self, window: usize) -> u64 {
        let i = self.windows.iter().position(|&w| w == window).expect("no layer has this window");
        self.spans.at(i * self.cap * SPAN)
    }

    /// About how much VRAM that takes.
    pub(crate) fn bytes(cfg: &impl Config, shape: &Shape, drafter: Option<&DrafterShape>, cap: usize) -> usize {
        let chunks = if cap == 1 { attention::MOST_CHUNKS } else { 8 };
        Room::of(cfg, shape, drafter, &|_| chunks, cap).bytes(cap)
    }
}
