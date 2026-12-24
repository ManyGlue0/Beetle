//! Weights of layers that stay in RAM, and how they get to the GPU.
//!
//! For a chunk of a prompt all of a layer's weights go into a buffer that all these layers share. The copy for the next
//! such layer runs while the GPU computes the layers before it. The weights of the last one, the resident layer, are in
//! the buffer after every prompt, so writing does not need the CPU for that one.
//!
//! VRAM that is left holds experts of the other layers that were used lately (`recent`).

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::codecs;

use crate::ops::{Matrix, PAD, Weights};
use crate::recent::{Held, Part, Recent, Source, Uses};
use crate::{DevBuf, Gpu, HostBuf, SideCopy};

/// The start of the matrices of a layer.
pub const ALIGN: usize = 256;
/// Most matrices of a layer.
const MATRICES: usize = 3;

/// Memory for the matrices of a layer that have `bytes` bytes together.
pub fn room(bytes: usize) -> usize {
    bytes + MATRICES * ALIGN + PAD
}

/// The weights of a layer in RAM, as they will be in the buffer on the GPU.
pub struct Packed {
    memory: HostBuf,
    used: usize,
    /// The buffer on the GPU.
    target: u64,
    /// The matrices as they are there.
    matrices: Vec<Weights>,
}

impl Packed {
    /// `bytes`: of all matrices.
    pub fn new(gpu: &Gpu, bytes: usize, target: u64) -> Result<Self> {
        let memory = gpu.alloc_host(room(bytes)).context("keeping a layer in RAM")?;
        Ok(Self { memory, used: 0, target, matrices: Vec::new() })
    }

    /// Add a matrix from the rows of several pieces, one after the other. It is where it will be on the GPU.
    pub fn stack(&mut self, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<Matrix> {
        ensure!(self.matrices.len() < MATRICES, "more than {MATRICES} matrices of a layer in RAM");
        let start = self.used;
        let mut weights = Weights { ptr: self.target + start as u64, fmt, n: 0, k };
        for piece in pieces {
            let (packed, data) = codecs::repack(fmt, k, piece);
            ensure!(self.used + data.len() + PAD <= self.memory.bytes, "a layer takes more room than planned");
            // SAFETY: there is room, and nobody else uses the memory yet
            unsafe { self.memory.ptr.add(self.used).copy_from_nonoverlapping(data.as_ptr(), data.len()) };
            self.used += data.len();
            weights.fmt = packed;
            weights.n += data.len() / codecs::row_bytes(packed, k);
        }
        self.used = self.used.next_multiple_of(ALIGN);
        self.matrices.push(weights);
        Ok(Matrix::view(weights))
    }

    /// Where in RAM the rows of one of the matrices are.
    pub fn rows(&self, w: &Weights) -> *const u8 {
        let offset = (w.ptr - self.target) as usize;
        assert!(offset + w.n * codecs::row_bytes(w.fmt, w.k) <= self.used, "the rows are not of this layer");
        // SAFETY: the memory is that long
        unsafe { self.memory.ptr.add(offset) }
    }

    /// What the slots for some of its `count` experts take their rows from.
    fn source(&self, count: usize) -> Source<'_> {
        let part = |w: &Weights| {
            let first = (w.ptr - self.target) as usize;
            Part { first, bytes: w.n / count * codecs::row_bytes(w.fmt, w.k) }
        };
        let parts: Vec<_> = self.matrices.iter().map(part).collect();
        Source { memory: vec![&self.memory; parts.len()], parts, count }
    }
}

/// The experts of a layer in RAM that are in VRAM too, like a layer with fewer experts.
pub struct Slots {
    pub gate_up: Vec<Matrix>,
    pub down: Matrix,
    pub count: usize,
}

impl Slots {
    fn new(packed: &Packed, held: &Held, experts: usize) -> Self {
        let count = held.slots();
        let view = |(i, w): (usize, &Weights)| {
            Matrix::view(Weights { ptr: held.ptr(i), n: w.n / experts * count, ..*w })
        };
        let mut gate_up: Vec<Matrix> = packed.matrices.iter().enumerate().map(view).collect();
        let down = gate_up.pop().expect("a layer has matrices");
        Self { gate_up, down, count }
    }
}

/// All layers in RAM.
pub struct Kept {
    /// By layer.
    layers: Vec<Option<Arc<Packed>>>,
    pub resident: usize,
    /// The buffer on the GPU, and whose weights are in it.
    buffer: DevBuf,
    inside: Cell<Option<usize>>,
    /// The layer whose weights are being copied into it.
    coming: Cell<Option<usize>>,
    /// How much of the next layer that is, from the start on, if the rest cannot be copied yet.
    begun: Cell<Option<usize>>,
    side: SideCopy,
    /// Another chunk that uses the buffer follows the current one.
    pub more: Cell<bool>,
    recent: Option<Recent>,
    /// By layer, if it has some.
    slots: Vec<Option<Slots>>,
}

impl Kept {
    /// `buffer`: the one the layers were packed for. `recent`: bytes of VRAM for experts used lately. `experts`: how
    /// many a layer has, and how many of them a token uses; none for a dense one.
    pub fn new(
        gpu: &Gpu,
        layers: Vec<Option<Arc<Packed>>>,
        buffer: DevBuf,
        recent: usize,
        experts: impl Fn(usize) -> Option<(usize, usize)>,
    ) -> Result<Self> {
        let resident = layers.iter().rposition(Option::is_some).context("no layer is in RAM")?;
        let of = |l: usize| Some((layers[l].as_deref().filter(|_| l != resident)?, experts(l)?));
        let all = 0..layers.len();
        let sources: Vec<_> = all.clone().map(|l| of(l).map(|(packed, (count, _))| packed.source(count))).collect();
        let used = all.clone().filter_map(of).map(|(_, (_, used))| used).max().unwrap_or(1);
        let recent = if recent > 0 { Recent::new(gpu, &sources, recent, used)? } else { None };
        let slots = |l: usize| {
            let (held, (packed, (count, _))) = (recent.as_ref()?.of(l)?, of(l)?);
            Some(Slots::new(packed, held, count))
        };
        let slots = all.map(slots).collect();
        drop(sources);
        let (inside, coming, begun) = (Cell::new(None), Cell::new(None), Cell::new(None));
        let (side, more) = (gpu.side_copy()?, Cell::new(false));
        Ok(Self { layers, resident, buffer, inside, coming, begun, side, more, recent, slots })
    }

    /// How many layers are in RAM.
    pub fn count(&self) -> usize {
        self.layers.iter().flatten().count()
    }

    /// How many experts of theirs have slots.
    pub fn recent_experts(&self) -> usize {
        self.slots.iter().flatten().map(|slots| slots.count).sum()
    }

    pub fn holds(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    fn packed(&self, layer: usize) -> &Packed {
        self.layers[layer].as_ref().expect("the layer is in VRAM")
    }

    /// The slots of a layer, if it has some.
    pub fn held(&self, layer: usize) -> Option<&Held> {
        self.recent.as_ref()?.of(layer)
    }

    pub fn slots(&self, layer: usize) -> Option<&Slots> {
        self.slots[layer].as_ref()
    }

    /// Where the CPU notes which experts of a layer were used, if it has slots.
    pub fn uses(&self, layer: usize) -> Option<Arc<Uses>> {
        self.recent.as_ref().filter(|r| r.of(layer).is_some()).map(|r| r.uses.clone())
    }

    /// What of a layer's weights the buffer gets from RAM: all but the experts in slots.
    fn parts(&self, gpu: &Gpu, layer: usize) -> Result<Vec<(usize, usize)>> {
        self.recent.as_ref().map_or(Ok(()), |recent| recent.learn(gpu, layer))?;
        Ok(self.held(layer).map_or_else(|| vec![(0, self.packed(layer).used)], Held::missing))
    }

    /// Have a layer's weights in the buffer for the launches from now on.
    pub fn fetch(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let gather = |layer| self.held(layer).map_or(Ok(()), |held| held.gather(gpu, self.buffer.ptr));
        if let Some(coming) = self.coming.take() {
            self.side.wait(gpu)?;
            gather(coming)?;
            self.inside.set(Some(coming));
        }
        if self.inside.get() != Some(layer) {
            self.inside.set(None);
            gpu.copy_from(self.buffer.ptr, &self.packed(layer).memory, &self.parts(gpu, layer)?)?;
            gather(layer)?;
            self.inside.set(Some(layer));
        }
        Ok(())
    }

    /// After `fetch`, with the `n` picks of a chunk: if it is the last one for now, the slots of the layer go to the
    /// experts that it uses most.
    pub fn refill(&self, gpu: &Gpu, layer: usize, picks: (u64, usize)) -> Result<()> {
        match &self.recent {
            Some(recent) if !self.more.get() => recent.refill(gpu, layer, self.buffer.ptr, picks),
            _ => Ok(()),
        }
    }

    /// After a pass over a few tokens was queued: change which experts have slots, for the next one.
    pub fn renew(&self, gpu: &Gpu) -> Result<()> {
        // a copy that is under way leaves out the ones that have some now
        match &self.recent {
            Some(recent) if self.coming.get().is_none() => recent.renew(gpu, |l, _| &self.packed(l).memory),
            _ => Ok(()),
        }
    }

    /// Before a pass over a few tokens, which takes the resident layer's weights from the buffer.
    pub fn settle(&self, gpu: &Gpu) -> Result<()> {
        self.fetch(gpu, self.resident)
    }

    /// The layer whose weights are needed in the buffer after those of `layer`.
    fn next(&self, layer: usize) -> Option<usize> {
        let first = || if self.more.get() { (0..layer).find(|&l| self.holds(l)) } else { None };
        (layer + 1..self.layers.len()).find(|&l| self.holds(l)).or_else(first)
    }

    /// The first matrices of `layer` in the buffer, all but the last, are not needed any more: start to copy what of
    /// the next layer goes there.
    pub fn fetch_first(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let (Some(next), Some(last)) = (self.next(layer), self.packed(layer).matrices.last()) else {
            return Ok(());
        };
        let end = (last.ptr - self.buffer.ptr) as usize;
        self.inside.set(None);
        self.begun.set(Some(end));
        self.start_copy(gpu, next, 0..end)
    }

    /// The weights of `layer` in the buffer are not needed any more: start to copy the ones needed next.
    pub fn fetch_next(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let begun = self.begun.take().unwrap_or(0);
        let Some(next) = self.next(layer) else { return Ok(()) };
        self.inside.set(None);
        self.start_copy(gpu, next, begun..usize::MAX)?;
        self.coming.set(Some(next));
        Ok(())
    }

    /// Start to copy what these bytes of the buffer get from a layer's memory.
    fn start_copy(&self, gpu: &Gpu, layer: usize, bytes: Range<usize>) -> Result<()> {
        let within = |(first, n): (usize, usize)| {
            let (start, end) = (first.max(bytes.start), (first + n).min(bytes.end));
            (start < end).then(|| (start, end - start))
        };
        let parts: Vec<_> = self.parts(gpu, layer)?.into_iter().filter_map(within).collect();
        self.side.start(gpu, self.buffer.ptr, &self.packed(layer).memory, &parts)
    }
}
