//! Experts of layers in RAM that are in VRAM too, because they were used lately. A text keeps going to the same ones
//! for a while: with half of a layer's in VRAM, most tokens find nine out of ten there.
//!
//! Which experts are there changes between passes. One that comes back after a few passes takes the place of the one
//! that was used least recently: that leaves the table first, then the copy starts beside the launches, and the new one
//! is entered when it is done. A pass finds the experts in the table itself (`split`), so it can be recorded.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result, ensure};

use crate::{CopyQueue, DevBuf, Event, Gpu, HostBuf, Param, args};

/// An expert that is used again after no more passes than this is worth a slot.
const CLOSE: u32 = 64;
/// Most experts that are copied at once.
const AT_ONCE: usize = 8;
/// Most that wait for it: the CPU notes them again at their next use.
const WAITING: usize = 256;
/// Between the slots of different matrices, for kernels that read past the end of one.
const GAP: usize = 256;

/// As in `bt_recent_change`: places in the table and slots, or -1.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Changes([[i32; 2]; 2 * AT_ONCE]);

// SAFETY: it is laid out like the struct of the kernel
unsafe impl Param for Changes {}

/// Where a matrix with the rows of all experts, one after the other, starts in the memory of its layer, and the bytes
/// of each expert.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub first: usize,
    pub bytes: usize,
}

/// When the experts were used. The CPU notes it during the passes.
pub struct Uses {
    layers: Vec<Notes>,
    /// Layers and experts that are worth a slot, the latest at the end.
    wanted: Mutex<Vec<(usize, usize)>>,
}

struct Notes {
    passes: AtomicU32,
    /// The pass of each expert's last use, from 1 on.
    last: Vec<AtomicU32>,
}

impl Uses {
    /// The experts of a pass as `split` writes them for the CPU.
    pub fn note(&self, layer: usize, picks: &[i32]) {
        let Notes { passes, last } = &self.layers[layer];
        let pass = passes.fetch_add(1, Ordering::Relaxed) + 1;
        for &pick in picks {
            let (missing, e) = (pick >= 0, if pick < 0 { !pick } else { pick } as usize);
            let before = last[e].swap(pass, Ordering::Relaxed);
            if missing && before > 0 && pass - before <= CLOSE {
                let mut wanted = self.wanted.lock().unwrap();
                if wanted.len() < WAITING {
                    wanted.push((layer, e));
                }
            }
        }
    }
}

/// The slots of a layer.
pub struct Held {
    parts: Vec<Part>,
    /// Where the slots of each part start in VRAM.
    ptrs: Vec<u64>,
    /// The expert in each slot, if it is there.
    experts: RefCell<Vec<Option<usize>>>,
    /// Its table on the GPU, and where that starts among all tables.
    table: u64,
    entry: usize,
    count: usize,
}

impl Held {
    pub fn slots(&self) -> usize {
        self.experts.borrow().len()
    }

    /// Where the slots for a part are.
    pub fn ptr(&self, part: usize) -> u64 {
        self.ptrs[part]
    }

    /// Split `n` picks: `ids` and `weights` become those for the slots, and the CPU's are written to `cpu`.
    pub fn split(&self, gpu: &Gpu, (ids, weights): (u64, u64), n: usize, cpu: (u64, u64)) -> Result<()> {
        gpu.launch("bt_recent_split", n.div_ceil(128).min(16), 128, args![
            self.table, self.slots() as i32, ids, weights, n as i32, cpu.0, cpu.1,
        ])
    }

    /// The parts of the layer's memory that are not in slots (first byte and how many).
    pub fn missing(&self) -> Vec<(usize, usize)> {
        let mut there = vec![false; self.count];
        self.experts.borrow().iter().flatten().for_each(|&e| there[e] = true);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for e in (0..self.count).filter(|&e| !there[e]) {
            match runs.last_mut() {
                Some((first, n)) if *first + *n == e => *n += 1,
                _ => runs.push((e, 1)),
            }
        }
        let of = |p: &Part| runs.iter().map(|&(e, n)| (p.first + e * p.bytes, n * p.bytes)).collect::<Vec<_>>();
        self.parts.iter().flat_map(of).collect()
    }

    /// Copy the experts in slots to where they are among all of the layer's, whose memory starts at `all`.
    pub fn gather(&self, gpu: &Gpu, all: u64) -> Result<()> {
        for (part, slots) in self.parts.iter().zip(&self.ptrs) {
            let blocks = (part.bytes.div_ceil(16 * 256).min(64), self.count);
            let all = all + part.first as u64;
            gpu.launch("bt_recent_gather", blocks, 256, args![self.table, *slots, all, part.bytes as i64])?;
        }
        Ok(())
    }
}

/// The slots of all layers.
pub struct Recent {
    layers: Vec<Option<Held>>,
    pub uses: Arc<Uses>,
    tables: DevBuf,
    _slots: DevBuf,
    /// The layer, the expert and the slot of each copy that is under way.
    coming: RefCell<Vec<(usize, usize, usize)>>,
    queue: CopyQueue,
    free: Event,
    done: Event,
}

/// A layer whose experts are to have slots: its memory, its matrices, and how many experts there are.
pub struct Source<'a> {
    pub memory: &'a HostBuf,
    pub parts: Vec<Part>,
    pub count: usize,
}

impl Recent {
    /// Share `bytes` bytes of VRAM among the layers that are there. None if that is too little to be of use for tokens
    /// that take `used` experts each.
    pub fn new(gpu: &Gpu, layers: &[Option<Source>], bytes: usize, used: usize) -> Result<Option<Self>> {
        let n = layers.iter().flatten().count();
        let slots = |l: &Source| {
            let expert = l.parts.iter().map(|p| p.bytes).sum::<usize>();
            (bytes / n.max(1)).saturating_sub(l.parts.len() * 2 * GAP).checked_div(expert).unwrap_or(0).min(l.count)
        };
        if n == 0 || layers.iter().flatten().any(|l| slots(l) < used) {
            return Ok(None);
        }
        let count = layers.iter().flatten().map(|l| l.count).max().unwrap_or(0);
        let (memory, tables) = (gpu.alloc(bytes)?, gpu.alloc(layers.len() * count * 4)?);
        let (queue, mut next) = (gpu.copy_queue()?, memory.ptr);
        let mut table = vec![-1i32; layers.len() * count];
        let mut held = Vec::with_capacity(layers.len());
        // the copies must not come before the memory is cleared
        gpu.sync()?;
        for (l, layer) in layers.iter().enumerate() {
            let Some(source) = layer else {
                held.push(None);
                continue;
            };
            let (slots, mut ptrs) = (slots(source), Vec::new());
            for part in &source.parts {
                ptrs.push(next);
                queue.copy(next, source.memory, part.first, slots * part.bytes)?;
                next = (next + (slots * part.bytes + GAP) as u64).next_multiple_of(GAP as u64);
            }
            let entry = l * count;
            (0..slots).for_each(|e| table[entry + e] = e as i32);
            held.push(Some(Held {
                parts: source.parts.clone(),
                ptrs,
                experts: RefCell::new((0..slots).map(Some).collect()),
                table: tables.at(entry * 4),
                entry,
                count: source.count,
            }));
        }
        ensure!(next <= memory.ptr + memory.bytes as u64, "the slots take more room than planned");
        queue.sync()?;
        gpu.write(tables.ptr, &table)?;
        let notes = |l: &Option<Source>| Notes {
            passes: AtomicU32::new(0),
            last: (0..l.as_ref().map_or(0, |l| l.count)).map(|_| AtomicU32::new(0)).collect(),
        };
        let uses = Uses { layers: layers.iter().map(notes).collect(), wanted: Mutex::default() };
        Ok(Some(Self {
            layers: held,
            uses: uses.into(),
            tables,
            _slots: memory,
            coming: RefCell::default(),
            queue,
            free: gpu.event()?,
            done: gpu.event()?,
        }))
    }

    /// The slots of a layer, if it has some.
    pub fn of(&self, layer: usize) -> Option<&Held> {
        self.layers.get(layer)?.as_ref()
    }

    /// Between passes: enter the experts that have arrived, and start to copy others that are worth a slot. `memory`:
    /// of a layer.
    pub fn renew<'a>(&self, gpu: &Gpu, memory: impl Fn(usize) -> &'a HostBuf) -> Result<()> {
        let mut coming = self.coming.borrow_mut();
        let mut changes: Vec<[i32; 2]> = Vec::new();
        if !coming.is_empty() {
            if !self.done.reached()? {
                return Ok(());
            }
            for (l, e, slot) in coming.drain(..) {
                let held = self.of(l).context("a layer without slots")?;
                held.experts.borrow_mut()[slot] = Some(e);
                changes.push([(held.entry + e) as i32, slot as i32]);
            }
        }
        let wanted = std::mem::take(&mut *self.uses.wanted.lock().unwrap());
        for (l, e) in wanted.into_iter().rev() {
            if coming.len() == AT_ONCE {
                break;
            }
            let held = self.of(l).context("a layer without slots")?;
            let mut experts = held.experts.borrow_mut();
            if experts.contains(&Some(e)) || coming.iter().any(|c| (c.0, c.1) == (l, e)) {
                continue;
            }
            let last = |e: usize| self.uses.layers[l].last[e].load(Ordering::Relaxed);
            let oldest = experts.iter().enumerate().filter_map(|(slot, e)| e.map(|e| (last(e), slot, e))).min();
            let Some((_, slot, old)) = oldest else { continue };
            experts[slot] = None;
            // the threads of a launch write in no order
            let old = (held.entry + old) as i32;
            changes.retain(|change| change[0] != old);
            changes.push([old, -1]);
            coming.push((l, e, slot));
        }
        if !changes.is_empty() {
            let mut all = Changes::default();
            all.0[..changes.len()].copy_from_slice(&changes);
            gpu.launch("bt_recent_change", 1, 32, args![self.tables.ptr, all, changes.len() as i32])?;
        }
        if coming.is_empty() {
            return Ok(());
        }
        // passes that are queued still find the old ones
        gpu.mark(&self.free)?;
        self.queue.wait_for(&self.free)?;
        for &(l, e, slot) in coming.iter() {
            let held = self.of(l).context("a layer without slots")?;
            for (part, ptr) in held.parts.iter().zip(&held.ptrs) {
                let dst = ptr + (slot * part.bytes) as u64;
                self.queue.copy(dst, memory(l), part.first + e * part.bytes, part.bytes)?;
            }
        }
        self.queue.mark(&self.done)
    }
}
