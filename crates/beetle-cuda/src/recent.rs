//! Experts of layers in RAM that are in VRAM too, because they were used lately. A text keeps going to the same ones
//! for a while: with half of a layer's in VRAM, most tokens find nine out of ten there.
//!
//! Which experts are there changes between passes. One that comes back after a few passes takes the place of the one
//! that was used least recently: that leaves the table first, then the copy starts beside the launches, and the new one
//! is entered when it is done. A pass finds the experts in the table itself (`split`), so it can be recorded.
//!
//! For a chunk of a prompt all experts of a layer are in VRAM for a moment. Then the slots go to the ones that it used
//! most (`refill`), so that writing starts with the right ones.

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result, ensure};

use crate::{CopyQueue, DevBuf, Event, Gpu, HostBuf, Param, args};

/// An expert that is used again after no more passes than this is worth a slot.
const CLOSE: u32 = 64;
/// Most experts that are copied at once.
const AT_ONCE: usize = 48;
/// Most that wait for it: the CPU notes them again at their next use.
const WAITING: usize = 256;
/// The most used experts of a chunk count as used within so many passes, the ones used most as the last.
const CHUNK: usize = 32;
/// Between the slots of different matrices, for kernels that read past the end of one.
const GAP: usize = 256;

/// As in `bt_recent_change`: places in the table and slots, or -1.
#[repr(C)]
#[derive(Clone, Copy)]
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

impl Notes {
    /// Count a chunk as some passes, by the experts it used and how many of them it used more. A layer has so many
    /// slots.
    fn count_chunk(&self, used: impl Iterator<Item = (usize, usize)>, slots: usize) {
        let now = self.passes.fetch_add(CHUNK as u32, Ordering::Relaxed) + CHUNK as u32;
        for (e, order) in used {
            self.last[e].store(now - (order * CHUNK / slots).min(CHUNK) as u32, Ordering::Relaxed);
        }
    }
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
    /// Only the table on the GPU says which experts are there since a refill.
    stale: Cell<bool>,
}

impl Held {
    /// Its table on the GPU: the slot of each expert, or -1.
    pub fn table(&self) -> u64 {
        self.table
    }

    pub fn has(&self, expert: usize) -> bool {
        self.experts.borrow().contains(&Some(expert))
    }

    /// The table as the GPU is to have it.
    fn slots_of_experts(&self) -> Vec<i32> {
        let mut table = vec![-1; self.count];
        let experts = self.experts.borrow();
        experts.iter().enumerate().filter_map(|(slot, e)| Some((slot, (*e)?))).for_each(|(s, e)| table[e] = s as i32);
        table
    }

    pub fn slots(&self) -> usize {
        self.experts.borrow().len()
    }

    /// Where the slots for a part are.
    pub fn ptr(&self, part: usize) -> u64 {
        self.ptrs[part]
    }

    /// Split `n` picks: `ids` and `weights` become those for the slots, and the CPU's are written to `cpu`. The
    /// weights of both can be 0 for none.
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
        let mut parts = self.parts.iter().enumerate();
        parts.try_for_each(|(i, part)| self.gather_some(gpu, i, (0, self.count), all + part.first as u64))
    }

    /// Copy one part of those in slots among `n` experts from `first` on to where it is among these, from `to` on.
    pub fn gather_some(&self, gpu: &Gpu, part: usize, (first, n): (usize, usize), to: u64) -> Result<()> {
        let bytes = self.parts[part].bytes;
        let blocks = (bytes.div_ceil(16 * 256).min(64), n);
        let table = self.table + 4 * first as u64;
        gpu.launch("bt_recent_gather", blocks, 256, args![table, self.ptrs[part], to, bytes as i64])
    }
}

/// The slots of all layers.
pub struct Recent {
    layers: Vec<Option<Held>>,
    pub uses: Arc<Uses>,
    /// For each layer as many places as the largest one has experts: the slots of its experts, and after all of those
    /// the orders of the last refills.
    tables: DevBuf,
    places: usize,
    /// For `refill`: the slots of the experts that are new there.
    moves: DevBuf,
    _slots: DevBuf,
    /// The layer, the expert and the slot of each copy that is under way.
    coming: RefCell<Vec<(usize, usize, usize)>>,
    queue: CopyQueue,
    free: Event,
    done: Event,
}

/// A layer whose experts are to have slots: its matrices, the memory of each, and how many experts there are.
pub struct Source<'a> {
    pub memory: Vec<&'a HostBuf>,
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
        let (memory, tables) = (gpu.alloc(bytes)?, gpu.alloc(2 * layers.len() * count * 4)?);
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
            for (part, memory) in source.parts.iter().zip(&source.memory) {
                ptrs.push(next);
                queue.copy(next, memory, part.first, slots * part.bytes)?;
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
                stale: Cell::new(false),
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
            places: layers.len() * count,
            moves: gpu.alloc(count * 4)?,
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

    /// While all of a layer's experts are in VRAM, from `all` on: give the slots to the ones that `n` picks go to most.
    pub fn refill(&self, gpu: &Gpu, layer: usize, all: u64, (ids, n): (u64, usize)) -> Result<()> {
        let Some(held) = self.of(layer) else { return Ok(()) };
        self.finish(gpu)?;
        let (slots, order) = (held.slots() as i32, held.table + (self.places * 4) as u64);
        let args = args![held.table, ids, n as i32, held.count as i32, slots, self.moves.ptr, order];
        gpu.launch("bt_recent_choose", 1, 256, args)?;
        for (part, slots) in held.parts.iter().zip(&held.ptrs) {
            let blocks = (part.bytes.div_ceil(16 * 256).min(64), held.count);
            let all = all + part.first as u64;
            gpu.launch("bt_recent_refill", blocks, 256, args![self.moves.ptr, all, *slots, part.bytes as i64])?;
        }
        held.stale.set(true);
        Ok(())
    }

    /// Wait for the copies that are under way, and enter the experts.
    fn finish(&self, gpu: &Gpu) -> Result<()> {
        if self.coming.borrow().is_empty() {
            return Ok(());
        }
        self.done.sync()?;
        let arrived = self.arrived()?;
        self.change(gpu, &arrived)
    }

    /// `refill` for a layer whose experts are not all in VRAM at once, with the picks on the CPU. It takes the slots
    /// of the experts that go, and returns which expert is to be copied into which slot before `enter`.
    pub fn make_room(&self, gpu: &Gpu, layer: usize, picks: &[i32]) -> Result<Vec<(usize, usize)>> {
        let Some(held) = self.of(layer) else { return Ok(Vec::new()) };
        self.finish(gpu)?;
        let mut counts = vec![0u32; held.count];
        picks.iter().for_each(|&e| counts[e as usize] += 1);
        let table = held.slots_of_experts();
        let mut order: Vec<usize> = (0..held.count).collect();
        order.sort_by_key(|&e| (Reverse(counts[e]), table[e] < 0, e));
        let slots = held.slots();
        let used = order.iter().enumerate().filter(|&(i, &e)| i < slots || counts[e] > 0);
        self.uses.layers[layer].count_chunk(used.map(|(i, &e)| (e, i)), slots);
        let (stay, go) = order.split_at(slots);
        let free = go.iter().filter(|&&e| table[e] >= 0).map(|&e| table[e] as usize);
        let moves: Vec<_> = stay.iter().filter(|&&e| table[e] < 0).copied().zip(free).collect();
        let mut experts = held.experts.borrow_mut();
        moves.iter().for_each(|&(_, slot)| experts[slot] = None);
        drop(experts);
        gpu.write(held.table, &held.slots_of_experts())?;
        Ok(moves)
    }

    /// The copies that `make_room` asked for are queued.
    pub fn enter(&self, gpu: &Gpu, layer: usize, moves: &[(usize, usize)]) -> Result<()> {
        let Some(held) = self.of(layer).filter(|_| !moves.is_empty()) else { return Ok(()) };
        moves.iter().for_each(|&(e, slot)| held.experts.borrow_mut()[slot] = Some(e));
        gpu.write(held.table, &held.slots_of_experts())
    }

    /// Before the CPU needs to know which experts of a layer are in slots.
    pub fn learn(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        if self.of(layer).is_some_and(|held| held.stale.get()) { self.learn_all(gpu) } else { Ok(()) }
    }

    /// Read what refills have changed.
    fn learn_all(&self, gpu: &Gpu) -> Result<()> {
        let stale = |(l, held): (usize, &'_ Option<Held>)| held.as_ref().is_some_and(|h| h.stale.get()).then_some(l);
        let stale: Vec<usize> = self.layers.iter().enumerate().filter_map(stale).collect();
        if stale.is_empty() {
            return Ok(());
        }
        let all: Vec<i32> = gpu.read(self.tables.ptr, 2 * self.places)?;
        for l in stale {
            let (held, notes) = (self.of(l).expect("it is stale"), &self.uses.layers[l]);
            let mut experts = held.experts.borrow_mut();
            let slots = experts.len();
            experts.fill(None);
            let of = |first: usize| all[first + held.entry..][..held.count].iter().enumerate();
            for (e, &slot) in of(0).filter(|(_, slot)| **slot >= 0) {
                experts[slot as usize] = Some(e);
            }
            let used = of(self.places).filter(|(_, order)| **order >= 0);
            notes.count_chunk(used.map(|(e, &order)| (e, order as usize)), slots);
            held.stale.set(false);
        }
        Ok(())
    }

    /// The changes that enter the experts whose copies are done.
    fn arrived(&self) -> Result<Vec<[i32; 2]>> {
        let enter = |(l, e, slot): (usize, usize, usize)| {
            let held = self.of(l).context("a layer without slots")?;
            held.experts.borrow_mut()[slot] = Some(e);
            Ok([(held.entry + e) as i32, slot as i32])
        };
        self.coming.borrow_mut().drain(..).map(enter).collect()
    }

    /// Change the tables on the GPU.
    fn change(&self, gpu: &Gpu, changes: &[[i32; 2]]) -> Result<()> {
        if changes.is_empty() {
            return Ok(());
        }
        let mut all = Changes([[0; 2]; 2 * AT_ONCE]);
        all.0[..changes.len()].copy_from_slice(changes);
        gpu.launch("bt_recent_change", 1, 128, args![self.tables.ptr, all, changes.len() as i32])
    }

    /// Between passes: enter the experts that have arrived, and start to copy others that are worth a slot. `memory`:
    /// of a layer's matrix.
    pub fn renew<'a>(&self, gpu: &Gpu, memory: impl Fn(usize, usize) -> &'a HostBuf) -> Result<()> {
        if !self.coming.borrow().is_empty() && !self.done.reached()? {
            return Ok(());
        }
        self.learn_all(gpu)?;
        let mut changes = self.arrived()?;
        let mut coming = self.coming.borrow_mut();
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
        self.change(gpu, &changes)?;
        if coming.is_empty() {
            return Ok(());
        }
        // passes that are queued still find the old ones
        gpu.mark(&self.free)?;
        self.queue.wait_for(&self.free)?;
        for &(l, e, slot) in coming.iter() {
            let held = self.of(l).context("a layer without slots")?;
            for (i, (part, ptr)) in held.parts.iter().zip(&held.ptrs).enumerate() {
                let dst = ptr + (slot * part.bytes) as u64;
                self.queue.copy(dst, memory(l, i), part.first + e * part.bytes, part.bytes)?;
            }
        }
        self.queue.mark(&self.done)
    }
}
