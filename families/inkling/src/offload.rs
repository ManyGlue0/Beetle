//! Layers whose experts stay in RAM.
//!
//! For a few tokens the CPU computes those experts: the GPU routes as always, and the activations, the choice and the
//! sums of the outputs go through a block of pinned memory. For a longer part of a prompt the GPU does it. It gets the
//! experts a few at a time, in two buffers in turn, so that it computes one group while the next one is copied.
//!
//! VRAM that is left holds experts that were used lately (`beetle_cuda::recent`). For a few tokens the GPU computes
//! those while the CPU does the others, and for a longer part they need no copy from RAM.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_cpu::{Exchange, Gating, Pool, Projection, Rows};
use beetle_cuda::ops::Q8;
use beetle_cuda::recent::{Held, Part, Recent, Source};
use beetle_cuda::{CopyQueue, DevBuf, Event, Gpu, HostBuf, HostFn, args};

use crate::args::ExpertWeights;
use crate::config::{CHOSEN, Config, EXPERT, WIDTH};
use crate::decode::expert_weights;
use crate::format::Format;
use crate::weights::{Experts, Layer, Memory, SLACK, Table};

/// Most tokens the CPU computes the experts of. Copying the experts to the GPU takes as long for 28 to 33 tokens
/// (Ryzen 9 5950X, RTX 3090).
pub const CPU_TOKENS: usize = 32;
/// Experts that are copied together.
const GROUP: usize = 16;

/// VRAM for the groups of layers with up to `bytes` bytes of experts.
pub fn group_bytes(c: &Config, bytes: usize) -> usize {
    2 * (bytes / c.n_expert * GROUP + SLACK)
}

/// The CPU's threads, and the memory that it shares with the GPU.
pub struct Desk {
    experts: Arc<beetle_cpu::Experts>,
    block: Arc<HostBuf>,
    /// Where things are in the block, for a single token (as `ink_moe_export` puts them) and for more.
    one: Exchange,
    more: Exchange,
}

impl Desk {
    /// This comes before the weights, because the system may not pin any more memory after them.
    pub fn new(gpu: &Gpu, c: &Config) -> Result<Self> {
        let experts = beetle_cpu::Experts {
            pool: Arc::new(Pool::new(beetle_cpu::threads())),
            d: WIDTH,
            hidden: EXPERT,
            n_expert: c.n_expert,
            used: CHOSEN,
            gating: Gating::Soft { gate: c.act_gate, up: c.act_linear },
            add_up: true,
        };
        let [one, more] = [1, CPU_TOKENS].map(|most| experts.exchange(most));
        Ok(Self { experts: Arc::new(experts), block: Arc::new(gpu.alloc_pinned(more.bytes)?), one, more })
    }
}

/// The experts of a layer that are in slots, like a layer with fewer experts.
#[derive(Clone, Copy)]
pub struct Slots {
    pub gate_up: ExpertWeights,
    pub down: ExpertWeights,
    pub count: usize,
}

/// Where the last convolution of a layer has its values: see `ink_moe_late`.
#[derive(Clone, Copy)]
pub struct Convolved {
    pub taps: u64,
    pub state: u64,
    pub x: u64,
    pub inputs: u64,
    pub copy: u64,
    pub streams: u64,
    pub stride: i32,
}

/// A layer for the CPU, with the memory that its rows are in.
type OnCpu = (Vec<Arc<HostBuf>>, beetle_cpu::Layer);

pub struct Offload {
    /// By layer.
    layers: Vec<Option<OnCpu>>,
    desk: Desk,
    /// The CPU's part for a layer and a number of tokens. Recorded passes refer to them.
    calls: RefCell<HashMap<(usize, usize), HostFn>>,
    queue: CopyQueue,
    copied: Event,
    /// The buffers for a group, and the end of the last work that used each.
    groups: [(DevBuf, Event); 2],
    recent: Option<Recent>,
    /// By layer: the memory of each part of its experts, as `parts` has them, and the slots if there are some.
    memory: Vec<Vec<Arc<HostBuf>>>,
    slots: Vec<Option<Slots>>,
    /// Another part of the prompt follows for which the GPU gets the experts.
    pub more: Cell<bool>,
}

/// The rows of a table in RAM.
fn rows(table: &Table) -> Rows {
    let start = |memory: &Memory| match memory {
        Memory::Ram(b) => b.ptr.cast_const(),
        Memory::Gpu(_) => unreachable!("the layer is in RAM"),
    };
    let (values, scales, k) = (start(&table.values), table.scales.as_ref().map(start), table.k);
    // SAFETY: the loader put that many rows there, and nobody changes them any more
    unsafe {
        match (table.format, scales) {
            (Format::Stored(id), None) => Rows::new(values, id, k, table.rows),
            (Format::Q8, Some(scales)) => Rows::split(values, scales, beetle_cpu::Layout::SplitQ8, k, table.rows),
            (Format::Nvfp4, Some(scales)) => {
                Rows::split(values, scales, beetle_cpu::Layout::SplitNvfp4, k, table.rows)
            }
            (format, _) => unreachable!("{format:?} is not for the CPU"),
        }
    }
}

fn on_cpu(e: &Experts) -> Option<OnCpu> {
    let tables = [&e.gate_up, &e.down];
    let memory = tables.into_iter().flat_map(|t| [Some(&t.values), t.scales.as_ref()]).flatten();
    let memory: Vec<_> = memory.filter_map(|m| if let Memory::Ram(b) = m { Some(b.clone()) } else { None }).collect();
    if memory.is_empty() {
        return None;
    }
    let gate = Projection { rows: rows(&e.gate_up), first: 0, step: 2 * EXPERT };
    let factors = [&e.gate_up_scale, &e.down_scale].map(|s| s.as_ref().map_or(Vec::new(), |s| s.values.clone()));
    let down = Projection { rows: rows(&e.down), first: 0, step: WIDTH };
    Some((memory, beetle_cpu::Layer { gate: Some(gate), up: Projection { first: EXPERT, ..gate }, down, factors }))
}

/// Bytes of an expert's values and scales in a table.
fn expert_parts(c: &Config, table: &Table) -> [usize; 2] {
    let values = table.k * table.rows;
    let (values, scales) = table.format.sizes(values);
    [values / c.n_expert, scales / c.n_expert]
}

/// The parts of a layer's experts, in memory of their own each: values and scales of both matrices, and then the
/// factors of both. Bytes of an expert, for those that there are.
fn parts(c: &Config, e: &Experts) -> [usize; 6] {
    let [[a, b], [c, d]] = [&e.gate_up, &e.down].map(|t| expert_parts(c, t));
    let [f, g] = [&e.gate_up_scale, &e.down_scale].map(|s| if s.is_some() { size_of::<f32>() } else { 0 });
    [a, b, c, d, f, g]
}

/// The memory of these parts, for a layer in RAM.
fn memory(gpu: &Gpu, e: &Experts, rows: &OnCpu) -> Result<Vec<Arc<HostBuf>>> {
    let mut all = rows.0.clone();
    for scale in [&e.gate_up_scale, &e.down_scale].into_iter().flatten() {
        let memory = gpu.alloc_host(size_of_val(&scale.values[..]))?;
        // SAFETY: it is new and that long
        unsafe { memory.ptr.cast::<f32>().copy_from_nonoverlapping(scale.values.as_ptr(), scale.values.len()) };
        all.push(Arc::new(memory));
    }
    Ok(all)
}

impl Slots {
    fn new(c: &Config, e: &Experts, held: &Held) -> Self {
        let mut next = 0;
        let ptrs = parts(c, e).map(|bytes| {
            let there = bytes > 0;
            next += usize::from(there);
            if there { held.ptr(next - 1) } else { 0 }
        });
        let weights = |table: &Table, [values, scales, factors]: [u64; 3]| {
            ExpertWeights { values, scales, factors, format: table.format.code(), range: 0 }
        };
        let [a, b, c, d, f, g] = ptrs;
        Self { gate_up: weights(&e.gate_up, [a, b, f]), down: weights(&e.down, [c, d, g]), count: held.slots() }
    }
}

impl Offload {
    /// `recent`: VRAM for experts that were used lately.
    pub fn new(gpu: &Gpu, c: &Config, layers: &[Layer], desk: Desk, recent: usize) -> Result<Self> {
        let bytes = |l: &Layer| -> usize {
            [&l.experts.gate_up, &l.experts.down].into_iter().flat_map(|t| expert_parts(c, t)).sum()
        };
        let for_cpu: Vec<_> = layers.iter().map(|l| on_cpu(&l.experts)).collect();
        let sizes = layers.iter().zip(&for_cpu).filter(|(_, cpu)| cpu.is_some()).map(|(l, _)| bytes(l));
        let largest = sizes.max().context("no layer has its experts in RAM")?;
        let group = || Ok::<_, anyhow::Error>((gpu.alloc(largest * GROUP + SLACK)?, gpu.event()?));
        let groups = [group()?, group()?];
        // the buffers are cleared in the order of the launches, which the queue does not wait for
        gpu.sync()?;
        let (queue, copied) = (gpu.copy_queue()?, gpu.event()?);
        let memory = |(l, cpu): (&Layer, &Option<OnCpu>)| {
            cpu.as_ref().map_or(Ok(Vec::new()), |rows| memory(gpu, &l.experts, rows))
        };
        let memory = layers.iter().zip(&for_cpu).map(memory).collect::<Result<Vec<_>>>()?;
        let source = |(l, memory): (&Layer, &'_ Vec<Arc<HostBuf>>)| {
            let parts = parts(c, &l.experts).into_iter().filter(|&bytes| bytes > 0);
            let parts = parts.map(|bytes| Part { first: 0, bytes }).collect();
            (!memory.is_empty()).then_some((parts, c.n_expert))
        };
        let sources: Vec<_> = layers.iter().zip(&memory).map(source).collect();
        let sources: Vec<_> = sources.into_iter().zip(&memory).map(|(source, memory)| {
            let (parts, count) = source?;
            Some(Source { memory: memory.iter().map(|m| &**m).collect(), parts, count })
        }).collect();
        let recent = if recent > 0 { Recent::new(gpu, &sources, recent, CHOSEN)? } else { None };
        drop(sources);
        let slots = |(i, l): (usize, &Layer)| Some(Slots::new(c, &l.experts, recent.as_ref()?.of(i)?));
        let slots = layers.iter().enumerate().map(slots).collect();
        let (calls, more) = (RefCell::default(), Cell::new(false));
        Ok(Self { layers: for_cpu, desk, calls, queue, copied, groups, recent, memory, slots, more })
    }

    /// How many experts have slots.
    pub fn recent_experts(&self) -> usize {
        self.slots.iter().flatten().map(|slots| slots.count).sum()
    }

    /// The slots of a layer, if it has some.
    pub fn slots(&self, layer: usize) -> Option<&Slots> {
        self.slots[layer].as_ref()
    }

    fn held(&self, layer: usize) -> Option<&Held> {
        self.recent.as_ref()?.of(layer)
    }

    /// Before a pass over a few tokens: change which experts have slots.
    pub fn renew(&self, gpu: &Gpu) -> Result<()> {
        self.recent.as_ref().map_or(Ok(()), |recent| recent.renew(gpu, |l, part| &self.memory[l][part]))
    }

    /// Let the CPU start to compute the experts of a layer with slots for `n` tokens, but those in slots. `chosen` and
    /// `shares` then are for the slots.
    pub fn start(&self, gpu: &Gpu, layer: usize, n: usize, x: Q8, chosen: u64, shares: u64) -> Result<()> {
        let Desk { block, more: at, .. } = &self.desk;
        let held = self.held(layer).context("the layer has no slots")?;
        let to = [at.ids, at.shares.expect("the CPU adds the outputs up")].map(|at| block.dev + at as u64);
        gpu.launch("ink_moe_split", n, 32, args![held.table(), held.slots() as i32, chosen, shares, to[0], to[1]])?;
        gpu.copies(&[
            (block.dev + at.values as u64, x.values, n * WIDTH),
            (block.dev + at.scales as u64, x.scales, n * WIDTH / 32 * 4),
        ])?;
        self.call(gpu, layer, n, *at, false)
    }

    /// Add the sums for the `n` tokens of `start` to those at `y`.
    pub fn add(&self, gpu: &Gpu, n: usize, y: u64) -> Result<()> {
        gpu.wait_host()?;
        let Desk { block, more: at, .. } = &self.desk;
        let blocks = (n * WIDTH).div_ceil(256);
        gpu.launch("bt_recent_add", blocks, 256, args![block.dev + at.out as u64, y, (n * WIDTH) as i32])
    }

    /// The same after a kernel that has also done the convolution over the sums.
    pub fn add_late(&self, gpu: &Gpu, n: usize, c: Convolved) -> Result<()> {
        gpu.wait_host()?;
        let Desk { block, more: at, .. } = &self.desk;
        let y = block.dev + at.out as u64;
        let args = args![y, n as i32, c.taps, c.state, c.x, c.inputs, c.copy, c.streams, c.stride, WIDTH as i32];
        gpu.launch("ink_moe_late", (WIDTH.div_ceil(256), n), 256, args)
    }

    /// How many layers have their experts in RAM.
    pub fn layers(&self) -> usize {
        self.layers.iter().flatten().count()
    }

    pub fn holds(&self, layer: usize) -> bool {
        self.layers[layer].is_some()
    }

    /// Let the CPU compute a layer's experts for one token, and add them up. Returns where the GPU finds the sum.
    pub fn compute_one(&self, gpu: &Gpu, layer: usize, x: Q8, chosen: u64, shares: u64) -> Result<u64> {
        let Desk { block, one, .. } = &self.desk;
        let args = args![x.values, x.scales, chosen, shares, block.dev, WIDTH as i32];
        gpu.launch("ink_moe_export", 1, 256, args)?;
        self.call(gpu, layer, 1, *one, true)?;
        Ok(block.dev + one.out as u64)
    }

    /// The same for `n` tokens.
    pub fn compute(&self, gpu: &Gpu, layer: usize, n: usize, x: Q8, chosen: u64, shares: u64) -> Result<u64> {
        if n == 1 {
            return self.compute_one(gpu, layer, x, chosen, shares);
        }
        let Desk { block, more: at, .. } = &self.desk;
        let to = at.shares.expect("the CPU adds the outputs up");
        gpu.copies(&[
            (block.dev + at.values as u64, x.values, n * WIDTH),
            (block.dev + at.scales as u64, x.scales, n * WIDTH / 32 * 4),
            (block.dev + at.ids as u64, chosen, n * CHOSEN * 4),
            (block.dev + to as u64, shares, n * CHOSEN * 4),
        ])?;
        self.call(gpu, layer, n, *at, true)?;
        Ok(block.dev + at.out as u64)
    }

    /// `wait`: later launches wait for it.
    fn call(&self, gpu: &Gpu, layer: usize, n: usize, at: Exchange, wait: bool) -> Result<()> {
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry((layer, n)).or_insert_with(|| {
            let (memory, weights) = self.layers[layer].clone().expect("the layer's experts are in VRAM");
            let (experts, block) = (self.desk.experts.clone(), self.desk.block.clone());
            let uses = self.recent.as_ref().filter(|r| r.of(layer).is_some()).map(|r| r.uses.clone());
            HostFn::new(move || {
                let _rows_stay = &memory;
                // SAFETY: the block is as large as `at` says, and the launches around this wait for it
                unsafe {
                    if let Some(uses) = &uses {
                        let ids = block.ptr.add(at.ids).cast::<i32>().cast_const();
                        uses.note(layer, std::slice::from_raw_parts(ids, n * CHOSEN));
                    }
                    experts.run(&weights, block.ptr, &at, n)
                }
            })
        });
        if wait { gpu.launch_host(call) } else { gpu.start_host(call) }
    }

    /// Launch `run` for each group of a layer's experts, with both matrices of the group in VRAM. After the last part
    /// of a prompt the slots have the experts that most of its picks, `n` at `chosen`, go to.
    pub fn in_groups(
        &self,
        gpu: &Gpu,
        (c, layer, experts): (&Config, usize, &Experts),
        (chosen, n): (u64, usize),
        run: impl Fn(ExpertWeights, ExpertWeights) -> Result<()>,
    ) -> Result<()> {
        let held = self.held(layer);
        let moves = match &self.recent {
            Some(recent) if held.is_some() && !self.more.get() => {
                recent.make_room(gpu, layer, &gpu.read(chosen, n)?)?
            }
            _ => Vec::new(),
        };
        let tables = [(&experts.gate_up, &experts.gate_up_scale), (&experts.down, &experts.down_scale)];
        for (i, first) in (0..c.n_expert).step_by(GROUP).enumerate() {
            let end = (first + GROUP).min(c.n_expert);
            let (buffer, used) = &self.groups[i % 2];
            self.queue.wait_for(used)?;
            // experts that are not in slots, in runs
            let mut missing: Vec<(usize, usize)> = Vec::new();
            for e in (first..end).filter(|&e| held.is_none_or(|held| !held.has(e))) {
                match missing.last_mut() {
                    Some((start, n)) if *start + *n == e => *n += 1,
                    _ => missing.push((e, 1)),
                }
            }
            let mut at = 0;
            let mut parts = Vec::new();
            let mut place = |memory: &Memory, bytes: usize| -> Result<u64> {
                let Memory::Ram(from) = memory else { unreachable!("the layer is in RAM") };
                let to = buffer.at(at);
                for &(e, n) in &missing {
                    self.queue.copy(to + ((e - first) * bytes) as u64, from, e * bytes, n * bytes)?;
                }
                parts.push((to, bytes));
                at += GROUP * bytes;
                // where the first expert of all would be
                Ok(to.wrapping_sub((first * bytes) as u64))
            };
            let mut group = |(table, scale): (&Table, _)| -> Result<ExpertWeights> {
                let [values, scales] = expert_parts(c, table);
                Ok(ExpertWeights {
                    values: place(&table.values, values)?,
                    scales: table.scales.as_ref().map_or(Ok(0), |s| place(s, scales))?,
                    range: (first | end << 16) as i32,
                    ..expert_weights(table, scale)
                })
            };
            let (gate_up, down) = (group(tables[0])?, group(tables[1])?);
            self.queue.mark(&self.copied)?;
            gpu.wait_for(&self.copied)?;
            if let Some(held) = held {
                // the factors come after these parts and are always in VRAM
                for (part, &(to, _)) in parts.iter().enumerate() {
                    held.gather_some(gpu, part, (first, end - first), to)?;
                }
                run(gate_up, down)?;
                for &(e, slot) in moves.iter().filter(|(e, _)| (first..end).contains(e)) {
                    for (part, &(from, bytes)) in parts.iter().enumerate() {
                        let to = held.ptr(part) + (slot * bytes) as u64;
                        gpu.copy(to, from + ((e - first) * bytes) as u64, bytes)?;
                    }
                }
            } else {
                run(gate_up, down)?;
            }
            gpu.mark(used)?;
        }
        let Some(recent) = self.recent.as_ref().filter(|_| !moves.is_empty()) else { return Ok(()) };
        let factors = [&experts.gate_up_scale, &experts.down_scale].into_iter().flatten();
        let first = self.memory[layer].len() - factors.clone().count();
        for (i, scale) in factors.enumerate() {
            let to = held.expect("it has moves").ptr(first + i);
            for &(e, slot) in &moves {
                gpu.copy(to + 4 * slot as u64, scale.on_gpu.at(4 * e), 4)?;
            }
        }
        recent.enter(gpu, layer, &moves)
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute experts");
        Ok(())
    }
}
