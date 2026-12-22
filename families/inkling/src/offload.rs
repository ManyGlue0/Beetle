//! Layers whose experts stay in RAM.
//!
//! For a few tokens the CPU computes those experts: the GPU routes as always, and the activations, the choice and the
//! sums of the outputs go through a block of pinned memory. For a longer part of a prompt the GPU does it. It gets the
//! experts a few at a time, in two buffers in turn, so that it computes one group while the next one is copied.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_cpu::{Exchange, Gating, Pool, Projection, Rows};
use monopoly_cuda::ops::Q8;
use monopoly_cuda::{CopyQueue, DevBuf, Event, Gpu, HostBuf, HostFn, args};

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
    experts: Arc<monopoly_cpu::Experts>,
    block: Arc<HostBuf>,
    /// Where things are in the block, for a single token (as `ink_moe_export` puts them) and for more.
    one: Exchange,
    more: Exchange,
}

impl Desk {
    /// This comes before the weights, because the system may not pin any more memory after them.
    pub fn new(gpu: &Gpu, c: &Config) -> Result<Self> {
        let experts = monopoly_cpu::Experts {
            pool: Pool::new(monopoly_cpu::threads()),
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

/// A layer for the CPU, with the memory that its rows are in.
type OnCpu = (Vec<Arc<HostBuf>>, monopoly_cpu::Layer);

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
            (Format::Q8, Some(scales)) => Rows::split(values, scales, monopoly_cpu::Layout::SplitQ8, k, table.rows),
            (Format::Nvfp4, Some(scales)) => {
                Rows::split(values, scales, monopoly_cpu::Layout::SplitNvfp4, k, table.rows)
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
    Some((memory, monopoly_cpu::Layer { gate, up: Projection { first: EXPERT, ..gate }, down, factors }))
}

/// Bytes of an expert's values and scales in a table.
fn expert_parts(c: &Config, table: &Table) -> [usize; 2] {
    let values = table.k * table.rows;
    let (values, scales) = table.format.sizes(values);
    [values / c.n_expert, scales / c.n_expert]
}

impl Offload {
    pub fn new(gpu: &Gpu, c: &Config, layers: &[Layer], desk: Desk) -> Result<Self> {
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
        Ok(Self { layers: for_cpu, desk, calls: RefCell::default(), queue, copied, groups })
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
        self.call(gpu, layer, 1, *one)?;
        Ok(block.dev + one.out as u64)
    }

    /// The same for `n` tokens.
    pub fn compute(&self, gpu: &Gpu, layer: usize, n: usize, x: Q8, chosen: u64, shares: u64) -> Result<u64> {
        if n == 1 {
            return self.compute_one(gpu, layer, x, chosen, shares);
        }
        let Desk { block, more: at, .. } = &self.desk;
        gpu.copy(block.dev + at.values as u64, x.values, n * WIDTH)?;
        gpu.copy(block.dev + at.scales as u64, x.scales, n * WIDTH / 32 * 4)?;
        gpu.copy(block.dev + at.ids as u64, chosen, n * CHOSEN * 4)?;
        let to = at.shares.expect("the CPU adds the outputs up");
        gpu.copy(block.dev + to as u64, shares, n * CHOSEN * 4)?;
        self.call(gpu, layer, n, *at)?;
        Ok(block.dev + at.out as u64)
    }

    fn call(&self, gpu: &Gpu, layer: usize, n: usize, at: Exchange) -> Result<()> {
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry((layer, n)).or_insert_with(|| {
            let (memory, weights) = self.layers[layer].clone().expect("the layer's experts are in VRAM");
            let (experts, block) = (self.desk.experts.clone(), self.desk.block.clone());
            HostFn::new(move || {
                let _rows_stay = &memory;
                // SAFETY: the block is as large as `at` says, and the launches around this wait for it
                unsafe { experts.run(&weights, block.ptr, &at, n) }
            })
        });
        // SAFETY: the calls are kept until the buffers of the engine are dropped, which waits for the GPU, and the
        // recorded passes are gone before
        unsafe { gpu.launch_host(call) }
    }

    /// Launch `run` for each group of a layer's experts, with both matrices of the group in VRAM.
    pub fn in_groups(
        &self,
        gpu: &Gpu,
        c: &Config,
        experts: &Experts,
        run: impl Fn(ExpertWeights, ExpertWeights) -> Result<()>,
    ) -> Result<()> {
        let tables = [(&experts.gate_up, &experts.gate_up_scale), (&experts.down, &experts.down_scale)];
        for (i, first) in (0..c.n_expert).step_by(GROUP).enumerate() {
            let end = (first + GROUP).min(c.n_expert);
            let (buffer, used) = &self.groups[i % 2];
            self.queue.wait_for(used)?;
            let mut at = 0;
            let mut place = |memory: &Memory, bytes: usize| -> Result<u64> {
                let Memory::Ram(from) = memory else { unreachable!("the layer is in RAM") };
                let to = buffer.at(at);
                self.queue.copy(to, from, first * bytes, (end - first) * bytes)?;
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
            run(gate_up, down)?;
            gpu.mark(used)?;
        }
        Ok(())
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute experts");
        Ok(())
    }
}
