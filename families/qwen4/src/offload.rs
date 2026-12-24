//! Layers whose routed experts stay in RAM.
//!
//! For a few tokens the CPU computes those experts: the GPU routes as always, and the activations, the choice and the
//! outputs go through a block of pinned memory. For a longer chunk of a prompt it takes less time to copy all of a
//! layer's experts to the GPU (`beetle_cuda::kept`). Those that were used lately have slots in VRAM, where the GPU
//! computes them while the CPU does the others.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, ensure};
use beetle_core::codecs;
use beetle_cpu::{Exchange, Experts, Gating, Pool, Projection, Rows};
use beetle_cuda::kept::{ALIGN, Kept, Packed};
use beetle_cuda::ops::{Matrix, Q8, Weights};
use beetle_cuda::{DevBuf, Gpu, HostBuf, HostFn, args};

use crate::config::Config;
use crate::weights::Moe;

/// Most tokens the CPU computes the experts of; copying them to the GPU takes as long as this many.
pub const CPU_TOKENS: usize = 56;

/// Where the routed experts of a layer are if not in VRAM.
pub enum Home {
    Ram(Packed),
    /// `next`: where in the buffer on the GPU there is room for the next matrix.
    Disk { next: u64 },
}

/// Room for a matrix from `next` on, as `Packed::stack` would place it.
pub fn place(next: &mut u64, w: Weights) -> Matrix {
    let ptr = *next;
    *next = (ptr + (w.n * codecs::row_bytes(w.fmt, w.k)) as u64).next_multiple_of(ALIGN as u64);
    Matrix::view(Weights { ptr, ..w })
}

pub struct Offload {
    pub kept: Kept,
    /// By layer; the closures that compute them share the memory.
    layers: Vec<Option<(Arc<Packed>, beetle_cpu::Layer)>>,
    experts: Arc<Experts>,
    block: Arc<HostBuf>,
    at: Exchange,
    /// The CPU's part for a layer and a number of tokens. Recorded passes refer to them.
    calls: RefCell<HashMap<(usize, usize), HostFn>>,
}

impl Offload {
    /// Take the experts in RAM from the weights. `buffer` is the one they were loaded for, and `recent` the VRAM for
    /// the ones used lately.
    pub fn new(
        gpu: &Gpu,
        cfg: &Config,
        weights: &mut crate::weights::Weights,
        buffer: DevBuf,
        recent: usize,
    ) -> Result<Self> {
        let ff = cfg.n_ff_exp;
        let for_cpu = |(packed, moe): (Packed, &Moe)| {
            // SAFETY: the loader put them there, and nobody changes them any more
            let rows = |w: &Weights| unsafe { Rows::new(packed.rows(w), w.fmt, w.k, w.n) };
            let projection = |w: &Weights, step| Projection { rows: rows(w), first: 0, step };
            let (gate, up) = match &moe.gate_up[..] {
                [(both, _)] => {
                    let gate = projection(both, 2 * ff);
                    (gate, Projection { first: ff, ..gate })
                }
                [(gate, _), (up, _)] => (projection(gate, ff), projection(up, ff)),
                _ => unreachable!("gate and up are one or two matrices"),
            };
            let down = projection(&moe.down, cfg.n_embd);
            let layer = beetle_cpu::Layer { gate: Some(gate), up, down, factors: [Vec::new(), Vec::new()] };
            (Arc::new(packed), layer)
        };
        let homes = std::mem::take(&mut weights.homes).into_iter().zip(&weights.layers);
        let of = |(home, layer): (Option<Home>, &crate::weights::Layer)| match home {
            Some(Home::Ram(packed)) => Some(for_cpu((packed, &layer.moe))),
            _ => None,
        };
        let layers: Vec<_> = homes.map(of).collect();
        let packed = layers.iter().map(|layer| layer.as_ref().map(|(packed, _)| packed.clone())).collect();
        let kept = Kept::new(gpu, packed, buffer, recent, |_| Some((cfg.n_expert, cfg.n_expert_used)))?;
        let experts = Arc::new(Experts {
            pool: Arc::new(Pool::new(beetle_cpu::threads())),
            d: cfg.n_embd,
            hidden: ff,
            n_expert: cfg.n_expert,
            used: cfg.n_expert_used,
            gating: Gating::Silu,
            add_up: false,
        });
        let at = experts.exchange(CPU_TOKENS);
        let block = Arc::new(gpu.alloc_pinned(at.bytes)?);
        Ok(Self { kept, layers, experts, block, at, calls: RefCell::default() })
    }

    /// Whether the CPU computes experts of a layer in a pass over `t` tokens.
    pub fn on_cpu(&self, layer: usize, t: usize) -> bool {
        self.kept.holds(layer) && layer != self.kept.resident && t <= CPU_TOKENS
    }

    /// Let the CPU start to compute the experts of a layer for `t` tokens: `ids` are the ones chosen for each. If the
    /// layer has slots it leaves out the experts there, and `ids` become slots.
    pub fn start(&self, gpu: &Gpu, layer: usize, t: usize, x: Q8, ids: u64) -> Result<()> {
        let (e, at, dev) = (&self.experts, self.at, self.block.dev);
        let picks = dev + at.ids as u64;
        let copies = [
            (dev + at.values as u64, x.values, t * e.d),
            (dev + at.scales as u64, x.scales, t * e.d / 32 * 4),
            (picks, ids, t * e.used * 4),
        ];
        match self.kept.held(layer) {
            Some(held) => {
                held.split(gpu, (ids, 0), t * e.used, (picks, 0))?;
                gpu.copies(&copies[..2])?;
            }
            None => gpu.copies(&copies)?,
        }
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry((layer, t)).or_insert_with(|| {
            let (packed, weights) = self.layers[layer].clone().expect("the layer's experts are in VRAM");
            let (experts, block, uses) = (e.clone(), self.block.clone(), self.kept.uses(layer));
            HostFn::new(move || {
                let _weights_stay = &packed;
                // SAFETY: the block is as large as `at` says, and the copies around this wait for it
                unsafe {
                    if let Some(uses) = &uses {
                        let ids = block.ptr.add(at.ids).cast::<i32>().cast_const();
                        uses.note(layer, std::slice::from_raw_parts(ids, t * experts.used));
                    }
                    experts.run(&weights, block.ptr, &at, t);
                }
            })
        });
        gpu.start_host(call)
    }

    /// Have the outputs of the experts that were started last at `out`, among those of the ones in slots.
    pub fn finish(&self, gpu: &Gpu, layer: usize, t: usize, out: u64) -> Result<()> {
        let (e, at, dev) = (&self.experts, self.at, self.block.dev);
        let (picks, from) = (t * e.used, dev + at.out as u64);
        gpu.wait_host()?;
        if self.kept.held(layer).is_none() {
            return gpu.copies(&[(out, from, picks * e.d * 4)]);
        }
        gpu.launch("bt_recent_take", picks, 256, args![dev + at.ids as u64, from, out, e.d as i32])
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute experts");
        Ok(())
    }
}
