//! Layers whose routed experts stay in RAM.
//!
//! For a few tokens the CPU computes those experts: the GPU routes as always, and the activations, the choice and the
//! outputs go through a block of pinned memory. For a longer chunk of a prompt it takes less time to copy all of a
//! layer's experts to the GPU, into a buffer that all these layers share. The copy of the next layer's experts runs
//! while the GPU computes the layers before it. The experts of the last such layer, the resident one, are in the buffer
//! after every prompt, so decoding does not need the CPU for that one.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::codecs;
use monopoly_cpu::{Exchange, Experts, Gating, Pool, Projection, Rows};
use monopoly_cuda::ops::{Matrix, PAD, Q8, Weights};
use monopoly_cuda::{DevBuf, Gpu, HostBuf, HostFn, SideCopy};

use crate::config::Config;
use crate::weights::Moe;

/// Most tokens the CPU computes the experts of; copying them to the GPU takes as long as this many.
pub const CPU_TOKENS: usize = 56;

/// The experts of a layer in RAM, as they will be in the buffer on the GPU.
pub struct Packed {
    memory: HostBuf,
    used: usize,
    /// The buffer on the GPU.
    target: u64,
}

impl Packed {
    /// `bytes`: of all matrices, `n` of them.
    pub fn new(gpu: &Gpu, bytes: usize, n: usize, target: u64) -> Result<Self> {
        let memory = gpu.alloc_host(room(bytes, n)).context("keeping experts in RAM")?;
        Ok(Self { memory, used: 0, target })
    }

    /// Add a matrix from the rows of several pieces, one after the other. It is where it will be on the GPU.
    pub fn stack(&mut self, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<Matrix> {
        let start = self.used;
        let mut weights = Weights { ptr: self.target + start as u64, fmt, n: 0, k };
        for piece in pieces {
            let (packed, data) = codecs::repack(fmt, k, piece);
            ensure!(self.used + data.len() + PAD <= self.memory.bytes, "the experts take more room than planned");
            // SAFETY: there is room, and nobody else uses the memory yet
            unsafe { self.memory.ptr.add(self.used).copy_from_nonoverlapping(data.as_ptr(), data.len()) };
            self.used += data.len();
            weights.fmt = packed;
            weights.n += data.len() / codecs::row_bytes(packed, k);
        }
        self.used = self.used.next_multiple_of(ALIGN);
        Ok(Matrix::view(weights))
    }

    /// The rows of one of the matrices for the CPU.
    fn rows(&self, w: &Weights) -> Rows {
        let offset = (w.ptr - self.target) as usize;
        // SAFETY: `stack` wrote that many rows there, and nobody changes them any more
        unsafe { Rows::new(self.memory.ptr.add(offset), w.fmt, w.k, w.n) }
    }
}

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

const ALIGN: usize = 256;

/// Memory for `n` matrices of `bytes` bytes together.
pub fn room(bytes: usize, n: usize) -> usize {
    bytes + n * ALIGN + PAD
}

pub struct Offload {
    /// By layer; the closures that compute them share the memory.
    layers: Vec<Option<(Arc<Packed>, monopoly_cpu::Layer)>>,
    resident: usize,
    /// The buffer on the GPU, and whose experts are in it.
    buffer: DevBuf,
    inside: Cell<Option<usize>>,
    /// The layer whose experts are being copied into it.
    coming: Cell<Option<usize>>,
    side: SideCopy,
    /// Another chunk that uses the buffer follows the current one.
    pub more: Cell<bool>,
    experts: Arc<Experts>,
    block: Arc<HostBuf>,
    at: Exchange,
    /// The CPU's part for a layer and a number of tokens. Recorded passes refer to them.
    calls: RefCell<HashMap<(usize, usize), HostFn>>,
}

impl Offload {
    /// Take the experts in RAM from the weights. `buffer` is the one they were loaded for.
    pub fn new(gpu: &Gpu, cfg: &Config, weights: &mut crate::weights::Weights, buffer: DevBuf) -> Result<Self> {
        let ff = cfg.n_ff_exp;
        let for_cpu = |(packed, moe): (Packed, &Moe)| {
            let projection = |w: &Weights, step| Projection { rows: packed.rows(w), first: 0, step };
            let (gate, up) = match &moe.gate_up[..] {
                [(both, _)] => {
                    let gate = projection(both, 2 * ff);
                    (gate, Projection { first: ff, ..gate })
                }
                [(gate, _), (up, _)] => (projection(gate, ff), projection(up, ff)),
                _ => unreachable!("gate and up are one or two matrices"),
            };
            let down = projection(&moe.down, cfg.n_embd);
            let layer = monopoly_cpu::Layer { gate, up, down, factors: [Vec::new(), Vec::new()] };
            (Arc::new(packed), layer)
        };
        let homes = std::mem::take(&mut weights.homes).into_iter().zip(&weights.layers);
        let of = |(home, layer): (Option<Home>, &crate::weights::Layer)| match home {
            Some(Home::Ram(packed)) => Some(for_cpu((packed, &layer.moe))),
            _ => None,
        };
        let layers: Vec<_> = homes.map(of).collect();
        let resident = layers.iter().rposition(Option::is_some).context("no layer has its experts in RAM")?;
        let experts = Arc::new(Experts {
            pool: Pool::new(monopoly_cpu::threads()),
            d: cfg.n_embd,
            hidden: ff,
            n_expert: cfg.n_expert,
            used: cfg.n_expert_used,
            gating: Gating::Silu,
            add_up: false,
        });
        let at = experts.exchange(CPU_TOKENS);
        Ok(Self {
            layers,
            resident,
            buffer,
            inside: Cell::new(None),
            coming: Cell::new(None),
            side: gpu.side_copy()?,
            more: Cell::new(false),
            block: Arc::new(gpu.alloc_pinned(at.bytes)?),
            experts,
            at,
            calls: RefCell::default(),
        })
    }

    /// How many layers have their experts in RAM.
    pub fn layers(&self) -> usize {
        self.layers.iter().flatten().count()
    }

    pub fn holds(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    /// Whether the CPU computes the experts of a layer in a pass over `t` tokens.
    pub fn on_cpu(&self, layer: usize, t: usize) -> bool {
        self.holds(layer) && layer != self.resident && t <= CPU_TOKENS
    }

    fn packed(&self, layer: usize) -> &Packed {
        &self.layers[layer].as_ref().expect("the layer's experts are in VRAM").0
    }

    /// Have a layer's experts in the buffer for the launches from now on.
    pub fn fetch(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        if let Some(coming) = self.coming.take() {
            self.side.wait(gpu)?;
            self.inside.set(Some(coming));
        }
        if self.inside.get() != Some(layer) {
            let packed = self.packed(layer);
            self.inside.set(None);
            gpu.copy_from(self.buffer.ptr, &packed.memory, packed.used)?;
            self.inside.set(Some(layer));
        }
        Ok(())
    }

    /// Before a pass over a few tokens, which takes the resident layer's experts from the buffer.
    pub fn settle(&self, gpu: &Gpu) -> Result<()> {
        self.fetch(gpu, self.resident)
    }

    /// The experts of `layer` in the buffer are not needed any more: start to copy the ones needed next.
    pub fn fetch_next(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let first = || if self.more.get() { (0..layer).find(|&l| self.holds(l)) } else { None };
        let Some(next) = (layer + 1..self.layers.len()).find(|&l| self.holds(l)).or_else(first) else { return Ok(()) };
        let packed = self.packed(next);
        self.inside.set(None);
        self.side.start(gpu, self.buffer.ptr, &packed.memory, packed.used)?;
        self.coming.set(Some(next));
        Ok(())
    }

    /// Let the CPU compute the experts of a layer for `t` tokens: `ids` are the ones chosen for each, and their outputs
    /// go to `out`.
    pub fn compute(&self, gpu: &Gpu, layer: usize, t: usize, x: Q8, ids: u64, out: u64) -> Result<()> {
        let (e, at, dev) = (&self.experts, self.at, self.block.dev);
        gpu.copy(dev + at.values as u64, x.values, t * e.d)?;
        gpu.copy(dev + at.scales as u64, x.scales, t * e.d / 32 * 4)?;
        gpu.copy(dev + at.ids as u64, ids, t * e.used * 4)?;
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry((layer, t)).or_insert_with(|| {
            let (packed, weights) = self.layers[layer].clone().expect("the layer's experts are in VRAM");
            let (experts, block) = (e.clone(), self.block.clone());
            HostFn::new(move || {
                let _weights_stay = &packed;
                // SAFETY: the block is as large as `at` says, and the copies around this wait for it
                unsafe { experts.run(&weights, block.ptr, &at, t) }
            })
        });
        // SAFETY: the calls are kept until the buffers of this engine are dropped, which waits for the GPU, and the
        // recorded passes are gone before
        unsafe { gpu.launch_host(call) }?;
        gpu.copy(out, dev + at.out as u64, t * e.used * e.d * 4)
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute experts");
        Ok(())
    }
}
