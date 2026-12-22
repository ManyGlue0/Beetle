//! Routed experts that stay on the disk, with the ones used most in VRAM and RAM.
//!
//! The kernels want the experts of a layer one after the other. So once a layer has chosen, the experts that it needs
//! are copied to their places in a buffer that all layers share, from wherever they are.

use std::cell::{RefCell, RefMut};

use anyhow::Result;
use monopoly_core::{Gguf, codecs};
use monopoly_cuda::{DevBuf, Gpu};
use monopoly_store::{Config, Store};

use crate::weights::{EXPERTS, Moe, Weights};

/// Most experts to wait for before those that are ready are copied.
const ARRIVALS: usize = 16;

pub struct Disk {
    store: RefCell<Store>,
    /// By layer: the gate, up and down matrices in the buffer.
    places: Vec<[Stacked; 3]>,
    _buffer: DevBuf,
}

/// One kind of matrix of all the experts of a layer.
#[derive(Clone, Copy)]
struct Stacked {
    /// The first expert's, and from one expert's to the next one's.
    first: u64,
    step: usize,
    bytes: usize,
}

impl Disk {
    /// `buffer`: the one that the weights were loaded for.
    pub fn new(gpu: &Gpu, model: &Gguf, weights: &Weights, buffer: DevBuf, config: Config) -> Result<Self> {
        let mut layers = monopoly_store::layers(model, EXPERTS)?;
        let packed = monopoly_store::find(model, &layers)?;
        // the drafting head comes after the layers and has its experts in VRAM
        layers.retain(|layer| layer.index < weights.layers.len());
        let experts = layers[0].experts;
        let store = Store::new(gpu, model, layers, packed, config)?;
        let places = weights.layers.iter().map(|layer| places(&layer.moe, experts)).collect();
        let disk = Self { store: RefCell::new(store), places, _buffer: buffer };
        disk.store().expect()?;
        Ok(disk)
    }

    pub fn store(&self) -> RefMut<'_, Store> {
        self.store.borrow_mut()
    }

    pub fn holds(&self, layer: usize) -> bool {
        layer < self.places.len()
    }

    /// Have the experts that a layer chose for `t` tokens in the buffer for the launches from now on.
    pub fn fetch(&self, gpu: &Gpu, layer: usize, t: usize, ids: &[i32]) -> Result<()> {
        let mut store = self.store();
        if layer == 0 {
            store.advance(t);
        }
        let mut experts: Vec<u16> = ids.iter().map(|&id| id as u16).collect();
        experts.sort_unstable();
        experts.dedup();
        let mut fetch = store.fetch(layer, &experts)?;
        loop {
            let ready = store.next(gpu, &mut fetch, ARRIVALS)?;
            if ready.is_empty() {
                return Ok(());
            }
            for &(expert, matrices) in &ready {
                for (from, to) in matrices.into_iter().zip(&self.places[layer]) {
                    gpu.copy(to.first + (usize::from(expert) * to.step) as u64, from, to.bytes)?;
                }
            }
            store.done(gpu, layer, ready.iter().map(|&(expert, _)| expert))?;
        }
    }
}

fn places(moe: &Moe, experts: usize) -> [Stacked; 3] {
    let stacked = |w: &monopoly_cuda::ops::Weights| {
        let step = w.n / experts * codecs::row_bytes(w.fmt, w.k);
        Stacked { first: w.ptr, step, bytes: step }
    };
    let [gate, up] = match &moe.gate_up[..] {
        [(both, _)] => {
            let both = stacked(both);
            let gate = Stacked { bytes: both.step / 2, ..both };
            [gate, Stacked { first: gate.first + gate.bytes as u64, ..gate }]
        }
        [(gate, _), (up, _)] => [stacked(gate), stacked(up)],
        _ => unreachable!("gate and up are one or two matrices"),
    };
    [gate, up, stacked(&moe.down)]
}
