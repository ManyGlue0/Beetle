//! For kernels that want the experts of a layer one after the other: once a layer has chosen, the experts that it needs
//! are copied to their places in a buffer that all layers share, from wherever they are.

use std::cell::{RefCell, RefMut};
use std::collections::BTreeMap;

use anyhow::{Context, Result};
use beetle_core::gguf::Header;
use beetle_cuda::{DevBuf, Gpu};

use crate::{Config, Store, find, layers};

/// Most experts to wait for before those that are ready are copied.
const ARRIVALS: usize = 16;

/// Where one kind of matrix of all the experts of a layer is in the buffer.
#[derive(Clone, Copy, Debug)]
pub struct Stacked {
    /// The first expert's, and from one expert's to the next one's.
    pub first: u64,
    pub step: usize,
    pub bytes: usize,
}

impl Stacked {
    /// One right after the other.
    pub fn new(first: u64, bytes: usize) -> Self {
        Self { first, step: bytes, bytes }
    }

    /// Two kinds in turns: an expert's first matrix and then its second one, of the same size.
    pub fn in_turns(first: u64, bytes: usize) -> [Self; 2] {
        [0, bytes].map(|after| Self { first: first + after as u64, step: 2 * bytes, bytes })
    }
}

pub struct Buffered {
    store: RefCell<Store>,
    /// By layer: its matrices, in the order of the names.
    places: BTreeMap<usize, Vec<Stacked>>,
    _buffer: DevBuf,
}

impl Buffered {
    /// The experts of the layers that have `places` in `buffer`; `names` are those of their tensors.
    pub fn new(
        gpu: &Gpu,
        model: &Header,
        names: &[&str],
        places: BTreeMap<usize, Vec<Stacked>>,
        buffer: DevBuf,
        config: Config,
    ) -> Result<Self> {
        let mut layers = layers(model, names)?;
        let packed = find(model, &layers)?;
        let kept = |index| places.contains_key(&index);
        let packed = packed.map(|mut packed| {
            let offsets = packed.offsets.iter().zip(&layers).filter(|(_, l)| kept(l.index));
            packed.offsets = offsets.map(|(&offset, _)| offset).collect();
            packed
        });
        // a layer that drafts can have its experts in VRAM
        layers.retain(|layer| kept(layer.index));
        let mut store = Store::new(gpu, model, layers, packed, config)?;
        store.expect()?;
        Ok(Self { store: RefCell::new(store), places, _buffer: buffer })
    }

    pub fn store(&self) -> RefMut<'_, Store> {
        self.store.borrow_mut()
    }

    pub fn holds(&self, layer: usize) -> bool {
        self.places.contains_key(&layer)
    }

    /// Go on with loading the experts that earlier runs used most. Returns whether some are left.
    pub fn warm(&self) -> Result<bool> {
        let mut store = self.store();
        store.fill(true)?;
        Ok(store.missing() > 0)
    }

    /// Have the experts that a layer chose for `t` tokens in the buffer for the launches from now on.
    pub fn fetch(&self, gpu: &Gpu, layer: usize, t: usize, ids: &[i32]) -> Result<()> {
        let mut store = self.store();
        if self.places.first_key_value().is_some_and(|(&first, _)| first == layer) {
            store.advance(t);
        }
        let places = self.places.get(&layer).with_context(|| format!("layer {layer} is not on the disk"))?;
        let mut experts: Vec<u16> = ids.iter().map(|&id| id as u16).collect();
        experts.sort_unstable();
        experts.dedup();
        let tokens = ids.chunks((ids.len() / t.max(1)).max(1));
        store.picked(layer, tokens.map(|ids| ids.iter().map(|&id| id as u16)))?;
        let mut fetch = store.fetch(layer, &experts)?;
        loop {
            let ready = store.next(gpu, &mut fetch, ARRIVALS)?;
            if ready.is_empty() {
                return Ok(());
            }
            for &(expert, matrices) in &ready {
                for (from, to) in matrices.into_iter().zip(places) {
                    gpu.copy(to.first + (usize::from(expert) * to.step) as u64, from, to.bytes)?;
                }
            }
            store.done(gpu, layer, ready.iter().map(|&(expert, _)| expert))?;
        }
    }
}
