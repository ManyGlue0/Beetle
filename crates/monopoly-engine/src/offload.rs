//! Layers whose feed-forward block, or its experts, stays in RAM. Attention and what it remembers are always in VRAM.
//!
//! For a few tokens the CPU computes those blocks: the activations and the outputs go through a block of pinned memory.
//! For a longer chunk of a prompt it takes less time to copy a layer's weights to the GPU, into a buffer that all these
//! layers share. The copy for the next such layer runs while the GPU computes the layers before it. The weights of the
//! last one, the resident layer, are in the buffer after every prompt, so writing does not need the CPU for that one.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, TensorInfo, codecs};
use monopoly_cpu::{Dense, DenseExchange, Exchange, Pool, Rows};
use monopoly_cuda::ops::{Matrix, PAD, Q8, Weights};
use monopoly_cuda::{DevBuf, Gpu, HostBuf, HostFn, SideCopy};
use monopoly_runtime::Place;
use monopoly_store::Stacked;

/// Most tokens the CPU computes experts for: copying all of a layer's to the GPU takes as long as for this many. All of
/// a dense block is needed for every token, so there the copy pays from about 6 tokens on (Ryzen 9 5950X, RTX 3090). A
/// pass that is recorded can have more, and cannot copy.
const EXPERTS_TOKENS: usize = 32;

/// The start of the matrices of a layer.
const ALIGN: usize = 256;
/// Most matrices of a layer.
const MATRICES: usize = 3;

/// The tensors of layer `l` that can stay in RAM: its experts, if it has some.
pub(crate) fn tensors(model: &Header, l: usize) -> Vec<&TensorInfo> {
    let of = |end: &str| -> Vec<_> {
        let names = ["gate", "up", "gate_up", "down"].map(|s| format!("blk.{l}.ffn_{s}{end}.weight"));
        names.iter().filter_map(|name| model.tensor(name)).collect()
    };
    let experts = of("_exps");
    if experts.is_empty() { of("") } else { experts }
}

/// What the names of the tensors with experts have after the number of the layer.
pub fn expert_names(model: &Header) -> Option<Vec<&str>> {
    let layers = model.tensors.iter().filter_map(|t| t.name.strip_prefix("blk.")?.split('.').next()?.parse().ok());
    let first = layers.filter(|&l| has_experts(model, l)).min()?;
    Some(tensors(model, first).iter().filter_map(|t| t.name.splitn(3, '.').nth(2)).collect())
}

pub(crate) fn has_experts(model: &Header, l: usize) -> bool {
    tensors(model, l).iter().any(|t| t.name.contains("_exps."))
}

/// Memory for the matrices of a layer that have `bytes` bytes together.
pub(crate) fn room(bytes: usize) -> usize {
    bytes + MATRICES * ALIGN + PAD
}

/// The weights of a layer in RAM, as they will be in the buffer on the GPU.
pub(crate) struct Packed {
    memory: HostBuf,
    used: usize,
    /// The buffer on the GPU.
    target: u64,
}

impl Packed {
    /// Add a matrix from the rows of several pieces, one after the other. It is where it will be on the GPU.
    pub fn stack(&mut self, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<Matrix> {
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
        Ok(Matrix::view(weights))
    }

    /// `n` rows of one of the matrices, from row `first` on, for the CPU.
    pub fn rows(&self, w: &Weights, first: usize, n: usize) -> Rows {
        let part = w.rows(first, n);
        let offset = (part.ptr - self.target) as usize;
        // SAFETY: `stack` wrote that many rows there, and nobody changes them any more
        unsafe { Rows::new(self.memory.ptr.add(offset), part.fmt, part.k, part.n) }
    }
}

/// What the CPU computes for a layer.
pub(crate) enum Block {
    Dense(Dense),
    Experts(monopoly_cpu::Experts, monopoly_cpu::Layer),
}

/// The layers that stay in RAM or on the disk while a model is loaded.
pub(crate) struct Homes {
    /// By layer of the model.
    pub places: Vec<Place>,
    pub buffer: DevBuf,
    pub pool: Arc<Pool>,
    pub left: RefCell<HashMap<usize, (Packed, Block)>>,
    /// Where the experts of the layers on the disk go in the buffer, by layer.
    pub on_disk: RefCell<BTreeMap<usize, Vec<Stacked>>>,
}

impl Homes {
    /// `bytes`: of the largest layer that is not in VRAM.
    pub fn new(gpu: &Gpu, places: Vec<Place>, bytes: usize) -> Result<Self> {
        let threads = if places.contains(&Place::Cpu) { monopoly_cpu::threads() } else { 1 };
        let (left, on_disk) = (RefCell::default(), RefCell::default());
        Ok(Self { places, buffer: gpu.alloc(room(bytes))?, pool: Arc::new(Pool::new(threads)), left, on_disk })
    }

    /// The experts of layer `l`, which stay on the disk, as they will be in the buffer: the matrices that a pass starts
    /// with, gate and up in turns if they have the same format, and down.
    pub fn views(&self, model: &Header, l: usize, count: usize) -> Result<(Vec<Matrix>, Matrix)> {
        let (mut next, mut stacked) = (self.buffer.ptr, Vec::new());
        let mut view = |t: &TensorInfo, times: usize| {
            let weights = Weights { ptr: next, fmt: t.ty.id(), n: times * t.n_rows(), k: t.row_len() };
            let bytes = t.n_bytes as usize / count;
            match times {
                1 => stacked.push(Stacked::new(next, bytes)),
                _ => stacked.extend(Stacked::in_turns(next, bytes)),
            }
            next = (next + times as u64 * t.n_bytes).next_multiple_of(ALIGN as u64);
            Matrix::view(weights)
        };
        let tensors = tensors(model, l);
        let float = tensors.iter().find(|t| codecs::is_float(t.ty.id()));
        ensure!(float.is_none(), "{} is not quantized: use a quantized model", float.unwrap().name);
        let (down, sides) = tensors.split_last().context("a layer without experts")?;
        let sides = match sides {
            [gate, up] if gate.ty == up.ty && gate.dims == up.dims => vec![view(gate, 2)],
            sides => sides.iter().map(|side| view(side, 1)).collect(),
        };
        let down = view(down, 1);
        self.on_disk.borrow_mut().insert(l, stacked);
        Ok((sides, down))
    }

    /// Memory for the weights of layer `l`, if they stay in RAM.
    pub fn of(&self, gpu: &Gpu, model: &Header, l: usize) -> Result<Option<Packed>> {
        if self.places.get(l) != Some(&Place::Cpu) {
            return Ok(None);
        }
        let bytes: usize = tensors(model, l).iter().map(|t| t.n_bytes as usize).sum();
        let memory = gpu.alloc_host(room(bytes)).context("keeping a layer in RAM")?;
        Ok(Some(Packed { memory, used: 0, target: self.buffer.ptr }))
    }
}

/// The output of a block that the CPU may still be computing while the GPU goes on with something else.
#[must_use = "the output is not there before `wait`"]
pub struct Later(Option<(u64, u64, usize)>);

impl Later {
    /// It is there already.
    pub(crate) const THERE: Self = Self(None);

    /// Have the output in its place for the launches from now on. Before the next block that can be in RAM.
    pub fn wait(self, gpu: &Gpu) -> Result<()> {
        let Some(copy) = self.0 else { return Ok(()) };
        gpu.wait_host()?;
        gpu.copies(&[copy])
    }
}

struct Layer {
    packed: Packed,
    block: Block,
    at: At,
}

#[derive(Clone, Copy)]
enum At {
    Dense(DenseExchange),
    Experts(Exchange),
}

/// The input of a block on the GPU: the activations before and after they were rounded, and for experts the route.
#[derive(Clone, Copy)]
pub(crate) struct Input {
    pub floats: u64,
    pub q8: Q8,
    pub route: Option<Route>,
}

/// Which experts the tokens go to on the GPU: their numbers, and their weights in the sum.
#[derive(Clone, Copy)]
pub(crate) struct Route {
    pub ids: u64,
    pub weights: u64,
}

pub struct Offload {
    /// By layer; the closures that compute them share them.
    layers: Vec<Option<Arc<Layer>>>,
    resident: usize,
    /// The buffer on the GPU, and whose weights are in it.
    buffer: DevBuf,
    inside: Cell<Option<usize>>,
    /// The layer whose weights are being copied into it.
    coming: Cell<Option<usize>>,
    side: SideCopy,
    /// Another chunk that uses the buffer follows the current one.
    pub(crate) more: Cell<bool>,
    pool: Arc<Pool>,
    /// Most tokens for the CPU.
    most: usize,
    block: Arc<HostBuf>,
    /// The CPU's part for a layer and a number of tokens. Recorded passes refer to them.
    calls: RefCell<HashMap<(usize, usize), HostFn>>,
}

impl Offload {
    /// `short`: most tokens of a pass that is recorded, which cannot copy weights.
    pub(crate) fn new(gpu: &Gpu, homes: Homes, short: usize) -> Result<Self> {
        let Homes { places, buffer, pool, left, .. } = homes;
        let mut left = left.into_inner();
        let experts = left.values().any(|(_, block)| matches!(block, Block::Experts(..)));
        let most = if experts { EXPERTS_TOKENS.max(short) } else { short };
        let mut layers = Vec::with_capacity(places.len());
        for (l, place) in places.into_iter().enumerate() {
            let layer = left.remove(&l).map(|(packed, block)| {
                let at = match &block {
                    Block::Dense(dense) => At::Dense(dense.exchange(most)),
                    Block::Experts(sizes, _) => At::Experts(sizes.exchange(most)),
                };
                Arc::new(Layer { packed, block, at })
            });
            ensure!(layer.is_some() == (place == Place::Cpu), "layer {l} was not loaded where it was planned");
            layers.push(layer);
        }
        let bytes = |layer: &Arc<Layer>| match layer.at {
            At::Dense(at) => at.bytes,
            At::Experts(at) => at.bytes,
        };
        let bytes = layers.iter().flatten().map(bytes).max().context("no layer is in RAM")?;
        Ok(Self {
            resident: layers.iter().rposition(Option::is_some).context("no layer is in RAM")?,
            layers,
            buffer,
            inside: Cell::new(None),
            coming: Cell::new(None),
            side: gpu.side_copy()?,
            more: Cell::new(false),
            pool,
            most,
            block: Arc::new(gpu.alloc_pinned(bytes)?),
            calls: RefCell::default(),
        })
    }

    /// How many layers are in RAM.
    pub fn layers(&self) -> usize {
        self.layers.iter().flatten().count()
    }

    fn holds(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    fn layer(&self, layer: usize) -> &Arc<Layer> {
        self.layers[layer].as_ref().expect("the layer is in VRAM")
    }

    /// Whether the weights go to the GPU for so many tokens.
    pub(crate) fn copies(&self, t: usize) -> bool {
        t > self.most
    }

    /// Have a layer's weights in the buffer for the launches from now on.
    fn fetch(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        if let Some(coming) = self.coming.take() {
            self.side.wait(gpu)?;
            self.inside.set(Some(coming));
        }
        if self.inside.get() != Some(layer) {
            let packed = &self.layer(layer).packed;
            self.inside.set(None);
            gpu.copy_from(self.buffer.ptr, &packed.memory, packed.used)?;
            self.inside.set(Some(layer));
        }
        Ok(())
    }

    /// Before a pass over `t` tokens: a few take the resident layer's weights from the buffer.
    pub(crate) fn settle(&self, gpu: &Gpu, t: usize) -> Result<()> {
        if self.copies(t) { Ok(()) } else { self.fetch(gpu, self.resident) }
    }

    /// The weights of `layer` in the buffer are not needed any more: start to copy the ones needed next.
    fn fetch_next(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let first = || if self.more.get() { (0..layer).find(|&l| self.holds(l)) } else { None };
        let Some(next) = (layer + 1..self.layers.len()).find(|&l| self.holds(l)).or_else(first) else { return Ok(()) };
        let packed = &self.layer(next).packed;
        self.inside.set(None);
        self.side.start(gpu, self.buffer.ptr, &packed.memory, packed.used)?;
        self.coming.set(Some(next));
        Ok(())
    }

    /// Start the block of `layer` over the activations `x` of `t` tokens, whose output will be in `y`. `on_gpu`
    /// launches it for weights in VRAM.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        (layer, t): (usize, usize),
        (x, y): (Input, u64),
        on_gpu: impl FnOnce() -> Result<()>,
    ) -> Result<Later> {
        if self.copies(t) {
            self.fetch(gpu, layer)?;
            on_gpu()?;
            self.fetch_next(gpu, layer)?;
        } else if layer == self.resident {
            on_gpu()?;
        } else {
            return Ok(Later(Some(self.compute(gpu, (layer, t), x, y)?)));
        }
        Ok(Later::THERE)
    }

    /// Start the CPU's part. The result is the copy of its output.
    fn compute(&self, gpu: &Gpu, key: (usize, usize), x: Input, y: u64) -> Result<(u64, u64, usize)> {
        let ((layer, t), dev) = (key, self.block.dev);
        let d = match &self.layer(layer).block {
            Block::Dense(dense) => dense.up.k(),
            Block::Experts(sizes, _) => sizes.d,
        };
        let at = |offset: usize| dev + offset as u64;
        let mut copies = Vec::new();
        let (values, scales, out) = match (&self.layer(layer).block, self.layer(layer).at) {
            (_, At::Dense(places)) => {
                copies.extend(places.floats.map(|floats| (at(floats), x.floats, t * d * 4)));
                (places.values, places.scales, places.out)
            }
            (Block::Dense(_), _) => unreachable!("the exchange is the block's"),
            (Block::Experts(sizes, _), At::Experts(at)) => {
                let route = x.route.context("experts without a route")?;
                let shares = at.shares.expect("they are added up");
                let bytes = t * sizes.used * 4;
                copies.extend([(dev + at.ids as u64, route.ids, bytes), (dev + shares as u64, route.weights, bytes)]);
                (at.values, at.scales, at.out)
            }
        };
        copies.extend([(at(values), x.q8.values, t * d), (at(scales), x.q8.scales, t * d / 32 * 4)]);
        gpu.copies(&copies)?;
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry(key).or_insert_with(|| {
            let (layer, block, pool) = (self.layer(layer).clone(), self.block.clone(), self.pool.clone());
            // SAFETY: the block is as large as `at` says, and the copies around this wait for it
            HostFn::new(move || unsafe {
                match (&layer.block, &layer.at) {
                    (Block::Dense(dense), At::Dense(at)) => dense.run(&pool, block.ptr, at, t),
                    (Block::Experts(sizes, experts), At::Experts(at)) => sizes.run(experts, block.ptr, at, t),
                    _ => unreachable!("the exchange is the block's"),
                }
            })
        });
        gpu.start_host(call)?;
        Ok((y, at(out), t * d * 4))
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub(crate) fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute a layer");
        Ok(())
    }
}
