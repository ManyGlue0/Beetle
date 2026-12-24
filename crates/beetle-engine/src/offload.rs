//! Layers whose feed-forward block, or its experts, stays in RAM. Attention and what it remembers are always in VRAM.
//!
//! For a few tokens the CPU computes those blocks: the activations and the outputs go through a block of pinned memory.
//! For a longer chunk of a prompt it takes less time to copy a layer's weights to the GPU, into a buffer that all these
//! layers share. The copy for the next such layer runs while the GPU computes the layers before it. The weights of the
//! last one, the resident layer, are in the buffer after every prompt, so writing does not need the CPU for that one.
//!
//! VRAM that is left holds experts of the other layers that were used lately (`beetle_cuda::recent`). For a few tokens
//! the GPU computes those and the CPU the others, both at the same time, and for a chunk they need no copy from RAM.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::{Header, TensorInfo, codecs};
use beetle_cpu::{Dense, DenseExchange, Exchange, Pool, Rows};
use beetle_cuda::ops::{Matrix, PAD, Q8, Weights};
use beetle_cuda::recent::{Held, Part, Recent, Source};
use beetle_cuda::{DevBuf, Gpu, HostBuf, HostFn, SideCopy, args};
use beetle_runtime::Place;
use beetle_store::Stacked;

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
    /// The matrices as they are there.
    matrices: Vec<Weights>,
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
        self.matrices.push(weights);
        Ok(Matrix::view(weights))
    }

    /// What the slots for some of its `count` experts take their rows from.
    fn source(&self, count: usize) -> Source<'_> {
        let part = |w: &Weights| {
            let first = (w.ptr - self.target) as usize;
            Part { first, bytes: w.n / count * codecs::row_bytes(w.fmt, w.k) }
        };
        Source { memory: &self.memory, parts: self.matrices.iter().map(part).collect(), count }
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
    Experts(beetle_cpu::Experts, beetle_cpu::Layer),
}

/// The layers that stay in RAM or on the disk while a model is loaded.
pub(crate) struct Homes {
    /// By layer of the model.
    pub places: Vec<Place>,
    pub buffer: DevBuf,
    /// Bytes of VRAM for experts of the layers in RAM that were used lately.
    recent: usize,
    pub pool: Arc<Pool>,
    pub left: RefCell<HashMap<usize, (Packed, Block)>>,
    /// Where the experts of the layers on the disk go in the buffer, by layer.
    pub on_disk: RefCell<BTreeMap<usize, Vec<Stacked>>>,
}

impl Homes {
    /// `bytes`: of the largest layer that is not in VRAM.
    pub fn new(gpu: &Gpu, places: Vec<Place>, bytes: usize, recent: usize) -> Result<Self> {
        let threads = if places.contains(&Place::Cpu) { beetle_cpu::threads() } else { 1 };
        let (left, on_disk) = (RefCell::default(), RefCell::default());
        let (buffer, pool) = (gpu.alloc(room(bytes))?, Arc::new(Pool::new(threads)));
        Ok(Self { places, buffer, recent, pool, left, on_disk })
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
        Ok(Some(Packed { memory, used: 0, target: self.buffer.ptr, matrices: Vec::new() }))
    }
}

/// The output of a block that the CPU may still be computing while the GPU goes on with something else.
#[must_use = "the output is not there before `wait`"]
pub struct Later(Option<Rest>);

/// What is still to be done: values from the CPU, to be put or added to the ones at `y`.
struct Rest {
    y: u64,
    from: u64,
    values: usize,
    add: bool,
}

impl Later {
    /// It is there already.
    pub(crate) const THERE: Self = Self(None);

    /// Have the output in its place for the launches from now on. Before the next block that can be in RAM.
    pub fn wait(self, gpu: &Gpu) -> Result<()> {
        let Some(Rest { y, from, values, add }) = self.0 else { return Ok(()) };
        gpu.wait_host()?;
        if add {
            gpu.launch("bt_recent_add", values.div_ceil(256).min(64), 256, args![from, y, values as i32])
        } else {
            gpu.copies(&[(y, from, values * 4)])
        }
    }
}

/// The experts of a layer in RAM that are in VRAM too, like a layer with fewer experts.
pub(crate) struct Slots {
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
    /// How much of the next layer that is, from the start on, if the rest cannot be copied yet.
    begun: Cell<Option<usize>>,
    side: SideCopy,
    /// Another chunk that uses the buffer follows the current one.
    pub(crate) more: Cell<bool>,
    pool: Arc<Pool>,
    /// Most tokens for the CPU.
    most: usize,
    block: Arc<HostBuf>,
    recent: Option<Recent>,
    /// By layer, if it has some.
    slots: Vec<Option<Slots>>,
    /// The CPU's part for a layer and a number of tokens. Recorded passes refer to them.
    calls: RefCell<HashMap<(usize, usize), HostFn>>,
}

impl Offload {
    /// `short`: most tokens of a pass that is recorded, which cannot copy weights.
    pub(crate) fn new(gpu: &Gpu, homes: Homes, short: usize) -> Result<Self> {
        let Homes { places, buffer, recent, pool, left, .. } = homes;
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
        let resident = layers.iter().rposition(Option::is_some).context("no layer is in RAM")?;
        let experts = |l: usize| match layers[l].as_deref() {
            Some(Layer { packed, block: Block::Experts(sizes, _), .. }) if l != resident => Some((packed, sizes)),
            _ => None,
        };
        let sources: Vec<_> = (0..layers.len()).map(|l| experts(l).map(|(p, e)| p.source(e.n_expert))).collect();
        let used = (0..layers.len()).filter_map(experts).map(|(_, sizes)| sizes.used).max().unwrap_or(1);
        let recent = if recent > 0 { Recent::new(gpu, &sources, recent, used)? } else { None };
        let slots = |l: usize| {
            let (held, (packed, sizes)) = (recent.as_ref()?.of(l)?, experts(l)?);
            Some(Slots::new(packed, held, sizes.n_expert))
        };
        let slots = (0..layers.len()).map(slots).collect();
        drop(sources);
        Ok(Self {
            recent,
            slots,
            resident,
            layers,
            buffer,
            inside: Cell::new(None),
            coming: Cell::new(None),
            begun: Cell::new(None),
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

    pub(crate) fn recent_experts(&self) -> usize {
        self.slots.iter().flatten().map(|slots| slots.count).sum()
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

    /// The slots of a layer, if it has some.
    fn held(&self, layer: usize) -> Option<&Held> {
        self.recent.as_ref()?.of(layer)
    }

    /// What of a layer's weights the buffer gets from RAM: all but the experts in slots.
    fn parts(&self, layer: usize) -> Vec<(usize, usize)> {
        self.held(layer).map_or_else(|| vec![(0, self.layer(layer).packed.used)], Held::missing)
    }

    /// Have a layer's weights in the buffer for the launches from now on.
    fn fetch(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let gather = |layer| self.held(layer).map_or(Ok(()), |held| held.gather(gpu, self.buffer.ptr));
        if let Some(coming) = self.coming.take() {
            self.side.wait(gpu)?;
            gather(coming)?;
            self.inside.set(Some(coming));
        }
        if self.inside.get() != Some(layer) {
            self.inside.set(None);
            gpu.copy_from(self.buffer.ptr, &self.layer(layer).packed.memory, &self.parts(layer))?;
            gather(layer)?;
            self.inside.set(Some(layer));
        }
        Ok(())
    }

    /// After a pass over a few tokens was queued: change which experts have slots, for the next one.
    pub(crate) fn renew(&self, gpu: &Gpu) -> Result<()> {
        // a copy that is under way leaves out the ones that have some now
        match &self.recent {
            Some(recent) if self.coming.get().is_none() => recent.renew(gpu, |l| &self.layer(l).packed.memory),
            _ => Ok(()),
        }
    }

    /// Before a pass over `t` tokens: a few take the resident layer's weights from the buffer.
    pub(crate) fn settle(&self, gpu: &Gpu, t: usize) -> Result<()> {
        if self.copies(t) { Ok(()) } else { self.fetch(gpu, self.resident) }
    }

    /// The layer whose weights are needed in the buffer after those of `layer`.
    fn next(&self, layer: usize) -> Option<usize> {
        let first = || if self.more.get() { (0..layer).find(|&l| self.holds(l)) } else { None };
        (layer + 1..self.layers.len()).find(|&l| self.holds(l)).or_else(first)
    }

    /// The first matrices of `layer` in the buffer, all but the last, are not needed any more: start to copy what of
    /// the next layer goes there.
    fn fetch_first(&self, gpu: &Gpu, layer: usize) -> Result<()> {
        let (Some(next), Some(last)) = (self.next(layer), self.layer(layer).packed.matrices.last()) else {
            return Ok(());
        };
        let end = (last.ptr - self.buffer.ptr) as usize;
        self.inside.set(None);
        self.begun.set(Some(end));
        self.start_copy(gpu, next, 0..end)
    }

    /// The weights of `layer` in the buffer are not needed any more: start to copy the ones needed next.
    fn fetch_next(&self, gpu: &Gpu, layer: usize) -> Result<()> {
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
        let parts: Vec<_> = self.parts(layer).into_iter().filter_map(within).collect();
        self.side.start(gpu, self.buffer.ptr, &self.layer(layer).packed.memory, &parts)
    }

    /// Start the block of `layer` over the activations `x` of `t` tokens, whose output will be in `y`. `on_gpu`
    /// launches it for weights in VRAM: all of them, or the experts in slots that the route then has. It
    /// calls the function it gets when only the last matrix is still needed.
    pub(crate) fn run(
        &self,
        gpu: &Gpu,
        (layer, t): (usize, usize),
        (x, y): (Input, u64),
        on_gpu: impl FnOnce(Option<&Slots>, &dyn Fn() -> Result<()>) -> Result<()>,
    ) -> Result<Later> {
        if self.copies(t) {
            self.fetch(gpu, layer)?;
            on_gpu(None, &|| self.fetch_first(gpu, layer))?;
            self.fetch_next(gpu, layer)?;
        } else if layer == self.resident {
            on_gpu(None, &|| Ok(()))?;
        } else {
            let rest = self.compute(gpu, (layer, t), x, y)?;
            if let Some(slots) = &self.slots[layer] {
                on_gpu(Some(slots), &|| Ok(()))?;
            }
            return Ok(Later(Some(rest)));
        }
        Ok(Later::THERE)
    }

    /// Start the CPU's part.
    fn compute(&self, gpu: &Gpu, key: (usize, usize), x: Input, y: u64) -> Result<Rest> {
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
                let (picks, ids, shares) = (t * sizes.used, dev + at.ids as u64, dev + shares as u64);
                match self.held(layer) {
                    Some(held) => held.split(gpu, (route.ids, route.weights), picks, (ids, shares))?,
                    None => copies.extend([(ids, route.ids, picks * 4), (shares, route.weights, picks * 4)]),
                }
                (at.values, at.scales, at.out)
            }
        };
        copies.extend([(at(values), x.q8.values, t * d), (at(scales), x.q8.scales, t * d / 32 * 4)]);
        gpu.copies(&copies)?;
        let mut calls = self.calls.borrow_mut();
        let call = calls.entry(key).or_insert_with(|| {
            let uses = self.recent.as_ref().filter(|r| r.of(layer).is_some()).map(|r| r.uses.clone());
            let (l, layer, block, pool) = (layer, self.layer(layer).clone(), self.block.clone(), self.pool.clone());
            // SAFETY: the block is as large as `at` says, and the copies around this wait for it
            HostFn::new(move || unsafe {
                match (&layer.block, &layer.at) {
                    (Block::Dense(dense), At::Dense(at)) => dense.run(&pool, block.ptr, at, t),
                    (Block::Experts(sizes, experts), At::Experts(at)) => {
                        if let Some(uses) = &uses {
                            let ids = block.ptr.add(at.ids).cast::<i32>().cast_const();
                            uses.note(l, std::slice::from_raw_parts(ids, t * sizes.used));
                        }
                        sizes.run(experts, block.ptr, at, t);
                    }
                    _ => unreachable!("the exchange is the block's"),
                }
            })
        });
        gpu.start_host(call)?;
        Ok(Rest { y, from: at(out), values: t * d, add: self.held(layer).is_some() })
    }

    /// An error if the CPU's part of a pass failed since the last check.
    pub(crate) fn check(&self) -> Result<()> {
        let failed = self.calls.borrow().values().filter(|call| call.panicked()).count();
        ensure!(failed == 0, "the CPU failed to compute a layer");
        Ok(())
    }
}
