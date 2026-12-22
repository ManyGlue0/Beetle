//! Training an adapter: the way forward and back through the model, whose weights stay as they are in the file.
//!
//! A sequence goes through the model once, and the input of every visit of a layer is kept. The way back runs each
//! visit again from its input, which gives the values in between, and then takes the gradients through it.

mod backward;
mod forward;
mod ops;
mod order;
mod room;

use anyhow::{Result, bail, ensure};
use monopoly_core::{Gguf, Header};
use monopoly_cuda::{DevBuf, Gpu, Limits, args};
use monopoly_runtime::{Adapter, Pair, Place, Sequence};

use self::order::Order;
use self::room::{F32, Room, STEP};
use crate::config::{KV, QUERIES, WIDTH};
use crate::lora::{RANK, TARGETS};
use crate::weights::{EMBEDDINGS, Weights};
use crate::Config;

/// VRAM that has to stay free. On Windows the driver moves memory to RAM when little is left, and training gets
/// several times slower.
const MARGIN: usize = 640 << 20;

/// Values a target's matrices go from and to, in the order of `TARGETS`.
const SHAPES: [(usize, usize); 4] = [(WIDTH, QUERIES), (WIDTH, KV), (WIDTH, KV), (QUERIES, WIDTH)];

/// The adapter's values, all pairs one after the other.
struct Learned {
    rank: usize,
    scale: f32,
    pairs: Vec<Pair>,
    /// Values, their gradient, and what AdamW remembers.
    p: DevBuf,
    g: DevBuf,
    m: DevBuf,
    v: DevBuf,
    n: usize,
}

/// Where the matrices of a pair and their gradients are.
#[derive(Clone, Copy)]
struct Matrices {
    a: u64,
    b: u64,
    ga: u64,
    gb: u64,
    inputs: usize,
    outputs: usize,
}

/// Values of a layer's pairs, for each rank.
fn values_per_rank() -> usize {
    SHAPES.iter().map(|(inputs, outputs)| inputs + outputs).sum()
}

impl Learned {
    fn bytes(cfg: &Config, rank: usize) -> usize {
        4 * cfg.n_layer * rank * values_per_rank() * F32
    }

    fn new(gpu: &Gpu, cfg: &Config, Adapter { rank, scale }: Adapter) -> Result<Self> {
        let n = cfg.n_layer * rank * values_per_rank();
        let pair = |layer| {
            let name = move |target| format!("blk.{layer}.{target}");
            let named = move |(target, (inputs, outputs))| Pair { name: name(target), inputs, outputs };
            TARGETS.into_iter().zip(SHAPES).map(named)
        };
        let pairs = (0..cfg.n_layer).flat_map(pair).collect();
        let part = || gpu.alloc(n * F32);
        Ok(Self { rank, scale, pairs, p: part()?, g: part()?, m: part()?, v: part()?, n })
    }

    fn matrices(&self, layer: usize, target: usize) -> Matrices {
        let before: usize = SHAPES[..target].iter().map(|(inputs, outputs)| inputs + outputs).sum();
        let (inputs, outputs) = SHAPES[target];
        let a = ((layer * values_per_rank() + before) * self.rank * F32) as u64;
        let b = a + (self.rank * inputs * F32) as u64;
        Matrices { a: self.p.ptr + a, b: self.p.ptr + b, ga: self.g.ptr + a, gb: self.g.ptr + b, inputs, outputs }
    }
}

pub struct Trainer {
    cfg: Config,
    weights: Weights,
    adapter: Learned,
    order: Order,
    room: Room,
    arena: DevBuf,
    /// The most tokens of a sequence, and those of the current one.
    longest: usize,
    t: usize,
    /// Dropped last, after its memory.
    gpu: Gpu,
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Bytes of the model that go to the GPU.
fn model_bytes(model: &Header) -> usize {
    model.tensors.iter().filter(|t| t.name != EMBEDDINGS).map(|t| t.n_bytes as usize).sum()
}

impl Trainer {
    pub fn load(model: Gguf, adapter: Adapter, longest: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        let rank = adapter.rank;
        ensure!(cfg.gate_rank.is_multiple_of(64) && cfg.soft_cap > 0.0, "training does not know this model's shape");
        ensure!(rank.is_multiple_of(2) && (2..=RANK).contains(&rank), "the rank must be even and at most {RANK}");
        let gpu = crate::gpu(Limits::default())?;
        ensure!(gpu.info.compute_capability.0 >= 8, "training needs an RTX 30 series GPU or newer");
        let order = Order::new(&cfg);
        let longest = longest.next_multiple_of(STEP);

        // before the model is loaded, which takes a while
        let fixed = model_bytes(&model) + Learned::bytes(&cfg, rank) + MARGIN;
        let need = |t| fixed + Room::new(&cfg, t, rank, order.n_places, 0).1;
        let free = gpu.free_vram()?.min(gpu.vram().remaining());
        if need(longest) > free {
            let fits = (4..longest / STEP).rev().map(|n| n * STEP).find(|&t| need(t) <= free);
            let shorter = fits.map(|t| format!("use --max-len {t} or less, or ")).unwrap_or_default();
            bail!(
                "training on sequences of up to {longest} tokens needs {:.1} GiB of GPU memory, and {:.1} GiB is \
                 free: {shorter}close other programs that use the GPU",
                gib(need(longest)),
                gib(free),
            );
        }
        let places = vec![Place::Gpu; cfg.n_layer];
        let weights = Weights::load(&gpu, &model, &cfg, &places, &mut |done| progress(done, cfg.n_layer))?;
        ensure!(weights.embeddings.ptr() != 0, "there is not enough RAM that the GPU can read, for the embeddings");
        let bytes = Room::new(&cfg, longest, rank, order.n_places, 0).1;
        let arena = gpu.alloc(bytes)?;
        let (room, _) = Room::new(&cfg, longest, rank, order.n_places, arena.ptr);
        let adapter = Learned::new(&gpu, &cfg, adapter)?;
        gpu.sync()?;
        Ok(Self { cfg, weights, adapter, order, room, arena, longest, t: 0, gpu })
    }

    /// Bytes of a row for each token.
    fn row_bytes(&self) -> u64 {
        (self.longest * WIDTH * F32) as u64
    }

    /// The rows with number `n` that are kept for the way back.
    fn row(&self, n: usize) -> u64 {
        self.nth(self.room.rows, n)
    }

    fn gradient(&self, n: usize) -> u64 {
        self.nth(self.room.gradients, self.order.places[n])
    }

    /// Rows number `n` of those that start at `base`.
    fn nth(&self, base: u64, n: usize) -> u64 {
        base + n as u64 * self.row_bytes()
    }

    /// The same for BF16.
    fn nth_b(&self, base: u64, n: usize) -> u64 {
        base + n as u64 * self.row_bytes() / 2
    }

    /// Tokens that a layer sees, 0 for all.
    fn window(&self, layer: usize) -> usize {
        if self.cfg.sliding[layer] { self.cfg.window } else { 0 }
    }

    fn set_sequence(&mut self, s: &Sequence) -> Result<()> {
        let t = s.tokens.len();
        ensure!((1..=self.longest).contains(&t), "a sequence of {t} tokens, of at most {}", self.longest);
        self.t = t;
        let next = |i: usize| s.learned.iter().any(|r| r.contains(&(i + 1))).then(|| s.tokens.get(i + 1)).flatten();
        let targets: Vec<i32> = (0..t).map(|i| next(i).map_or(-1, |&token| token as i32)).collect();
        let count = 1.0 / s.total.max(1) as f32;
        let counts: Vec<f32> = targets.iter().map(|&g| if g >= 0 { count } else { 0.0 }).collect();
        let (floor, alpha) = (self.cfg.log_scale_floor, self.cfg.log_scale_alpha);
        let scales: Vec<f32> = (1..=t).map(|p| 1.0 + alpha * (p as f32 / floor).max(1.0).ln()).collect();
        self.gpu.write(self.room.tokens, s.tokens)?;
        self.gpu.write(self.room.targets, &targets)?;
        self.gpu.write(self.room.counts, &counts)?;
        self.gpu.write(self.room.scales, &scales)
    }
}

impl monopoly_runtime::Trainer for Trainer {
    fn pairs(&self) -> &[Pair] {
        &self.adapter.pairs
    }

    fn set(&mut self, values: &[f32]) -> Result<()> {
        let l = &self.adapter;
        ensure!(values.len() == l.n, "{} values for an adapter of {}", values.len(), l.n);
        [&l.g, &l.m, &l.v].into_iter().try_for_each(|b| self.gpu.clear(b))?;
        self.gpu.write(l.p.ptr, values)
    }

    fn values(&self) -> Result<Vec<f32>> {
        self.gpu.read(self.adapter.p.ptr, self.adapter.n)
    }

    fn learn(&mut self, sequence: &Sequence) -> Result<f32> {
        self.set_sequence(sequence)?;
        self.forward()?;
        self.backward()
    }

    fn loss(&mut self, sequence: &Sequence) -> Result<f32> {
        self.set_sequence(sequence)?;
        self.forward()?;
        self.output()
    }

    fn update(&mut self, step: usize, rate: f32) -> Result<f32> {
        let (l, n) = (&self.adapter, self.adapter.n as i64);
        let (sums, parts) = (self.room.logits, 256);
        self.gpu.launch("tr_sumsq", parts, 256, args![l.g.ptr, n, sums])?;
        let norm = self.gpu.read::<f32>(sums, parts)?.iter().map(|&v| f64::from(v)).sum::<f64>().sqrt() as f32;
        ensure!(norm.is_finite(), "the gradient is not finite (norm {norm})");
        let (b1, b2, step) = (0.9f32, 0.999f32, step as i32);
        self.gpu.launch("tr_adamw", l.n.div_ceil(256), 256, args![
            l.p.ptr, l.g.ptr, l.m.ptr, l.v.ptr, n, rate, b1, b2, 1e-8f32, 0f32, 1.0 - b1.powi(step),
            1.0 - b2.powi(step), 1.0 / norm.max(1.0),
        ])?;
        self.fill(l.g.ptr, l.n, 0.0)?;
        Ok(norm)
    }

    fn memory(&self) -> Result<(usize, usize)> {
        let used = self.arena.bytes + 4 * self.adapter.n * F32;
        Ok((used, self.gpu.free_vram()?.min(self.gpu.vram().remaining())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monopoly_runtime::Trainer as _;

    /// Training twice from the same values gives the same losses and the same adapter, to the last bit.
    #[test]
    #[ignore = "needs a model and a GPU"]
    fn training_repeats() {
        let path = std::env::var("INKLING_MODEL").expect("INKLING_MODEL names a GGUF file");
        let model = Gguf::open(std::path::Path::new(&path)).unwrap();
        let mut trainer = Trainer::load(model, Adapter { rank: 16, scale: 2.0 }, 256, &mut |_, _| {}).unwrap();
        let n = trainer.adapter.n;
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let values: Vec<f32> = (0..n).map(|_| (random() as f32 / 8_388_608.0 - 1.0) * 0.004).collect();
        let texts: Vec<Vec<u32>> = (0..4).map(|i| (0..60 + 60 * i).map(|_| random() % 50_000).collect()).collect();
        let mut run = || {
            trainer.set(&values).unwrap();
            let mut losses = vec![];
            for step in 1..=3 {
                for tokens in &texts {
                    let learned = [tokens.len() / 2..tokens.len()];
                    losses.push(trainer.learn(&Sequence { tokens, learned: &learned, total: 300 }).unwrap());
                }
                losses.push(trainer.update(step, 2e-4).unwrap());
            }
            (losses, trainer.values().unwrap())
        };
        let (losses, learned) = run();
        println!("losses and norms {losses:?}");
        for _ in 0..3 {
            let (again, values) = run();
            assert_eq!(losses, again);
            assert!(learned == values, "the same losses, but another adapter");
        }
    }
}
