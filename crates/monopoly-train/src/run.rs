//! The training: AdamW with a warmup and a cosine decay, and examples held out to see what it brings.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use monopoly_core::{Value, Writer};
use monopoly_runtime::{Adapter, Sequence, Trainer};

use crate::examples::Example;
use crate::preview::thousands;

/// One of this many examples is held out, but no more than `MOST_HELD`, and none of fewer than `ENOUGH`.
const HELD: usize = 20;
const MOST_HELD: usize = 100;
const ENOUGH: usize = 200;
/// Seconds between two lines about the progress.
const REPORT: f64 = 15.0;
const F32: u32 = 0;

/// How to train.
#[derive(Clone, Debug)]
pub struct Training {
    pub adapter: Adapter,
    /// How often to go through the examples; parts of a time are possible.
    pub epochs: f32,
    /// How many steps to do, whatever `epochs` says.
    pub steps: Option<usize>,
    /// How many examples a step learns from.
    pub batch: usize,
    /// The highest learning rate.
    pub rate: f32,
    pub seed: u64,
    /// The file to write, also after every `save_every` steps.
    pub out: PathBuf,
    pub save_every: usize,
    /// What the file says about itself.
    pub name: String,
    /// `general.architecture` of the model.
    pub architecture: String,
}

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Between 0 and 1.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1 << 24) as f32
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

impl Training {
    fn steps(&self, examples: usize) -> usize {
        let epoch = examples.div_ceil(self.batch);
        self.steps.unwrap_or((epoch as f32 * self.epochs).ceil() as usize).max(1)
    }

    /// The learning rate of a step, which count from 1.
    fn rate(&self, step: usize, steps: usize) -> f32 {
        let warmup = (steps / 20).clamp(1, 100);
        if step <= warmup {
            return self.rate * step as f32 / warmup as f32;
        }
        let done = (step - warmup) as f32 / (steps - warmup) as f32;
        self.rate * (0.1 + 0.9 * 0.5 * (1.0 + (PI * done).cos()))
    }

    fn save(&self, trainer: &dyn Trainer, steps: usize) -> Result<()> {
        let values = trainer.values()?;
        let mut file = Writer::default();
        for (key, value) in [
            ("general.architecture", self.architecture.as_str()),
            ("general.type", "adapter"),
            ("general.name", &self.name),
            ("adapter.type", "lora"),
        ] {
            file.kv(key, Value::Str(value.into()));
        }
        let rank = self.adapter.rank;
        file.kv("adapter.lora.alpha", Value::F32(self.adapter.scale * rank as f32));
        file.kv("training.steps", Value::U32(steps as u32));
        let mut rest = &values[..];
        for pair in trainer.pairs() {
            for (name, dims) in [("lora_a", [pair.inputs, rank]), ("lora_b", [rank, pair.outputs])] {
                let (matrix, after) = rest.split_at(dims[0] * dims[1]);
                let bytes = matrix.iter().flat_map(|x| x.to_le_bytes()).collect();
                file.tensor(format!("{}.{name}", pair.name), &dims, F32, bytes);
                rest = after;
            }
        }
        // an interrupted write leaves the older file as it was
        let part = PathBuf::from(format!("{}.part", self.out.display()));
        file.write(&part)?;
        std::fs::rename(&part, &self.out).with_context(|| self.out.display().to_string())
    }
}

/// The values to start from: A small and random, B zero, so that the adapter changes nothing yet.
fn start(trainer: &dyn Trainer, rank: usize, random: &mut Random) -> Vec<f32> {
    let mut values = Vec::new();
    for pair in trainer.pairs() {
        let bound = 1.0 / (pair.inputs as f32).sqrt();
        values.extend((0..rank * pair.inputs).map(|_| (2.0 * random.unit() - 1.0) * bound));
        values.resize(values.len() + rank * pair.outputs, 0.0);
    }
    values
}

/// The sequences of some examples that are learned from together.
fn batch<'a>(examples: &[&'a Example]) -> Vec<Sequence<'a>> {
    let total = examples.iter().map(|example| example.targets()).sum::<usize>().max(1);
    let sequence = |example: &&'a Example| Sequence { tokens: &example.tokens, learned: &example.learned, total };
    examples.iter().map(sequence).collect()
}

/// Train on the examples. `trainer` makes the family's trainer for sequences of up to so many tokens.
pub fn train<'a>(
    mut examples: Vec<Example>,
    training: &Training,
    trainer: impl FnOnce(usize) -> Result<Box<dyn Trainer + 'a>>,
) -> Result<()> {
    let longest = examples.iter().map(|example| example.tokens.len()).max().context("there is nothing to learn")?;
    let mut random = Random::new(training.seed);
    random.shuffle(&mut examples);
    let held = if examples.len() < ENOUGH { 0 } else { (examples.len() / HELD).min(MOST_HELD) };
    let held: Vec<_> = examples.drain(..held).collect();
    let steps = training.steps(examples.len());
    if let Some(folder) = training.out.parent() {
        ensure!(folder == Path::new("") || folder.is_dir(), "there is no folder {}", folder.display());
    }

    let mut trainer = trainer(longest)?;
    trainer.set(&start(&*trainer, training.adapter.rank, &mut random))?;
    println!("training  {steps} steps on {} examples, {} held out", thousands(examples.len()), held.len());
    let (used, free) = trainer.memory()?;
    let gib = |bytes: usize| bytes as f64 / (1 << 30) as f64;
    println!("VRAM      {:.1} GiB beside the model, {:.1} GiB still free", gib(used), gib(free));

    let held = batch(&held.iter().collect::<Vec<_>>());
    let test = |trainer: &mut dyn Trainer| held.iter().map(|s| trainer.loss(s)).sum::<Result<f32>>();
    let before = test(&mut *trainer)?;
    if !held.is_empty() {
        println!("held out  loss {before:.4} before the training");
    }

    let begun = Instant::now();
    let (mut order, mut next) = ((0..examples.len()).collect::<Vec<_>>(), examples.len());
    let (mut tokens, mut average, mut reported) = (0, None, 0.0);
    for step in 1..=steps {
        let mut chosen = Vec::new();
        while chosen.len() < training.batch.min(examples.len()) {
            if next == order.len() {
                random.shuffle(&mut order);
                next = 0;
            }
            chosen.push(&examples[order[next]]);
            next += 1;
        }
        let mut loss = 0.0;
        for sequence in batch(&chosen) {
            loss += trainer.learn(&sequence)?;
            tokens += sequence.tokens.len();
        }
        let rate = training.rate(step, steps);
        let gradient = trainer.update(step, rate)?;
        let smooth = average.map_or(loss, |average| 0.9 * average + 0.1 * loss);
        average = Some(smooth);

        let seconds = begun.elapsed().as_secs_f64();
        if step <= 3 || step == steps || seconds - reported >= REPORT {
            reported = seconds;
            println!(
                "step {step:>5}/{steps}  loss {loss:.4} (average {smooth:.4})  rate {rate:.2e}  \
                 gradient {gradient:.3}  {:.0} tok/s  {} left",
                tokens as f64 / seconds,
                time(seconds / step as f64 * (steps - step) as f64)
            );
        }
        if step == steps || training.save_every > 0 && step % training.save_every == 0 {
            training.save(&*trainer, step)?;
        }
    }
    println!("trained   {steps} steps in {}", time(begun.elapsed().as_secs_f64()));
    if !held.is_empty() {
        println!("held out  loss {:.4}, {before:.4} before", test(&mut *trainer)?);
    }
    println!("saved     {}", training.out.display());
    Ok(())
}

fn time(seconds: f64) -> String {
    match seconds {
        ..90.0 => format!("{seconds:.0} s"),
        ..5400.0 => format!("{:.0} min", seconds / 60.0),
        _ => format!("{:.1} h", seconds / 3600.0),
    }
}
