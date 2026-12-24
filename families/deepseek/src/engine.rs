//! A loaded model: its buffers and its experts, and the passes over tokens. What the streams do with them is in
//! `stream`.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, ensure};
use beetle_core::sampling::{Sampling, sample_allowed};
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{DevBuf, Gpu, Limits};
use beetle_runtime::{Footprint, Free, Place, Plan, Wishes};
use beetle_store::{Profile, Store};

use crate::chat::Chat;
use crate::config::Config;
use crate::ops::HYPER;
use crate::pass::{Part, Pass, SHORT};
use crate::state::{Scratch, Shape, State};
use crate::stream::Stream;
use crate::weights::{EXPERTS, Ranks, Weights, vram_bytes};

const F32: usize = size_of::<f32>();
const MIB: usize = 1 << 20;
/// VRAM to leave free: Windows moves memory out to RAM before the last of it is used.
const VRAM_RESERVE: usize = 768 * MIB;
/// Shared memory of the blocks that compute attention, for something else than its rows.
const SHARED_RESERVE: usize = 2 << 10;
/// What a block can have on the GPUs since Ampere, to plan with before one is opened.
pub(crate) const SHARED: usize = 100 << 10;

pub struct Options {
    /// Positions of each stream's context; if not given 32768, or all the model knows if that is less.
    pub context: Option<usize>,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens of a prompt that go through the layers together.
    pub chunk: usize,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
    /// RAM for experts, in bytes; most of what is free if not given.
    pub ram: Option<usize>,
    /// Prompts to keep the state after, in RAM, over all streams.
    pub copies: usize,
    /// Take an expert that is in memory rather than one that is not if its score is at most this much lower. Changes
    /// what the model writes.
    pub margin: f32,
    /// Threads that read experts from the disk.
    pub readers: usize,
    /// What earlier runs used, to have the right experts in memory from the start.
    pub profile: Option<PathBuf>,
    /// Keep there what this run uses, when asked to `remember`.
    pub learn: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: None,
            streams: 1,
            chunk: 2048,
            vram: None,
            ram: None,
            copies: 4,
            margin: 0.0,
            readers: 8,
            profile: None,
            learn: false,
        }
    }
}

/// One choice of a token: the row of its logits, the rules, and the tokens so far.
pub(crate) struct Choice<'a> {
    pub row: usize,
    pub sampling: &'a Sampling,
    pub allowed: Option<&'a [u32]>,
    pub history: &'a [u32],
}

pub struct Engine {
    pub(crate) store: Store,
    b: Scratch,
    sampler: Sampler,
    /// The logits after up to `SHORT` tokens, and the tokens chosen from them.
    logits: DevBuf,
    chosen: DevBuf,
    pub(crate) state: State,
    weights: Weights,
    pub(crate) gpu: Gpu,
    pub(crate) cfg: Config,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    margin: f32,
    pub(crate) copies: usize,
    /// Where to keep which experts were used.
    learned: Option<PathBuf>,
    pub(crate) streams: Vec<Stream>,
}

/// What is left of the free VRAM.
fn room(free: usize) -> usize {
    free.saturating_sub(VRAM_RESERVE)
}

/// How a model is loaded with so much free memory, on a GPU whose blocks can have `shared` bytes of shared memory.
pub(crate) fn plan(model: &Header, cfg: &Config, options: &Options, free: Free, shared: usize) -> Result<Plan> {
    let &Options { streams, chunk, .. } = options;
    ensure!(chunk > 0, "chunks of {chunk} tokens");
    let longest = cfg.longest(shared.saturating_sub(SHARED_RESERVE) / F32);
    let context_ok = options.context.is_none_or(|n| (1..=longest).contains(&n));
    ensure!(context_ok, "the context of this model can have {longest} tokens on this GPU");
    let ranks = Ranks::of(&model.tensors, cfg)?;
    let rest = |context: usize, chunk: usize, _| {
        let positions = context.next_multiple_of(cfg.step());
        vram_bytes(&model.tensors)
            + State::bytes(cfg, Shape { positions, streams })
            + Scratch::bytes(cfg, ranks, positions, chunk.max(SHORT))
            + SHORT * cfg.n_vocab * F32
    };
    let footprint = Footprint {
        experts: beetle_store::layers(model, &EXPERTS)?.iter().map(|l| l.shape.slot() * l.experts).collect(),
        rest: Box::new(rest),
        ram: options.copies * State::copy_bytes(cfg),
        chunks: vec![chunk],
        long_chunks: &[],
        longest,
        places: &[Place::Disk],
        order: None,
        keep_head: false,
        recent: false,
        buffer: Box::new(|_, _| 0),
    };
    let wishes = Wishes {
        context: options.context,
        chunk: Some(chunk.min(options.context.unwrap_or(chunk))),
        head: Some(false),
        cpu_layers: None,
        ram: options.ram,
        recent: None,
    };
    let vram = room(free.vram).min(options.vram.unwrap_or(usize::MAX));
    footprint.plan(&wishes, Free { vram, ..free })
}

impl Engine {
    /// `progress` is called with what is being loaded, how much of it is done and how much there is.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(&str, usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        let &Options { streams, copies, margin, readers, .. } = options;
        ensure!((1..=SHORT).contains(&streams), "{streams} streams (1 to {SHORT} are supported)");

        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let layers = beetle_store::layers(&model, &EXPERTS)?;
        let packed = beetle_store::find(&model, &layers)?;
        let profile = options.profile.as_deref().map(Profile::load).transpose()?.unwrap_or_default();

        let gpu = crate::gpu(Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() })?;
        let free = Free { vram: gpu.free_vram()?, ram: beetle_core::free_ram() };
        let Plan { context, chunk, cache: [_, ram], .. } = plan(&model, &cfg, options, free, gpu.info.shared)?;
        let positions = context.next_multiple_of(cfg.step());

        let weights = Weights::load(&gpu, &model, &cfg, &mut |done| progress("weights", done, cfg.n_layer))?;
        let state = State::new(&gpu, &cfg, Shape { positions, streams })?;
        let b = Scratch::new(&gpu, &cfg, weights.ranks, positions, chunk.max(SHORT))?;
        let sampler = Sampler::new(&gpu)?;
        let (logits, chosen) = (gpu.alloc(SHORT * cfg.n_vocab * F32)?, gpu.alloc(SHORT * F32)?);
        gpu.sync()?;
        let vram = room(gpu.free_vram()?).min(gpu.vram().remaining());
        let mut store = Store::new(&gpu, &model, layers, packed, beetle_store::Config { vram, ram, readers, profile })?;
        store.expect()?;
        Ok(Self {
            store,
            b,
            sampler,
            logits,
            chosen,
            state,
            weights,
            gpu,
            cfg,
            model,
            tokenizer,
            margin,
            copies,
            learned: options.profile.clone().filter(|_| options.learn),
            streams: (0..streams).map(|_| Stream::default()).collect(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn model(&self) -> &Gguf {
        &self.model
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// Where the experts are, and which ones were used.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Go on with loading the experts that earlier runs used most. Returns whether some are left.
    pub fn warm(&mut self) -> Result<bool> {
        self.store.fill(true)?;
        Ok(self.store.missing() > 0)
    }

    pub fn chat(&self) -> Result<Chat> {
        Chat::new(self.tokenizer.clone())
    }

    /// Process `tokens` as the next ones of a stream. `reading` is called with the number of tokens done; when it
    /// returns false, the rest is left out, and so is this function's result.
    pub fn prefill(
        &mut self,
        stream: usize,
        tokens: &[u32],
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<bool> {
        self.check(stream, tokens)?;
        let mut done = 0;
        for chunk in tokens.chunks(self.b.most) {
            let at = self.streams[stream].tokens.len();
            self.read(&[Part { stream, at, row: 0, n: chunk.len() }], chunk)?;
            self.streams[stream].tokens.extend_from_slice(chunk);
            done += chunk.len();
            if done < tokens.len() && !reading(done) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Read tokens, those of all parts.
    pub(crate) fn read(&mut self, parts: &[Part], tokens: &[u32]) -> Result<()> {
        let bytes = HYPER * self.cfg.n_embd * F32;
        let (gpu, last) = (&self.gpu, &self.state.last);
        let pass = Pass {
            gpu,
            cfg: &self.cfg,
            model: &self.model,
            weights: &self.weights,
            state: &self.state,
            b: &self.b,
            parts,
            margin: self.margin,
        };
        pass.run(&mut self.store, tokens)?;
        parts.iter().try_for_each(|p| gpu.copy(last.of(p.stream), pass.after(p.row + p.n - 1), bytes))
    }

    /// Compute the logits after the last token of some streams, a row each in this order.
    pub(crate) fn logits_of(&self, streams: &[usize]) -> Result<()> {
        for s in streams {
            ensure!(!self.streams[*s].tokens.is_empty(), "stream {s} has read nothing");
        }
        let after: Vec<u64> = streams.iter().map(|&s| self.state.last.of(s)).collect();
        self.logits_after(&after)
    }

    fn logits_after(&self, after: &[u64]) -> Result<()> {
        ensure!(after.len() <= SHORT, "the logits after {} tokens", after.len());
        let Self { gpu, cfg, model, weights, state, b, margin, .. } = self;
        Pass { gpu, cfg, model, weights, state, b, parts: &[], margin: *margin }.logits(after, self.logits.ptr)
    }

    /// The logits after a stream's last token.
    pub fn logits(&self, stream: usize) -> Result<Vec<f32>> {
        self.logits_of(&[stream])?;
        self.gpu.read(self.logits.ptr, self.cfg.n_vocab)
    }

    /// Read tokens as the next ones of a stream and return the logits after each. With `steps` they are read one by
    /// one.
    pub fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>> {
        self.check(0, tokens)?;
        let row = HYPER * self.cfg.n_embd * F32;
        let mut all = Vec::with_capacity(tokens.len() * self.cfg.n_vocab);
        for chunk in tokens.chunks(if steps { 1 } else { self.b.most }) {
            self.prefill(0, chunk, &mut |_| true)?;
            let rows: Vec<u64> = (0..chunk.len()).map(|r| self.b.streams[0].at(r * row)).collect();
            for few in rows.chunks(SHORT) {
                self.logits_after(few)?;
                all.extend(self.gpu.read::<f32>(self.logits.ptr, few.len() * self.cfg.n_vocab)?);
            }
        }
        Ok(all)
    }

    /// Keep which experts were used, so that the next run starts with the right ones in memory.
    pub fn remember(&self) -> Result<()> {
        match &self.learned {
            Some(path) => self.store.profile().save(path),
            None => Ok(()),
        }
    }

    fn logits_row(&self, row: usize) -> u64 {
        self.logits.at(row * self.cfg.n_vocab * F32)
    }

    fn best(&self, row: usize) -> Result<()> {
        self.sampler.greedy(&self.gpu, self.logits_row(row), self.cfg.n_vocab, self.chosen.at(row * F32), None)
    }

    /// Choose tokens from the logits, which change.
    pub(crate) fn choose(&self, choices: &[Choice]) -> Result<Vec<u32>> {
        let n = self.cfg.n_vocab;
        for c in choices.iter().filter(|c| c.allowed.is_none()) {
            if c.sampling.is_greedy() {
                self.best(c.row)?;
            } else {
                let (logits, out) = (self.logits_row(c.row), self.chosen.at(c.row * F32));
                self.sampler.draw(&self.gpu, logits, n, c.sampling, c.history, out, 0)?;
            }
        }
        let chosen: Vec<u32> = self.gpu.read(self.chosen.ptr, SHORT)?;
        let choose = |c: &Choice| match c.allowed {
            Some(allowed) => {
                let mut logits = self.gpu.read(self.logits_row(c.row), n)?;
                Ok(sample_allowed(&mut logits, c.sampling, c.history, allowed))
            }
            None => Ok(chosen[c.row]),
        };
        choices.iter().map(choose).collect()
    }

    pub(crate) fn check(&self, stream: usize, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(stream < self.streams.len(), "there is no stream {stream}");
        let (used, context) = (self.streams[stream].tokens.len(), self.state.shape.positions);
        ensure!(used + tokens.len() <= context, "{} more tokens after {used} do not fit in {context}", tokens.len());
        let known = tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab);
        ensure!(known, "a token is outside the vocabulary of {}", self.cfg.n_vocab);
        Ok(())
    }
}
