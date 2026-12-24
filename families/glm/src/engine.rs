//! A loaded model: its buffers and its experts, and the passes over tokens. What the streams do with them is in
//! `stream`.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::sampling::{Sampling, sample_allowed};
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_cuda::ops::Rows;
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{DevBuf, Gpu, Limits};
use beetle_runtime::{Footprint, Free, Place, Plan, Wishes};
use beetle_store::{Profile, Store};

use crate::chat::Chat;
use crate::config::Config;
use crate::ops::{self, SHORT};
use crate::pass::{Part, Pass, Routing};
use crate::state::{LatentFormat, Scratch, Shape, State};
use crate::stream::Stream;
use crate::weights::{EXPERTS, Weights, vram_bytes};

const F32: usize = size_of::<f32>();
const MIB: usize = 1 << 20;
/// VRAM to leave free: Windows moves memory out to RAM before the last of it is used.
const VRAM_RESERVE: usize = 768 * MIB;

pub struct Options {
    /// Positions of each stream's context; if not given 32768, or all the model knows if that is less.
    pub context: Option<usize>,
    pub latents: LatentFormat,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens to draft per pass, 0 or 1.
    pub drafts: usize,
    /// Tokens of a prompt that go through the layers together, and through most operations at once.
    pub sweep: usize,
    pub chunk: usize,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
    /// RAM for experts, in bytes; most of what is free if not given.
    pub ram: Option<usize>,
    /// Prompts to keep the state after, in RAM, over all streams.
    pub copies: usize,
    pub routing: Routing,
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
            latents: LatentFormat::default(),
            streams: 1,
            drafts: 0,
            sweep: 8192,
            chunk: 512,
            vram: None,
            ram: None,
            copies: 4,
            routing: Routing::default(),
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
    pub(crate) weights: Weights,
    pub(crate) gpu: Gpu,
    pub(crate) cfg: Config,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    routing: Routing,
    sweep: usize,
    pub(crate) copies: usize,
    /// Where to keep which experts were used.
    learned: Option<PathBuf>,
    pub(crate) streams: Vec<Stream>,
}

/// What is left of the free VRAM.
fn room(free: usize) -> usize {
    free.saturating_sub(VRAM_RESERVE)
}

/// How a model is loaded with so much free memory.
pub(crate) fn plan(model: &Header, cfg: &Config, options: &Options, free: Free) -> Result<Plan> {
    let &Options { latents, streams, drafts, sweep, chunk, .. } = options;
    ensure!(chunk > 0 && sweep > 0, "chunks of {chunk} tokens in sweeps of {sweep}");
    let longest = cfg.context_length;
    let context_ok = options.context.is_none_or(|n| (1..=longest).contains(&n));
    ensure!(context_ok, "the model's context has {longest} tokens");
    let layers = beetle_store::layers(model, &EXPERTS)?;
    let layers = layers.iter().filter(|l| l.index < cfg.n_layer + drafts);
    let rest = |context: usize, chunk, head| {
        let positions = context.next_multiple_of(cfg.idx_pool);
        vram_bytes(&model.tensors, cfg, head)
            + State::bytes(cfg, Shape { latents, positions, streams, head })
            + Scratch::bytes(cfg, positions, sweep.min(context), chunk, options.routing.ordered)
            + SHORT * cfg.n_vocab * F32
    };
    let footprint = Footprint {
        experts: layers.map(|l| l.shape.slot() * l.experts).collect(),
        rest: Box::new(rest),
        ram: options.copies * State::copy_bytes(cfg, drafts > 0),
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
        chunk: Some(chunk.min(sweep).min(options.context.unwrap_or(chunk))),
        head: Some(drafts > 0),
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
        let &Options { latents, streams, drafts, sweep, copies, routing, readers, .. } = options;
        ensure!((1..=SHORT).contains(&streams), "{streams} streams (1 to {SHORT} are supported)");
        ensure!(drafts <= 1, "{drafts} drafts per pass (1 is supported)");
        ensure!(drafts == 0 || cfg.n_layer_mtp > 0, "this model has no layer for drafting");
        let head = drafts > 0;

        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let layers = beetle_store::layers(&model, &EXPERTS)?;
        let layers: Vec<_> = layers.into_iter().filter(|l| l.index < cfg.n_layer + drafts).collect();
        let packed = beetle_store::find(&model, &layers)?;
        let profile = options.profile.as_deref().map(Profile::load).transpose()?.unwrap_or_default();

        let gpu = crate::gpu(Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() })?;
        let free = Free { vram: gpu.free_vram()?, ram: beetle_core::free_ram() };
        let Plan { context, chunk, cache: [_, ram], .. } = plan(&model, &cfg, options, free)?;
        let (sweep, positions) = (sweep.min(context), context.next_multiple_of(cfg.idx_pool));
        let shape = Shape { latents, positions, streams, head };

        let mut loaded = |done| progress("weights", done, cfg.n_layer + drafts);
        let weights = Weights::load(&gpu, &model, &cfg, head, &mut loaded)?;
        let state = State::new(&gpu, &cfg, shape)?;
        let b = Scratch::new(&gpu, &cfg, positions, sweep, chunk, routing.ordered)?;
        let sampler = Sampler::new(&gpu)?;
        let (logits, chosen) = (gpu.alloc(SHORT * cfg.n_vocab * F32)?, gpu.alloc(SHORT * F32)?);
        gpu.sync()?;
        let config = beetle_store::Config { vram: room(gpu.free_vram()?).min(gpu.vram().remaining()), ram, readers, profile };
        let mut store = Store::new(&gpu, &model, layers, packed, config)?;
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
            routing,
            sweep,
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

    /// Tokens drafted per pass.
    pub fn drafts(&self) -> usize {
        self.weights.head.is_some() as usize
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
        for sweep in tokens.chunks(self.sweep) {
            self.read(stream, sweep)?;
            done += sweep.len();
            if done < tokens.len() && !reading(done) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Read a sweep.
    fn read(&mut self, stream: usize, tokens: &[u32]) -> Result<()> {
        let (d, n) = (self.cfg.n_embd, tokens.len());
        if self.weights.head.is_some() && self.streams[stream].waiting > 0 {
            self.read_waiting(&[(stream, tokens[0])])?;
        }
        let at = self.streams[stream].tokens.len();
        let parts = chunks(stream, at, n, self.b.chunk);
        let (pass, store) = self.pass(&parts);
        pass.trunk(store, tokens)?;
        // the state after the last token waits for the token that follows it, which is not known yet
        let last = pass.b.output.at((n - 1) * d * F32);
        pass.gpu.copy(pass.state.waiting.of(stream), last, d * F32)?;
        if let Some(head) = pass.weights.head.as_ref().filter(|_| n > 1) {
            let parts = chunks(stream, at, n - 1, pass.b.chunk);
            Pass { parts: &parts, ..pass }.draft(store, head, &tokens[1..])?;
        }
        let state = &mut self.streams[stream];
        state.tokens.extend_from_slice(tokens);
        state.waiting = 1;
        Ok(())
    }

    /// Let the layer that drafts read what waits for it, given the token that follows in each of the streams. The
    /// states it leaves are in rows, in this order; returns the row after each stream's last.
    pub(crate) fn read_waiting(&mut self, streams: &[(usize, u32)]) -> Result<Vec<usize>> {
        let d = self.cfg.n_embd;
        let (mut parts, mut next, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for &(stream, token) in streams {
            let Stream { tokens, waiting: n, .. } = &self.streams[stream];
            let (n, at, row) = (*n, tokens.len() - n, next.len());
            parts.push(Part { stream, at, row, n, save: false });
            next.extend_from_slice(&tokens[at + 1..]);
            next.push(token);
            ends.push(next.len());
            self.gpu.copy(self.b.output.at(row * d * F32), self.state.waiting.of(stream), n * d * F32)?;
        }
        let (pass, store) = self.pass(&parts);
        pass.draft(store, pass.weights.head.as_ref().context("no layer for drafting")?, &next)?;
        for &(stream, _) in streams {
            self.streams[stream].waiting = 0;
        }
        Ok(ends)
    }

    /// The best tokens after rows that the layer that drafts has left, up to `SHORT`.
    pub(crate) fn best_drafts(&self, rows: &[usize]) -> Result<Vec<u32>> {
        let (b, d) = (&self.b, self.cfg.n_embd);
        let head = self.weights.head.as_ref().context("no layer for drafting")?;
        let normed = |i: usize| b.output.at(i * d * F32);
        for (i, row) in rows.iter().enumerate() {
            ops::rmsnorm(&self.gpu, b.streams.at(row * d * F32), head.norm, normed(i), 1, d, self.cfg.rms_eps)?;
        }
        self.logits_after(normed(0), rows.len())?;
        for i in 0..rows.len() {
            self.best(i)?;
        }
        self.gpu.read(self.chosen.ptr, rows.len())
    }

    /// Read a few tokens, one or two of each stream in the parts. The normed states after them are added to those that
    /// wait, and the logits are ready to choose from.
    pub(crate) fn read_few(&mut self, parts: &[Part], tokens: &[u32]) -> Result<()> {
        let row = self.cfg.n_embd * F32;
        let (pass, store) = self.pass(parts);
        pass.trunk(store, tokens)?;
        self.logits_after(self.b.output.ptr, tokens.len())?;
        for part in parts {
            // without the layer that drafts only the last state is needed
            let waiting = if self.weights.head.is_some() { self.streams[part.stream].waiting } else { 0 };
            ensure!(waiting + part.n <= SHORT, "too many states wait for the layer that drafts");
            let to = self.state.waiting.of(part.stream) + (waiting * row) as u64;
            self.gpu.copy(to, self.b.output.at(part.row * row), part.n * row)?;
        }
        Ok(())
    }

    /// Compute the logits after a stream's last token as the first row.
    pub(crate) fn logits_of(&self, stream: usize) -> Result<()> {
        let waiting = self.streams[stream].waiting;
        ensure!(waiting > 0, "stream {stream} has read nothing");
        self.logits_after(self.state.waiting.of(stream) + ((waiting - 1) * self.cfg.n_embd * F32) as u64, 1)
    }

    /// The logits after a stream's last token.
    pub fn logits(&self, stream: usize) -> Result<Vec<f32>> {
        self.logits_of(stream)?;
        self.gpu.read(self.logits.ptr, self.cfg.n_vocab)
    }

    /// Read tokens as the next ones of a stream and return the logits after each. With `steps` they are read one by
    /// one.
    pub fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>> {
        ensure!(self.weights.head.is_none(), "the logits after every token are there only without drafts");
        self.check(0, tokens)?;
        let row = self.cfg.n_embd * F32;
        let mut all = Vec::with_capacity(tokens.len() * self.cfg.n_vocab);
        for sweep in tokens.chunks(if steps { 1 } else { self.sweep }) {
            self.read(0, sweep)?;
            for at in (0..sweep.len()).step_by(SHORT) {
                let rows = SHORT.min(sweep.len() - at);
                self.logits_after(self.b.output.at(at * row), rows)?;
                all.extend(self.gpu.read::<f32>(self.logits.ptr, rows * self.cfg.n_vocab)?);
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

    fn logits_after(&self, states: u64, rows: usize) -> Result<()> {
        let w = &self.weights.output;
        let (states, logits) = (Rows { ptr: states, stride: w.k }, Rows { ptr: self.logits.ptr, stride: w.n });
        ops::product(&self.gpu, w, states, logits, rows, false)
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

    fn pass<'a>(&'a mut self, parts: &'a [Part]) -> (Pass<'a>, &'a mut Store) {
        let Self { gpu, cfg, model, weights, state, b, routing, store, .. } = self;
        (Pass { gpu, cfg, model, weights, state, b, routing: *routing, parts }, store)
    }
}

/// `n` tokens of a stream from position `at` as parts of at most `chunk`.
fn chunks(stream: usize, at: usize, n: usize, chunk: usize) -> Vec<Part> {
    let part = |row| Part { stream, at: at + row, row, n: chunk.min(n - row), save: false };
    (0..n).step_by(chunk).map(part).collect()
}
