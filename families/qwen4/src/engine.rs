//! A loaded model and its one sequence.

use std::ops::Range;

use anyhow::{Context, Result, ensure};
use monopoly_core::codecs;
use monopoly_core::{Gguf, Sampling};
use monopoly_cuda::sampler::Sampler;
use monopoly_cuda::{DevBuf, Gpu, Graph, Limits};

use crate::config::Config;
use crate::kv::KvFormats;
use crate::pass::{Pass, Pending};
use crate::state::{Scratch, State};
use crate::weights::{ENGRAM_TABLE, Weights, vram_bytes};

const MIB: usize = 1 << 20;
/// Contexts are whole multiples of this.
const CONTEXT_STEP: usize = 4096;
/// Most tokens whose logits are all kept at once.
const ALL_LOGITS: usize = 64;

pub struct Options {
    /// Positions of the context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Tokens of a prompt that are processed at once.
    pub chunk: usize,
    /// Record the decode step and replay it. Without, every kernel is launched on its own.
    pub record: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { context: None, kv: KvFormats::default(), chunk: 1024, record: true }
    }
}

pub struct Engine {
    // a graph refers to the buffers below: it goes first
    step: Option<(Graph, Pending, Graph)>,
    batch: Option<Scratch>,
    single: Scratch,
    sampler: Sampler,
    logits: DevBuf,
    next: DevBuf,
    state: State,
    pub(crate) weights: Weights,
    engram: Option<EngramTable>,
    gpu: Gpu,
    cfg: Config,
    model: Gguf,
    chunk: usize,
    record: bool,
    tokens: Vec<u32>,
    /// The last pass was a step, which leaves the position after it on the GPU.
    stepped: bool,
    /// The token chosen after that step, which is already the input of the next one.
    pub(crate) staged: Option<u32>,
}

/// The engram's table stays in the model file, which the OS keeps in RAM as far as there is room.
struct EngramTable {
    tensor: monopoly_core::TensorInfo,
    scale: f32,
}

impl Engine {
    /// `progress` is called with the number of layers loaded and of all layers.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        ensure!(options.chunk >= 1, "chunks of 0 tokens");
        let gpu = Gpu::new(0, crate::KERNELS, Limits::default())?;
        let reserve = reserve(options.chunk);
        let per_position = State::bytes_per_position(&cfg, options.kv);
        let free = gpu.free_vram()?;
        let least = options.context.unwrap_or(CONTEXT_STEP);
        ensure!(least >= 1 && least <= cfg.context_length, "the model's context has {} positions", cfg.context_length);
        // On Windows an allocation past the VRAM does not fail but moves memory to RAM, and everything gets slow.
        let needed = vram_bytes(&model, &cfg) + reserve + least * per_position;
        ensure!(
            needed <= free,
            "the model does not fit in VRAM: with a context of {least} it takes {} MiB, and {} MiB are free",
            needed / MIB,
            free / MIB
        );
        let weights = Weights::load(&gpu, &model, &cfg, &mut |done| progress(done, cfg.n_layer))?;
        gpu.sync()?;
        let context = match options.context {
            Some(n) => n,
            None => {
                let room = gpu.free_vram()?.saturating_sub(reserve) / per_position;
                (room / CONTEXT_STEP * CONTEXT_STEP).clamp(CONTEXT_STEP, cfg.context_length)
            }
        };
        // the block scores need a whole number of blocks
        let positions = context.next_multiple_of(cfg.idx_block);
        let engram = match &cfg.engram {
            Some(e) => {
                let tensor = model.require(ENGRAM_TABLE)?.clone();
                ensure!(tensor.row_len() == e.head_dim, "{ENGRAM_TABLE} has rows of {} values", tensor.row_len());
                ensure!(codecs::supported(tensor.ty.id()), "{ENGRAM_TABLE}: no decoder for {}", tensor.ty);
                let scale = match model.tensor("per_layer_token_embd.scale") {
                    Some(t) => *codecs::dequant_row(t.ty.id(), model.data(t), 1).first().context("an empty scale")?,
                    None => 1.0,
                };
                model.warm(&tensor);
                Some(EngramTable { tensor, scale })
            }
            None => None,
        };
        Ok(Self {
            step: None,
            batch: None,
            single: Scratch::new(&gpu, &cfg, positions, 1)?,
            sampler: Sampler::new(&gpu)?,
            logits: gpu.alloc(cfg.n_vocab * 4)?,
            next: gpu.alloc(4)?,
            state: State::new(&gpu, &cfg, options.kv, positions)?,
            weights,
            engram,
            gpu,
            cfg,
            model,
            chunk: options.chunk,
            record: options.record,
            tokens: Vec::new(),
            stepped: false,
            staged: None,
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

    /// Positions of the context.
    pub fn context(&self) -> usize {
        self.state.positions
    }

    /// The sequence so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Start a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        (self.stepped, self.staged) = (false, None);
        self.state.reset(&self.gpu)
    }

    /// Process `tokens` as the next ones, in chunks. The logits after the last are then ready to choose from.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.check(tokens)?;
        if !self.can_batch() {
            return tokens.iter().try_for_each(|&t| self.step(t));
        }
        let chunk = self.chunk.min(tokens.len());
        self.ensure_batch(chunk)?;
        let mut left = tokens.len();
        for chunk in tokens.chunks(chunk) {
            left -= chunk.len();
            self.extend(chunk);
            let (pass, pending) = self.run_last(chunk.len())?;
            if left == 0 {
                pass.last_logits(pending, self.logits.ptr)?;
                self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, None)?;
            }
        }
        Ok(())
    }

    /// `prefill` that returns the logits after every token, one row after the other.
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(tokens)?;
        ensure!(self.can_batch(), "the experts' format has no batched kernels");
        self.ensure_batch(self.chunk.min(tokens.len()))?;
        let n = self.cfg.n_vocab;
        let rows = self.chunk.min(ALL_LOGITS);
        let logits = self.gpu.alloc(rows.min(tokens.len()) * n * 4)?;
        let mut all = Vec::with_capacity(tokens.len() * n);
        for chunk in tokens.chunks(rows) {
            self.extend(chunk);
            let (pass, pending) = self.run_last(chunk.len())?;
            pass.all_logits(pending, logits.ptr)?;
            all.extend(self.gpu.read::<f32>(logits.ptr, chunk.len() * n)?);
        }
        Ok(all)
    }

    /// Process one token as the next one.
    pub fn step(&mut self, token: u32) -> Result<()> {
        self.check(&[token])?;
        let position = self.tokens.len();
        self.tokens.push(token);
        self.stepped = true;
        if self.staged.take() != Some(token) {
            self.gpu.write(self.single.tokens.ptr, &[token])?;
            self.gpu.write(self.single.position.ptr, &[position as i32])?;
        }
        if self.record && !self.gpu.profiling() {
            if self.step.is_none() {
                self.step = Some(self.record_step()?);
            }
            let (head, _, tail) = self.step.as_ref().unwrap();
            self.gpu.replay(head)?;
            self.write_engram(&self.single, position..position + 1)?;
            return self.gpu.replay(tail);
        }
        let pending = self.pass(&self.single, 1, None).head()?;
        self.write_engram(&self.single, position..position + 1)?;
        self.step_tail(pending)
    }

    fn record_step(&self) -> Result<(Graph, Pending, Graph)> {
        let mut pending = Pending::None;
        let head = self.gpu.record(|| {
            pending = self.pass(&self.single, 1, None).head()?;
            Ok(())
        })?;
        let tail = self.gpu.record(|| self.step_tail(pending))?;
        Ok((head, pending, tail))
    }

    /// The step after the engram. The best token and the position after it become the input of the next step.
    fn step_tail(&self, pending: Pending) -> Result<()> {
        let (b, pass) = (&self.single, self.pass(&self.single, 1, None));
        pass.last_logits(pass.tail(pending)?, self.logits.ptr)?;
        let input = Some((b.tokens.ptr, b.position.ptr));
        self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, input)
    }

    /// The best token after the last one.
    pub fn best(&mut self) -> Result<u32> {
        let token = self.gpu.read::<u32>(self.next.ptr, 1)?[0];
        self.staged = self.stepped.then_some(token);
        Ok(token)
    }

    /// Choose the token after the last one. `draw` numbers the draws of a request. The logits change, unless the choice
    /// is the best one.
    pub fn choose(&mut self, s: &Sampling, draw: u64) -> Result<u32> {
        let history = &self.tokens;
        if s.is_greedy() && s.penalized(history).is_empty() && s.ban.is_none() {
            return self.best();
        }
        let input = if self.stepped { self.single.tokens.ptr } else { 0 };
        let n = self.cfg.n_vocab;
        self.sampler.draw(&self.gpu, self.logits.ptr, n, s, history, draw, self.next.ptr, input)?;
        self.best()
    }

    /// The logits after the last token.
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.gpu.read(self.logits.ptr, self.cfg.n_vocab)
    }

    /// Wait until the engram's table is in RAM, for measurements: until then a step can wait for the drive.
    pub fn wait_ready(&self) {
        self.model.wait_warm();
    }
}

impl Engine {
    fn check(&self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        let (used, context) = (self.tokens.len(), self.context());
        ensure!(used + tokens.len() <= context, "{} more tokens after {used} do not fit in {context}", tokens.len());
        let known = tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab);
        ensure!(known, "a token is outside the vocabulary of {}", self.cfg.n_vocab);
        Ok(())
    }

    /// The matmuls have no kernels for experts in Q2_K, or with rows that are not a multiple of 128 values.
    fn can_batch(&self) -> bool {
        let q2_k = 10;
        self.weights.layers.iter().all(|l| {
            let mut experts = l.moe.gate_up.iter().map(|(routed, _)| routed).chain([&l.moe.down]);
            experts.all(|m| m.fmt != q2_k && m.k % 128 == 0)
        })
    }

    pub(crate) fn pass<'a>(&'a self, b: &'a Scratch, t: usize, first: Option<usize>) -> Pass<'a> {
        Pass { gpu: &self.gpu, cfg: &self.cfg, weights: &self.weights, state: &self.state, b, t, first }
    }

    /// Make room for chunks of `tokens`.
    fn ensure_batch(&mut self, tokens: usize) -> Result<()> {
        // a scratch for one token would select the kernels for decoding
        let cap = tokens.max(2);
        if self.batch.as_ref().is_none_or(|b| b.cap < cap) {
            self.batch = None;
            self.batch = Some(Scratch::new(&self.gpu, &self.cfg, self.state.positions, cap)?);
        }
        Ok(())
    }

    fn extend(&mut self, chunk: &[u32]) {
        self.tokens.extend_from_slice(chunk);
        (self.stepped, self.staged) = (false, None);
    }

    /// Run the last `n` tokens through the layers as a chunk.
    fn run_last(&self, n: usize) -> Result<(Pass<'_>, Pending)> {
        let first = self.tokens.len() - n;
        let b = self.batch.as_ref().expect("no room for a chunk");
        self.gpu.write(b.tokens.ptr, &self.tokens[first..])?;
        self.gpu.write(b.position.ptr, &[first as i32])?;
        let pass = self.pass(b, n, Some(first));
        let pending = pass.head()?;
        self.write_engram(b, first..first + n)?;
        Ok((pass, pass.tail(pending)?))
    }

    /// Gather the engram rows of the tokens at `positions` for a pass over `b`.
    fn write_engram(&self, b: &Scratch, positions: Range<usize>) -> Result<()> {
        let (Some(e), Some(table)) = (&self.cfg.engram, &self.engram) else { return Ok(()) };
        let fmt = table.tensor.ty.id();
        let data = self.model.data(&table.tensor);
        let size = codecs::row_bytes(fmt, e.head_dim);
        let mut rows = vec![0; e.n_heads()];
        let mut values = Vec::with_capacity(positions.len() * self.cfg.n_embd);
        for position in positions {
            let before: Vec<Option<u32>> =
                (1..e.ngram).map(|back| position.checked_sub(back).map(|p| self.tokens[p])).collect();
            e.rows(self.tokens[position], &before, &mut rows);
            ensure!(rows.iter().all(|&r| (r as usize) < table.tensor.n_rows()), "an engram row is outside the table");
            let ranges: Vec<_> = rows.iter().map(|&r| (r as usize * size, size)).collect();
            // rows that are not in RAM yet are read at the same time
            self.model.prefetch(&table.tensor, &ranges);
            for (start, size) in ranges {
                codecs::dequant_row_into(fmt, &data[start..start + size], e.head_dim, &mut values);
            }
        }
        values.iter_mut().for_each(|v| *v *= table.scale);
        self.gpu.write(b.engram.ptr, &values)
    }
}

/// VRAM to leave free for what does not grow with the context: the scratch, the recorded step and the allocator's
/// slack.
fn reserve(chunk: usize) -> usize {
    472 * MIB + chunk.max(64) * (504 << 10)
}
