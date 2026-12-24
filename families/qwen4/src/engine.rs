//! A loaded model: its buffers, and the passes over one stream. What the streams do with them is in `stream`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::codecs;
use beetle_core::sampling::{Sampling, sample_allowed};
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_cuda::kept;
use beetle_cuda::kv::KvFormats;
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{DevBuf, Gpu, Graph, Limits};
use beetle_runtime::{Footprint, Free, ImageRows, Place, Placed, Plan, Wishes};
use beetle_store::{Buffered, Profile};
use beetle_vision::{Home, Needs, Reader, Vision};

use crate::chat::Chat;
use crate::config::Config;
use crate::draft::Drafting;
use crate::offload::{CPU_TOKENS, Offload};
use crate::pass::{Pass, Tokens};
use crate::state::{Scratch, Shape, State};
use crate::stream::Stream;
use crate::weights::{EMBEDDINGS, ENGRAM_TABLE, Weights, expert_bytes, vram_bytes};

const MIB: usize = 1 << 20;
/// Tokens of a prompt that are processed at once, and with little room.
const CHUNK: usize = 1024;
const SMALL_CHUNK: usize = 512;
/// Most tokens whose logits are all kept at once.
const ALL_LOGITS: usize = 64;
/// Most tokens of a short pass: over drafts to check, or over one token of several streams. The products have kernels
/// for so few.
pub const SHORT: usize = 8;
/// Drafts per pass when nothing else is asked for.
const DRAFTS: usize = 2;

pub struct Options {
    /// Positions of each stream's context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens to draft per pass, up to 7; 0 leaves the drafting head out. If not given: 2 when the head fits.
    pub drafts: Option<usize>,
    /// Let the drafting head remember only so many of the last positions, which saves memory.
    pub draft_window: Option<usize>,
    /// Tokens of a prompt that are processed at once. If not given: 1024, or 512 if only then everything fits.
    pub chunk: Option<usize>,
    /// Layers whose experts stay in RAM; if not given, as few as needed for the rest to fit.
    pub cpu_layers: Option<usize>,
    /// VRAM for experts in RAM that were used lately, in bytes. If not given: none with this many `cpu_layers`, and
    /// otherwise what is left.
    pub recent: Option<usize>,
    /// The most RAM for experts, in bytes. If they need more, they stay on the disk, and the ones used most are kept in
    /// VRAM and RAM.
    pub ram: Option<usize>,
    /// Read the experts from the disk even if there is room for them, with so many bytes of VRAM for the ones used
    /// most.
    pub stream: Option<usize>,
    /// Threads that read experts from the disk.
    pub readers: usize,
    /// The file that says which experts were used most, for a model that reads them from the disk.
    pub profile: Option<PathBuf>,
    /// Keep that file up to date.
    pub learn: bool,
    /// The file with the image encoder; without it there are no images.
    pub images: Option<PathBuf>,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
    /// Record the passes that are repeated and replay them. Without, every kernel is launched on its own.
    pub record: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: None,
            kv: KvFormats::default(),
            streams: 1,
            drafts: None,
            draft_window: None,
            chunk: None,
            cpu_layers: None,
            recent: None,
            ram: None,
            stream: None,
            readers: 8,
            profile: None,
            learn: false,
            images: None,
            vram: None,
            record: true,
        }
    }
}

/// The recorded pieces of work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Work {
    /// A step of a stream, before and after the engram.
    StepStart(usize),
    StepEnd(usize),
    /// A pass of `t` tokens that checks a stream's drafts, before and after the engram.
    CheckStart { stream: usize, t: usize },
    CheckEnd { stream: usize, t: usize },
    /// Drafts after `rows` tokens, chosen from the first `vocabulary` ones.
    Draft { stream: usize, rows: usize, vocabulary: usize },
    /// Taking drafts back: only the first `n` tokens of a pass stay.
    Keep { stream: usize, n: usize },
    /// One token of `t` streams each, before and after the engram.
    TogetherStart(usize),
    TogetherEnd(usize),
}

/// For passes over a few tokens.
pub(crate) struct Short {
    pub scratch: Scratch,
    /// The row table of a pass over several streams.
    pub rows: DevBuf,
    /// The logits after each token, and the best token.
    pub logits: DevBuf,
    pub next: DevBuf,
}

pub struct Engine {
    // they refer to the buffers below, so they go first
    graphs: RefCell<HashMap<Work, Graph>>,
    batch: Option<Scratch>,
    pub(crate) short: Short,
    pub(crate) single: Scratch,
    pub(crate) drafting: Option<Drafting>,
    pub(crate) sampler: Sampler,
    /// The logits of the last prompt or step, and the token chosen from them.
    pub(crate) logits: DevBuf,
    pub(crate) next: DevBuf,
    /// The stream and the number of tokens they belong to.
    pub(crate) logits_of: Option<(usize, usize)>,
    pub(crate) state: State,
    pub(crate) offload: Option<Offload>,
    pub(crate) disk: Option<Buffered>,
    vision: Option<Vision>,
    pub(crate) weights: Weights,
    engram: Option<EngramTable>,
    pub(crate) gpu: Gpu,
    pub(crate) cfg: Config,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    chunk: usize,
    record: bool,
    /// The file in which to keep which experts were used.
    learned: Option<PathBuf>,
    /// All weights have kernels for batches.
    pub(crate) batches: bool,
    pub(crate) streams: Vec<Stream>,
    /// The stream of the last step, which leaves the position after it on the GPU.
    pub(crate) stepped: Option<usize>,
    /// The token chosen after that step, which is already the input of the next one.
    pub(crate) staged: Option<u32>,
}

/// The engram's table stays in the model file, which the OS keeps in RAM as far as there is room.
struct EngramTable {
    tensor: beetle_core::TensorInfo,
    scale: f32,
}

impl Options {
    fn drafts(&self, cfg: &Config) -> usize {
        self.drafts.unwrap_or(if cfg.n_layer_mtp > 0 { DRAFTS } else { 0 })
    }

    fn wishes(&self, cfg: &Config) -> Wishes {
        let decided = self.drafts.is_some() || cfg.n_layer_mtp == 0;
        Wishes {
            context: self.context,
            chunk: self.chunk,
            head: decided.then_some(self.drafts(cfg) > 0),
            cpu_layers: self.cpu_layers,
            ram: self.ram,
            recent: self.recent,
        }
    }
}

/// What a model takes, or what is wrong with the options.
fn footprint<'a>(model: &'a Header, cfg: &'a Config, options: &Options) -> Result<Footprint<'a>> {
    let &Options { kv, streams, .. } = options;
    ensure!(options.chunk != Some(0), "chunks of 0 tokens");
    ensure!((1..=SHORT).contains(&streams), "{streams} streams (1 to {SHORT} are supported)");
    let (drafts, has_head) = (options.drafts(cfg), cfg.n_layer_mtp > 0);
    ensure!(drafts < SHORT, "{drafts} drafts per pass (up to {} are supported)", SHORT - 1);
    ensure!(drafts == 0 || has_head, "this model has no head for drafting");
    let window = options.draft_window.unwrap_or(0);
    let window_ok = window % cfg.idx_block == 0 && (window == 0 || window >= 2 * cfg.idx_top_k);
    let (smallest, step) = (2 * cfg.idx_top_k, cfg.idx_block);
    ensure!(window_ok, "a draft window of {window} (at least {smallest}, in steps of {step})");
    let context = options.context.unwrap_or(1);
    ensure!((1..=cfg.context_length).contains(&context), "the model's context has {} tokens", cfg.context_length);

    let experts: Vec<usize> = (0..cfg.n_layer).map(|l| expert_bytes(model, l)).collect();
    let all_experts: usize = experts.iter().sum();
    let rest = move |context: usize, chunk, head| {
        // a stream has its state and the copy to come back to; the first one's is in the fixed part, as are the copies
        // for taking back two drafts
        let copies = (streams - 1) * 2 + drafts.saturating_sub(DRAFTS);
        let of_head = if head { streams * State::bytes_per_stream(cfg, kv, true, window) } else { 0 };
        let states = copies * State::bytes_per_stream(cfg, kv, false, 0) + of_head;
        let per_position = streams * State::bytes_per_position(cfg, kv, head, window);
        vram_bytes(model, cfg, head) - all_experts + reserve(chunk) + states + context * per_position
    };
    Ok(Footprint {
        experts,
        rest: Box::new(rest),
        ram: model.tensor(EMBEDDINGS).map_or(0, |t| t.n_bytes as usize),
        chunks: vec![CHUNK, SMALL_CHUNK],
        long_chunks: &[],
        longest: cfg.context_length,
        places: if options.stream.is_some() { &[Place::Disk] } else { &[Place::Gpu, Place::Cpu, Place::Disk] },
        order: None,
        keep_head: false,
        recent: true,
        buffer: Box::new(|_, bytes| kept::room(bytes)),
    })
}

/// How a model is loaded with so much free memory.
pub(crate) fn plan(model: &Header, cfg: &Config, options: &Options, free: Free) -> Result<Plan> {
    let images = match &options.images {
        Some(path) => Needs::read(path)?.weights,
        None => 0,
    };
    let vram = free.vram.min(options.vram.unwrap_or(usize::MAX)).saturating_sub(images);
    footprint(model, cfg, options)?.plan(&options.wishes(cfg), Free { vram, ..free })
}

/// The image encoder in a file, for a model.
pub(crate) fn encoder(gpu: &Gpu, path: &Path, cfg: &Config) -> Result<Vision> {
    let placeholder = cfg.engram.as_ref().map_or(0, |e| e.image_token);
    ensure!(placeholder != 0, "the model does not say which token stands for an image");
    Vision::load(gpu, path, placeholder, cfg.n_embd, Home::Vram)
}

impl Engine {
    /// `progress` is called with the number of layers loaded and of all layers.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        let &Options { kv, streams, .. } = options;
        let drafts = options.drafts(&cfg);
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let limits = Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() };
        let gpu = crate::gpu(limits)?;
        // On Windows an allocation past the VRAM does not fail but moves memory to RAM, and everything gets slow.
        let free = || Ok::<_, anyhow::Error>(gpu.free_vram()?.min(gpu.vram().remaining()));
        let vision = options.images.as_ref().map(|path| encoder(&gpu, path, &cfg)).transpose()?;
        gpu.sync()?;
        let footprint = footprint(&model, &cfg, options)?;
        let free_now = Free { vram: free()?, ram: beetle_core::free_ram() };
        let plan = footprint.plan(&options.wishes(&cfg), free_now)?;
        let Plan { chunk, head, ref places, .. } = plan;
        let elsewhere = footprint.experts.iter().zip(places).filter(|(_, place)| **place != Place::Gpu);
        let buffer = match elsewhere.map(|(bytes, _)| *bytes).max() {
            Some(bytes) => Some(gpu.alloc(kept::room(bytes))?),
            None => None,
        };
        let homes = (&places[..], buffer.as_ref().map_or(0, |b| b.ptr));
        let mut weights = Weights::load(&gpu, &model, &cfg, head, homes, &mut |done| progress(done, cfg.n_layer))?;
        let streamed = plan.count(Place::Disk) > 0;
        let (offload, buffer) = match buffer {
            Some(buffer) if !streamed => (Some(Offload::new(&gpu, &cfg, &mut weights, buffer, plan.recent)?), None),
            buffer => (None, buffer),
        };
        gpu.sync()?;
        // now that the weights are there
        let rest = vram_bytes(&model, &cfg, head) - footprint.experts.iter().sum::<usize>();
        let room = free()? + rest;
        let context = match options.context {
            Some(n) => n,
            None if streamed => plan.context,
            None => footprint.longest_within(room, chunk, head),
        };
        let for_experts = room.saturating_sub((footprint.rest)(context, chunk, head));
        drop(footprint);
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
                // experts from the disk have more use for the RAM
                if !streamed {
                    model.warm(&tensor);
                }
                Some(EngramTable { tensor, scale })
            }
            None => None,
        };
        let window = options.draft_window.unwrap_or(0);
        let state = State::new(&gpu, &cfg, Shape { kv, positions, streams, head, window })?;
        let batches = weights.batches();
        ensure!(batches || vision.is_none(), "images need formats with batched kernels, which not all weights have");
        let short = Short {
            scratch: Scratch::new(&gpu, &cfg, positions, SHORT, head)?,
            rows: gpu.alloc(SHORT * 8)?,
            logits: gpu.alloc(SHORT * cfg.n_vocab * 4)?,
            next: gpu.alloc(SHORT * 4)?,
        };
        let single = Scratch::new(&gpu, &cfg, positions, 1, head)?;
        let drafting = if head && batches { Some(Drafting::new(&gpu, &cfg, &state, drafts)?) } else { None };
        let disk = match buffer {
            Some(buffer) => {
                let profile = options.profile.as_deref().map(Profile::load).transpose()?.unwrap_or_default();
                let (vram, ram) = (for_experts.min(options.stream.unwrap_or(usize::MAX)), plan.cache[1]);
                let config = beetle_store::Config { vram, ram, readers: options.readers, profile };
                Some(crate::disk::new(&gpu, &model, (&weights, cfg.n_expert), buffer, config)?)
            }
            None => None,
        };
        Ok(Self {
            graphs: RefCell::default(),
            batch: None,
            short,
            single,
            drafting,
            sampler: Sampler::new(&gpu)?,
            logits: gpu.alloc(cfg.n_vocab * 4)?,
            next: gpu.alloc(4)?,
            logits_of: None,
            state,
            offload,
            // the choices are read back during a pass, which a recorded one cannot do
            record: options.record && disk.is_none(),
            learned: options.profile.clone().filter(|_| options.learn && disk.is_some()),
            disk,
            vision,
            weights,
            engram,
            gpu,
            cfg,
            model,
            tokenizer,
            chunk,
            batches,
            streams: (0..streams).map(|_| Stream::default()).collect(),
            stepped: None,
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

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn chat(&self) -> Result<Chat> {
        Chat::new(self.tokenizer.clone(), self.images().cloned())
    }

    /// How images are prepared, if the encoder is loaded.
    pub fn images(&self) -> Option<&Reader> {
        self.vision.as_ref().map(|v| &v.reader)
    }

    /// Tokens drafted per pass.
    pub fn drafts(&self) -> usize {
        self.drafting.as_ref().map_or(0, |d| d.count)
    }

    /// Layers whose experts are in RAM.
    pub fn cpu_layers(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.kept.count())
    }

    /// How many of their experts are in VRAM too, because they were used lately.
    pub fn recent_experts(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.kept.recent_experts())
    }

    /// Go on with loading the experts that earlier runs used most. Returns whether some are left.
    pub fn warm(&mut self) -> Result<bool> {
        self.disk.as_ref().map_or(Ok(false), Buffered::warm)
    }

    /// Keep which experts were used, so that the next run starts with the right ones in memory.
    pub fn remember(&self) -> Result<()> {
        match (&self.learned, &self.disk) {
            (Some(path), Some(disk)) => disk.store().profile().save(path),
            _ => Ok(()),
        }
    }

    /// Process `tokens` as the next ones of a stream, in chunks. The logits after the last are then ready to choose
    /// from. `reading` is called with the number of tokens done; when it returns false, the rest is left out, and so
    /// is this function's result.
    pub fn prefill(
        &mut self,
        stream: usize,
        tokens: &[u32],
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<bool> {
        self.prefill_with(stream, tokens, &[], reading)
    }

    /// `prefill` with the embeddings of the images among the tokens.
    pub(crate) fn prefill_with(
        &mut self,
        stream: usize,
        tokens: &[u32],
        images: &[ImageRows],
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<bool> {
        self.check(stream, tokens)?;
        let mut done = 0;
        if !self.batches {
            for &token in tokens {
                self.step(stream, token)?;
                done += 1;
                if done < tokens.len() && !reading(done) {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        self.leave_step();
        let chunk = self.chunk.min(tokens.len());
        self.ensure_batch(chunk)?;
        for chunk in tokens.chunks(chunk) {
            self.streams[stream].tokens.extend_from_slice(chunk);
            done += chunk.len();
            if let Some(offload) = &self.offload {
                offload.kept.more.set((tokens.len() - done).min(self.chunk) > CPU_TOKENS);
            }
            self.read_chunk(stream, chunk.len(), images, done == tokens.len())?;
            if done < tokens.len() && !reading(done) {
                return Ok(false);
            }
        }
        self.logits_of = Some((stream, self.streams[stream].tokens.len()));
        Ok(true)
    }

    /// The last `n` tokens of a stream as a chunk, through the drafting head too. `last`: with logits.
    fn read_chunk(&self, stream: usize, n: usize, images: &[ImageRows], last: bool) -> Result<()> {
        let pass = self.run_last(stream, n, images)?;
        let Some(head) = self.weights.head.as_ref().filter(|_| self.drafting.is_some()) else {
            if last {
                pass.last_logits(self.logits.ptr)?;
                self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, None)?;
            }
            return Ok(());
        };
        pass.finish_streams()?;
        if last {
            pass.logits_of(n - 1, self.logits.ptr)?;
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, None)?;
        }
        // the head reads each token with the streams after the one before it
        let (residual, size) = self.residual(stream);
        let residuals = &pass.b.head.as_ref().expect("no room for the drafting head").residuals;
        self.gpu.copy(residuals.ptr, residual, size)?;
        self.gpu.copy(residuals.at(size), pass.b.h.ptr, n * size)?;
        pass.head(head, residuals.ptr)?;
        self.gpu.copy(residual, residuals.at(n * size), size)
    }

    /// Where the hyper-connection streams after a stream's last token are kept for the drafting head, and their size.
    pub(crate) fn residual(&self, stream: usize) -> (u64, usize) {
        let residual = self.state.residual.as_ref().expect("no drafting head");
        (residual.of(stream), residual.part)
    }

    /// `prefill` of the first stream that returns the logits after every token, one row after the other.
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(0, tokens)?;
        ensure!(self.batches, "the experts' format has no batched kernels");
        self.leave_step();
        self.ensure_batch(self.chunk.min(tokens.len()))?;
        let n = self.cfg.n_vocab;
        let rows = self.chunk.min(ALL_LOGITS);
        let logits = self.gpu.alloc(rows.min(tokens.len()) * n * 4)?;
        let mut all = Vec::with_capacity(tokens.len() * n);
        for chunk in tokens.chunks(rows) {
            self.streams[0].tokens.extend_from_slice(chunk);
            self.run_last(0, chunk.len(), &[])?.all_logits(logits.ptr)?;
            all.extend(self.gpu.read::<f32>(logits.ptr, chunk.len() * n)?);
        }
        Ok(all)
    }

    /// Process one token as the next one of a stream.
    pub fn step(&mut self, stream: usize, token: u32) -> Result<()> {
        self.check(stream, &[token])?;
        let position = self.streams[stream].tokens.len();
        self.streams[stream].tokens.push(token);
        let staged = self.stepped == Some(stream) && self.staged == Some(token);
        if !staged {
            self.gpu.write(self.single.tokens.ptr, &[token])?;
            self.gpu.write(self.single.position.ptr, &[position as i32])?;
        }
        (self.stepped, self.staged) = (Some(stream), None);
        self.logits_of = Some((stream, position + 1));

        let pass = || self.next_tokens(&self.single, stream, 1, None);
        self.run(Work::StepStart(stream), || pass().before_engram())?;
        self.write_engram(&self.single, self.positions(stream, position, 1))?;
        self.run(Work::StepEnd(stream), || {
            let (b, pass) = (&self.single, pass());
            pass.after_engram()?;
            pass.last_logits(self.logits.ptr)?;
            if self.drafting.is_some() {
                let (residual, size) = self.residual(stream);
                self.gpu.copy(residual, b.h.ptr, size)?;
            }
            // the best token and the position after it become the input of the next step
            let input = Some((b.tokens.ptr, b.position.ptr));
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, input)
        })
    }

    /// The best token after the last prompt or step.
    pub fn best(&mut self) -> Result<u32> {
        let token = self.gpu.read::<u32>(self.next.ptr, 1)?[0];
        self.staged = self.stepped.map(|_| token);
        Ok(token)
    }

    /// Choose the token after the last prompt or step, which was `stream`'s, among all or only the `allowed` ones (a
    /// bit each). The logits change, unless the choice is the best one of all.
    pub fn choose(&mut self, stream: usize, s: &Sampling, allowed: Option<&[u32]>) -> Result<u32> {
        let history = &self.streams[stream].tokens;
        ensure!(self.logits_of == Some((stream, history.len())), "there are no logits after the last token");
        if let Some(allowed) = allowed {
            let mut logits = self.logits()?;
            self.staged = None;
            return Ok(sample_allowed(&mut logits, s, history, allowed));
        }
        if s.is_greedy() && s.penalized(history).is_empty() && s.ban.is_none() {
            return self.best();
        }
        self.logits_of = None;
        let input = if self.stepped.is_some() { self.single.tokens.ptr } else { 0 };
        self.sampler.draw(&self.gpu, self.logits.ptr, self.cfg.n_vocab, s, history, self.next.ptr, input)?;
        self.best()
    }

    /// The logits after the last prompt or step.
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.gpu.read(self.logits.ptr, self.cfg.n_vocab)
    }

    /// Wait until the engram's table is in RAM, for measurements: until then a step can wait for the drive.
    pub fn wait_ready(&self) {
        self.model.wait_warm();
    }
}

impl Engine {
    pub(crate) fn check(&self, stream: usize, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(stream < self.streams.len(), "there is no stream {stream}");
        let (used, context) = (self.streams[stream].tokens.len(), self.state.positions);
        ensure!(used + tokens.len() <= context, "{} more tokens after {used} do not fit in {context}", tokens.len());
        let known = tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab);
        ensure!(known, "a token is outside the vocabulary of {}", self.cfg.n_vocab);
        Ok(())
    }

    /// Replay `work` as it was recorded the first time, or run it.
    pub(crate) fn run(&self, key: Work, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.settle_experts()?;
        if !self.record || self.gpu.profiling() {
            return work();
        }
        if let Some(graph) = self.graphs.borrow().get(&key) {
            return self.gpu.replay(graph);
        }
        let graph = self.gpu.record(work).with_context(|| format!("recording {key:?}"))?;
        self.gpu.replay(&graph)?;
        self.graphs.borrow_mut().insert(key, graph);
        Ok(())
    }

    /// Get the experts ready for a pass over a few tokens.
    fn settle_experts(&self) -> Result<()> {
        let Some(Offload { kept, .. }) = &self.offload else { return Ok(()) };
        kept.settle(&self.gpu)?;
        kept.renew(&self.gpu)
    }

    /// An error if the CPU failed to compute experts in a pass that is done.
    pub(crate) fn check_experts(&self) -> Result<()> {
        self.offload.as_ref().map_or(Ok(()), Offload::check)
    }

    pub(crate) fn pass<'a>(&'a self, b: &'a Scratch, t: usize, rows: Tokens<'a>) -> Pass<'a> {
        let (offload, disk) = (self.offload.as_ref(), self.disk.as_ref());
        let (gpu, cfg, weights, state) = (&self.gpu, &self.cfg, &self.weights, &self.state);
        Pass { gpu, cfg, weights, state, offload, disk, b, t, rows, images: &[] }
    }

    pub(crate) fn next_tokens<'a>(
        &'a self,
        b: &'a Scratch,
        stream: usize,
        t: usize,
        first: Option<usize>,
    ) -> Pass<'a> {
        self.pass(b, t, Tokens::Next { stream, first, slots: None })
    }

    /// Something else than a step is about to run.
    pub(crate) fn leave_step(&mut self) {
        (self.stepped, self.staged, self.logits_of) = (None, None, None);
    }

    /// The embeddings of the images of a prompt that are not wholly within its first `known` tokens.
    pub(crate) fn encode_images(&mut self, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        if images.iter().all(|p| p.first + p.image.tokens() <= known) {
            return Ok(Vec::new());
        }
        let vision = self.vision.as_ref().context("the model was loaded without its image encoder")?;
        // the encoder's scratch takes the place of the one for chunks
        self.batch = None;
        self.gpu.sync()?;
        let rows = vision.encode_new(&self.gpu, images, known)?;
        self.gpu.sync()?;
        Ok(rows)
    }

    /// Make room for chunks of `tokens`.
    fn ensure_batch(&mut self, tokens: usize) -> Result<()> {
        // a scratch for one token would select the kernels for decoding
        let cap = tokens.max(2);
        if self.batch.as_ref().is_none_or(|b| b.cap < cap) {
            self.batch = None;
            let head = self.drafting.is_some();
            self.batch = Some(Scratch::new(&self.gpu, &self.cfg, self.state.positions, cap, head)?);
        }
        Ok(())
    }

    /// Run the last `n` tokens of a stream through the layers as a chunk.
    fn run_last<'a>(&'a self, stream: usize, n: usize, images: &'a [ImageRows]) -> Result<Pass<'a>> {
        let tokens = &self.streams[stream].tokens;
        let first = tokens.len() - n;
        if n <= CPU_TOKENS {
            self.settle_experts()?;
        }
        let b = self.batch.as_ref().expect("no room for a chunk");
        self.gpu.write(b.tokens.ptr, &tokens[first..])?;
        self.gpu.write(b.position.ptr, &[first as i32])?;
        let pass = Pass { images, ..self.next_tokens(b, stream, n, Some(first)) };
        pass.before_engram()?;
        self.write_engram(b, self.positions(stream, first, n))?;
        pass.after_engram()?;
        Ok(pass)
    }

    /// `n` positions of a stream, each with the stream's tokens.
    pub(crate) fn positions(&self, stream: usize, first: usize, n: usize) -> impl Iterator<Item = (&[u32], usize)> {
        let tokens = &self.streams[stream].tokens[..];
        (first..first + n).map(move |position| (tokens, position))
    }

    /// Gather the engram rows for a pass over `b`: of each token, given as a position in a sequence.
    pub(crate) fn write_engram<'a>(
        &self,
        b: &Scratch,
        tokens: impl Iterator<Item = (&'a [u32], usize)>,
    ) -> Result<()> {
        let (Some(e), Some(table)) = (&self.cfg.engram, &self.engram) else { return Ok(()) };
        let fmt = table.tensor.ty.id();
        let data = self.model.data(&table.tensor);
        let size = codecs::row_bytes(fmt, e.head_dim);
        let mut rows = vec![0; e.n_heads()];
        let mut values = Vec::with_capacity(tokens.size_hint().0 * self.cfg.n_embd);
        for (tokens, position) in tokens {
            let before: Vec<Option<u32>> =
                (1..e.ngram).map(|back| position.checked_sub(back).map(|p| tokens[p])).collect();
            e.rows(tokens[position], &before, &mut rows);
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

/// VRAM to leave free for what does not grow with the context: the scratch, a stream's copies, the recorded passes and
/// the allocator's slack. Windows moves memory out to RAM before the last of it is used: with 300 MiB left free a step
/// took a third longer, and with 500 MiB still one run in three was slower by a fifth. With 800 MiB none was.
fn reserve(chunk: usize) -> usize {
    let fixed = if cfg!(windows) { 1112 } else { 472 };
    fixed * MIB + chunk.max(64) * (504 << 10)
}
