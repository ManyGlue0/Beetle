//! A loaded model: its buffers, and the passes over tokens. What the streams do with them is in `stream`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::sampling::{Sampling, sample_allowed};
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::sampler::Sampler;
use monopoly_cuda::{DevBuf, Gpu, Graph, Limits};
use monopoly_runtime::{Footprint, Free, ImageRows, Place, Placed, Plan, Wishes};
use monopoly_vision::{Reader, Vision};

use crate::chat::{Chat, IMAGE_TOKEN};
use crate::config::Config;
use crate::draft::Drafting;
use crate::pass::{Pass, Tokens};
use crate::state::{Scratch, State};
use crate::stream::Stream;
use crate::weights::{Weights, ram_bytes, vram_bytes};

const F32: usize = size_of::<f32>();
const MIB: usize = 1 << 20;
/// Tokens of a prompt that are processed at once, and as few when room is short.
const CHUNK: usize = 1024;
const SMALL_CHUNK: usize = 512;
/// Tokens whose logits are computed at once when all are wanted.
const ALL_LOGITS: usize = 64;
/// Most tokens of a short pass: over drafts to check, or over one token of several streams.
pub const SHORT: usize = 8;
/// Most tokens to draft per pass, if nothing else is said. Each takes room for a copy of the recurrent state.
const DRAFTS: usize = 5;
/// VRAM to leave free: Windows moves memory out to RAM before the last of it is used. The rest is for recorded passes
/// and the allocator's slack.
const RESERVE: usize = if cfg!(windows) { 1000 * MIB } else { 300 * MIB };

pub struct Options {
    /// Positions of each stream's context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens of a prompt that are processed at once. If not given: 1024, or 512 if only then everything fits.
    pub chunk: Option<usize>,
    /// Tokens to draft per pass, up to 7; 0 leaves the drafting head out. If not given: as many as pay, up to 5, when
    /// the head fits.
    pub drafts: Option<usize>,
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
            chunk: None,
            drafts: None,
            images: None,
            vram: None,
            record: true,
        }
    }
}

/// The recorded pieces of work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Work {
    /// One token of a stream.
    Step(usize),
    /// One token of so many streams each.
    Together(usize),
    /// Guesses among the first tokens of the vocabulary, after so many tokens that the head has not read.
    Draft { stream: usize, rows: usize, vocabulary: usize },
    /// The guess after `i` others, from the last of them.
    DraftMore { stream: usize, i: usize, vocabulary: usize },
    /// A pass over so many tokens of a stream that can be taken back.
    Check { stream: usize, t: usize },
    /// Taking drafts back: only the first `n` tokens of a pass stay.
    Keep { stream: usize, n: usize },
}

/// For passes over a few tokens, of one stream or several.
pub(crate) struct Short {
    pub scratch: Scratch,
    /// The row table of the pass.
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
    pub(crate) weights: Weights,
    vision: Option<Vision>,
    pub(crate) gpu: Gpu,
    pub(crate) cfg: Config,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    /// The token that starts the reasoning.
    pub(crate) think: Option<u32>,
    chunk: usize,
    record: bool,
    pub(crate) streams: Vec<Stream>,
    /// The stream of the last step, which leaves the position after it on the GPU.
    stepped: Option<usize>,
    /// The token chosen after that step, which is already the input of the next one.
    staged: Option<u32>,
}

impl Options {
    /// Most drafts per pass, if the head is loaded.
    fn drafts(&self, cfg: &Config) -> usize {
        self.drafts.unwrap_or(if cfg.has_head { DRAFTS } else { 0 })
    }

    fn wishes(&self, cfg: &Config) -> Wishes {
        let decided = self.drafts.is_some() || !cfg.has_head;
        let head = decided.then_some(self.drafts(cfg) > 0);
        Wishes { context: self.context, chunk: self.chunk, head, ..Wishes::default() }
    }
}

/// What a model takes, or what is wrong with the options.
fn footprint<'a>(model: &'a Header, cfg: &'a Config, options: &Options) -> Result<Footprint<'a>> {
    let &Options { kv, streams, .. } = options;
    ensure!(options.chunk != Some(0), "chunks of 0 tokens");
    ensure!((1..=SHORT).contains(&streams), "{streams} streams (1 to {SHORT} are supported)");
    let drafts = options.drafts(cfg);
    ensure!(drafts < SHORT, "{drafts} drafts per pass (up to {} are supported)", SHORT - 1);
    ensure!(drafts == 0 || cfg.has_head, "this model has no head for drafting");
    let context = options.context.unwrap_or(1);
    ensure!((1..=cfg.context_length).contains(&context), "the model's context has {} tokens", cfg.context_length);

    let scratch = Scratch::bytes(cfg, 1) + Scratch::bytes(cfg, SHORT);
    // a stream has its state and the copy to come back to
    let states = 2 * streams * (State::recurrent_bytes(cfg) + cfg.n_vocab * F32) + SHORT * cfg.n_vocab * F32;
    let fixed = scratch + states + RESERVE;
    let rest = move |context: usize, chunk, head| {
        let of_head = if head { drafts * State::recurrent_bytes(cfg) + cfg.n_vocab * F32 } else { 0 };
        let per_position = streams * State::bytes_per_position(cfg, kv, head);
        vram_bytes(model, cfg, head) + of_head + fixed + Scratch::bytes(cfg, chunk) + context * per_position
    };
    Ok(Footprint {
        experts: Vec::new(),
        rest: Box::new(rest),
        ram: ram_bytes(model),
        chunks: [CHUNK, SMALL_CHUNK],
        longest: cfg.context_length,
        places: &[Place::Gpu],
        order: None,
        buffer: Box::new(|_, _| 0),
    })
}

/// How a model is loaded with so much free memory.
pub(crate) fn plan(model: &Header, cfg: &Config, options: &Options, free: Free) -> Result<Plan> {
    let images = options.images.as_deref().map(monopoly_vision::vram_bytes).transpose()?.unwrap_or(0);
    let vram = free.vram.min(options.vram.unwrap_or(usize::MAX)).saturating_sub(images);
    footprint(model, cfg, options)?.plan(&options.wishes(cfg), Free { vram, ..free })
}

/// The image encoder in a file, for a model.
pub(crate) fn encoder(gpu: &Gpu, path: &Path, cfg: &Config, tokenizer: &Tokenizer) -> Result<Vision> {
    let placeholder = tokenizer.id(IMAGE_TOKEN).with_context(|| format!("the tokenizer has no {IMAGE_TOKEN}"))?;
    Vision::load(gpu, path, placeholder, cfg.n_embd)
}

impl Engine {
    /// `progress` is called with the number of layers loaded and of all layers.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let gpu = crate::gpu(Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() })?;
        let free = Free { vram: gpu.free_vram()?, ram: monopoly_cpu::free_ram() };
        let Plan { context, chunk, head, .. } = plan(&model, &cfg, options, free)?;

        let vision = options.images.as_ref().map(|path| encoder(&gpu, path, &cfg, &tokenizer)).transpose()?;
        let weights = Weights::load(&gpu, &model, &cfg, head, &mut |done| progress(done, cfg.n_layer))?;
        let state = State::new(&gpu, &cfg, options.kv, context, options.streams, head)?;
        let drafts = options.drafts(&cfg);
        let drafting = if head { Some(Drafting::new(&gpu, &cfg, &state, drafts, options.drafts.is_some())?) } else { None };
        let short = Short {
            scratch: Scratch::new(&gpu, &cfg, SHORT)?,
            rows: gpu.alloc(SHORT * 8)?,
            logits: gpu.alloc(SHORT * cfg.n_vocab * F32)?,
            next: gpu.alloc(SHORT * 4)?,
        };
        Ok(Self {
            graphs: RefCell::default(),
            batch: None,
            short,
            single: Scratch::new(&gpu, &cfg, 1)?,
            drafting,
            sampler: Sampler::new(&gpu)?,
            logits: gpu.alloc(cfg.n_vocab * F32)?,
            next: gpu.alloc(4)?,
            logits_of: None,
            state,
            weights,
            vision,
            gpu,
            cfg,
            model,
            think: tokenizer.id("<think>"),
            tokenizer,
            chunk,
            record: options.record,
            streams: (0..options.streams).map(|_| Stream::default()).collect(),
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

    /// Most tokens drafted per pass.
    pub fn drafts(&self) -> usize {
        self.drafting.as_ref().map_or(0, |d| d.most)
    }

    pub fn chat(&self) -> Result<Chat> {
        Chat::new(&self.model, self.tokenizer.clone(), self.images().cloned())
    }

    /// How images are prepared, if the encoder is loaded.
    pub fn images(&self) -> Option<&Reader> {
        self.vision.as_ref().map(|v| &v.reader)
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
        self.leave_step();
        let chunk = self.chunk.min(tokens.len());
        self.ensure_batch(chunk)?;
        let mut done = 0;
        for chunk in tokens.chunks(chunk) {
            self.streams[stream].tokens.extend_from_slice(chunk);
            done += chunk.len();
            let last = done == tokens.len();
            self.read_chunk(stream, chunk.len(), images, last)?;
            if !last && !reading(done) {
                return Ok(false);
            }
        }
        self.logits_of = Some((stream, self.streams[stream].tokens.len()));
        Ok(true)
    }

    /// The last `n` tokens of a stream as a chunk, through the drafting head too. `last`: with logits.
    fn read_chunk(&self, stream: usize, n: usize, images: &[ImageRows], last: bool) -> Result<()> {
        let pass = self.run_last(stream, n, images)?;
        if self.drafting.is_none() && !last {
            return Ok(());
        }
        if let Some(head) = &self.weights.head {
            pass.finish()?;
            if last {
                pass.logits_of(n - 1, self.logits.ptr)?;
            }
            // the last output is for the next token, and has to be out of the way before the head's own
            let (before, size) = self.before(stream);
            let kept = self.single.x.ptr;
            self.gpu.copy(kept, pass.b.x.at((n - 1) * size), size)?;
            pass.head(head, before, pass.b.x.ptr)?;
            self.gpu.copy(before, kept, size)?;
        } else {
            pass.last_logits(self.logits.ptr)?;
        }
        if last {
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, None)?;
        }
        Ok(())
    }

    /// Where the trunk's normed output at a stream's last token is kept for the drafting head, and its size.
    pub(crate) fn before(&self, stream: usize) -> (u64, usize) {
        let (_, before) = self.state.head.as_ref().expect("no drafting head");
        (before.of(stream), before.part)
    }

    /// `prefill` of the first stream that returns the logits after every token, one row after the other.
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(0, tokens)?;
        self.leave_step();
        let (n, rows) = (self.cfg.n_vocab, self.chunk.min(ALL_LOGITS).min(tokens.len()));
        self.ensure_batch(rows)?;
        let logits = self.gpu.alloc(rows * n * F32)?;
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
        self.run(Work::Step(stream), || {
            let b = &self.single;
            let pass = self.pass(b, 1, Tokens::Next { stream, first: None, slots: None });
            pass.layers()?;
            pass.last_logits(self.logits.ptr)?;
            if self.drafting.is_some() {
                let (before, size) = self.before(stream);
                self.gpu.copy(before, b.x.ptr, size)?;
            }
            // the best token and the position after it become the input of the next step
            let input = Some((b.tokens.ptr, b.position.ptr));
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.cfg.n_vocab, self.next.ptr, input)
        })
    }

    /// The best token after the last prompt or step.
    fn best(&mut self) -> Result<u32> {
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

    pub(crate) fn pass<'a>(&'a self, b: &'a Scratch, t: usize, rows: Tokens<'a>) -> Pass<'a> {
        Pass { gpu: &self.gpu, cfg: &self.cfg, weights: &self.weights, state: &self.state, b, t, rows, images: &[] }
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
            self.batch = Some(Scratch::new(&self.gpu, &self.cfg, cap)?);
        }
        Ok(())
    }

    /// Run the last `n` tokens of a stream through the layers as a chunk.
    fn run_last<'a>(&'a self, stream: usize, n: usize, images: &'a [ImageRows]) -> Result<Pass<'a>> {
        let tokens = &self.streams[stream].tokens;
        let first = tokens.len() - n;
        let b = self.batch.as_ref().expect("no room for a chunk");
        self.gpu.write(b.tokens.ptr, &tokens[first..])?;
        self.gpu.write(b.position.ptr, &[first as i32])?;
        let pass = Pass { images, ..self.pass(b, n, Tokens::Next { stream, first: Some(first), slots: None }) };
        pass.layers()?;
        Ok(pass)
    }
}
