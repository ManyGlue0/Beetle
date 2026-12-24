//! A loaded model: its buffers, and the passes over one stream. What the streams do with them is in `stream`.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::sampling::{Sampling, sample_allowed};
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{DevBuf, Gpu, Graph, Limits};
use beetle_runtime::{Footprint, Free, ImageRows, Place, Placed, Plan, Wishes};
use beetle_vision::{Home, Needs, Reader, Vision};

use crate::chat::image_token;
use crate::chunk::{Chunk, FEW, Room};
use crate::config::{Config, WIDTH};
use crate::decode::{ROW, Step, soft_cap};
use crate::draft::{MAX_DRAFT, Size};
use crate::drafting::{DRAFTS, Drafting, history_bytes};
use crate::kv::KvFormats;
use crate::lora::{self, Adapter};
use crate::offload::{CPU_TOKENS, Offload, group_bytes};
use crate::state::{CHUNK, Scratch, State};
use crate::stream::Stream;
use crate::weights::{Weights, expert_bytes};

const MIB: usize = 1 << 20;
/// Most tokens whose logits are all kept at once.
const ALL_LOGITS: usize = 64;

pub struct Options {
    /// Positions of each stream's context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens of a prompt that are processed at once, up to 2048.
    pub chunk: Option<usize>,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
    /// Layers whose experts stay in RAM; as few as possible if not given.
    pub cpu_layers: Option<usize>,
    /// VRAM for experts in RAM that were used lately, in bytes. If not given: none with this many `cpu_layers`, and
    /// otherwise what is left.
    pub recent: Option<usize>,
    /// The file or folder of a model that guesses tokens.
    pub drafter: Option<PathBuf>,
    /// Tokens to guess per pass, up to 7. If not given, 3 if the drafter fits besides the model.
    pub draft: Option<usize>,
    /// The file with the image encoder; without it there are no images.
    pub images: Option<PathBuf>,
    /// A LoRA adapter's file.
    pub lora: Option<PathBuf>,
    /// Record the passes that are repeated and replay them. Without, every kernel is launched on its own.
    pub record: bool,
}

impl Default for Options {
    fn default() -> Self {
        let kv = KvFormats::default();
        Self {
            context: None,
            kv,
            streams: 1,
            chunk: None,
            vram: None,
            cpu_layers: None,
            recent: None,
            drafter: None,
            images: None,
            lora: None,
            draft: None,
            record: true,
        }
    }
}

/// The recorded pieces of work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Work {
    /// A step of a stream.
    Step(usize),
    /// The same with a drafter.
    Noted(usize),
    /// One token of so many streams each.
    Together(usize),
    /// The drafter takes in one of these tokens, of a stream.
    Remember { row: usize, stream: usize },
    /// `k` guesses for a stream, among so many tokens.
    Guess { stream: usize, k: usize, vocabulary: usize },
    /// A pass over `k` guesses and the token before.
    Drafted { stream: usize, k: usize },
    /// Only the first `n` tokens of that pass stay.
    Keep { stream: usize, n: usize },
}

/// For passes over one token of several streams.
pub(crate) struct Together {
    /// The stream and the position of each token.
    pub rows: DevBuf,
    /// The logits after each token, and the best token.
    pub logits: DevBuf,
    pub next: DevBuf,
}

pub struct Engine {
    // they refer to the buffers below, so they go first
    graphs: RefCell<HashMap<Work, Graph>>,
    pub(crate) room: Room,
    pub(crate) together: Together,
    pub(crate) single: Scratch,
    /// The input of a step: a token and its position.
    input: DevBuf,
    pub(crate) sampler: Sampler,
    /// The token chosen after the last step, whose logits are in `single`.
    pub(crate) next: DevBuf,
    /// The stream and the number of tokens they belong to.
    pub(crate) logits_of: Option<(usize, usize)>,
    pub(crate) state: State,
    pub(crate) drafting: Option<Drafting>,
    vision: Option<Vision>,
    pub(crate) weights: Weights,
    pub(crate) gpu: Gpu,
    pub(crate) cfg: Config,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    pub(crate) kv: KvFormats,
    chunk: usize,
    record: bool,
    pub(crate) streams: Vec<Stream>,
    /// The stream of the last step, which leaves the position after it on the GPU.
    stepped: Option<usize>,
    /// The token chosen after that step, which is already the input of the next one.
    staged: Option<u32>,
}

impl Options {
    fn wishes(&self) -> Wishes {
        let &Self { context, chunk, cpu_layers, recent, .. } = self;
        // without a drafter or a wish for one, the plan is made without
        let head = if self.drafter.is_none() { Some(false) } else { self.draft.map(|n| n > 0) };
        Wishes { context, chunk, head, cpu_layers, ram: None, recent }
    }
}

/// What a model takes, or what is wrong with the options.
fn footprint<'a>(model: &'a Header, cfg: &'a Config, options: &Options) -> Result<Footprint<'a>> {
    let &Options { kv, streams, .. } = options;
    ensure!(options.chunk.is_none_or(|n| (1..=CHUNK).contains(&n)), "chunks have 1 to {CHUNK} tokens");
    ensure!((1..=FEW).contains(&streams), "{streams} streams (1 to {FEW} are supported)");
    ensure!(options.draft.is_none_or(|n| n <= MAX_DRAFT), "at most {MAX_DRAFT} tokens are guessed at once");
    ensure!(
        options.draft.is_none_or(|n| n == 0) || options.drafter.is_some(),
        "there is no model that guesses tokens beside this one; name it with --drafter"
    );
    let drafter = options.drafter.as_deref().map(Size::of).transpose()?;
    let context = options.context.unwrap_or(1);
    ensure!((1..=cfg.context_length).contains(&context), "the model's context has {} tokens", cfg.context_length);
    let experts: Vec<usize> = (0..cfg.n_layer).map(|l| expert_bytes(model, l)).collect();
    let all: usize = model.tensors.iter().map(|t| t.n_bytes as usize).sum();
    let others = all - experts.iter().sum::<usize>();
    // A token visits the looped layers several times, so they are the last to leave the GPU. Large ones go first.
    let mut order: Vec<usize> = (0..cfg.n_layer).collect();
    order.sort_by_key(|&l| (cfg.looped.contains(&l), Reverse(experts[l]), Reverse(l)));
    Ok(Footprint {
        experts,
        rest: Box::new(move |context, _, head| {
            let drafter = drafter.as_ref().filter(|_| head);
            let drafter = drafter.map_or(0, |d| d.bytes(context, streams) + history_bytes(cfg));
            others + reserve() + drafter + streams * State::bytes_per_stream(cfg, kv, context)
        }),
        ram: 0,
        chunks: vec![CHUNK],
        long_chunks: &[],
        longest: cfg.context_length,
        places: &[Place::Gpu, Place::Cpu],
        order: Some(order),
        keep_head: false,
        recent: true,
        buffer: Box::new(|_, bytes| group_bytes(cfg, bytes)),
    })
}

/// How a model is loaded with so much free memory.
pub(crate) fn plan(model: &Header, cfg: &Config, options: &Options, free: Free) -> Result<Plan> {
    let images = options.images.as_deref().map(Needs::read).transpose()?.map_or(0, |n| n.weights + n.scratch);
    let adapter = options.lora.as_deref().map(|path| lora::File::open(path, model)).transpose()?;
    let beside = images + adapter.map_or(0, |a| a.bytes());
    let vram = free.vram.min(options.vram.unwrap_or(usize::MAX)).saturating_sub(beside);
    footprint(model, cfg, options)?.plan(&options.wishes(), Free { vram, ..free })
}

impl Engine {
    /// `progress` is called with the number of layers loaded and of all layers.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = Config::from_gguf(&model)?;
        let &Options { kv, streams, .. } = options;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let gpu = crate::gpu(Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() })?;
        // On Windows an allocation past the VRAM does not fail but moves memory to RAM, and everything gets slow.
        let vram = gpu.free_vram()?.min(gpu.vram().remaining());
        let free = Free { vram, ram: beetle_core::free_ram() };
        let Plan { context, chunk, places, head, recent, .. } = plan(&model, &cfg, options, free)?;
        let mut loaded = |done| progress(done, cfg.n_layer);
        let mut weights = Weights::load(&gpu, &model, &cfg, (&places, recent), &mut loaded)?;
        let adapter = options.lora.as_deref().map(|path| lora::File::open(path, &model)).transpose()?;
        weights.adapter = adapter.map(|file| Adapter::load(&gpu, &cfg, file)).transpose()?;
        gpu.sync()?;
        let drafter = options.drafter.as_deref().filter(|_| head);
        let count = options.draft.unwrap_or(DRAFTS);
        let drafting = drafter.map(|path| Drafting::load(&gpu, path, &cfg, count, context, streams)).transpose()?;
        let encoder = options.images.as_deref();
        let vision = encoder.map(|path| Vision::load(&gpu, path, image_token(&tokenizer)?, WIDTH, Home::Vram)).transpose()?;
        let single = Scratch::new(&gpu, &cfg)?;
        Ok(Self {
            graphs: RefCell::default(),
            room: Room::new(&gpu, &cfg, &single)?,
            together: Together {
                rows: gpu.alloc(FEW * 8)?,
                logits: gpu.alloc(FEW * cfg.n_vocab * 4)?,
                next: gpu.alloc(FEW * 4)?,
            },
            single,
            input: gpu.alloc(8)?,
            sampler: Sampler::new(&gpu)?,
            next: gpu.alloc(4)?,
            logits_of: None,
            state: State::new(&gpu, &cfg, kv, context, streams)?,
            drafting,
            vision,
            weights,
            gpu,
            cfg,
            model,
            tokenizer,
            kv,
            chunk,
            record: options.record,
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

    /// The name of the LoRA adapter, if there is one.
    pub fn adapter(&self) -> Option<&str> {
        self.weights.adapter.as_ref().map(|a| a.name.as_str())
    }

    /// How images are prepared, if the encoder is loaded.
    pub fn images(&self) -> Option<&Reader> {
        self.vision.as_ref().map(|v| &v.reader)
    }

    /// Process `tokens` as the next ones of a stream: all but the last in chunks, and that as a step, after which the
    /// next one can be chosen. `reading` is called with the number of tokens done; when it returns false, the rest is
    /// left out, and so is this function's result.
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
        let (&last, before) = tokens.split_last().expect("checked above");
        let mut done = 0;
        for chunk in before.chunks(self.chunk) {
            done += chunk.len();
            if let Some(offload) = &self.weights.offload {
                offload.more.set((before.len() - done).min(self.chunk) > CPU_TOKENS);
            }
            self.read_chunk(stream, chunk, images)?;
            if !reading(done) {
                return Ok(false);
            }
        }
        self.step(stream, last)?;
        Ok(true)
    }

    /// Run the next tokens of a stream through the layers as a chunk.
    fn read_chunk(&mut self, stream: usize, tokens: &[u32], images: &[ImageRows]) -> Result<()> {
        self.leave_step();
        let start = self.streams[stream].tokens.len();
        self.room.set(&self.gpu, tokens, start)?;
        self.streams[stream].tokens.extend_from_slice(tokens);
        let pass = self.pass(stream, tokens.len(), None);
        pass.embed()?;
        for (row, values) in images.iter().filter_map(|image| image.within(start, tokens.len(), WIDTH)) {
            self.gpu.write(self.room.x.at(row * ROW), values)?;
        }
        pass.layers()?;
        self.remember(stream, self.room.first.ptr, 0, tokens.len())
    }

    /// The embeddings of the images of a prompt that are not wholly within its first `known` tokens.
    pub(crate) fn encode_images(&self, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        let new = images.iter().filter(|p| p.first + p.image.tokens() > known);
        let encode = |p: &Placed| {
            let vision = self.vision.as_ref().context("the model was loaded without its image encoder")?;
            Ok(ImageRows { first: p.first, sound: false, values: vision.encode(&self.gpu, &p.image)? })
        };
        new.map(encode).collect()
    }

    /// The logits after every one of the next tokens of the first stream, one row after the other.
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(0, tokens)?;
        let size = self.chunk.min(ALL_LOGITS);
        let logits = self.gpu.alloc(size.min(tokens.len()) * self.cfg.n_vocab * 4)?;
        let mut all = Vec::with_capacity(tokens.len() * self.cfg.n_tokens);
        for chunk in tokens.chunks(size) {
            self.read_chunk(0, chunk, &[])?;
            self.logits_after(&self.pass(0, chunk.len(), None), logits.ptr)?;
            for i in 0..chunk.len() {
                all.extend(self.gpu.read::<f32>(logits.at(i * self.cfg.n_vocab * 4), self.cfg.n_tokens)?);
            }
            self.check_cpu()?;
        }
        Ok(all)
    }

    /// Process one token as the next one of a stream.
    pub fn step(&mut self, stream: usize, token: u32) -> Result<()> {
        self.check(stream, &[token])?;
        if self.drafting.is_some() {
            return self.step_noted(stream, token);
        }
        let position = self.streams[stream].tokens.len();
        self.streams[stream].tokens.push(token);
        let staged = self.stepped == Some(stream) && self.staged == Some(token);
        if !staged {
            self.gpu.write(self.input.ptr, &[token as i32, position as i32])?;
        }
        (self.stepped, self.staged) = (Some(stream), None);
        self.logits_of = Some((stream, position + 1));
        let Self { gpu, cfg, weights, state, single: b, input, .. } = &*self;
        self.run(Work::Step(stream), || {
            Step { gpu, cfg, weights, state, b, stream, token: input.ptr }.run()?;
            // the best token and the position after it become the input of the next step
            let input = Some((input.ptr, input.at(4)));
            self.sampler.greedy(gpu, b.logits.ptr, cfg.n_tokens, self.next.ptr, input)
        })
    }

    /// The best token after the last step.
    pub fn best(&mut self) -> Result<u32> {
        let token = self.gpu.read::<u32>(self.next.ptr, 1)?[0];
        self.check_cpu()?;
        self.staged = self.stepped.map(|_| token);
        Ok(token)
    }

    /// Choose the token after the last step, which was `stream`'s, among all or only the `allowed` ones (a bit each).
    /// The logits change, unless the choice is the best one of all.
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
        let input = if self.stepped.is_some() { self.input.ptr } else { 0 };
        let logits = self.single.logits.ptr;
        self.sampler.draw(&self.gpu, logits, self.cfg.n_tokens, s, history, self.next.ptr, input)?;
        self.best()
    }

    /// The logits after the last step.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let logits = self.gpu.read(self.single.logits.ptr, self.cfg.n_tokens)?;
        self.check_cpu()?;
        Ok(logits)
    }

    /// An error if the CPU could not do its part of the passes so far, whose results have just been read.
    pub(crate) fn check_cpu(&self) -> Result<()> {
        self.weights.offload.as_ref().map_or(Ok(()), Offload::check)
    }

    /// Layers whose experts are in RAM.
    pub fn cpu_layers(&self) -> usize {
        self.weights.offload.as_ref().map_or(0, Offload::layers)
    }

    /// How many of their experts are in VRAM too, because they were used lately.
    pub fn recent_experts(&self) -> usize {
        self.weights.offload.as_ref().map_or(0, Offload::recent_experts)
    }

    pub(crate) fn check(&self, stream: usize, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(stream < self.streams.len(), "there is no stream {stream}");
        let (used, context) = (self.streams[stream].tokens.len(), self.state.positions);
        ensure!(used + tokens.len() <= context, "{} more tokens after {used} do not fit in {context}", tokens.len());
        let known = tokens.iter().all(|&t| (t as usize) < self.cfg.n_tokens);
        ensure!(known, "a token is outside the vocabulary of {}", self.cfg.n_tokens);
        Ok(())
    }

    /// Replay `work` as it was recorded the first time, or run it.
    pub(crate) fn run(&self, key: Work, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.weights.offload.as_ref().map_or(Ok(()), |offload| offload.renew(&self.gpu))?;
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

    /// The tokens in `room`: the next `n` of a stream, or one each of those in the table `streams`.
    pub(crate) fn pass(&self, stream: usize, n: usize, streams: Option<u64>) -> Chunk<'_> {
        let Self { gpu, cfg, weights, state, room: b, .. } = self;
        let taps = self.drafting.as_ref().map(|d| d.drafter.taps());
        Chunk { gpu, cfg, weights, state, b, n, stream, streams, history: None, taps }
    }

    /// The logits after every token of a pass.
    pub(crate) fn logits_after(&self, pass: &Chunk, logits: u64) -> Result<()> {
        pass.head(0, pass.n, logits)?;
        (0..pass.n).try_for_each(|i| soft_cap(&self.gpu, &self.cfg, logits + (i * self.cfg.n_vocab * 4) as u64))
    }

    /// Something else than a step is about to run.
    pub(crate) fn leave_step(&mut self) {
        (self.stepped, self.staged, self.logits_of) = (None, None, None);
    }
}

/// VRAM to leave free for what does not grow with the context: the room for a chunk, the scratch, the recorded passes
/// and what Windows needs to not move memory out to RAM.
fn reserve() -> usize {
    let fixed = if cfg!(windows) { 1400 } else { 760 };
    fixed * MIB
}
