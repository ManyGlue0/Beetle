//! A loaded model: its buffers, and the passes over tokens. What the streams do with them is in `stream`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::sampling::{Sampling, sample_allowed};
use beetle_core::{Gguf, Header, Lora, Tokenizer};
use beetle_cuda::kv::KvFormats;
use beetle_cuda::landing::Landing;
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{DevBuf, Gpu, Graph, Limits};
use beetle_runtime::{ChatFormat, Free, ImageEncoder, ImageRows, Place, Placed, Plan, Readers};
use beetle_store::{Buffered, Profile};
use beetle_vision::{Encoder, Home, Placeholders, Senses};

use crate::SHORT;
use crate::draft::{Drafting, PassRows};
use crate::load::Loader;
use crate::offload::{Homes, Offload, expert_names};
use crate::network::{Config, DrafterShape, Network, Shape};
use crate::pass::{Pass, Tokens};
use crate::plan::{Options, largest_outside, plan};
use crate::speech::Marks;
use crate::state::{Rooms, Scratch, Slots, State};
use crate::stream::Stream;

const F32: usize = size_of::<f32>();
/// The file beside a model with the experts that were used, if they are read from the disk.
const HOT: &str = "hot-experts.txt";
/// Tokens whose logits are computed at once when all are wanted.
const ALL_LOGITS: usize = 64;

/// The recorded pieces of work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Work {
    /// One token of a stream.
    Step(usize),
    /// A moment of its speech, which takes the place of a token.
    Hear(usize),
    /// The next moment of a stream's speech.
    Speak(usize),
    /// One token of so many streams each.
    Together(usize),
    /// Guesses among the first tokens of the vocabulary, after so many tokens that the drafter has not read.
    Draft { stream: usize, rows: usize, vocabulary: usize },
    /// The guess after `i` others, from the last of them.
    DraftMore { stream: usize, i: usize, vocabulary: usize },
    /// Reading so many tokens of the last pass into the drafter's memory.
    DraftRead { stream: usize, rows: usize },
    /// So many guesses at once.
    DraftBlock { stream: usize, n: usize, vocabulary: usize },
    /// So many guesses among the first tokens of the vocabulary, one after the other.
    DraftChain { stream: usize, n: usize, vocabulary: usize },
    /// A pass over so many tokens of a stream that can be taken back.
    Check { stream: usize, t: usize },
    /// Taking drafts back: only the first `n` tokens of a pass stay.
    Keep { stream: usize, n: usize },
}

/// For passes over a few tokens, of one stream or several.
pub struct Short {
    pub scratch: Scratch,
    /// The row table of the pass.
    pub rows: DevBuf,
    /// The logits after each token, and the best token.
    pub logits: DevBuf,
    pub next: DevBuf,
}

pub struct Engine<N: Network> {
    // they refer to the buffers below, so they go first
    graphs: RefCell<HashMap<Work, Graph>>,
    pub(crate) batch: Option<Scratch>,
    pub(crate) short: Short,
    pub(crate) single: Scratch,
    pub(crate) drafting: Option<Drafting<N>>,
    pub(crate) sampler: Sampler,
    /// The layers whose feed-forward blocks stay in RAM.
    pub(crate) offload: Option<Offload>,
    /// The experts, if they stay on the disk.
    pub(crate) disk: Option<Buffered>,
    /// The file for which of them were used, if that is to be kept.
    learned: Option<PathBuf>,
    /// The logits of the last prompt or step, and the token chosen from them.
    pub(crate) logits: DevBuf,
    pub(crate) next: DevBuf,
    /// The stream and the number of tokens they belong to.
    pub(crate) logits_of: Option<(usize, usize)>,
    /// The output that the logits are made from, if the model can speak.
    pub(crate) hidden: Option<DevBuf>,
    pub(crate) state: State,
    pub(crate) net: N,
    pub(crate) senses: Option<Senses>,
    pub(crate) marks: Option<Marks>,
    pub(crate) gpu: Gpu,
    cfg: N::Config,
    pub(crate) shape: Shape,
    /// Of the drafter that is loaded.
    drafter: Option<DrafterShape>,
    model: Gguf,
    tokenizer: Arc<Tokenizer>,
    /// The name of the LoRA adapter, if there is one.
    adapted_by: Option<String>,
    /// The token that starts the reasoning, if the model has one for it.
    pub(crate) think: Option<u32>,
    chunk: usize,
    record: bool,
    pub(crate) streams: Vec<Stream>,
    /// The stream of the last step, which leaves the position after it on the GPU.
    stepped: Option<usize>,
    /// The token chosen after that step, which is already the input of the next one.
    staged: Option<u32>,
}

/// The image encoder in a file, alone on the GPU.
pub fn image_encoder<N: Network>(model: &Header, path: &Path) -> Result<Box<dyn ImageEncoder>> {
    let shape = N::Config::from_gguf(model)?.shape(KvFormats::default());
    let gpu = N::gpu(Limits::default())?;
    let senses = encoder::<N>(&gpu, path, &Tokenizer::from_gguf(model)?, shape.width, Home::Vram)?;
    Ok(Box::new(Encoder { senses, gpu }))
}

/// The encoders of images and sound in a file, for a model of the family with embeddings of `width` values.
fn encoder<N: Network>(gpu: &Gpu, path: &Path, tokenizer: &Tokenizer, width: usize, home: Home) -> Result<Senses> {
    ensure!(!N::IMAGE.is_empty(), "this family takes no images");
    let [image, sound] = [N::IMAGE, N::SOUND].map(|names| names.iter().find_map(|token| tokenizer.id(token)));
    ensure!(image.is_some() || sound.is_some(), "the tokenizer has none of {:?} and {:?}", N::IMAGE, N::SOUND);
    let speech = marks::<N>(tokenizer).map(|marks| marks.moment);
    Senses::load(gpu, path, Placeholders { image, sound, speech }, width, home)
}

/// The tokens around speech, if the family speaks and the model has them all.
fn marks<N: Network>(tokenizer: &Tokenizer) -> Option<Marks> {
    let names = N::SPEECH?;
    Some(Marks {
        moment: names.moment.iter().find_map(|name| tokenizer.id(name))?,
        start: tokenizer.id(names.start)?,
        mixed: tokenizer.id(names.mixed)?,
        text_end: tokenizer.id(names.text_end)?,
        turns: names.turns,
    })
}

impl<N: Network> Engine<N> {
    /// `progress` is called with the number of layers loaded and of all layers.
    pub fn load(model: Gguf, options: &Options, progress: &mut dyn FnMut(usize, usize)) -> Result<Self> {
        let cfg = N::Config::from_gguf(&model)?;
        let shape = cfg.shape(options.kv);
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model)?);
        let gpu = N::gpu(Limits { vram: options.vram.unwrap_or(usize::MAX), ..Limits::default() })?;
        let free = Free { vram: gpu.free_vram()?, ram: beetle_core::free_ram() };
        let plan = plan::<N>(&model, &cfg, options, free)?;
        let Plan { context, chunk, head, encoder_in_ram, places, cache, recent, .. } = plan;
        let drafter = N::drafter_shape(&model, &cfg, options)?.filter(|_| head);

        let home = if encoder_in_ram > 0 { Home::Ram } else { Home::Vram };
        let senses = options.images.as_ref().map(|path| encoder::<N>(&gpu, path, &tokenizer, shape.width, home));
        let senses = senses.transpose()?;
        let marks = marks::<N>(&tokenizer).filter(|_| senses.as_ref().is_some_and(|s| s.speaking.is_some()));
        let mut loader = Loader::new(&gpu, &model);
        let adapter = options.lora.as_ref().map(|path| Lora::open(path, &model)).transpose()?;
        let adapted_by = adapter.as_ref().map(|a| a.name.clone());
        let short = SHORT.max(1 + options.drafts(drafter.as_ref()));
        if let Some(adapter) = adapter {
            loader.adapt(adapter, chunk.max(short))?;
        }
        let bytes = largest_outside(&model, &places);
        loader.homes = bytes.map(|bytes| Homes::new(&gpu, places, bytes, recent)).transpose()?;
        let net = N::load(&loader, &cfg, &mut |done| progress(done, shape.layers.len()))?;
        let (offload, on_disk) = match loader.homes.take() {
            Some(homes) if homes.places.contains(&Place::Disk) => (None, Some(homes)),
            homes => (homes.map(|homes| Offload::new(&gpu, homes, short)).transpose()?, None),
        };
        let most = options.drafts(drafter.as_ref());
        let (head, rooms) = (drafter.as_ref(), Rooms::new(context, chunk.max(short)));
        let state = State::new(&gpu, &model, &shape, head, options.kv, rooms, options.streams, cfg.by_position())?;
        let drafting = head.map(|d| {
            let drafter = N::drafter(&loader, &cfg, options)?;
            let (slots, drafts) = (Slots::new(&gpu, &state, most)?, gpu.alloc(short * 4)?);
            let landing = if d.check > 0.0 { Some((Landing::new(&gpu, short)?, d.check)) } else { None };
            let counts = match options.drafts {
                Some(_) => vec![most],
                None if d.counts.is_empty() => (1..=most).collect(),
                None => d.counts.clone(),
            };
            anyhow::Ok(Drafting { drafter, most, counts, pass: d.pass, slots, drafts, landing })
        });
        let drafting = drafting.transpose()?;
        loader.check_adapter(&shape)?;
        let short = Short {
            scratch: Scratch::new(&gpu, &cfg, &shape, head, short)?,
            rows: gpu.alloc(SHORT * 8)?,
            logits: gpu.alloc(short * shape.vocab * F32)?,
            next: gpu.alloc(short * 4)?,
        };
        let single = Scratch::new(&gpu, &cfg, &shape, head, 1)?;
        let hot = model.paths[0].with_file_name(HOT);
        let disk = on_disk.map(|homes| {
            let profile = Profile::load(&hot)?;
            let [vram, ram] = [cache[0].min(options.stream.unwrap_or(usize::MAX)), cache[1]];
            let config = beetle_store::Config { vram, ram, readers: options.readers, profile };
            let names = expert_names(&model).context("experts on the disk of a model without any")?;
            Buffered::new(&gpu, &model, &names, homes.on_disk.into_inner(), homes.buffer, config)
        });
        let disk = disk.transpose()?;
        Ok(Self {
            graphs: RefCell::default(),
            batch: None,
            short,
            single,
            drafting,
            sampler: Sampler::new(&gpu)?,
            offload,
            // the choices are read back during a pass, which a recorded one cannot do
            record: options.record && disk.is_none(),
            learned: Some(hot).filter(|_| options.learn && disk.is_some()),
            disk,
            logits: gpu.alloc(shape.vocab * F32)?,
            next: gpu.alloc(4)?,
            logits_of: None,
            hidden: marks.map(|_| gpu.alloc(shape.width * F32)).transpose()?,
            state,
            net,
            senses,
            marks,
            gpu,
            cfg,
            shape,
            drafter,
            model,
            adapted_by,
            think: tokenizer.id("<think>"),
            tokenizer,
            chunk,
            streams: (0..options.streams).map(|_| Stream::default()).collect(),
            stepped: None,
            staged: None,
        })
    }

    /// How many layers have their feed-forward blocks in RAM.
    pub fn cpu_layers(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.kept.count())
    }

    /// How many experts of those layers have room in VRAM, for the ones used lately.
    pub fn recent_experts(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.kept.recent_experts())
    }

    /// Keep which experts were used, so that the next run starts with the right ones in memory.
    pub(crate) fn remember(&self) -> Result<()> {
        match (&self.learned, &self.disk) {
            (Some(path), Some(disk)) => disk.store().profile().save(path),
            _ => Ok(()),
        }
    }

    pub fn config(&self) -> &N::Config {
        &self.cfg
    }

    pub fn net(&self) -> &N {
        &self.net
    }

    pub fn state(&self) -> &State {
        &self.state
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
    pub fn adapted_by(&self) -> Option<&str> {
        self.adapted_by.as_deref()
    }

    /// Most tokens drafted per pass.
    pub fn drafts(&self) -> usize {
        self.drafting.as_ref().map_or(0, |d| d.most)
    }

    pub fn chat(&self) -> Result<Arc<dyn ChatFormat>> {
        N::chat(&self.model, self.tokenizer.clone(), self.senses.as_ref())
    }

    /// How images and sounds are prepared, if the encoders are loaded.
    pub fn readers(&self) -> Readers<'_> {
        self.senses.as_ref().map_or(Readers::default(), Senses::readers)
    }

    // for drafters

    /// The scratches of passes over one token, and over a few.
    pub fn single(&self) -> &Scratch {
        &self.single
    }

    pub fn short(&self) -> &Short {
        &self.short
    }

    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    /// Where the drafts go from number `i` on.
    pub fn drafts_at(&self, i: usize) -> u64 {
        self.drafting.as_ref().expect("no drafter").drafts.at(i * 4)
    }

    /// Where the drafter writes how sure it is of draft `i` if those before it are right, as an f32; 0 if nobody asks.
    pub fn chance_at(&self, i: usize) -> u64 {
        let landing = self.drafting.as_ref().and_then(|d| d.landing.as_ref());
        landing.map_or(0, |(landing, _)| landing.chances.at(i * 4))
    }

    /// The tokens read of a stream.
    pub fn read(&self, stream: usize) -> &[u32] {
        &self.streams[stream].tokens
    }

    /// How many of the first tokens of the vocabulary are worth guessing from.
    pub fn vocabulary(&self, stream: usize) -> usize {
        self.streams[stream].rarity.vocabulary(self.shape.vocab)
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
        while done < tokens.len() {
            let chunk = &tokens[done..self.end_of_chunk(stream, tokens, done, chunk, images)];
            self.streams[stream].add(chunk);
            done += chunk.len();
            if let Some(offload) = &self.offload {
                offload.kept.more.set(offload.copies((tokens.len() - done).min(chunk.len())));
            }
            let last = done == tokens.len();
            self.read_chunk(stream, chunk.len(), images, last)?;
            if !last && !reading(done) {
                return Ok(false);
            }
        }
        self.logits_of = Some((stream, self.streams[stream].tokens.len()));
        Ok(true)
    }

    /// Where a chunk of up to `chunk` tokens after the first `done` ends: not in an image that has to be whole.
    fn end_of_chunk(
        &self,
        stream: usize,
        tokens: &[u32],
        done: usize,
        chunk: usize,
        images: &[ImageRows],
    ) -> usize {
        let end = (done + chunk).min(tokens.len());
        if !self.net.images_whole() {
            return end;
        }
        // positions of the stream
        let start = self.streams[stream].tokens.len();
        let last = start + end - done;
        let splits = |image: &&ImageRows| !image.sound && image.first < last && image.end(self.shape.width) > last;
        let cut = images.iter().find(splits).filter(|image| image.first > start);
        cut.map_or(end, |image| done + image.first - start)
    }

    /// The last `n` tokens of a stream as a chunk, for the drafter too. `last`: with logits.
    fn read_chunk(&self, stream: usize, n: usize, images: &[ImageRows], last: bool) -> Result<()> {
        let remembering = self.shape.remembering();
        let only_last = remembering < self.shape.layers.len()
            && self.drafting.as_ref().is_none_or(|d| !d.drafter.reads_all());
        let pass = if only_last {
            let pass = self.last_as_chunk(stream, n, images)?;
            pass.layers_until(remembering)?;
            if !last {
                return Ok(());
            }
            self.settle_weights(1)?;
            let b = &self.single;
            self.gpu.write(b.position.ptr, &[self.streams[stream].tokens.len() as i32 - 1])?;
            let next = Tokens::Next { stream, first: None, slots: None };
            let one = Pass { from: remembering, ..self.pass(b, 1, next) };
            pass.last_goes_on(&one)?;
            one
        } else {
            self.run_last(stream, n, images)?
        };
        let n = pass.t;
        if self.drafting.is_none() && !last {
            return Ok(());
        }
        if let Some(d) = &self.drafting {
            pass.finish()?;
            if last {
                pass.logits_of(n - 1, self.logits.ptr)?;
            }
            d.drafter.read(self, stream, &pass)?;
        } else {
            pass.last_logits(self.logits.ptr)?;
            self.keep_output(pass.b)?;
        }
        if last {
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.shape.vocab, self.next.ptr, None)?;
        }
        Ok(())
    }

    /// `prefill` of the first stream that returns the logits after every token, one row after the other.
    pub fn prefill_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.check(0, tokens)?;
        self.leave_step();
        let (n, rows) = (self.shape.vocab, self.chunk.min(ALL_LOGITS).min(tokens.len()));
        self.ensure_batch(rows)?;
        let logits = self.gpu.alloc(rows * n * F32)?;
        let mut all = Vec::with_capacity(tokens.len() * n);
        for chunk in tokens.chunks(rows) {
            self.streams[0].add(chunk);
            self.run_last(0, chunk.len(), &[])?.all_logits(logits.ptr)?;
            all.extend(self.gpu.read::<f32>(logits.ptr, chunk.len() * n)?);
        }
        Ok(all)
    }

    /// After `Pass::last_logits`: keep the output they are made from.
    fn keep_output(&self, b: &Scratch) -> Result<()> {
        self.hidden.as_ref().map_or(Ok(()), |hidden| self.gpu.copy(hidden.ptr, b.x.ptr, hidden.bytes))
    }

    /// Process one token as the next one of a stream.
    pub fn step(&mut self, stream: usize, token: u32) -> Result<()> {
        self.check(stream, &[token])?;
        let position = self.streams[stream].tokens.len();
        self.streams[stream].add(&[token]);
        let staged = self.stepped == Some(stream) && self.staged == Some(token);
        if !staged {
            self.gpu.write(self.single.tokens.ptr, &[token])?;
            self.gpu.write(self.single.position.ptr, &[position as i32])?;
        }
        (self.stepped, self.staged) = (Some(stream), None);
        self.logits_of = Some((stream, position + 1));
        self.run_step(Work::Step(stream), stream, 0)
    }

    /// The same for the last moment of its speech, which `token` stands for.
    pub(crate) fn step_speech(&mut self, stream: usize, token: u32) -> Result<()> {
        self.check(stream, &[token])?;
        let position = self.streams[stream].tokens.len();
        self.streams[stream].add(&[token]);
        self.gpu.write(self.single.position.ptr, &[position as i32])?;
        (self.stepped, self.staged) = (Some(stream), None);
        self.logits_of = Some((stream, position + 1));
        let row = self.said_row(stream)?;
        self.run_step(Work::Hear(stream), stream, row)
    }

    /// `row`: where the embedding is, if it is not that of the token.
    fn run_step(&self, work: Work, stream: usize, row: u64) -> Result<()> {
        self.run(work, || {
            let b = &self.single;
            let pass = self.pass(b, 1, Tokens::Next { stream, first: None, slots: None });
            Pass { row, ..pass }.layers()?;
            pass.last_logits(self.logits.ptr)?;
            self.keep_output(b)?;
            if let Some(d) = &self.drafting {
                d.drafter.after(self, stream, PassRows { b, first: 0, n: 1, position: b.position.ptr })?;
            }
            // the best token and the position after it become the input of the next step
            let input = Some((b.tokens.ptr, b.position.ptr));
            self.sampler.greedy(&self.gpu, self.logits.ptr, self.shape.vocab, self.next.ptr, input)
        })
    }

    /// The best token after the last prompt or step.
    fn best(&mut self) -> Result<u32> {
        let token = self.gpu.read::<u32>(self.next.ptr, 1)?[0];
        self.check_cpu()?;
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
        self.sampler.draw(&self.gpu, self.logits.ptr, self.shape.vocab, s, history, self.next.ptr, input)?;
        self.best()
    }

    /// The logits after the last prompt or step.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let logits = self.gpu.read(self.logits.ptr, self.shape.vocab)?;
        self.check_cpu()?;
        Ok(logits)
    }

    pub(crate) fn check(&self, stream: usize, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(stream < self.streams.len(), "there is no stream {stream}");
        let (used, context) = (self.streams[stream].tokens.len(), self.state.rooms.positions);
        ensure!(used + tokens.len() <= context, "{} more tokens after {used} do not fit in {context}", tokens.len());
        let known = tokens.iter().all(|&t| (t as usize) < self.shape.vocab);
        ensure!(known, "a token is outside the vocabulary of {}", self.shape.vocab);
        Ok(())
    }

    /// Replay `work` as it was recorded the first time, or run it.
    pub fn run(&self, key: Work, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.settle_weights(1)?;
        if !self.record || self.gpu.profiling() {
            work()?;
            return self.renew_weights();
        }
        if let Some(graph) = self.graphs.borrow().get(&key) {
            self.gpu.replay(graph)?;
            return self.renew_weights();
        }
        let graph = self.gpu.record(work).with_context(|| format!("recording {key:?}"))?;
        self.gpu.replay(&graph)?;
        self.graphs.borrow_mut().insert(key, graph);
        self.renew_weights()
    }

    /// After a pass over a few tokens was queued: change which experts are in VRAM for the next one, while the GPU is
    /// busy with it.
    fn renew_weights(&self) -> Result<()> {
        self.offload.as_ref().map_or(Ok(()), |o| o.kept.renew(&self.gpu))
    }

    /// Before a pass over `t` tokens: have the weights in VRAM that it expects there.
    pub(crate) fn settle_weights(&self, t: usize) -> Result<()> {
        self.offload.as_ref().map_or(Ok(()), |o| o.settle(&self.gpu, t))
    }

    /// An error if the CPU's part of a pass failed.
    pub(crate) fn check_cpu(&self) -> Result<()> {
        self.offload.as_ref().map_or(Ok(()), Offload::check)
    }

    pub fn pass<'a>(&'a self, b: &'a Scratch, t: usize, rows: Tokens<'a>) -> Pass<'a, N> {
        let eps = self.net.trunk().eps;
        let (gpu, net, state, width) = (&self.gpu, &self.net, &self.state, self.shape.width);
        let (offload, disk) = (self.offload.as_ref(), self.disk.as_ref());
        let images = &[];
        Pass { gpu, net, state, b, t, width, rows, eps, row: 0, images, offload, disk, sets: None, ends: 0, from: 0 }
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
        let senses = self.senses.as_ref().context("the model was loaded without its encoder")?;
        // the encoder's scratch takes the place of the one for chunks
        self.batch = None;
        self.gpu.sync()?;
        let rows = senses.encode_new(&self.gpu, images, known)?;
        self.gpu.sync()?;
        Ok(rows)
    }

    /// Make room for chunks of `tokens`.
    pub(crate) fn ensure_batch(&mut self, tokens: usize) -> Result<()> {
        // a scratch for one token would select the kernels for decoding
        let cap = tokens.max(2);
        if self.batch.as_ref().is_none_or(|b| b.cap < cap) {
            self.batch = None;
            self.batch = Some(Scratch::new(&self.gpu, &self.cfg, &self.shape, self.drafter.as_ref(), cap)?);
        }
        Ok(())
    }

    /// Run the last `n` tokens of a stream through the layers as a chunk.
    fn run_last<'a>(&'a self, stream: usize, n: usize, images: &'a [ImageRows]) -> Result<Pass<'a, N>> {
        let pass = self.last_as_chunk(stream, n, images)?;
        pass.layers()?;
        Ok(pass)
    }

    /// The pass for that.
    fn last_as_chunk<'a>(&'a self, stream: usize, n: usize, images: &'a [ImageRows]) -> Result<Pass<'a, N>> {
        let tokens = &self.streams[stream].tokens;
        let first = tokens.len() - n;
        let b = self.batch.as_ref().expect("no room for a chunk");
        self.settle_weights(n)?;
        self.gpu.write(b.tokens.ptr, &tokens[first..])?;
        self.gpu.write(b.position.ptr, &[first as i32])?;
        let ends = if self.net.images_whole() { self.ends(b, first..first + n, images)? } else { 0 };
        let rows = Tokens::Next { stream, first: Some(first), slots: None };
        Ok(Pass { images, ends, ..self.pass(b, n, rows) })
    }

    /// How far the tokens at these positions see (`Pass::ends`), if there are images among them.
    fn ends(&self, b: &Scratch, positions: Range<usize>, images: &[ImageRows]) -> Result<u64> {
        let mut ends: Vec<i32> = positions.clone().map(|p| p as i32).collect();
        let mut any = false;
        for image in images.iter().filter(|image| !image.sound) {
            let from = image.first.max(positions.start);
            let to = image.end(self.shape.width).min(positions.end);
            for p in from..to {
                ends[p - positions.start] = to as i32 - 1;
                any = true;
            }
        }
        if any {
            self.gpu.write(b.ends.ptr, &ends)?;
        }
        Ok(if any { b.ends.ptr } else { 0 })
    }
}
