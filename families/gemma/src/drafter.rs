//! The drafter Google made for each model (`gemma4-assistant`): four small layers that read the keys and values the
//! model remembers, and remember nothing themselves. It guesses one token after the other from the last one and the
//! model's output before it, and then from its own. All of them are as if at the position of the first.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use beetle_core::{Gguf, Header, codecs};
use beetle_cuda::attention::{self, Attention, Cache, Cells, Heads, Places, SPAN};
use beetle_cuda::ops::{self, Matrix};
use beetle_cuda::{DevBuf, Gpu, args};
use beetle_engine::{
    After, Config as _, Drafter, DrafterShape, Engine, FeedForward, Gating, Kept, Loader, Memory, Pass, PassRows,
    Tokens, Trunk, Work, room,
};

use crate::config::{Config, Numbers};
use crate::model::Model;

const ARCHITECTURE: &str = "gemma4-assistant";
const F32: usize = size_of::<f32>();
/// Most drafts, and how many there are if nothing is said.
const MOST: usize = 15;
const USUAL: usize = 7;
/// How long a pass takes without drafts, in units of what each draft adds.
const PASS: f32 = 6.0;

/// The numbers of a drafter.
struct Sizes {
    width: usize,
    eps: f32,
    layers: Vec<Layer>,
}

#[derive(Clone, Copy)]
struct Layer {
    /// The layer of the model whose keys and values it reads.
    source: usize,
    window: usize,
    heads: Heads,
    n_ff: usize,
}

impl Sizes {
    fn from_gguf(m: &Header, model: &Config) -> Result<Self> {
        ensure!(m.arch()? == ARCHITECTURE, "the drafter is not a {ARCHITECTURE} model");
        let count = m.u64(&format!("{ARCHITECTURE}.block_count"))? as usize;
        ensure!((1..=64).contains(&count), "{count} layers");
        let n = Numbers { file: m, arch: ARCHITECTURE, count };
        let of = n.int("embedding_length_out")?;
        ensure!(of == model.n_embd, "a drafter for {of} values, where the model has {}", model.n_embd);
        let width = n.int("embedding_length")?;
        ensure!(width > 0 && width % 128 == 0 && width <= model.n_embd, "a drafter {width} values wide");
        let vocab = m.require("token_embd.weight")?.n_rows();
        ensure!(vocab == model.n_vocab, "a drafter with {vocab} tokens, where the model has {}", model.n_vocab);
        let (heads, n_ff) = (n.heads()?, n.each("feed_forward_length")?);
        let layer = |(window, n_ff): (usize, usize)| {
            let windowed = window > 0;
            let source = model.last_like(windowed).context("the model has no layer like one of the drafter's")?;
            let (own, theirs) = (heads[windowed as usize], model.heads_of(source));
            let same = own.size == theirs.size && window == model.layers[source].window;
            ensure!(same, "the drafter's attention is not like the model's");
            let heads = Heads { kv: theirs.kv, ..own };
            heads.check()?;
            ensure!(n_ff > 0 && n_ff % 128 == 0 && n_ff <= 1 << 16, "feed-forward size {n_ff}");
            Ok(Layer { source, window, heads, n_ff })
        };
        let layers = n.windows()?.into_iter().zip(n_ff).map(layer).collect::<Result<_>>()?;
        Ok(Self { width, eps: n.float("attention.layer_norm_rms_epsilon")?, layers })
    }

    /// Its input, the attention's parts and the feed-forward block's.
    fn scratch(&self, model: &Config) -> Vec<Vec<usize>> {
        let mut attention = [0; 7];
        for Layer { heads, .. } in &self.layers {
            let parts = heads.scratch(attention::MOST_CHUNKS);
            attention.iter_mut().zip(parts).for_each(|(most, n)| *most = n.max(*most));
        }
        let ff = self.layers.iter().map(|layer| layer.n_ff).max().unwrap_or(0);
        vec![vec![2 * model.n_embd], attention.to_vec(), vec![2 * ff, ff]]
    }
}

/// How the planner sees the drafter in a file.
pub fn shape(path: &Path, model: &Config) -> Result<DrafterShape> {
    let file = Header::read(path)?;
    let sizes = Sizes::from_gguf(&file, model).with_context(|| path.display().to_string())?;
    Ok(DrafterShape {
        vram: room(file.tensors.iter()),
        memory: vec![Memory::Changing(model.n_embd * F32)],
        scratch: sizes.scratch(model),
        single: true,
        most: MOST,
        usual: USUAL,
        pass: PASS,
        ..DrafterShape::default()
    })
}

/// Whether a file with this name, in lower case, has a drafter.
pub fn named(name: &str) -> bool {
    ["mtp", "assistant"].iter().any(|word| name.contains(word)) && name.ends_with(".gguf")
}

/// The drafter for a model in the file `path`, if there is one beside it.
pub fn beside(path: &Path, model: &Header) -> Option<PathBuf> {
    let model = Config::from_gguf(model).ok()?;
    beetle_runtime::beside(path, |path, name| {
        let fits = || Header::read(path).is_ok_and(|file| Sizes::from_gguf(&file, &model).is_ok());
        (named(name) && fits()).then(|| name.to_owned())
    })
}

pub struct Assistant {
    sizes: Sizes,
    /// Its own embeddings are only its output matrix: it reads tokens with the model's.
    trunk: Trunk,
    /// From a token's embedding and the output before it to its own width, and back to an output.
    input: Matrix,
    output: Matrix,
    layers: Vec<Weights>,
    /// The output before the next token.
    before: DevBuf,
    /// The position before that of the drafts: the last one there are keys and values for.
    last: DevBuf,
    /// Which cells it reads, with a window and without.
    spans: DevBuf,
    logits: DevBuf,
}

struct Weights {
    norm: DevBuf,
    attention: Attention,
    after_attention: DevBuf,
    norm_ff: DevBuf,
    ff: FeedForward,
    after_ff: DevBuf,
    scale: f32,
}

impl Assistant {
    pub fn load(gpu: &Gpu, path: &Path, model: &Config) -> Result<Self> {
        let file = Gguf::open(path)?;
        Self::read(gpu, &file, model).with_context(|| path.display().to_string())
    }

    fn read(gpu: &Gpu, file: &Gguf, model: &Config) -> Result<Self> {
        let sizes = Sizes::from_gguf(file, model)?;
        let (loader, d) = (Loader::new(gpu, file), sizes.width);
        let layer = |(l, of): (usize, &Layer)| {
            let name = |s: &str| format!("blk.{l}.{s}.weight");
            let norm = |s: &str| loader.vector(&name(s), d);
            let mut attention = loader.attention_with(l, d, of.heads)?;
            (attention.k, attention.v) = (None, None);
            let scale = file.require(&name("layer_output_scale"))?;
            Ok(Weights {
                norm: norm("attn_norm")?,
                attention,
                after_attention: norm("post_attention_norm")?,
                norm_ff: norm("ffn_norm")?,
                ff: loader.feed_forward(l, d, of.n_ff, Gating::Gelu)?,
                after_ff: norm("post_ffw_norm")?,
                scale: codecs::dequant_row(scale.ty.id(), file.data(scale), 1)[0],
            })
        };
        // names of before and after the format settled
        let names = ["nextn.pre_projection.weight", "blk.0.nextn.pre_projection.weight"];
        let input = names.iter().find(|name| file.tensor(name).is_some()).unwrap_or(&names[0]);
        Ok(Self {
            trunk: loader.trunk(model.n_vocab, d, sizes.eps)?,
            input: loader.matrix(input, d, 2 * model.n_embd)?,
            output: loader.matrix("nextn.post_projection.weight", model.n_embd, d)?,
            layers: sizes.layers.iter().enumerate().map(layer).collect::<Result<_>>()?,
            before: gpu.alloc(model.n_embd * F32)?,
            last: gpu.alloc(size_of::<i32>())?,
            spans: gpu.alloc(2 * SPAN)?,
            logits: gpu.alloc(model.n_vocab * F32)?,
            sizes,
        })
    }

    /// Where the model's output at a stream's last token is kept, and its size.
    fn kept(&self, e: &Engine<Model>, stream: usize) -> (u64, usize) {
        let Kept { all, .. } = &e.state().drafter[0];
        (all.of(stream), all.part)
    }

    /// Guess number `i`, after the token in the scratch for one: among the first tokens of the vocabulary.
    fn guess(&self, e: &Engine<Model>, stream: usize, i: usize, vocabulary: usize) -> Result<()> {
        let (b, gpu, d, model) = (e.single(), e.gpu(), self.sizes.width, e.net());
        let next = Tokens::Next { stream, first: None, slots: None };
        let p = Pass { width: d, eps: self.sizes.eps, ..e.pass(b, 1, next) };
        let (step, q) = (p.step(), b.q8.q8());
        let [x] = *b.drafter_list(0) else { unreachable!("one buffer") };
        let wide = model.config().n_embd;
        ops::gather_rows(gpu, beetle_engine::Network::trunk(model).embeddings(), b.tokens.ptr, 1, b.y.ptr)?;
        gpu.launch("gm_draft_input", (2 * wide).div_ceil(256), 256, args![
            b.y.ptr, (wide as f32).sqrt(), self.before.ptr, x, q.values, q.scales, wide as i32,
        ])?;
        step.products(x, &[(&self.input, b.h.ptr)])?;

        let m = b.drafter_list(1);
        let mut after = After::Nothing;
        for (of, w) in self.sizes.layers.iter().zip(&self.layers) {
            p.norm(&w.norm, 0, 1, after)?;
            let (cells, ring) = e.state().rooms.cells(of.window);
            let [k, v] = &e.state().layers[of.source][..] else { unreachable!("keys and values") };
            let cache = Cache { k: &k.all, v: &v.all, formats: e.state().kv, cells, ring };
            let m = attention::Scratch::new(m, attention::chunks(gpu, of.heads.kv, 1));
            let rope = &e.state().ropes[(of.window > 0) as usize].all;
            step.products(b.x.ptr, &step.attention_in(&w.attention, of.heads, &m))?;
            step.remember(&w.attention, of.heads, cache, Places { position: b.position.ptr, rope }, &m)?;
            step.attend(&w.attention, of.heads, cache, Cells::Spans(self.spans(of.window)), &m, b.y.ptr)?;
            p.norm(&w.norm_ff, 0, 1, After::AddNormed { w: &w.after_attention, eps: self.sizes.eps, scale: 1.0 })?;
            p.feed_forward(&w.ff, b.drafter_list(2))?;
            after = After::AddNormed { w: &w.after_ff, eps: self.sizes.eps, scale: w.scale };
        }
        p.norm(&self.trunk.norm, 0, 1, after)?;
        ops::matvec(gpu, &self.trunk.output.rows(0, vocabulary), b.x.ptr, q, self.logits.ptr, false)?;
        step.products(b.x.ptr, &[(&self.output, self.before.ptr)])?;
        let input = Some((b.tokens.ptr, 0));
        e.sampler().greedy_sure(gpu, self.logits.ptr, vocabulary, e.drafts_at(i), input, e.chance_at(i))
    }

    fn spans(&self, window: usize) -> u64 {
        self.spans.at(if window > 0 { SPAN } else { 0 })
    }
}

impl Drafter<Model> for Assistant {
    fn reads_all(&self) -> bool {
        false
    }

    fn read(&self, e: &Engine<Model>, stream: usize, pass: &Pass<Model>) -> Result<()> {
        let (kept, size) = self.kept(e, stream);
        e.gpu().copy(kept, pass.b.x.at((pass.t - 1) * size), size)
    }

    fn after(&self, e: &Engine<Model>, stream: usize, rows: PassRows) -> Result<()> {
        let (kept, size) = self.kept(e, stream);
        e.gpu().copy(kept, rows.b.x.at((rows.first + rows.n - 1) * size), size)
    }

    fn draft(&self, e: &Engine<Model>, stream: usize, rows: &[u32], n: usize, fresh: bool) -> Result<()> {
        let (gpu, b, t) = (e.gpu(), e.single(), rows.len());
        let (kept, size) = self.kept(e, stream);
        gpu.copy(self.before.ptr, if fresh { kept } else { e.short().scratch.x.at((t - 1) * size) }, size)?;
        let position = e.read(stream).len() as i32;
        gpu.write(b.tokens.ptr, &rows[t - 1..])?;
        gpu.write(b.position.ptr, &[position])?;
        gpu.write(self.last.ptr, &[position - 1])?;
        let vocabulary = e.vocabulary(stream);
        e.run(Work::DraftChain { stream, n, vocabulary }, || {
            let step = e.pass(b, 1, Tokens::Next { stream, first: None, slots: None });
            for window in [0, self.sizes.layers.iter().map(|layer| layer.window).max().unwrap_or(0)] {
                // the window is over the position of the drafts, which has no cell yet
                let (cells, ring) = e.state().rooms.cells(window);
                step.step().spans(self.last.ptr, window.saturating_sub(1), cells, ring, self.spans(window))?;
            }
            (0..n).try_for_each(|i| self.guess(e, stream, i, vocabulary))
        })
    }
}
