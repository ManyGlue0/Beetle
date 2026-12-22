//! The model's layers, and its drafting head.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::{Header, Tokenizer};
use monopoly_cuda::gated::{Attention, AttentionScratch, Cache, Cells, DeltaScratch, DeltaState, Places};
use monopoly_cuda::{Gpu, Limits, args, ops};
use monopoly_engine::{After, Chain, Drafter, DrafterShape, Kept, Loader, Memory, Network, Options, Pass, Shape, State};
use monopoly_engine::{SHORT, Trunk};
use monopoly_runtime::{ChatFormat, ImageReader, ImageRows, Placed, Span};

use crate::chat::{Chat, IMAGE_TOKEN};
use crate::config::Config;
use crate::weights::{Head, Layer, Mixer, Weights};

/// Most tokens to draft per pass, if nothing else is said. Each takes room for a copy of the recurrent state.
const DRAFTS: usize = 5;
/// How long a pass takes without drafts, in units of what each draft adds: on an RTX 3090, 25 ms and 3.4 for a model of
/// 17 GB. Most of the first is reading the weights, and most of the second computing with them.
const PASS: f32 = 7.5;

pub struct Model {
    cfg: Config,
    weights: Weights,
}

impl Network for Model {
    type Config = Config;
    type Vision = Vision;

    fn gpu(limits: Limits) -> Result<Gpu> {
        crate::gpu(limits)
    }

    fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        Ok(Self { cfg: cfg.clone(), weights: Weights::load(loader, cfg, progress)? })
    }

    fn trunk(&self) -> &Trunk {
        &self.weights.trunk
    }

    fn layer(&self, pass: &Pass<Self>, l: usize) -> Result<()> {
        let slots = pass.slots(l).map(|(pieces, n)| ((pieces[1].ptr, pieces[0].ptr), n));
        self.cfg.layer(pass, &self.weights.layers[l], &pass.state.layers[l], pass.before(l), slots)
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, vision: Option<&Vision>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(model, tokenizer, vision.map(|v| v.0.reader.clone()))?))
    }

    fn drafter_shape(model: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        if !cfg.has_head {
            return Ok(None);
        }
        let start = format!("blk.{}.", cfg.n_layer);
        let mut memory = cfg.attention(options.kv);
        memory.push(Memory::Changing(cfg.n_embd * size_of::<f32>()));
        let vram = monopoly_engine::room(model.tensors.iter().filter(|t| t.name.starts_with(&start)));
        Ok(Some(DrafterShape { vram, memory, most: SHORT - 1, usual: DRAFTS, pass: PASS }))
    }

    fn drafter(loader: &Loader, cfg: &Config, _: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let logits = loader.gpu.alloc(cfg.n_vocab * size_of::<f32>())?;
        Ok(Box::new(Chain { head: Head::load(loader, cfg)?, logits }))
    }
}

impl monopoly_engine::Head<Model> for Head {
    fn pass(&self, p: &Pass<Model>, before: u64, states: u64) -> Result<()> {
        let (b, cfg) = (p.b, &p.net.cfg);
        p.embed()?;
        let q = b.q8.q8();
        p.gpu.launch("mp_head_input", (2, p.t), 1024, args![
            b.h.ptr, before, states, self.norm_embedding.ptr, self.norm_state.ptr, q.values, q.scales,
            cfg.n_embd as i32, cfg.rms_eps,
        ])?;
        p.step().product(&self.project, b.h.ptr)?;
        p.spans()?;
        cfg.layer(p, &self.layer, &p.state.drafter, After::Nothing, None)
    }

    fn logits(&self, p: &Pass<Model>, vocabulary: usize, logits: u64) -> Result<()> {
        let trunk = p.net.trunk();
        p.norm(self.norm.as_ref().unwrap_or(&trunk.norm), p.t - 1, 1, After::Add)?;
        ops::matvec(p.gpu, &trunk.output.rows(0, vocabulary), p.b.x.ptr, p.b.q8.q8(), logits, false)
    }
}

/// Where the states of the heads and of the conv after each token go, and for how many tokens.
type Copies = Option<((u64, u64), i32)>;

impl Config {
    /// A layer that remembers `kept`, after an output that is added like `before`.
    fn layer(&self, p: &Pass<Model>, layer: &Layer, kept: &[Kept], before: After, slots: Copies) -> Result<()> {
        let (b, first, second) = (p.b, &kept[0].all, &kept[1].all);
        p.norm(&layer.norm_mixer, 0, p.t, before)?;
        match &layer.mixer {
            Mixer::DeltaNet(w) => {
                let &[qkvz, beta_alpha, conv, out] = b.list(0) else { unreachable!() };
                let m = DeltaScratch { qkvz, beta_alpha, conv, out };
                let state = DeltaState { conv: first, heads: second, slots };
                p.step().delta_net(w, self.delta, state, &m, b.x.ptr, b.y.ptr)?
            }
            Mixer::Attention(w) => {
                let formats = p.state.kv;
                self.attend(p, w, Cache { k: first, v: second, formats, positions: p.state.positions, window: 0 })?
            }
        }
        p.norm(&layer.norm_ff, 0, p.t, After::Add)?;
        p.feed_forward(&layer.ff, b.list(2))
    }

    fn attend(&self, p: &Pass<Model>, w: &Attention, cache: Cache) -> Result<()> {
        let (b, h, step, position) = (p.b, self.heads, p.step(), p.b.position.ptr);
        let &[q_gate, k, v, q, out, partial, partial_sums] = b.list(1) else { unreachable!() };
        let m = &AttentionScratch { q_gate, k, v, q, out, partial, partial_sums, chunks: b.chunks(h.kv) };
        step.products(b.x.ptr, &[(&w.q, m.q_gate), (&w.k, m.k), (&w.v, m.v)])?;
        step.remember(w, h, cache, Places { position, rope: &p.state.ropes[0].all }, m)?;
        match p.prefix() {
            Some(end) => step.attend_prefix(w, h, cache, position, end, m, b.y.ptr),
            None => step.attend(w, h, cache, Cells::All { spans: b.spans.ptr }, m, b.y.ptr),
        }
    }
}

/// The Qwen families' image encoder.
pub struct Vision(pub monopoly_vision::Vision);

impl monopoly_engine::Vision for Vision {
    fn load(gpu: &Gpu, path: &Path, tokenizer: &Tokenizer, shape: &Shape) -> Result<Self> {
        let placeholder = tokenizer.id(IMAGE_TOKEN).with_context(|| format!("the tokenizer has no {IMAGE_TOKEN}"))?;
        monopoly_vision::Vision::load(gpu, path, placeholder, shape.width).map(Self)
    }

    fn vram_bytes(path: &Path) -> Result<usize> {
        monopoly_vision::vram_bytes(path)
    }

    fn reader(&self) -> &dyn ImageReader {
        &self.0.reader
    }

    fn encode_new(&self, gpu: &Gpu, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        self.0.encode_new(gpu, images, known)
    }

    fn place(gpu: &Gpu, state: &State, stream: usize, images: &[Span]) -> Result<()> {
        let turns = &state.ropes[0];
        monopoly_vision::place_images(gpu, turns.all.of(stream), turns.rope.n_rot, images)
    }
}
