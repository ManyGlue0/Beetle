//! The model's tensors on the GPU, and its layers.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::{Header, Tokenizer};
use beetle_cuda::DevBuf;
use beetle_cuda::attention::Attention;
use beetle_cuda::shortconv::ShortConv;
use beetle_engine::{
    After, Config as _, DFlash, Drafter, DrafterShape, Experts, FeedForward, Gating, Loader, Network, Options, Pass,
    SpeechTokens, Trunk, dflash,
};
use beetle_runtime::{ChatFormat, Reading};
use beetle_vision::{Scorer, Senses};

use crate::chat::{Chat, IMAGE_TOKENS, SOUND_TOKENS, SPEECH};
use crate::config::{Config, Mixer};

/// How long a pass takes without drafts, in units of what each adds, and the same with only what checking one adds.
const PASS: f32 = 80.0;
const CHECK: f32 = 10.0;

pub struct Model {
    cfg: Config,
    trunk: Trunk,
    layers: Vec<Layer>,
    scorer: Option<Scorer>,
}

struct Layer {
    norm_mixer: DevBuf,
    mixer: Weights,
    /// Of the mixer's output, before it is added; LFM3 has it.
    after_mixer: Option<DevBuf>,
    norm_ff: DevBuf,
    ff: Inner,
    after_ff: Option<DevBuf>,
}

enum Weights {
    Conv(ShortConv),
    Attention(Attention),
}

enum Inner {
    Dense(FeedForward),
    Experts(Experts),
}

impl Layer {
    fn load(loader: &Loader, c: &Config, l: usize) -> Result<Self> {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let norm = |s: &str| loader.vector(&name(s), c.n_embd);
        let after = |s: &str| loader.model.tensor(&name(s)).map(|_| norm(s)).transpose();
        let mixer = match c.mixers[l] {
            Mixer::Conv => Weights::Conv(loader.short_conv(l, c.n_embd, c.conv)?),
            Mixer::Attention { kv, .. } => Weights::Attention(loader.attention(l, c.n_embd, c.heads_of(kv))?),
        };
        let layer = Self {
            norm_mixer: norm("attn_norm")?,
            mixer,
            after_mixer: after("post_attention_norm")?,
            norm_ff: norm("ffn_norm")?,
            ff: match c.experts_of(l) {
                Some(of) => Inner::Experts(loader.experts(l, c.n_embd, of)?),
                None => Inner::Dense(loader.feed_forward(l, c.n_embd, c.n_ff, Gating::Silu)?),
            },
            after_ff: after("post_ffw_norm")?,
        };
        ensure!(layer.after_mixer.is_some() == layer.after_ff.is_some(), "layer {l} has one of two norms after blocks");
        Ok(layer)
    }
}

impl Network for Model {
    type Config = Config;

    const IMAGE: &[&str] = &IMAGE_TOKENS;
    const SOUND: &[&str] = &SOUND_TOKENS;
    const SPEECH: Option<SpeechTokens> = Some(SPEECH);

    fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let trunk = loader.trunk(cfg.n_vocab, cfg.n_embd, cfg.rms_eps)?;
        let mut layers = Vec::with_capacity(cfg.mixers.len());
        for l in 0..cfg.mixers.len() {
            layers.push(Layer::load(loader, cfg, l)?);
            progress(l + 1);
        }
        let scorer = cfg.scorer.map(|shape| Scorer::load(loader.gpu, loader.model, shape)).transpose()?;
        Ok(Self { cfg: cfg.clone(), trunk, layers, scorer })
    }

    fn trunk(&self) -> &Trunk {
        &self.trunk
    }

    fn layer(&self, p: &Pass<Self>, l: usize) -> Result<()> {
        let (layer, kept) = (&self.layers[l], &p.state.layers[l]);
        p.enter(l, &layer.norm_mixer)?;
        match (&layer.mixer, self.cfg.mixers[l]) {
            (Weights::Attention(w), Mixer::Attention { kv, window }) => {
                p.attention(w, self.cfg.heads_of(kv), kept, self.cfg.rope_of(window), p.b.list(1))?
            }
            (Weights::Conv(w), _) if self.scorer.is_some() => p.centred_conv(w, p.b.list(0))?,
            (Weights::Conv(w), _) => p.short_conv(w, kept, p.b.list(0))?,
            _ => unreachable!("the weights are those of the mixer"),
        }
        p.norm(&layer.norm_ff, 0, p.t, self.added(&layer.after_mixer))?;
        match &layer.ff {
            Inner::Dense(w) => p.feed_forward(w, p.b.list(2)),
            Inner::Experts(w) => p.experts(w, p.b.list(3)),
        }
    }

    fn after(&self, l: usize) -> After<'_> {
        self.added(&self.layers[l].after_ff)
    }

    fn scores(&self, p: &Pass<Self>, r: &Reading) -> Result<Option<Vec<Vec<f32>>>> {
        let Some(scorer) = &self.scorer else { return Ok(None) };
        // it only sees the text after the images or the sound
        let (first, x) = (r.shared, p.b.x.at(r.shared * self.cfg.n_embd * size_of::<f32>()));
        let kind = r.slots[0].labels[0][0];
        let one = r.ends.len() == 1 && r.slots.iter().all(|s| s.at >= first && *s.labels == [vec![kind]]);
        ensure!(one, "this model takes one question at a time");
        let places: Vec<usize> = r.slots.iter().map(|s| s.at - first).collect();
        let scores = scorer.scores(p.gpu, x, p.t - first, kind as usize, &places)?;
        Ok(Some(scores.into_iter().map(|score| vec![score]).collect()))
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, senses: Option<&Senses>) -> Result<Arc<dyn ChatFormat>> {
        let (images, sounds) = (senses.and_then(Senses::reader), senses.and_then(Senses::listener));
        let voice = senses.and_then(|senses| senses.speaking.as_ref()).map(|speaking| speaking.tone());
        Ok(Arc::new(Chat::new(model, tokenizer, images.cloned(), sounds.cloned(), voice)?))
    }

    fn drafter_shape(_: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        let shape = |path: &PathBuf| dflash::shape(path, &cfg.shape(options.kv), options.kv, (PASS, CHECK));
        ensure!(options.drafter.is_none() || !cfg.both_ways(), "a model that only answers questions has no drafter");
        options.drafter.as_ref().map(shape).transpose()
    }

    fn drafter(loader: &Loader, cfg: &Config, options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let path = options.drafter.as_ref().context("no file with a drafter")?;
        Ok(Box::new(DFlash::load(loader.gpu, path, &cfg.shape(options.kv))?))
    }
}

impl Model {
    fn added<'a>(&self, norm: &'a Option<DevBuf>) -> After<'a> {
        norm.as_ref().map_or(After::Add, |w| After::AddNormed { w, eps: self.cfg.rms_eps, scale: 1.0 })
    }
}
