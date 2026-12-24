//! The model's tensors on the GPU, and its layers.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use beetle_core::{Header, Tokenizer};
use beetle_cuda::attention::Attention;
use beetle_cuda::DevBuf;
use beetle_engine::{
    After, Config as _, DFlash, Drafter, DrafterShape, Embed, FeedForward, Gating, Loader, Network, Options, Pass,
    Trunk, dflash,
};
use beetle_runtime::ChatFormat;
use beetle_vision::Senses;

use crate::chat::{Chat, IMAGE_TOKEN};
use crate::config::Config;

/// In the norms after a block, unlike those before one.
const AFTER_EPS: f32 = 1e-8;
/// How long a pass takes without drafts, in units of what each adds, and the same with only what checking one adds.
const PASS: f32 = 90.0;
const CHECK: f32 = 20.0;

pub struct Model {
    cfg: Config,
    trunk: Trunk,
    layers: Vec<Layer>,
}

struct Layer {
    norm_attention: DevBuf,
    attention: Attention,
    /// Of the attention's output, before it is added.
    after_attention: DevBuf,
    norm_ff: DevBuf,
    ff: FeedForward,
    after_ff: DevBuf,
}

impl Layer {
    fn load(loader: &Loader, c: &Config, l: usize) -> Result<Self> {
        let norm = |s: &str| loader.vector(&format!("blk.{l}.{s}.weight"), c.n_embd);
        Ok(Self {
            norm_attention: norm("attn_norm")?,
            attention: loader.attention(l, c.n_embd, c.heads)?,
            after_attention: norm("post_attention_norm")?,
            norm_ff: norm("ffn_norm")?,
            ff: loader.feed_forward(l, c.n_embd, c.n_ff, Gating::Silu)?,
            after_ff: norm("post_ffw_norm")?,
        })
    }
}

impl Network for Model {
    type Config = Config;

    const IMAGE: &[&str] = &[IMAGE_TOKEN];

    fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let mut trunk = loader.trunk(cfg.n_vocab, cfg.n_embd, cfg.rms_eps)?;
        (trunk.embed, trunk.logits) = (Embed::Norm, Some(cfg.soften()));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            layers.push(Layer::load(loader, cfg, l)?);
            progress(l + 1);
        }
        Ok(Self { cfg: cfg.clone(), trunk, layers })
    }

    fn trunk(&self) -> &Trunk {
        &self.trunk
    }

    fn layer(&self, p: &Pass<Self>, l: usize) -> Result<()> {
        let layer = &self.layers[l];
        p.enter(l, &layer.norm_attention)?;
        p.attention(&layer.attention, self.cfg.heads_of(l), &p.state.layers[l], 0, p.b.list(0))?;
        p.norm(&layer.norm_ff, 0, p.t, After::AddNormed { w: &layer.after_attention, eps: AFTER_EPS, scale: 1.0 })?;
        p.feed_forward(&layer.ff, p.b.list(1))
    }

    fn after(&self, l: usize) -> After<'_> {
        After::AddNormed { w: &self.layers[l].after_ff, eps: AFTER_EPS, scale: 1.0 }
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, senses: Option<&Senses>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(model, tokenizer, senses.and_then(Senses::reader).cloned())?))
    }

    fn drafter_shape(_: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        let shape = |path: &PathBuf| dflash::shape(path, &cfg.shape(options.kv), options.kv, (PASS, CHECK));
        options.drafter.as_ref().map(shape).transpose()
    }

    fn drafter(loader: &Loader, cfg: &Config, options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let path = options.drafter.as_ref().context("no file with a drafter")?;
        Ok(Box::new(DFlash::load(loader.gpu, path, &cfg.shape(options.kv))?))
    }
}
