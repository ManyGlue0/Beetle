//! The model's tensors on the GPU, and its layers.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::{Header, Tokenizer};
use monopoly_cuda::attention::Attention;
use monopoly_cuda::{DevBuf, Gpu, Limits};
use monopoly_engine::{
    After, Config as _, DFlash, Drafter, DrafterShape, Embed, FeedForward, Loader, Network, NoVision, Options, Pass, Trunk,
    dflash,
};
use monopoly_runtime::ChatFormat;

use crate::chat::Chat;
use crate::config::Config;

/// In the norms after a block, unlike those before one.
const AFTER_EPS: f32 = 1e-8;
/// How long a pass takes without drafts, in units of what each adds.
const PASS: f32 = 44.0;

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
            ff: loader.feed_forward(l, c.n_embd, c.n_ff)?,
            after_ff: norm("post_ffw_norm")?,
        })
    }
}

impl Network for Model {
    type Config = Config;
    type Vision = NoVision;

    fn gpu(limits: Limits) -> Result<Gpu> {
        crate::gpu(limits)
    }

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
        p.norm(&layer.norm_ff, 0, p.t, After::AddNormed { w: &layer.after_attention, eps: AFTER_EPS })?;
        p.feed_forward(&layer.ff, p.b.list(1))
    }

    fn after(&self, l: usize) -> After<'_> {
        After::AddNormed { w: &self.layers[l].after_ff, eps: AFTER_EPS }
    }

    fn chat(_: &Header, tokenizer: Arc<Tokenizer>, _: Option<&NoVision>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(tokenizer)?))
    }

    fn drafter_shape(_: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        let shape = |path: &PathBuf| dflash::shape(path, &cfg.shape(options.kv), options.kv, PASS);
        options.drafter.as_ref().map(shape).transpose()
    }

    fn drafter(loader: &Loader, cfg: &Config, options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let path = options.drafter.as_ref().context("no file with a drafter")?;
        Ok(Box::new(DFlash::load(loader.gpu, path, &cfg.shape(options.kv))?))
    }
}
