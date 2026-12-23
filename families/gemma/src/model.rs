//! The model's tensors on the GPU, and its layers.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Tokenizer, codecs};
use monopoly_cuda::attention::Attention;
use monopoly_cuda::ops::{self, Matrix, Rows};
use monopoly_cuda::{DevBuf, Gpu, Limits, args};
use monopoly_engine::{
    After, Drafter, DrafterShape, Embed, Experts, FeedForward, Gating, Loader, Network, Options, Pass, Tokens, Trunk,
};
use monopoly_runtime::ChatFormat;
use monopoly_vision::Senses;

use crate::chat::{Chat, IMAGE_TOKEN, SOUND_TOKEN};
use crate::config::{Config, Layer as Numbers};
use crate::drafter::{self, Assistant};

const F32: usize = size_of::<f32>();

pub struct Model {
    cfg: Config,
    trunk: Trunk,
    layers: Vec<Layer>,
    about: Option<About>,
}

struct Layer {
    norm_attention: DevBuf,
    attention: Attention,
    after_attention: DevBuf,
    norm_ff: DevBuf,
    ff: FeedForward,
    /// The experts beside the dense block.
    beside: Option<Beside>,
    after_ff: DevBuf,
    /// What the layer makes of the values about each token.
    told: Option<Told>,
    /// What the sums are multiplied by after the layer.
    scale: f32,
}

struct Beside {
    norm: DevBuf,
    experts: Experts,
    /// The norms of the outputs of both.
    after_dense: DevBuf,
    after_experts: DevBuf,
}

/// Embeddings with values for every layer.
struct About {
    /// In pinned RAM.
    embeddings: Matrix,
    /// From the embeddings of the trunk to as many values.
    from_trunk: Matrix,
    norm: DevBuf,
    /// The token that stands for parts of images here, again and again.
    padding: DevBuf,
}

struct Told {
    gate: Matrix,
    up: Matrix,
    after: DevBuf,
}

/// Rows of `About::padding`.
const PADDING: usize = 1024;

impl Layer {
    fn load(loader: &Loader, c: &Config, l: usize) -> Result<Self> {
        let d = c.n_embd;
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let norm = |s: &str| loader.vector(&name(s), d);
        let mut attention = loader.attention_with(l, d, c.heads_of(l))?;
        attention.unit_values = true;
        if c.layers[l].source != l {
            (attention.k, attention.v) = (None, None);
        } else {
            ensure!(attention.k.is_some(), "layer {l} has no keys");
        }
        let experts = |of| {
            let norm = norm("pre_ffw_norm_2")?;
            let read = |name: &str| {
                let t = loader.model.require(name)?;
                ensure!(t.n_elements() as usize == d, "{name}: {:?} values where {d} are expected", t.dims);
                Ok(codecs::dequant_row(t.ty.id(), loader.model.data(t), d))
            };
            // The router reads the sums divided by their root mean square, times weights of its own. The experts'
            // input is the same but for the weights, so the router gets the difference.
            let (scale, norm_values) = (read(&format!("blk.{l}.ffn_gate_inp.scale"))?, read(&name("pre_ffw_norm_2"))?);
            ensure!(norm_values.iter().all(|&v| v != 0.0), "a weight of the experts' norm in layer {l} is 0");
            let root = (d as f32).sqrt();
            let factors: Vec<f32> = scale.iter().zip(norm_values).map(|(s, w)| s / root / w).collect();
            let router = loader.matrix_times(&name("ffn_gate_inp"), c.experts.map_or(0, |of| of.count), d, &factors)?;
            anyhow::Ok(Beside {
                norm,
                experts: loader.experts_after(router, l, d, of)?,
                after_dense: loader.vector(&name("post_ffw_norm_1"), d)?,
                after_experts: loader.vector(&name("post_ffw_norm_2"), d)?,
            })
        };
        let told = || {
            anyhow::Ok(Told {
                gate: loader.matrix(&name("inp_gate"), c.per_layer, d)?,
                up: loader.matrix(&name("proj"), d, c.per_layer)?,
                after: norm("post_norm")?,
            })
        };
        let scale = name("layer_output_scale");
        let scale = match loader.model.tensor(&scale) {
            Some(t) => codecs::dequant_row(t.ty.id(), loader.model.data(t), 1)[0],
            None => 1.0,
        };
        Ok(Self {
            norm_attention: norm("attn_norm")?,
            attention,
            after_attention: norm("post_attention_norm")?,
            norm_ff: norm("ffn_norm")?,
            ff: loader.feed_forward(l, d, c.layers[l].n_ff, Gating::Gelu)?,
            beside: c.experts.map(experts).transpose()?,
            after_ff: norm("post_ffw_norm")?,
            told: (c.per_layer > 0).then(told).transpose()?,
            scale,
        })
    }
}

impl About {
    fn load(loader: &Loader, c: &Config) -> Result<Self> {
        let embeddings = loader.pinned("per_layer_token_embd.weight")?;
        ensure!(embeddings.n == c.n_vocab && embeddings.k == c.about(), "embeddings of {} values", embeddings.k);
        Ok(Self {
            embeddings,
            from_trunk: loader.matrix("per_layer_model_proj.weight", c.about(), c.n_embd)?,
            norm: loader.vector("per_layer_proj_norm.weight", c.per_layer)?,
            padding: loader.gpu.upload(&[0i32; PADDING])?,
        })
    }
}

impl Network for Model {
    type Config = Config;

    const IMAGE: &[&str] = &[IMAGE_TOKEN];
    const SOUND: &[&str] = &[SOUND_TOKEN];

    fn gpu(limits: Limits) -> Result<Gpu> {
        crate::gpu(limits)
    }

    fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let mut trunk = loader.trunk(cfg.n_vocab, cfg.n_embd, cfg.rms_eps)?;
        (trunk.embed, trunk.logits) = (Embed::Scale((cfg.n_embd as f32).sqrt()), cfg.soften());
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for l in 0..cfg.layers.len() {
            layers.push(Layer::load(loader, cfg, l)?);
            progress(l + 1);
        }
        let about = (cfg.per_layer > 0).then(|| About::load(loader, cfg)).transpose()?;
        Ok(Self { cfg: cfg.clone(), trunk, layers, about })
    }

    fn trunk(&self) -> &Trunk {
        &self.trunk
    }

    /// The small models read images like text.
    fn images_whole(&self) -> bool {
        self.about.is_none()
    }

    /// Make the values about each token that the layers read.
    fn embedded(&self, p: &Pass<Self>) -> Result<()> {
        let Some(about) = &self.about else { return Ok(()) };
        let (gpu, c, n) = (p.gpu, &self.cfg, self.cfg.about());
        let &[x, y] = p.b.list(0) else { unreachable!("two buffers") };
        ops::gather_rows(gpu, &about.embeddings, p.b.tokens.ptr, p.t, x)?;
        if let Tokens::Next { first: Some(start), .. } = p.rows {
            for (row, values) in p.images.iter().filter_map(|image| image.within(start, p.t, c.n_embd)) {
                let tokens = values.len() / c.n_embd;
                for from in (0..tokens).step_by(PADDING) {
                    let to = x + ((row + from) * n * F32) as u64;
                    ops::gather_rows(gpu, &about.embeddings, about.padding.ptr, PADDING.min(tokens - from), to)?;
                }
            }
        }
        p.products_of(p.b.h.ptr, &[(&about.from_trunk, y)])?;
        // the authors divide the product by the root of `n_embd` first, and the sum by that of 2
        let (share, eps) = (0.5f32.sqrt(), c.rms_eps * c.n_embd as f32);
        gpu.launch("gm_per_layer", (c.layers.len(), p.t), c.per_layer, args![
            x, y, about.norm.ptr, (c.per_layer as f32).sqrt() * share, share, eps,
        ])
    }

    fn goes_on(&self, from: &Pass<Self>, row: usize, to: &Pass<Self>) -> Result<()> {
        let bytes = self.cfg.about() * F32;
        if bytes == 0 {
            return Ok(());
        }
        from.gpu.copy(to.b.list(0)[0], from.b.list(0)[0] + (row * bytes) as u64, bytes)
    }

    fn layer(&self, p: &Pass<Self>, l: usize) -> Result<()> {
        let (layer, c) = (&self.layers[l], &self.cfg);
        let Numbers { window, source, .. } = c.layers[l];
        let kept = &p.state.layers[source];
        p.enter(l, &layer.norm_attention)?;
        p.attention(&layer.attention, c.heads_of(l), kept, (window > 0) as usize, &p.b.list(1)[1..])?;
        let after = self.added(&layer.after_attention, 1.0);
        let Some(beside) = &layer.beside else {
            p.norm(&layer.norm_ff, 0, p.t, after)?;
            p.feed_forward(&layer.ff, &p.b.list(2)[1..])?;
            return layer.told.as_ref().map_or(Ok(()), |told| self.told(p, l, told));
        };
        // the output of the dense block is in a buffer of its own: the CPU may compute the experts at the same time
        let [_, scratch @ .., dense] = p.b.list(3) else { unreachable!("it has eleven buffers") };
        let (of_dense, of_experts) = scratch.split_at(2);
        p.norm(&beside.norm, 0, p.t, after)?;
        let experts = p.start_experts(&beside.experts, of_experts)?;
        p.norm(&layer.norm_ff, 0, p.t, After::Nothing)?;
        p.feed_forward_to(&layer.ff, of_dense, *dense)?;
        experts.wait(p.gpu)?;
        p.gpu.launch("gm_sum_normed", p.t, 1024, args![
            *dense, beside.after_dense.ptr, p.b.y.ptr, beside.after_experts.ptr, c.n_embd as i32, c.rms_eps,
        ])
    }

    fn after(&self, l: usize) -> After<'_> {
        let layer = &self.layers[l];
        self.added(layer.told.as_ref().map_or(&layer.after_ff, |told| &told.after), layer.scale)
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, senses: Option<&Senses>) -> Result<Arc<dyn ChatFormat>> {
        let (images, sounds) = (senses.and_then(Senses::reader), senses.and_then(Senses::listener));
        Ok(Arc::new(Chat::new(model, tokenizer, images.cloned(), sounds.cloned())?))
    }

    fn drafter_shape(_: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        options.drafter.as_ref().map(|path| drafter::shape(path, cfg)).transpose()
    }

    fn drafter(loader: &Loader, cfg: &Config, options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let path = options.drafter.as_ref().context("no file with a drafter")?;
        Ok(Box::new(Assistant::load(loader.gpu, path, cfg)?))
    }
}

impl Model {
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    fn added<'a>(&self, w: &'a DevBuf, scale: f32) -> After<'a> {
        After::AddNormed { w, eps: self.cfg.rms_eps, scale }
    }

    /// The last part of a layer: the sums choose from the values about each token.
    fn told(&self, p: &Pass<Self>, l: usize, told: &Told) -> Result<()> {
        let n = self.cfg.per_layer;
        let &[about, gate, z] = p.b.list(3) else { unreachable!("three buffers") };
        p.add(self.added(&self.layers[l].after_ff, 1.0))?;
        p.products_of(p.b.h.ptr, &[(&told.gate, gate)])?;
        let mine = Rows { ptr: about + (l * n * F32) as u64, stride: self.cfg.about() };
        p.gated(Gating::Gelu, Rows { ptr: gate, stride: n }, mine, z, n, p.t)?;
        p.step().products(z, &[(&told.up, p.b.y.ptr)])
    }
}
