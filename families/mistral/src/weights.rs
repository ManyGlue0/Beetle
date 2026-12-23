//! The model's tensors on the GPU.

use anyhow::{Result, ensure};
use monopoly_core::codecs;
use monopoly_cuda::DevBuf;
use monopoly_cuda::attention::Attention;
use monopoly_cuda::ops::Matrix;
use monopoly_engine::{Experts, FeedForward, Loader, Trunk};

use crate::config::{Block, Config, INDEX, Inner, KEYS, Mixer, STREAMS, UPDATES, VALUES};

/// Where a layer turns from one of its blocks to the next: how the output of the one before goes into the streams, and
/// what mixes of them are read then. The table that `ms_turn` takes.
pub struct Turn(pub DevBuf);

pub struct DeltaNet {
    /// Each with the place of its product in a row.
    pub products: Vec<(Matrix, usize)>,
    pub conv: DevBuf,
    pub dt_bias: DevBuf,
    pub a: DevBuf,
    pub norm: DevBuf,
    pub out: Matrix,
}

/// Attention to the positions an indexer picks.
pub struct Indexed {
    pub attention: Attention,
    pub keys: Matrix,
    /// The weights and the bias of the norm of its keys, and of what its queries are made of.
    pub norm_keys: [DevBuf; 2],
    pub norm_queries: [DevBuf; 2],
    pub queries: Matrix,
    /// What its heads count for.
    pub weights: Matrix,
}

pub enum Mixing {
    DeltaNet(DeltaNet),
    Attention(Indexed),
}

/// The experts a router picks. They read what was there before the layer's attention, with a norm of its own.
pub struct Routed {
    /// Without it they read what the shared expert does.
    pub norm: Option<DevBuf>,
    /// To the experts' width and back.
    pub down: Matrix,
    pub up: Matrix,
    pub experts: Experts,
    /// Of the sum of what they say.
    pub norm_sum: DevBuf,
}

/// A feed-forward block, which is the shared expert if there are others.
pub struct Feed {
    pub norm: DevBuf,
    pub block: FeedForward,
    pub routed: Option<Routed>,
}

pub struct Layer {
    pub norm: DevBuf,
    pub mixing: Mixing,
    pub feed: Option<Feed>,
}

pub struct Weights {
    pub trunk: Trunk,
    pub layers: Vec<Layer>,
    /// Before each layer's attention or DeltaNet, before its feed-forward block, and after the last one.
    pub enter: Vec<Turn>,
    pub between: Vec<Option<Turn>>,
    pub leave: Turn,
}

/// The layer that drafts, and what comes before and after it.
pub struct Head {
    pub norm_embedding: DevBuf,
    pub norm_state: DevBuf,
    /// Both side by side to one row.
    pub project: Matrix,
    pub layer: Layer,
    pub norm: DevBuf,
}

/// How a block writes to the streams: a mix of what they were, and the weights of its output.
type Written = [f32; STREAMS * (STREAMS + 1)];

fn floats<const N: usize>(loader: &Loader, name: &str) -> Result<[f32; N]> {
    let t = loader.model.require(name)?;
    ensure!(codecs::is_float(t.ty.id()) && t.n_elements() as usize == N, "{name} is not {N} floats");
    let values = codecs::dequant_row(t.ty.id(), loader.model.data(t), N);
    Ok(values.try_into().expect("as many as asked for"))
}

fn written(loader: &Loader, l: usize, block: &str) -> Result<Written> {
    let mix: [f32; STREAMS * STREAMS] = floats(loader, &format!("blk.{l}.hc_{block}_mix.weight"))?;
    let write: [f32; STREAMS] = floats(loader, &format!("blk.{l}.hc_{block}_write.weight"))?;
    let mut all = [0.0; STREAMS * (STREAMS + 1)];
    all[..mix.len()].copy_from_slice(&mix);
    all[mix.len()..].copy_from_slice(&write);
    Ok(all)
}

impl Turn {
    fn new(loader: &Loader, before: &Written, read: &str, second: Option<&str>) -> Result<Self> {
        let read: [f32; STREAMS] = floats(loader, read)?;
        let second: [f32; STREAMS] = second.map_or(Ok([0.0; STREAMS]), |name| floats(loader, name))?;
        Ok(Self(loader.gpu.upload(&[&before[..], &read, &second].concat())?))
    }
}

impl Weights {
    /// `progress` is called with the number of layers done.
    pub fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let trunk = loader.trunk(cfg.n_vocab, cfg.n_embd, cfg.rms_eps)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let (mut enter, mut between) = (Vec::with_capacity(cfg.n_layer), Vec::with_capacity(cfg.n_layer));
        // nothing is written before the first layer
        let mut last: Written = [0.0; STREAMS * (STREAMS + 1)];
        for (l, &block) in cfg.blocks[..cfg.n_layer].iter().enumerate() {
            let read = |block: &str| format!("blk.{l}.hc_{block}_read.weight");
            let routed = (block.inner == Inner::Experts).then(|| read("moe"));
            enter.push(Turn::new(loader, &last, &read("attn"), routed.as_deref())?);
            last = written(loader, l, "attn")?;
            between.push(if block.inner == Inner::None {
                None
            } else {
                let turn = Turn::new(loader, &last, &read("ffn"), None)?;
                last = written(loader, l, "ffn")?;
                Some(turn)
            });
            layers.push(Layer::load(loader, cfg, l, block)?);
            ensure!(layers[l].has_norms(), "layer {l} has experts without a norm of their own");
            progress(l + 1);
        }
        let leave = Turn::new(loader, &last, "hc_head_read.weight", None)?;
        Ok(Self { trunk, layers, enter, between, leave })
    }
}

impl Head {
    pub fn load(loader: &Loader, cfg: &Config) -> Result<Self> {
        let (l, d) = (cfg.n_layer, cfg.n_embd);
        let name = |s: &str| format!("blk.{l}.nextn.{s}.weight");
        Ok(Self {
            norm_embedding: loader.vector(&name("enorm"), d)?,
            norm_state: loader.vector(&name("hnorm"), d)?,
            project: loader.quantized(&name("eh_proj"), d, 2 * d)?,
            layer: Layer::load(loader, cfg, l, Block { mixer: Mixer::Attention, inner: Inner::Experts })?,
            norm: loader.vector(&name("shared_head_norm"), d)?,
        })
    }
}

impl Layer {
    fn load(loader: &Loader, cfg: &Config, l: usize, block: Block) -> Result<Self> {
        let d = cfg.n_embd;
        let norm = |s: &str| loader.vector(&format!("blk.{l}.{s}.weight"), d);
        let gating = cfg.experts.gating;
        let feed = match block.inner {
            Inner::None => None,
            Inner::Dense(n) => Some((loader.feed_forward(l, d, n, gating)?, None)),
            Inner::Experts => {
                let shared = loader.shared_expert(l, d, cfg.experts.inner, gating)?;
                Some((shared, Some(Routed::load(loader, cfg, l)?)))
            }
        };
        Ok(Self {
            norm: norm("attn_norm")?,
            mixing: match block.mixer {
                Mixer::DeltaNet => Mixing::DeltaNet(DeltaNet::load(loader, cfg, l)?),
                Mixer::Attention => Mixing::Attention(Indexed::load(loader, cfg, l)?),
            },
            feed: feed
                .map(|(block, routed)| anyhow::Ok(Feed { norm: norm("ffn_norm")?, block, routed }))
                .transpose()?,
        })
    }

    fn has_norms(&self) -> bool {
        self.feed.iter().flat_map(|feed| &feed.routed).all(|routed| routed.norm.is_some())
    }
}

impl DeltaNet {
    fn load(loader: &Loader, cfg: &Config, l: usize) -> Result<Self> {
        let (d, h) = (cfg.n_embd, cfg.delta_heads);
        let name = |s: &str| format!("blk.{l}.{s}");
        // in the order they have in a row
        let parts = [
            ("attn_q", h * KEYS),
            ("attn_k", h * KEYS * UPDATES),
            ("attn_v", h * VALUES * UPDATES),
            ("attn_gate", h * VALUES),
            ("ssm_beta", h * UPDATES),
            ("ssm_alpha", h),
        ];
        let (mut products, mut at) = (Vec::with_capacity(parts.len()), 0);
        for (part, rows) in parts {
            products.push((loader.matrix(&name(&format!("{part}.weight")), rows, d)?, at));
            at += rows;
        }
        Ok(Self {
            products,
            conv: loader.vector(&name("ssm_conv1d.weight"), cfg.channels() * cfg.conv)?,
            dt_bias: loader.vector(&name("ssm_dt.bias"), h)?,
            a: loader.vector(&name("ssm_a.weight"), h)?,
            norm: loader.vector(&name("ssm_norm.weight"), h * VALUES)?,
            out: loader.quantized(&name("attn_output.weight"), d, h * VALUES)?,
        })
    }
}

impl Indexed {
    fn load(loader: &Loader, cfg: &Config, l: usize) -> Result<Self> {
        let d = cfg.n_embd;
        let name = |s: &str| format!("blk.{l}.indexer.{s}");
        let norm = |s: &str, n: usize| -> Result<[DevBuf; 2]> {
            let of = |end: &str| loader.vector(&name(&format!("{s}.{end}")), n);
            Ok([of("weight")?, of("bias")?])
        };
        Ok(Self {
            attention: loader.attention(l, d, cfg.heads)?,
            keys: loader.matrix(&name("attn_k.weight"), INDEX, d)?,
            norm_keys: norm("k_norm", INDEX)?,
            norm_queries: norm("q_norm", d)?,
            queries: loader.quantized(&name("attn_q_b.weight"), cfg.index_heads * INDEX, d)?,
            weights: loader.matrix(&name("proj.weight"), cfg.index_heads, d)?,
        })
    }
}

impl Routed {
    fn load(loader: &Loader, cfg: &Config, l: usize) -> Result<Self> {
        let (d, latent) = (cfg.n_embd, cfg.latent);
        let name = |s: &str| format!("blk.{l}.ffn_{s}.weight");
        let router = loader.matrix(&name("gate_inp"), cfg.experts.count, d)?;
        let norm = name("pre_exp_norm");
        Ok(Self {
            norm: loader.model.tensor(&norm).map(|_| loader.vector(&norm, d)).transpose()?,
            down: loader.matrix(&name("latent_down"), latent, d)?,
            up: loader.quantized(&name("latent_up"), d, latent)?,
            experts: loader.experts_after(router, l, latent, cfg.experts)?,
            norm_sum: loader.vector(&name("routed_norm"), latent)?,
        })
    }
}
