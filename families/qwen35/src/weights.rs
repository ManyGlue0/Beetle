//! The model's tensors on the GPU.

use anyhow::Result;
use monopoly_cuda::DevBuf;
use monopoly_cuda::attention::{Attention, Gate};
use monopoly_cuda::gated::{DELTA_HEAD, DeltaNet};
use monopoly_cuda::ops::Matrix;
use monopoly_engine::{FeedForward, Gating, Loader, Trunk};

use crate::config::Config;

pub enum Mixer {
    DeltaNet(DeltaNet),
    Attention(Attention),
}

pub struct Layer {
    pub norm_mixer: DevBuf,
    pub mixer: Mixer,
    pub norm_ff: DevBuf,
    pub ff: FeedForward,
}

/// The drafting head: it guesses the token after the next one from the trunk's normed output and the next token.
pub struct Head {
    pub norm_embedding: DevBuf,
    pub norm_state: DevBuf,
    /// Both side by side to one row.
    pub project: Matrix,
    pub layer: Layer,
    /// Before the output matrix; the trunk's if there is none.
    pub norm: Option<DevBuf>,
}

pub struct Weights {
    pub trunk: Trunk,
    pub layers: Vec<Layer>,
}

impl Weights {
    /// `progress` is called with the number of layers done.
    pub fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let trunk = loader.trunk(cfg.n_vocab, cfg.n_embd, cfg.rms_eps)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (l, &recurrent) in cfg.is_recurrent.iter().enumerate() {
            layers.push(layer(loader, cfg, l, recurrent)?);
            progress(l + 1);
        }
        Ok(Self { trunk, layers })
    }
}

impl Head {
    pub fn load(loader: &Loader, cfg: &Config) -> Result<Self> {
        let (l, d) = (cfg.n_layer, cfg.n_embd);
        let name = |s: &str| format!("blk.{l}.nextn.{s}.weight");
        let norm = name("shared_head_norm");
        Ok(Self {
            norm_embedding: loader.vector(&name("enorm"), d)?,
            norm_state: loader.vector(&name("hnorm"), d)?,
            project: loader.quantized(&name("eh_proj"), d, 2 * d)?,
            layer: layer(loader, cfg, l, false)?,
            norm: loader.model.tensor(&norm).map(|_| loader.vector(&norm, d)).transpose()?,
        })
    }
}

fn layer(loader: &Loader, c: &Config, l: usize, recurrent: bool) -> Result<Layer> {
    let name = |s: &str| format!("blk.{l}.{s}");
    let mixer = if recurrent { delta_net(loader, c, &name)? } else { attention(loader, c, &name)? };
    Ok(Layer {
        norm_mixer: loader.vector(&name("attn_norm.weight"), c.n_embd)?,
        mixer,
        norm_ff: loader.vector(&name("post_attention_norm.weight"), c.n_embd)?,
        ff: loader.feed_forward(l, c.n_embd, c.n_ff, Gating::Silu)?,
    })
}

fn delta_net(loader: &Loader, c: &Config, name: &dyn Fn(&str) -> String) -> Result<Mixer> {
    let (d, s) = (c.n_embd, &c.delta);
    let (qkv, gate) = (name("attn_qkv.weight"), name("attn_gate.weight"));
    let (qkv, z) = match loader.stacked([&qkv, &gate], [s.channels(), s.values()], d)? {
        Some(both) => (both, None),
        None => (loader.matrix(&qkv, s.channels(), d)?, Some(loader.matrix(&gate, s.values(), d)?)),
    };
    let (beta, alpha) = (name("ssm_beta.weight"), name("ssm_alpha.weight"));
    let beta_alpha = loader.stacked([&beta, &alpha], [s.v_heads; 2], d)?;
    let Some(beta_alpha) = beta_alpha else { anyhow::bail!("{beta} and {alpha} have different formats") };
    Ok(Mixer::DeltaNet(DeltaNet {
        qkv,
        z,
        beta_alpha,
        conv: loader.vector(&name("ssm_conv1d.weight"), s.channels() * s.conv)?,
        dt_bias: loader.vector(&name("ssm_dt.bias"), s.v_heads)?,
        a: loader.vector(&name("ssm_a"), s.v_heads)?,
        norm: loader.vector(&name("ssm_norm.weight"), DELTA_HEAD)?,
        out: loader.quantized(&name("ssm_out.weight"), d, s.values())?,
    }))
}

fn attention(loader: &Loader, c: &Config, name: &dyn Fn(&str) -> String) -> Result<Mixer> {
    let (d, h) = (c.n_embd, &c.heads);
    let (queries, kv) = (h.values(), h.kv * h.size);
    Ok(Mixer::Attention(Attention {
        q: loader.matrix(&name("attn_q.weight"), 2 * queries, d)?,
        gate: Gate::PerHead,
        k: Some(loader.matrix(&name("attn_k.weight"), kv, d)?),
        v: Some(loader.matrix(&name("attn_v.weight"), kv, d)?),
        unit_values: false,
        q_norm: Some(loader.vector(&name("attn_q_norm.weight"), h.size)?),
        k_norm: Some(loader.vector(&name("attn_k_norm.weight"), h.size)?),
        out: loader.matrix(&name("attn_output.weight"), d, queries)?,
    }))
}
