//! Model hyperparameters from the GGUF metadata (`glm5-next.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};

use crate::ops::{HYPER, LATENT};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "glm5-next";

/// Values per head of the linear attention, which its kernel is written for.
pub const DELTA: usize = 128;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    /// Trunk layers; the layer that drafts follows them.
    pub n_layer: usize,
    pub n_layer_mtp: usize,
    /// Per layer: true = linear attention, false = latent attention.
    pub is_recurrent: Vec<bool>,
    pub n_head: usize,
    pub rms_eps: f32,
    pub context_length: usize,

    /// Layers before the first one with experts.
    pub n_dense: usize,
    pub n_ff: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub expert_scale: f32,
    /// The weights of a token's experts are divided by their sum.
    pub expert_norm: bool,
    /// Per layer, the limit of the gated activations in the routed experts and in the shared or dense part; 0: none.
    pub clamp_routed: Vec<f32>,
    pub clamp_shared: Vec<f32>,

    /// Latent attention: ranks of the query and of the shared key and value projection, sizes of a head.
    pub q_rank: usize,
    pub head_k: usize,
    pub head_v: usize,

    /// The indexer, which chooses the positions latent attention looks at: `idx_top` of them, in pools of `idx_pool`.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top: usize,
    pub idx_pool: usize,

    /// Linear attention.
    pub conv: usize,
    pub gate_low: f32,

    pub hyper_iterations: usize,
    pub hyper_eps: f32,
}

impl Config {
    pub fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a GLM (`{ARCHITECTURE}`) model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let int_or = |s: &str, default: usize| if g.get(&key(s)).is_some() { int(s) } else { Ok(default) };
        let real = |s: &str| g.f64(&key(s)).map(|v| v as f32);
        let real_or = |s: &str, default: f32| if g.get(&key(s)).is_some() { real(s) } else { Ok(default) };

        let all = int("block_count")?;
        let n_layer_mtp = int_or("nextn_predict_layers", 0)?;
        ensure!(n_layer_mtp < all && all <= u16::MAX as usize, "{n_layer_mtp} drafting layers of {all}");
        // latent attention shares its keys and values among all heads, linear attention has none
        let shared_heads = g.arr(&key("attention.head_count_kv"))?;
        ensure!(shared_heads.len() == all, "head_count_kv has {} entries for {all} layers", shared_heads.len());
        let is_recurrent = shared_heads.iter().map(|v| v.as_u64() == Some(0)).collect();
        let clamp = |s: &str| -> Result<Vec<f32>> {
            let Some(value) = g.get(&key(s)) else { return Ok(vec![0.0; all]) };
            let one = |v: &Value| v.as_f64().map(|v| v as f32).with_context(|| format!("{s}: not a number"));
            let Some(list) = value.as_arr() else { return Ok(vec![one(value)?; all]) };
            ensure!(list.len() >= all, "{s} has {} entries for {all} layers", list.len());
            list.iter().map(one).collect()
        };

        let c = Self {
            n_embd: int("embedding_length")?,
            n_vocab: int("vocab_size")?,
            n_layer: all - n_layer_mtp,
            n_layer_mtp,
            is_recurrent,
            n_head: int("attention.head_count")?,
            rms_eps: real("attention.layer_norm_rms_epsilon")?,
            context_length: int("context_length")?,
            n_dense: int_or("leading_dense_block_count", 0)?,
            n_ff: int("feed_forward_length")?,
            n_ff_exp: int("expert_feed_forward_length")?,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            n_expert_shared: int_or("expert_shared_count", 1)?,
            expert_scale: real_or("expert_weights_scale", 1.0)?,
            expert_norm: g.get(&key("expert_weights_norm")).and_then(Value::as_u64) == Some(1),
            clamp_routed: clamp("swiglu_clamp_exp")?,
            clamp_shared: clamp("swiglu_clamp_shexp")?,
            q_rank: int("attention.q_lora_rank")?,
            head_k: int("attention.key_length_mla")?,
            head_v: int("attention.value_length_mla")?,
            idx_heads: int("attention.indexer.head_count")?,
            idx_dim: int("attention.indexer.key_length")?,
            idx_top: int("attention.indexer.top_k")?,
            idx_pool: int("attention.indexer.kpool")?,
            conv: int("ssm.conv_kernel")?,
            gate_low: real_or("kda.gate_lower_bound", f32::NEG_INFINITY)?,
            hyper_iterations: int("hyper_connection.sinkhorn_iterations")?,
            hyper_eps: real("hyper_connection.epsilon")?,
        };
        let fixed = [
            ("attention.kv_lora_rank", LATENT),
            ("kda.head_dim", DELTA),
            ("hyper_connection.count", HYPER),
        ];
        for (name, kernels) in fixed {
            let value = int(name)?;
            ensure!(value == kernels, "{name} is {value}, and the kernels are written for {kernels}");
        }
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        let c = self;
        let large = 1..=1 << 24;
        for (name, v) in [("vocabulary", c.n_vocab), ("feed-forward", c.n_ff)] {
            ensure!(large.contains(&v), "{name} size {v}");
        }
        let limits = [
            ("embedding", c.n_embd, 32, 1 << 20),
            ("expert", c.n_ff_exp, 32, 1 << 20),
            ("heads", c.n_head, 16, 64),
            ("query head", c.head_k, 32, 1024),
            ("value head", c.head_v, 1, 1024),
            ("query rank", c.q_rank, 32, SMALL),
            ("indexer key", c.idx_dim, 32, 128),
        ];
        for (name, v, step, most) in limits {
            ensure!(v > 0 && v % step == 0 && v <= most, "{name} size {v} (a multiple of {step}, up to {most})");
        }
        ensure!((2..=8).contains(&c.conv), "convolutions over {} tokens", c.conv);
        ensure!((1..=4096).contains(&c.idx_pool), "indexer pools of {}", c.idx_pool);
        ensure!((c.idx_pool..=1 << 20).contains(&c.idx_top), "an indexer that chooses {}", c.idx_top);
        ensure!(c.idx_heads > 0 && c.idx_heads * c.idx_dim <= c.wide(), "{} indexer heads", c.idx_heads);
        ensure!(c.hyper_iterations <= 64, "{} iterations for the hyper-connections", c.hyper_iterations);
        let experts = 1..=c.n_expert.min(u16::MAX as usize);
        ensure!(experts.contains(&c.n_expert_used), "{} of {} experts per token", c.n_expert_used, c.n_expert);
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        layer >= self.n_dense
    }

    /// Values per token of the linear attention's queries, keys and values.
    pub fn delta(&self) -> usize {
        self.n_head * DELTA
    }

    /// Values per token of the large scratch buffers: enough for the widest thing between two products.
    pub fn wide(&self) -> usize {
        // the indexer's keys and gates share one of them
        [self.n_ff, self.delta(), self.n_head * self.head_k, self.n_head * self.head_v, 2 * self.idx_dim]
            .into_iter()
            .max()
            .expect("not empty")
    }
}

/// Values per token of the small scratch buffers.
pub const SMALL: usize = 2048;
