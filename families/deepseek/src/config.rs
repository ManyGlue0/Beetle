//! Model hyperparameters from the GGUF metadata (`deepseek4.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};

use crate::ops::{BLOCK, GROUP, HYPER, Rope, Sinkhorn};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "deepseek4";

/// Positions to a compressed row in the layers that also have an indexer.
pub const INDEXED: usize = 4;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// Values per head, and of the one row per position that is key and value to all heads.
    pub head: usize,
    pub rms_eps: f32,
    pub context_length: usize,

    /// Positions that attention sees one by one: the last ones.
    pub window: usize,
    /// Per layer: how many positions make one row of what lies before the window; 0: none does.
    pub ratios: Vec<usize>,
    pub ropes: Vec<Rope>,

    /// The indexer, which chooses the `idx_top` compressed rows that attention sees once there are more.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top: usize,

    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_scale: f32,
    /// Per layer, the limit of the gated activations.
    pub clamp: Vec<f32>,

    pub hyper: Sinkhorn,
}

impl Config {
    pub fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a DeepSeek V4 (`{ARCHITECTURE}`) model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let int_or = |s: &str, default: usize| if g.get(&key(s)).is_some() { int(s) } else { Ok(default) };
        let real = |s: &str| g.f64(&key(s)).map(|v| v as f32);
        let real_or = |s: &str, default: f32| if g.get(&key(s)).is_some() { real(s) } else { Ok(default) };

        let n_layer = int("block_count")?;
        ensure!((1..=1024).contains(&n_layer), "{n_layer} layers");
        let per_layer = |s: &str, default: f64| -> Result<Vec<f64>> {
            let Some(value) = g.get(&key(s)) else { return Ok(vec![default; n_layer]) };
            let one = |v: &Value| v.as_f64().with_context(|| format!("{s}: not a number"));
            let Some(list) = value.as_arr() else { return Ok(vec![one(value)?; n_layer]) };
            ensure!(list.len() >= n_layer, "{s} has {} entries for {n_layer} layers", list.len());
            list[..n_layer].iter().map(one).collect()
        };
        let ratios: Vec<usize> = per_layer("attention.compress_ratios", 0.0)?.iter().map(|&r| r as usize).collect();

        // compressed layers have positions of their own, stretched to the context without a change in magnitude
        let plain = Rope {
            dims: int("rope.dimension_count")?,
            original_context: 0,
            base: real("rope.freq_base")?,
            scale: 1.0,
            extrapolation: 0.0,
            attention: 1.0,
            beta_fast: real_or("rope.scaling.yarn_beta_fast", 32.0)?,
            beta_slow: real_or("rope.scaling.yarn_beta_slow", 1.0)?,
        };
        let mut far = plain;
        if ratios.iter().any(|&r| r > 0) {
            let base = real_or("attention.compress_rope_freq_base", 0.0)?;
            let factor = real_or("rope.scaling.factor", 1.0)?;
            far.original_context = int("rope.scaling.original_context_length")?;
            if base > 0.0 {
                far.base = base;
            }
            if factor > 0.0 {
                far.scale = 1.0 / factor;
            }
            if factor > 1.0 {
                far.extrapolation = 1.0;
                far.attention = 1.0 / (1.0 + 0.1 * (1.0 / far.scale).ln());
            }
        }

        let c = Self {
            n_embd: int("embedding_length")?,
            n_vocab: int("vocab_size")?,
            n_layer,
            n_head: int("attention.head_count")?,
            head: int("attention.key_length")?,
            rms_eps: real_or("attention.layer_norm_rms_epsilon", 1e-6)?,
            context_length: int("context_length")?,
            window: int_or("attention.sliding_window", 128)?,
            ropes: ratios.iter().map(|&r| if r > 0 { far } else { plain }).collect(),
            ratios,
            idx_heads: int_or("attention.indexer.head_count", 64)?,
            idx_dim: int_or("attention.indexer.key_length", 128)?,
            idx_top: int_or("attention.indexer.top_k", 512)?,
            n_ff: int("expert_feed_forward_length")?,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            expert_scale: real_or("expert_weights_scale", 1.5)?,
            clamp: per_layer("swiglu_clamp_exp", 10.0)?.iter().map(|&v| v as f32).collect(),
            hyper: Sinkhorn {
                iterations: int_or("hyper_connection.sinkhorn_iterations", 20)?,
                eps: real_or("hyper_connection.epsilon", 1e-6)?,
            },
        };
        let hyper = int_or("hyper_connection.count", HYPER)?;
        ensure!(hyper == HYPER, "{hyper} hyper-connection streams, and the kernels are written for {HYPER}");
        // 4: the root of a softplus
        let gating = int_or("expert_gating_func", 4)?;
        ensure!(gating == 4, "the experts' scores have an unknown function ({gating})");
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        let c = self;
        ensure!((1..=1 << 24).contains(&c.n_vocab), "vocabulary size {}", c.n_vocab);
        let limits = [
            ("embedding", c.n_embd, BLOCK, 1 << 16),
            ("expert", c.n_ff, BLOCK, 1 << 16),
            ("head", c.head, 64, 1024),
            ("window", c.window, 1, 4096),
        ];
        for (name, v, step, most) in limits {
            ensure!(v > 0 && v % step == 0 && v <= most, "{name} size {v} (a multiple of {step}, up to {most})");
        }
        // the experts' kernels share a row among at least 8 threads
        ensure!(c.n_embd.min(c.n_ff) >= 8 * BLOCK, "experts of {} by {} values", c.n_embd, c.n_ff);
        ensure!((1..=256).contains(&c.n_head), "{} heads", c.n_head);
        ensure!((c.n_head * c.head).is_multiple_of(BLOCK), "{} heads of {}", c.n_head, c.head);
        ensure!(c.ratios.iter().all(|&r| r <= 4096), "compression ratios {:?}", c.ratios);
        if c.ratios.contains(&INDEXED) {
            ensure!(c.idx_dim == 128, "indexer keys of {}", c.idx_dim);
            ensure!((1..=256).contains(&c.idx_heads) && c.idx_top > 0, "{} indexer heads", c.idx_heads);
        }
        for r in &c.ropes {
            let whole = r.dims > 0 && r.dims.is_multiple_of(2) && (r.dims <= c.head) && r.dims <= c.idx_dim;
            ensure!(whole && r.base > 0.0 && r.scale > 0.0, "positions as {r:?}");
        }
        let experts = 1..=c.n_expert.min(u16::MAX as usize).min(GROUP);
        ensure!(experts.contains(&c.n_expert_used), "{} of {} experts per token", c.n_expert_used, c.n_expert);
        ensure!(c.hyper.iterations <= 64, "{} iterations for the hyper-connections", c.hyper.iterations);
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }

    /// Values per token of all heads.
    pub fn heads(&self) -> usize {
        self.n_head * self.head
    }

    /// Contexts are multiples of this, so that they end with a whole row in every layer.
    pub fn step(&self) -> usize {
        self.ratios.iter().copied().max().unwrap_or(0).max(1)
    }

    /// The longest context whose rows `rows` can hold, those of the window included.
    pub fn longest(&self, rows: usize) -> usize {
        let least = self.ratios.iter().copied().filter(|&r| r > 0).min();
        let most = least.map_or(self.context_length, |ratio| rows.saturating_sub(self.window) * ratio);
        most.min(self.context_length) / self.step() * self.step()
    }
}
