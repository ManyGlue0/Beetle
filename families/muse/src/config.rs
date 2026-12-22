//! Model hyperparameters from the GGUF metadata (`muse-glimmer.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};
use monopoly_cuda::attention::Heads;
use monopoly_cuda::kv::KvFormats;
use monopoly_engine::{Memory, Rope, Shape, Soften};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "muse-glimmer";

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub context_length: usize,
    pub heads: Heads,
    /// Per layer: how many of the last positions it attends to, 0 for all.
    pub windows: Vec<usize>,
    pub rope_base: f32,
    pub logit_scale: f32,
    pub logit_cap: f32,
}

impl monopoly_engine::Config for Config {
    fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a Muse Glimmer (`{ARCHITECTURE}`) model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let float = |s: &str| g.f64(&key(s)).map(|v| v as f32);

        let n_layer = int("block_count")?;
        ensure!((1..=1024).contains(&n_layer), "{n_layer} layers");
        let window = int("attention.sliding_window")?;
        let pattern = g.get(&key("attention.sliding_window_pattern"));
        let windowed: Vec<bool> = match pattern.and_then(Value::as_arr) {
            Some(list) => list.iter().map(|v| matches!(v, Value::Bool(true)) || v.as_u64() == Some(1)).collect(),
            // all but every so many-th layer
            None => {
                let every = pattern.and_then(Value::as_u64).unwrap_or(4) as usize;
                ensure!(every > 0, "a window in every 0th layer");
                (0..n_layer).map(|l| (l + 1) % every != 0).collect()
            }
        };
        ensure!(windowed.len() >= n_layer, "{} kinds of layer for {n_layer} layers", windowed.len());

        let (size, rms_eps) = (int("attention.key_length")?, float("attention.layer_norm_rms_epsilon")?);
        ensure!(int("attention.value_length")? == size, "keys of {size} values, and other values");
        let c = Self {
            n_embd: int("embedding_length")?,
            n_vocab: g.tensor("token_embd.weight").context("there is no token_embd.weight")?.n_rows(),
            n_layer,
            n_ff: int("feed_forward_length")?,
            rms_eps,
            context_length: int("context_length")?,
            heads: Heads::new(int("attention.head_count")?, int("attention.head_count_kv")?, size, size, rms_eps),
            windows: windowed[..n_layer].iter().map(|&w| if w { window } else { 0 }).collect(),
            rope_base: float("rope.freq_base")?,
            logit_scale: float("logit_scale")?,
            logit_cap: float("final_logit_softcapping")?,
        };
        c.check(window).context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    fn shape(&self, kv: KvFormats) -> Shape {
        let layer = |&window: &usize| {
            [kv.keys, kv.values].map(|f| Memory::Rows { bytes: self.heads.kv * f.row_bytes(self.heads.size), window })
        };
        Shape {
            vocab: self.n_vocab,
            width: self.n_embd,
            context: self.context_length,
            layers: self.windows.iter().map(|window| layer(window).to_vec()).collect(),
            ropes: vec![Rope {
                base: self.rope_base,
                n_rot: self.heads.n_rot,
                sections: [0; 4],
                neighbours: true,
                factors: None,
            }],
            widest: self.n_embd.max(self.n_ff).max(self.heads.values()),
            parts: 2 * self.n_ff,
            drafting: Vec::new(),
        }
    }

    /// The attention's, the feed-forward block's.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>> {
        vec![self.heads.scratch(chunks(self.heads.kv)).to_vec(), vec![2 * self.n_ff, self.n_ff]]
    }
}

impl Config {
    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self, window: usize) -> Result<()> {
        let c = self;
        ensure!((1..=1 << 24).contains(&c.n_vocab), "vocabulary size {}", c.n_vocab);
        for (name, n) in [("embedding", c.n_embd), ("feed-forward", c.n_ff)] {
            // what the kernels for batches need
            ensure!(n > 0 && n % 128 == 0 && n <= 1 << 16, "{name} size {n} (a multiple of 128, up to 65536)");
        }
        c.heads.check()?;
        ensure!((1..=1 << 24).contains(&window), "a window of {window} tokens");
        ensure!(c.rope_base > 0.0, "a rope base of {}", c.rope_base);
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        let logits = c.logit_scale > 0.0 && c.logit_scale.is_finite() && c.logit_cap > 0.0 && c.logit_cap.is_finite();
        ensure!(logits, "logits are scaled by {} and end at {}", c.logit_scale, c.logit_cap);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }

    /// The attention of layer `l`. Only the ones with a window know where the tokens are.
    pub fn heads_of(&self, l: usize) -> Heads {
        Heads { n_rot: if self.windows[l] > 0 { self.heads.n_rot } else { 0 }, ..self.heads }
    }

    pub fn soften(&self) -> Soften {
        Soften { scale: self.logit_scale, cap: self.logit_cap }
    }
}
