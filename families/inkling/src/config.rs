//! What the kernels need to know about the shape of the model, and the order in which a token goes through its layers.
//!
//! Files come in two layouts. In the older one (`inkling2`) the metadata counts every visit of a layer, 48 in Inkling 2
//! Mini, though there are weights for 24. In the newer one (`inkling2_loop`) it counts the layers.

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::{Header, Value};

pub const ARCHITECTURES: [&str; 2] = ["inkling2", "inkling2_loop"];

/// Sizes that the kernels are written for.
pub const WIDTH: usize = 2304;
pub const HEADS: usize = 24;
pub const HEADS_KV: usize = 8;
pub const HEAD: usize = 128;
/// Keys or values of a token.
pub const KV: usize = HEADS_KV * HEAD;
/// Queries of a token.
pub const QUERIES: usize = HEADS * HEAD;
/// Values with which a head describes how much it cares about each distance.
pub const RELATIVE: usize = 16;
pub const EXPERT: usize = 1152;
/// Experts a token goes to.
pub const CHOSEN: usize = 8;
/// Tokens that a short convolution looks at.
pub const TAPS: usize = 4;

#[derive(Clone, Debug)]
pub struct Config {
    /// Rows of the output matrix.
    pub n_vocab: usize,
    /// Tokens that exist; the rows after them are padding.
    pub n_tokens: usize,
    pub n_layer: usize,
    pub n_expert: usize,
    pub expert_scale: f32,
    pub act_gate: f32,
    pub act_linear: f32,
    pub rms_eps: f32,
    /// Tokens that the layers with a sliding window see.
    pub window: usize,
    /// For each layer, whether it has a sliding window.
    pub sliding: Vec<bool>,
    /// Layers per block. A block starts from its input alone, and what comes later can look back at that input.
    pub block: usize,
    /// Distances that the relative bias covers.
    pub distances: usize,
    pub clip_qk: f32,
    pub clip_relative: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub soft_cap: f32,
    /// The layers that run `passes` times.
    pub looped: std::ops::Range<usize>,
    pub passes: usize,
    /// Rank of the gates that mix the previous pass into the next.
    pub gate_rank: usize,
    pub context_length: usize,
}

/// One run of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    /// What it remembers of earlier tokens: each visit has a cache of its own.
    pub slot: usize,
    pub layer: usize,
    /// 0, or how many times the layer has run for this token already.
    pub pass: usize,
}

impl Config {
    pub fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(ARCHITECTURES.contains(&arch), "a `{arch}` model is not an Inkling model");
        let key = |s: &str| format!("{arch}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let real = |s: &str| g.f64(&key(s)).map(|v| v as f32);
        // one value for all layers, or a list of equal ones
        let same = |s: &str| -> Result<usize> {
            let name = key(s);
            let value = g.get(&name).with_context(|| format!("{name} is missing"))?;
            let list = value.as_arr().unwrap_or(std::slice::from_ref(value));
            let first = list.first().and_then(Value::as_u64).with_context(|| format!("{name} is not a number"))?;
            ensure!(list.iter().all(|v| v.as_u64() == Some(first)), "{name} differs between layers");
            Ok(first as usize)
        };

        let blocks = int("block_count")?;
        let (looped, passes, again);
        if arch == "inkling2_loop" {
            if let Some(Value::Bool(true)) = g.get(&key("loop.varying")) {
                bail!("layers that run a varying number of times are not supported");
            }
            (looped, passes) = (int("loop.start")?..int("loop.end")?, int("loop.count")?);
            again = 0;
        } else {
            (looped, passes) = (int("loop.core_start")?..int("loop.core_end")?, int("num_loops")?);
            again = passes.saturating_sub(1).saturating_mul(looped.len());
        }
        let layers = blocks.checked_sub(again).filter(|&n| n <= 512 && looped.end <= n);
        let n_layer = layers.filter(|_| passes >= 2 && passes <= 64 && !looped.is_empty());
        let n_layer = n_layer.with_context(|| format!("layers {looped:?} run {passes} times, of {blocks} in all"))?;

        let mut c = Self {
            n_vocab: int("vocab_size")?,
            n_tokens: int("vocab_size_unpadded")?,
            n_layer,
            n_expert: int("expert_count")?,
            expert_scale: real("expert_weights_scale")?,
            act_gate: real("activation.situ_beta")?,
            act_linear: real("activation.situ_linear_beta")?,
            rms_eps: real("attention.layer_norm_rms_epsilon")?,
            window: int("attention.sliding_window")?,
            sliding: Vec::new(),
            block: int("attn_res.block_size")?,
            distances: int("attention.relative_extent")?,
            clip_qk: real("attention.qk_clip")?,
            clip_relative: real("attention.relative_clip")?,
            log_scale_floor: real("attention.log_scale_floor")?,
            log_scale_alpha: real("attention.log_scale_alpha")?,
            soft_cap: if g.get(&key("final_logit_softcapping")).is_some() { real("final_logit_softcapping")? } else { 0.0 },
            looped,
            passes,
            gate_rank: int("loop.gate_rank")?,
            context_length: int("context_length")?,
        };
        let sizes = [
            ("embedding_length", int("embedding_length")?, WIDTH),
            ("attention.head_count", same("attention.head_count")?, HEADS),
            ("attention.head_count_kv", same("attention.head_count_kv")?, HEADS_KV),
            ("attention.key_length", int("attention.key_length")?, HEAD),
            ("attention.relative_length", int("attention.relative_length")?, RELATIVE),
            ("expert_feed_forward_length", int("expert_feed_forward_length")?, EXPERT),
            ("expert_used_count", int("expert_used_count")?, CHOSEN),
            ("shortconv.l_cache", int("shortconv.l_cache")?, TAPS),
        ];
        for (name, value, kernels) in sizes {
            ensure!(value == kernels, "{name} is {value}, and the kernels are written for {kernels}");
        }

        // the pattern lists either the layers or their visits
        let name = key("attention.sliding_window_pattern");
        let pattern: Vec<bool> = g.arr(&name)?.iter().map(|v| v.as_u64().is_some_and(|v| v != 0)).collect();
        c.sliding = if pattern.len() == c.n_layer {
            pattern
        } else {
            ensure!(pattern.len() == c.visits().len(), "{name} has {} entries", pattern.len());
            // in the order of the visits
            let mut sliding = vec![false; c.n_layer];
            for (visit, &is) in c.visits().iter().zip(&pattern) {
                sliding[visit.layer] = is;
            }
            sliding
        };
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<()> {
        ensure!((CHOSEN..=128).contains(&self.n_expert), "{} experts", self.n_expert);
        ensure!(self.n_tokens > 0 && self.n_tokens <= self.n_vocab, "{} tokens in {} rows", self.n_tokens, self.n_vocab);
        ensure!(self.gate_rank > 0 && self.gate_rank.is_multiple_of(8), "gates of rank {}", self.gate_rank);
        let aligned = self.block > 0 && [self.looped.start, self.looped.end].iter().all(|l| l.is_multiple_of(self.block));
        ensure!(aligned, "layers {:?} are not whole blocks of {}", self.looped, self.block);
        ensure!(self.window > 0 && self.distances > 0 && self.context_length > 0, "an empty window or context");
        Ok(())
    }

    /// The layers a token goes through, in order.
    pub fn visits(&self) -> Vec<Visit> {
        let once = |layer| Visit { slot: layer, layer, pass: 0 };
        let mut all: Vec<Visit> = (0..self.looped.start).map(once).collect();
        for pass in 0..self.passes {
            // the first pass has the slots of the layers, the others come after them
            let first = if pass == 0 { self.looped.start } else { self.n_layer + (pass - 1) * self.looped.len() };
            all.extend(self.looped.clone().zip(first..).map(|(layer, slot)| Visit { slot, layer, pass }));
        }
        all.extend((self.looped.end..self.n_layer).map(once));
        all
    }
}
