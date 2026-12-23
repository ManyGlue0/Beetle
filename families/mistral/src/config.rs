//! Model hyperparameters from the GGUF metadata (`nemochonk.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};
use monopoly_cuda::attention::Heads;
use monopoly_cuda::kv::KvFormats;
use monopoly_engine::{Gating, Memory, Mixture, Rope, Score, Shape};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "nemochonk";

/// The residual streams that the layers read a mix of.
pub const STREAMS: usize = 3;
/// Updates of a DeltaNet's state for each token.
pub const UPDATES: usize = 3;
/// Values of a DeltaNet head's keys, and of its values.
pub const KEYS: usize = 128;
pub const VALUES: usize = 64;
/// Values of an indexer head.
pub const INDEX: usize = 128;
/// The hidden values of a feed-forward block are max(16 tanh(x / 16), 0)^2.
const SQUARE: Gating = Gating::Square { limit: 16.0 };

/// Tokens whose positions the indexer scores at the same time.
pub const SCORED: usize = 64;

const F32: usize = size_of::<f32>();

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mixer {
    DeltaNet,
    Attention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Inner {
    None,
    /// With so many values in between.
    Dense(usize),
    Experts,
}

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub mixer: Mixer,
    pub inner: Inner,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    /// Of the indexer's norms.
    pub norm_eps: f32,
    pub context_length: usize,
    /// The model's, and then the drafting layer's if the file has it.
    pub blocks: Vec<Block>,
    /// How many of them are the model's.
    pub n_layer: usize,
    pub heads: Heads,
    /// The indexer's heads, and how many positions it picks.
    pub index_heads: usize,
    pub picked: usize,
    /// The DeltaNets' heads, and how many tokens their conv spans.
    pub delta_heads: usize,
    pub conv: usize,
    /// The least the logarithm of a state's decay can be.
    pub decay_min: Option<f32>,
    pub experts: Mixture,
    /// Values that the experts read and write.
    pub latent: usize,
}

/// A number for each block, or one for all.
fn each(g: &Header, key: &str, count: usize) -> Result<Vec<usize>> {
    let value = g.get(key).with_context(|| format!("there is no {key}"))?;
    let int = |v: &Value| v.as_u64().map(|v| v as usize).with_context(|| format!("{key} is not a number"));
    let Some(list) = value.as_arr() else { return Ok(vec![int(value)?; count]) };
    ensure!(list.len() == count, "{key} has {} numbers for {count} blocks", list.len());
    list.iter().map(int).collect()
}

impl monopoly_engine::Config for Config {
    fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a Mistral 5 Nano (`{ARCHITECTURE}`) model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let float = |s: &str| g.f64(&key(s)).map(|v| v as f32);

        let count = int("block_count")?;
        let drafting = int("nextn_predict_layers").unwrap_or(0);
        ensure!((2..=1024).contains(&count) && drafting <= 1, "{count} blocks, {drafting} of them for drafting");
        let kv = each(g, &key("attention.head_count_kv"), count)?;
        let dense = each(g, &key("feed_forward_length"), count)?;
        let routed = each(g, &key("expert_feed_forward_length"), count)?;
        ensure!(kv.iter().all(|&n| n <= 1), "attention with more than one KV head");
        let size = routed.iter().copied().max().unwrap_or(0);
        ensure!(routed.iter().all(|&n| n == 0 || n == size), "experts of several sizes");
        let block = |i: usize| Block {
            mixer: if kv[i] == 0 { Mixer::DeltaNet } else { Mixer::Attention },
            inner: match (dense[i], routed[i]) {
                (_, 1..) => Inner::Experts,
                (0, 0) => Inner::None,
                (n, 0) => Inner::Dense(n),
            },
        };
        let score = match g.str(&key("router_bias_space"))? {
            "score" => Score::Sigmoid,
            "logit" => Score::SigmoidOfBiased,
            other => anyhow::bail!("a bias on the experts' {other}s is not supported"),
        };
        let normalized = matches!(g.get(&key("expert_weights_norm")), Some(Value::Bool(true)));
        ensure!(normalized && int("expert_gating_func")? == 2, "experts are not weighted by a normalized sigmoid");
        ensure!(int("expert_shared_count")? == 1, "not one shared expert");
        ensure!(int("hyper_connection.count")? == STREAMS, "the residual is not {STREAMS} streams");

        let (head, rms_eps) = (int("attention.key_length")?, float("attention.layer_norm_rms_epsilon")?);
        ensure!(int("attention.value_length")? == head, "keys of {head} values, and other values");
        let delta_heads = int("ssm.group_count")?;
        let same = int("ssm.time_step_rank")? == delta_heads && int("ssm.inner_size")? == VALUES * delta_heads;
        ensure!(same && int("ssm.state_size")? == KEYS, "DeltaNet heads that are not {KEYS} by {VALUES}");
        ensure!(int("attention.indexer.key_length")? == INDEX, "indexer heads that do not have {INDEX} values");

        let c = Self {
            n_embd: int("embedding_length")?,
            n_vocab: g.tensor("token_embd.weight").context("there is no token_embd.weight")?.n_rows(),
            rms_eps,
            norm_eps: float("attention.layer_norm_epsilon")?,
            context_length: int("context_length")?,
            blocks: (0..count).map(block).collect(),
            n_layer: count - drafting,
            heads: Heads::new(int("attention.head_count")?, 1, head, 0, rms_eps),
            index_heads: int("attention.indexer.head_count")?,
            picked: int("attention.indexer.top_k")?,
            delta_heads,
            conv: int("ssm.conv_kernel")?,
            decay_min: float("ssm.decay_min").ok().filter(|&least| least < 0.0),
            experts: Mixture {
                count: int("expert_count")?,
                used: int("expert_used_count")?,
                inner: size,
                score,
                scale: float("expert_weights_scale")?,
                gating: SQUARE,
            },
            latent: int("moe_latent_size")?,
        };
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    fn shape(&self, kv: KvFormats) -> Shape {
        let layer = |block: &Block| match block.mixer {
            Mixer::DeltaNet => self.delta_net(),
            Mixer::Attention => self.attention(kv),
        };
        let used = &self.experts;
        let inner = self.widest_inner();
        Shape {
            vocab: self.n_vocab,
            width: self.n_embd,
            context: self.context_length,
            layers: self.blocks[..self.n_layer].iter().map(layer).collect(),
            // positions are not told to attention
            ropes: vec![Rope { base: 1.0, n_rot: 0, sections: [0; 4], neighbours: false, factors: None }],
            // the drafting layer's projection reads two rows at once
            widest: (2 * self.n_embd).max(inner).max(self.heads.values()).max(used.widest()),
            parts: 2 * self.delta_row().max(inner),
            drafting: vec![format!("blk.{}.", self.n_layer)],
        }
    }

    /// The DeltaNet's, the attention's and the indexer's, the feed-forward block's, the experts'. Each list starts with
    /// what a layer keeps from one of its parts to the next: `Common`.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>> {
        let d = self.n_embd;
        let common = [STREAMS * d, d, d, d / 4, d / 32];
        let list = |parts: &[usize]| [&common[..], parts].concat();
        let (h, v) = (self.delta_heads, VALUES * self.delta_heads);
        let index = [INDEX, d, self.index_heads * INDEX, self.index_heads, self.picked, 1];
        let experts = self.experts.scratch(self.latent);
        vec![
            list(&[self.delta_row(), self.channels(), GRAMS * h, v]),
            list(&[&index[..], &self.heads.scratch(chunks(1))].concat()),
            list(&[self.widest_inner(), self.widest_inner()]),
            list(&[&[self.latent][..], &experts].concat()),
        ]
    }

    /// The indexer's scores.
    fn by_position(&self) -> usize {
        SCORED * F32
    }
}

/// Products of a DeltaNet head's queries and keys of a token with each other.
const GRAMS: usize = UPDATES * (UPDATES + 1) / 2;

impl Config {
    /// Values of a DeltaNet's conv for a token: the queries, and the keys and values of each update.
    pub fn channels(&self) -> usize {
        self.delta_heads * (KEYS + UPDATES * (KEYS + VALUES))
    }

    /// Those, the gate's, and what each update and the decay are weighted by.
    pub fn delta_row(&self) -> usize {
        self.channels() + self.delta_heads * (VALUES + UPDATES + 1)
    }

    /// The widest feed-forward block, the shared experts among them.
    fn widest_inner(&self) -> usize {
        let dense = |block: &Block| if let Inner::Dense(n) = block.inner { n } else { 0 };
        self.blocks.iter().map(dense).max().unwrap_or(0).max(self.experts.inner)
    }

    /// What a DeltaNet remembers: the last inputs of its conv, and the state of each head.
    fn delta_net(&self) -> Vec<Memory> {
        let conv = (self.conv - 1) * self.channels() * F32;
        vec![Memory::Changing(conv), Memory::Changing(self.delta_heads * KEYS * VALUES * F32)]
    }

    /// What attention does: keys and values, and the indexer's keys.
    pub fn attention(&self, kv: KvFormats) -> Vec<Memory> {
        let rows = [kv.keys, kv.values].map(|f| f.row_bytes(self.heads.size));
        let rows = rows.into_iter().chain([INDEX * size_of::<u16>()]);
        rows.map(|bytes| Memory::Rows { bytes, window: 0 }).collect()
    }

    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        ensure!((1..=1 << 24).contains(&self.n_vocab), "vocabulary size {}", self.n_vocab);
        let dense = |block: &Block| if let Inner::Dense(n) = block.inner { Some(("feed-forward", n)) } else { None };
        let sizes = [("embedding", self.n_embd), ("expert", self.experts.inner), ("latent", self.latent)];
        for (name, n) in self.blocks.iter().filter_map(dense).chain(sizes) {
            ensure!(n > 0 && n % 128 == 0 && n <= 1 << 16, "{name} size {n} (a multiple of 128, up to 65536)");
        }
        ensure!(self.n_embd <= 4096, "rows of {} values", self.n_embd);
        self.heads.check()?;
        self.experts.check()?;
        ensure!((1..=8).contains(&self.index_heads), "{} indexer heads", self.index_heads);
        ensure!((1..=1 << 16).contains(&self.picked), "{} positions picked", self.picked);
        ensure!((1..=256).contains(&self.delta_heads), "{} DeltaNet heads", self.delta_heads);
        ensure!((2..=16).contains(&self.conv), "a conv over {} tokens", self.conv);
        let last = self.blocks[self.n_layer..].iter().all(|b| b.mixer == Mixer::Attention && b.inner == Inner::Experts);
        ensure!(last, "a drafting layer without attention or experts");
        for (name, eps) in [("RMS", self.rms_eps), ("norm", self.norm_eps)] {
            ensure!(eps.is_finite() && eps >= 0.0, "{name} epsilon {eps}");
        }
        ensure!(self.context_length > 0, "a context of 0 tokens");
        Ok(())
    }
}
