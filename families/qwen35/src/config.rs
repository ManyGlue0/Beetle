//! Model hyperparameters from the GGUF metadata (`qwen35.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};
use monopoly_cuda::gated::{ATTENTION_HEAD, DELTA_HEAD, DeltaShape, Gate, Heads};
use monopoly_cuda::kv::KvFormats;
use monopoly_engine::{Memory, Rope, Shape};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "qwen35";

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    /// Without the drafting head's.
    pub n_layer: usize,
    /// Layers of the drafting head, which come after the others in the file.
    pub n_layer_mtp: usize,
    /// The drafting head is there, and of the kind that is known here: one layer that shares the trunk's vocabulary.
    pub has_head: bool,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub context_length: usize,
    /// Per layer: a DeltaNet, or attention.
    pub is_recurrent: Vec<bool>,
    pub heads: Heads,
    pub rope_base: f32,
    pub rope_sections: [u32; 4],
    pub delta: DeltaShape,
}

impl monopoly_engine::Config for Config {
    fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a Qwen3.5 (`{ARCHITECTURE}`) model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);

        let all = int("block_count")?;
        let n_layer_mtp = g.get(&key("nextn_predict_layers")).and_then(Value::as_u64).unwrap_or(0) as usize;
        ensure!((1..=1024).contains(&all) && n_layer_mtp < all, "{all} layers, {n_layer_mtp} of them for drafting");
        let n_layer = all - n_layer_mtp;
        let of_head = |s: &str| g.tensor(&format!("blk.{n_layer}.nextn.{s}.weight")).is_some();
        let own_vocabulary = of_head("embed_tokens") || of_head("shared_head_head");
        let is_recurrent = match g.get(&key("attention.recurrent_layers")).and_then(Value::as_arr) {
            Some(list) => list.iter().map(|v| v.as_u64() == Some(1)).collect(),
            None => {
                let every = int("full_attention_interval")?;
                ensure!(every > 0, "attention in every 0th layer");
                (0..n_layer).map(|l| (l + 1) % every != 0).collect::<Vec<_>>()
            }
        };
        ensure!(is_recurrent.len() >= n_layer, "{} kinds of layer for {n_layer} layers", is_recurrent.len());

        let rms_eps = g.f64(&key("attention.layer_norm_rms_epsilon"))? as f32;
        let n_rot = int("rope.dimension_count")?;
        let mut rope_sections = [0; 4];
        for (size, value) in rope_sections.iter_mut().zip(g.arr(&key("rope.dimension_sections"))?) {
            *size = value.as_u64().context("a section of the positions is not a number")? as u32;
        }
        for size in ["attention.key_length", "attention.value_length"] {
            let n = int(size)?;
            ensure!(n == ATTENTION_HEAD, "{size} is {n}, and the kernels are written for {ATTENTION_HEAD}");
        }
        let state = int("ssm.state_size")?;
        ensure!(state == DELTA_HEAD, "DeltaNet heads of {state} values, and the kernels are written for {DELTA_HEAD}");

        let c = Self {
            n_embd: int("embedding_length")?,
            n_vocab: g.tensor("token_embd.weight").context("there is no token_embd.weight")?.n_rows(),
            n_layer,
            n_layer_mtp,
            has_head: n_layer_mtp == 1 && of_head("eh_proj") && !own_vocabulary,
            n_ff: int("feed_forward_length")?,
            rms_eps,
            context_length: int("context_length")?,
            is_recurrent: is_recurrent[..n_layer].to_vec(),
            heads: Heads {
                queries: int("attention.head_count")?,
                kv: int("attention.head_count_kv")?,
                n_rot,
                eps: rms_eps,
            },
            rope_base: g.f64(&key("rope.freq_base"))? as f32,
            rope_sections,
            delta: DeltaShape {
                k_heads: int("ssm.group_count")?,
                v_heads: int("ssm.time_step_rank")?,
                conv: int("ssm.conv_kernel")?,
                eps: rms_eps,
                gate: Gate::Silu,
            },
        };
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    fn shape(&self, kv: KvFormats) -> Shape {
        let (c, h) = (self, &self.heads);
        let layer = |&recurrent: &bool| if recurrent { c.delta_net() } else { c.attention(kv) };
        let input = if c.has_head { 2 * c.n_embd } else { c.n_embd };
        Shape {
            vocab: c.n_vocab,
            width: c.n_embd,
            context: c.context_length,
            layers: c.is_recurrent.iter().map(layer).collect(),
            ropes: vec![Rope { base: c.rope_base, n_rot: h.n_rot, sections: c.rope_sections }],
            widest: input.max(c.n_ff).max(h.queries * ATTENTION_HEAD).max(c.delta.values()),
            parts: 2 * c.n_ff,
            drafting: (c.n_layer..c.n_layer + c.n_layer_mtp).map(|l| format!("blk.{l}.")).collect(),
        }
    }

    /// The DeltaNet's, the attention's, the feed-forward block's.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>> {
        let attention = self.heads.scratch(chunks(self.heads.kv));
        vec![self.delta.scratch().to_vec(), attention.to_vec(), vec![2 * self.n_ff, self.n_ff]]
    }
}

impl Config {
    /// What a DeltaNet remembers: the last inputs of its conv, and the state of each head.
    fn delta_net(&self) -> Vec<Memory> {
        let (conv, heads) = self.delta.state_bytes();
        vec![Memory::Changing(conv), Memory::Changing(heads)]
    }

    /// What an attention layer does: keys and values.
    pub fn attention(&self, kv: KvFormats) -> Vec<Memory> {
        [kv.keys, kv.values].map(|f| Memory::Rows(self.heads.kv * f.row_bytes())).to_vec()
    }

    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        let (c, h, d) = (self, &self.heads, &self.delta);
        ensure!((1..=1 << 24).contains(&c.n_vocab), "vocabulary size {}", c.n_vocab);
        for (name, n) in [("embedding", c.n_embd), ("feed-forward", c.n_ff)] {
            // what the kernels for batches need
            ensure!(n > 0 && n % 128 == 0 && n <= 1 << 16, "{name} size {n} (a multiple of 128, up to 65536)");
        }
        ensure!((1..=256).contains(&h.queries) && (1..=h.queries).contains(&h.kv), "{h:?}");
        h.check()?;
        let rope_ok = (2..=ATTENTION_HEAD).contains(&h.n_rot) && h.n_rot % 2 == 0 && c.rope_base > 0.0;
        ensure!(rope_ok, "{} rotated values with the base {}", h.n_rot, c.rope_base);
        ensure!((1..=256).contains(&d.k_heads) && (1..=256).contains(&d.v_heads), "{d:?}");
        ensure!(d.v_heads % d.k_heads == 0, "{} DeltaNet heads share {} keys", d.v_heads, d.k_heads);
        ensure!((2..=16).contains(&d.conv), "a conv over {} tokens", d.conv);
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }
}
