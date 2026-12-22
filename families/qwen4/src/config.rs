//! Model hyperparameters from the GGUF metadata (`qwen4exp.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};

use monopoly_core::{Header, Value};
use monopoly_cuda::attention::Heads;
use monopoly_cuda::gated::{DeltaShape, Gate};

/// `general.architecture` of the family.
pub const ARCHITECTURE: &str = "qwen4exp";

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    /// trunk layers (the MTP layers follow them)
    pub n_layer: usize,
    pub n_layer_mtp: usize,
    /// per trunk + MTP layer: true = Gated DeltaNet, false = QSA attention
    pub is_recurrent: Vec<bool>,
    pub rms_eps: f32,

    pub hc: usize,
    pub hc_rank: usize,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,

    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub rope_sections: [u32; 4],

    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    /// cells per QSA block
    pub idx_block: usize,
    /// cells a token attends to at most (blocks: idx_top_k / idx_block), plus its tail
    pub idx_top_k: usize,

    pub ssm_conv: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_head_dim: usize,

    pub engram: Option<Engram>,
    pub context_length: usize,
}

/// The n-gram memory: rows of a large table, chosen by hashing the last tokens, that enter one layer. The GGUF names
/// it PLE (per-layer embedding).
#[derive(Debug, Clone)]
pub struct Engram {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos: u32,
    pub image_token: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab: Vec<u64>,
}

impl Engram {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Engram rows for a token given its predecessors (most recent first; None = before the sequence start).
    /// An EOS in the window cuts everything at and before it; the token's own EOS does not.
    pub fn rows(&self, token: u32, prev: &[Option<u32>], out: &mut [u32]) {
        let n = self.ngram;
        let mut ctx = [0u64; 8];
        ctx[0] = token as u64;
        let mut cut = false;
        for s in 1..n {
            let t = if cut { None } else { prev.get(s - 1).copied().flatten() };
            cut = cut || t.is_none_or(|t| t == self.eos);
            ctx[s] = if cut { self.eos as u64 } else { t.unwrap() as u64 };
        }
        for g in 2..=n {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..g {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            for k in 0..self.heads_per_ngram {
                let h = (g - 2) * self.heads_per_ngram + k;
                out[h] = (mixed % self.head_vocab[h] + self.head_offsets[h]) as u32;
            }
        }
    }
}

fn arr_u64(g: &Header, key: &str) -> Result<Vec<u64>> {
    g.arr(key)?
        .iter()
        .map(|v| v.as_u64().with_context(|| format!("`{key}`: not an unsigned integer")))
        .collect()
}

impl Config {
    pub fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a Qwen4 (`{ARCHITECTURE}`) model");
        let k = |s: &str| format!("qwen4exp.{s}");
        let u = |s: &str| g.u64(&k(s)).map(|v| v as usize);

        let n_layer_all = u("block_count")?;
        let n_layer_mtp = g.get(&k("nextn_predict_layers")).and_then(Value::as_u64).unwrap_or(0) as usize;
        ensure!(n_layer_mtp < n_layer_all, "bad layer counts");
        let n_layer = n_layer_all - n_layer_mtp;

        let is_recurrent: Vec<bool> = match g.get(&k("attention.recurrent_layers")).and_then(Value::as_arr) {
            Some(a) => a.iter().map(|v| v.as_u64() == Some(1)).collect(),
            None => {
                let every = u("full_attention_interval").unwrap_or(4);
                (0..n_layer_all).map(|i| i < n_layer && (i + 1) % every != 0).collect()
            }
        };
        let listed = is_recurrent.len();
        ensure!(listed == n_layer_all, "recurrent_layers has {listed} entries for {n_layer_all} layers");

        let ratios = arr_u64(g, &k("attention.compress_ratios"))?;
        let mut idx_block = 0;
        for (l, &r) in ratios.iter().enumerate() {
            if r == 0 {
                continue;
            }
            ensure!(!is_recurrent[l], "layer {l} has a QSA compress ratio but is a DeltaNet layer");
            ensure!(idx_block == 0 || idx_block == r as usize, "QSA layers must share one block size");
            idx_block = r as usize;
        }
        for l in 0..n_layer_all {
            ensure!(
                is_recurrent[l] || ratios.get(l).copied().unwrap_or(0) > 0,
                "attention layer {l} has no QSA block size (dense attention is not implemented)"
            );
        }
        let idx_top_k = u("attention.indexer.top_k")?;
        ensure!(
            idx_block > 1 && idx_top_k % idx_block == 0,
            "QSA block size {idx_block} must divide the budget {idx_top_k}"
        );

        let sections = arr_u64(g, &k("rope.dimension_sections"))?;
        let mut rope_sections = [0u32; 4];
        for (d, s) in rope_sections.iter_mut().zip(&sections) {
            *d = *s as u32;
        }

        let engram = match g.get(&k("ple.layers")).and_then(Value::as_arr) {
            Some(layers) if !layers.is_empty() => {
                ensure!(layers.len() == 1, "only one PLE layer is supported");
                let layer = layers[0].as_u64().context("ple.layers")? as usize;
                ensure!(layer < n_layer && is_recurrent[layer], "PLE layer {layer} must be a trunk DeltaNet layer");
                let p = Engram {
                    layer,
                    ngram: u("ple.ngram_size")?,
                    heads_per_ngram: u("ple.heads_per_ngram")?,
                    head_dim: u("embedding_length_per_layer_input")?,
                    conv_kernel: u("ple.conv_kernel")?,
                    eos: u("ple.eos_token_id")? as u32,
                    image_token: g.get(&k("ple.image_token_id")).and_then(Value::as_u64).map_or(0, |v| v as u32),
                    multipliers: arr_u64(g, &k("ple.layer_multipliers"))?,
                    head_offsets: arr_u64(g, &k("ple.head_offsets"))?,
                    head_vocab: arr_u64(g, &k("ple.head_vocab_sizes"))?,
                };
                ensure!((2..=8).contains(&p.ngram), "PLE n-gram size {} out of range", p.ngram);
                ensure!(p.multipliers.len() >= p.ngram, "ple.layer_multipliers too short");
                let heads = p.head_offsets.len().min(p.head_vocab.len());
                ensure!(heads >= p.n_heads(), "PLE head arrays too short");
                ensure!(p.head_vocab.iter().take(p.n_heads()).all(|&v| v > 0), "PLE head with an empty range");
                Some(p)
            }
            _ => None,
        };

        let c = Self {
            n_embd: u("embedding_length")?,
            n_vocab: g.require("token_embd.weight")?.n_rows(),
            n_layer,
            n_layer_mtp,
            is_recurrent,
            rms_eps: g.f64(&k("attention.layer_norm_rms_epsilon"))? as f32,
            hc: u("hyper_connection.count")?,
            hc_rank: u("hyper_connection.low_rank")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            n_ff_shexp: u("expert_shared_feed_forward_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: g.f64(&k("rope.freq_base"))? as f32,
            rope_sections,
            idx_n_head: u("attention.indexer.head_count")?,
            idx_head_dim: u("attention.indexer.key_length")?,
            idx_block,
            idx_top_k,
            ssm_conv: u("ssm.conv_kernel")?,
            ssm_k_heads: u("ssm.group_count")?,
            ssm_v_heads: u("ssm.time_step_rank")?,
            ssm_head_dim: u("ssm.state_size")?,
            engram,
            context_length: u("context_length")?,
        };
        ensure!((2..=8).contains(&c.hc), "{} hyper-connection streams (2 to 8 are supported)", c.hc);
        let shape_ok = c.n_embd % 256 == 0 && c.n_embd <= 2048;
        ensure!(shape_ok, "embeddings of {} values (up to 2048 are supported, in steps of 256)", c.n_embd);
        let rank_ok = c.hc_rank % 32 == 0 && (32..=1024).contains(&c.hc_rank);
        ensure!(rank_ok, "hyper-connection rank {} (up to 1024 is supported, in steps of 32)", c.hc_rank);
        let experts_ok = c.n_expert <= 256 && (1..=32).contains(&c.n_expert_used);
        ensure!(experts_ok, "{} of {} experts per token (32 of 256 are supported)", c.n_expert_used, c.n_expert);
        ensure!(c.n_ff_shexp == c.n_ff_exp, "the shared expert has another size than the routed ones");
        ensure!(c.n_ff_exp % 128 == 0, "experts of {} values (not a multiple of 128)", c.n_ff_exp);
        ensure!(c.head_dim == 256, "attention heads of {} values (only 256 is supported)", c.head_dim);
        let group = c.n_head / c.n_head_kv.max(1);
        ensure!([1, 2, 4, 8].contains(&group), "{group} query heads per KV head (1, 2, 4 or 8 are supported)");
        ensure!(c.ssm_head_dim == 128, "DeltaNet heads of {} values (only 128 is supported)", c.ssm_head_dim);
        let indexer_ok = c.idx_head_dim <= 1024 && c.idx_head_dim % 32 == 0;
        ensure!(indexer_ok, "indexer heads of {} values", c.idx_head_dim);
        ensure!(u("attention.value_length")? == c.head_dim, "K and V head sizes differ");
        ensure!(c.n_head % c.n_head_kv == 0, "head counts not divisible");
        ensure!(c.ssm_v_heads % c.ssm_k_heads == 0, "DeltaNet head counts not divisible");
        ensure!(u("ssm.inner_size")? == c.ssm_v_heads * c.ssm_head_dim, "ssm.inner_size mismatch");
        if let Some(p) = &c.engram {
            ensure!(p.n_heads() * p.head_dim == c.n_embd, "PLE heads x head dim must equal the hidden size");
        }
        Ok(c)
    }

    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }

    pub fn delta_shape(&self) -> DeltaShape {
        let (k_heads, v_heads) = (self.ssm_k_heads, self.ssm_v_heads);
        DeltaShape { k_heads, v_heads, conv: self.ssm_conv, eps: self.rms_eps, gate: Gate::Sigmoid }
    }

    pub fn heads(&self) -> Heads {
        Heads::new(self.n_head, self.n_head_kv, self.head_dim, self.n_rot, self.rms_eps)
    }

    /// Q, K and V channels of a DeltaNet layer (the conv width).
    pub fn ssm_conv_dim(&self) -> usize {
        (2 * self.ssm_k_heads + self.ssm_v_heads) * self.ssm_head_dim
    }

    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_v_heads * self.ssm_head_dim
    }

    pub fn n_attention_layers(&self) -> usize {
        self.is_recurrent[..self.n_layer].iter().filter(|r| !**r).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engram() -> Engram {
        Engram {
            layer: 1,
            ngram: 3,
            heads_per_ngram: 2,
            head_dim: 128,
            conv_kernel: 4,
            eos: 9,
            image_token: 0,
            multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab: vec![97, 89, 83, 79],
        }
    }

    #[test]
    fn engram_rows() {
        let p = engram();
        let mut r = [0u32; 4];
        // token 4 after 2, then 1: bigram 4*3 ^ 2*5, trigram also ^ 1*7
        p.rows(4, &[Some(2), Some(1)], &mut r);
        let (bi, tri) = ((4u64 * 3) ^ (2 * 5), (4u64 * 3) ^ (2 * 5) ^ 7);
        assert_eq!(r, [(bi % 97) as u32, (bi % 89 + 100) as u32, (tri % 83 + 200) as u32, (tri % 79 + 300) as u32]);
        // an EOS predecessor cuts the window: both context slots read as EOS
        p.rows(4, &[Some(9), Some(1)], &mut r);
        let (bi, tri) = ((4u64 * 3) ^ (9 * 5), (4u64 * 3) ^ (9 * 5) ^ (9 * 7));
        assert_eq!(r[0], (bi % 97) as u32);
        assert_eq!(r[2], (tri % 83 + 200) as u32);
        // a missing predecessor reads as EOS too
        let mut r2 = [0u32; 4];
        p.rows(4, &[None, None], &mut r2);
        assert_eq!(r, r2);
    }
}
