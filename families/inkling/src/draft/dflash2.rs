//! DFlash2, Inco AI's drafter for Inkling 2 Mini (safetensors, BF16).
//!
//! * Memory: the four copies of the model's stream side by side go through a matrix and a norm. Each layer makes its
//!   own keys and values of that.
//! * Guess: the last token and as many mask tokens as there are guesses, with the model's embeddings, go through 5
//!   layers that see each other and the memory. What goes into and comes out of their parts passes a convolution over
//!   the block, whose weights depend on the row. Of the 16 best tokens of each row, the selector takes the one that
//!   fits best after the token before.
//!
//! Follows `dflash.cpp` and `dflash2.cpp` of llama.cpp.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use half::bf16;
use monopoly_cuda::ops::Q8;
use monopoly_cuda::{DevBuf, Gpu, args};
use serde_json::Value;

use super::safetensors::Safetensors;
use super::{BLOCK, Bench, Block, F32, Layer, RANK, Shape, Size};
use crate::chunk::{embed, normalize, products};
use crate::config::{Config, HEAD, HEADS_KV, KV, WIDTH};
use crate::decode::ROW;
use crate::format::Format;
use crate::state::CHUNK;
use crate::weights::{Memory, Table, q8};

/// Tokens the selector takes one of.
const BEST: usize = 16;
/// Weights of the convolutions of a row: two taps before and after a part of a layer, in groups of 16 values.
const CONV: usize = 2 * 2 * WIDTH / 16;

pub struct DFlash2 {
    layers: Vec<DLayer>,
    /// From the four copies to a row of the stream, and its norm.
    join: Table,
    join_norm: DevBuf,
    norm: DevBuf,
    /// The selector: what it makes of a row, and its rows for the token before and for the token to come.
    gate: DevBuf,
    before: DevBuf,
    after: DevBuf,
    /// The last token, then mask tokens (i32).
    block: DevBuf,
    conv: DevBuf,
    mixed: DevBuf,
    best: DevBuf,
    best_logits: DevBuf,
    gates: DevBuf,
}

struct DLayer {
    layer: Layer,
    norm: DevBuf,
    ffn_norm: DevBuf,
    attention_conv: Convolution,
    ffn_conv: Convolution,
}

struct Convolution {
    /// From a row to what is added to the weights.
    weights: Table,
    /// The weights, before and after.
    base: DevBuf,
}

/// The safetensors file, the shape and the mask token.
fn open(path: &Path) -> Result<(PathBuf, Shape, usize)> {
    let folder = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new("")) };
    let weights = if path.is_dir() { path.join("model.safetensors") } else { path.into() };
    let config = folder.join("config.json");
    let text = std::fs::read(&config).with_context(|| config.display().to_string())?;
    let config: Value = serde_json::from_slice(&text).with_context(|| config.display().to_string())?;
    let (shape, mask) = shape(&config).with_context(|| path.display().to_string())?;
    Ok((weights, shape, mask))
}

fn shape(config: &Value) -> Result<(Shape, usize)> {
    ensure!(config["architectures"][0] == "DFlash2DraftModel", "not a DFlash2 drafter");
    let own = &config["dflash_config"];
    let number = |of: &Value, key: &str| of[key].as_u64().map(|v| v as usize).with_context(|| format!("no {key}"));
    for (of, key, expected) in [
        (config, "hidden_size", WIDTH),
        (config, "head_dim", HEAD),
        (config, "num_key_value_heads", HEADS_KV),
        (own, "block_size", BLOCK),
        (own, "selector_top_k", BEST),
        (own, "selector_rank", RANK),
        (own, "conv_kernel_size", 2),
        (own, "conv_group_size", 16),
    ] {
        let found = number(of, key)?;
        ensure!(found == expected, "{key} is {found}, there are only kernels for {expected}");
    }
    let (heads, hidden) = (number(config, "num_attention_heads")?, number(config, "intermediate_size")?);
    let known = heads.is_multiple_of(HEADS_KV) && hidden.is_multiple_of(256);
    ensure!(known, "no kernels for {heads} heads, {hidden} hidden");
    let sliding = config["use_sliding_window"] == true;
    let window = if sliding { Some(number(config, "sliding_window")?) } else { None };
    let taps = own["target_layer_ids"].as_array().context("no target_layer_ids")?;
    let base = config["rope_parameters"]["rope_theta"].as_f64().or(config["rope_theta"].as_f64());
    let shape = Shape {
        taps: taps.iter().filter_map(Value::as_u64).map(|v| v as usize).collect(),
        heads,
        hidden,
        windows: vec![window; number(config, "num_hidden_layers")?],
        eps: config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        rope_base: base.unwrap_or(10000.0) as f32,
        softcap: own["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32,
    };
    Ok((shape, number(own, "mask_token_id")?))
}

pub fn size(path: &Path) -> Result<Size> {
    let (weights, shape, _) = open(path)?;
    let file = Safetensors::open(&weights)?;
    let bytes = |(name, t): (&String, &super::safetensors::Tensor)| {
        let values: usize = t.shape.iter().product();
        // the selector's stay as they are, the other matrices become q8, and the rest F32
        match t.shape.len() {
            2 if name.starts_with("candidate_selector.") => 2 * values,
            2 => values + values / 16,
            _ => F32 * values,
        }
    };
    Ok(Size { weights: file.tensors.iter().map(bytes).sum(), windows: shape.windows })
}

/// Loads tensors in the layouts of the kernels.
struct Loader<'a> {
    gpu: &'a Gpu,
    file: Safetensors,
}

impl Loader<'_> {
    fn floats(&mut self, name: &str, shape: &[usize]) -> Result<DevBuf> {
        let values: Vec<f32> = self.file.bf16(name, shape)?.into_iter().map(bf16::to_f32).collect();
        self.gpu.upload(&values)
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<DevBuf> {
        let bits: Vec<u16> = self.file.bf16(name, shape)?.into_iter().map(bf16::to_bits).collect();
        self.gpu.upload(&bits)
    }

    /// Matrices with rows of `k` values as one in q8, a scale (F16) for 32 values.
    fn matrices(&mut self, all: &[(&str, usize)], k: usize) -> Result<Table> {
        ensure!(k.is_multiple_of(32), "rows of {k} values are not whole blocks");
        let (mut values, mut scales) = (Vec::new(), Vec::new());
        for &(name, rows) in all {
            let floats: Vec<f32> = self.file.bf16(name, &[rows, k])?.into_iter().map(bf16::to_f32).collect();
            let (v, s) = q8(&floats);
            values.extend(v);
            scales.extend(s);
        }
        let rows = all.iter().map(|m| m.1).sum();
        let (values, scales) = (Memory::Gpu(self.gpu.upload(&values)?), Memory::Gpu(self.gpu.upload(&scales)?));
        Ok(Table { values, scales: Some(scales), format: Format::Q8, rows, k })
    }

    fn convolution(&mut self, name: &str) -> Result<Convolution> {
        let weights = self.matrices(&[(&format!("{name}.kernel_projection.weight"), CONV)], WIDTH)?;
        Ok(Convolution { weights, base: self.floats(&format!("{name}.base_kernel"), &[2, 2, WIDTH])? })
    }

    fn layer(&mut self, i: usize, s: &Shape) -> Result<DLayer> {
        let (queries, hidden) = (s.heads * HEAD, s.hidden);
        let own = |part: &str| format!("layers.{i}.{part}");
        let n = |part: &str| own(&format!("{part}.weight"));
        let layer = Layer {
            q: self.matrices(&[(&n("self_attn.q_proj"), queries)], WIDTH)?,
            kv: self.matrices(&[(&n("self_attn.k_proj"), KV), (&n("self_attn.v_proj"), KV)], WIDTH)?,
            out: self.matrices(&[(&n("self_attn.o_proj"), WIDTH)], queries)?,
            q_norm: self.floats(&n("self_attn.q_norm"), &[HEAD])?,
            k_norm: self.floats(&n("self_attn.k_norm"), &[HEAD])?,
            gate_up: self.matrices(&[(&n("mlp.gate_proj"), hidden), (&n("mlp.up_proj"), hidden)], WIDTH)?,
            down: self.matrices(&[(&n("mlp.down_proj"), WIDTH)], hidden)?,
        };
        Ok(DLayer {
            layer,
            norm: self.floats(&n("input_layernorm"), &[WIDTH])?,
            ffn_norm: self.floats(&n("post_attention_layernorm"), &[WIDTH])?,
            attention_conv: self.convolution(&own("attention_conv"))?,
            ffn_conv: self.convolution(&own("mlp_conv"))?,
        })
    }
}

impl DFlash2 {
    pub fn load(gpu: &Gpu, path: &Path, c: &Config) -> Result<(Self, Shape)> {
        let (weights, shape, mask) = open(path)?;
        ensure!(mask < c.n_tokens, "{}: its mask is not a token of the model", path.display());
        let mut l = Loader { gpu, file: Safetensors::open(&weights)? };
        let rows = |values: usize| gpu.alloc(BLOCK * values * F32);
        let selector = |part: &str| format!("candidate_selector.{part}");
        let drafter = Self {
            layers: (0..shape.windows.len()).map(|i| l.layer(i, &shape)).collect::<Result<_>>()?,
            join: l.matrices(&[("fc.weight", WIDTH)], 4 * WIDTH)?,
            join_norm: l.floats("hidden_norm.weight", &[WIDTH])?,
            norm: l.floats("norm.weight", &[WIDTH])?,
            gate: l.bf16(&selector("hidden_projection.weight"), &[RANK, WIDTH])?,
            before: l.bf16(&selector("predecessor_codebook"), &[c.n_vocab, RANK])?,
            after: l.bf16(&selector("successor_codebook"), &[c.n_vocab, RANK])?,
            block: gpu.upload(&[mask as i32; BLOCK])?,
            conv: rows(CONV)?,
            mixed: rows(WIDTH)?,
            best: rows(BEST)?,
            best_logits: rows(BEST)?,
            gates: rows(RANK)?,
        };
        Ok((drafter, shape))
    }

    pub fn remember(&self, on: &Bench, b: &Block, row: usize, n: usize) -> Result<()> {
        let (gpu, spare) = (on.gpu, on.room.spare());
        let Q8 { values, scales } = spare.wide;
        let args = args![b.taps.at(row * ROW), CHUNK as i32, values, scales];
        gpu.launch("ink_df_feat_q8", (4, n), 768, args)?;
        products(gpu, n, &[(&self.join, spare.wide, spare.rows, WIDTH)], 4 * WIDTH)?;
        // of the normalized rows only the q8 is used; the floats go after the others
        let normed = spare.rows + (CHUNK * ROW) as u64;
        normalize(gpu, on.cfg, n, &[(spare.rows, self.join_norm.ptr, normed, spare.narrow)])?;
        for (i, l) in self.layers.iter().enumerate() {
            products(gpu, n, &[(&l.layer.kv, spare.narrow, spare.keys_values, 2 * KV)], WIDTH)?;
            b.remember(on, i, &l.layer.k_norm, spare.keys_values, n)?;
        }
        Ok(())
    }

    pub fn guess(&self, on: &Bench, b: &Block, k: usize) -> Result<()> {
        let (gpu, c, t) = (on.gpu, on.cfg, k + 1);
        gpu.copy(self.block.ptr, b.tokens.ptr, size_of::<i32>())?;
        embed(gpu, c, on.weights, self.block.ptr, t, b.x.ptr)?;
        // before a part of a layer, from the normalized rows to its input
        let enter = |conv: &Convolution, norm: &DevBuf| -> Result<Q8> {
            b.normalize(on, norm, t)?;
            let x = b.normed_q8.q8();
            products(gpu, t, &[(&conv.weights, x, self.conv.ptr, CONV)], WIDTH)?;
            let (from, to) = (b.normed.ptr, self.mixed.ptr);
            let args = args![from, self.conv.ptr, conv.base.ptr, 0i32, to, 0i32, x.values, x.scales];
            gpu.launch("ink_df_conv", t, 768, args)?;
            Ok(x)
        };
        // after it, from its output to the stream
        let leave = |conv: &Convolution| {
            let args = args![b.out.ptr, self.conv.ptr, conv.base.ptr, 1i32, b.x.ptr, 1i32, 0u64, 0u64];
            gpu.launch("ink_df_conv", t, 768, args)
        };
        for (i, l) in self.layers.iter().enumerate() {
            let x = enter(&l.attention_conv, &l.norm)?;
            b.attend(on, i, &l.layer, x, t, b.shape.windows[i].map_or(0, |w| w as i32))?;
            leave(&l.attention_conv)?;
            let x = enter(&l.ffn_conv, &l.ffn_norm)?;
            b.feed_forward(on, &l.layer, x, t)?;
            leave(&l.ffn_conv)?;
        }
        b.head(on, &self.norm, t)?;
        let (best, best_logits, gates) = (self.best.ptr, self.best_logits.ptr, self.gates.ptr);
        let args = args![b.logits.ptr, c.n_vocab as i32, c.n_tokens as i32, b.shape.softcap, best, best_logits];
        gpu.launch("ink_df_topk16", t, 1024, args)?;
        gpu.launch("ink_df_gate", (RANK / 8, t), 256, args![self.gate.ptr, b.last.ptr, gates])?;
        let args = args![best, best_logits, gates, self.before.ptr, self.after.ptr, b.tokens.ptr, k as i32];
        gpu.launch("ink_df_select", 1, 512, args)
    }
}
