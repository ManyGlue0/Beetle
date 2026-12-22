//! DSpark, the drafter that comes with Inkling 2 Mini (a GGUF of the architecture `dflash`).
//!
//! * Memory: each layer mixes the four copies of the model's stream with weights of its own, and makes keys and values
//!   of the mix. One more mix of the last token is what the Markov head knows of the context.
//! * Guess: the last token and as many mask rows as there are guesses go through 3 layers that see each other and the
//!   memory. The model's output matrix turns them into logits, and the Markov head goes from guess to guess and
//!   corrects each one's logits for the token before.
//!
//! Follows `dflash.cpp` and `dspark.cpp` of llama.cpp.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use monopoly_core::{Gguf, Header};
use monopoly_cuda::ops::Q8;
use monopoly_cuda::{DevBuf, Gpu, PerStream, args};

use super::{BLOCK, Bench, Block, F32, Layer, MAX_DRAFT, RANK, Shape, Size};
use crate::chunk::{embed, products};
use crate::config::{Config, HEAD, KV, WIDTH};
use crate::decode::ROW;
use crate::state::CHUNK;
use crate::weights::{Loader, Table};

/// Values the Markov head joins: its state, the last token's and the guess's.
const JOINT: usize = 3 * RANK;

pub struct DSpark {
    layers: Vec<DLayer>,
    norm: DevBuf,
    /// The rows of the stream where guesses go, one for each.
    masks: DevBuf,
    joint: DevBuf,
    joint_bias: DevBuf,
    /// Weights of the mix for the Markov head, and its norm.
    mix: [f32; 4],
    mix_norm: DevBuf,
    /// The Markov head's row for the token before, and for the token to come.
    before: DevBuf,
    after: DevBuf,
    after_bias: DevBuf,
    /// What the Markov head knows of the last token, and a copy.
    context: PerStream,
    context_copy: PerStream,
    joined: DevBuf,
    state: DevBuf,
    markov: DevBuf,
    corrected: DevBuf,
}

struct DLayer {
    layer: Layer,
    norm: DevBuf,
    ffn_norm: DevBuf,
    /// Weights of the mix of the four copies, its norm, and what makes keys and values of it.
    mix: [f32; 4],
    mix_norm: DevBuf,
    remember: Table,
    remember_norm: DevBuf,
}

fn shape(g: &Header) -> Result<Shape> {
    ensure!(g.str("general.architecture")? == "dflash", "not a drafter for Inkling");
    let layers = g.u64("dflash.block_count")? as usize;
    ensure!(g.u64("dflash.embedding_length")? as usize == WIDTH, "a drafter for a model of another width");
    ensure!(g.u64("dflash.block_size")? as usize == BLOCK, "a drafter with blocks of another size");
    let numbers = |key: &str| -> Result<Vec<u64>> {
        let all = g.get(key).and_then(|v| v.as_arr()).with_context(|| format!("no {key}"))?;
        Ok(all.iter().filter_map(|v| v.as_u64()).collect())
    };
    let sliding = numbers("dflash.attention.sliding_window_pattern")?;
    let window = g.u64("dflash.attention.sliding_window")? as usize;
    ensure!(sliding.len() == layers && window > 0, "bad sliding windows");
    Ok(Shape {
        taps: numbers("dflash.target_layers")?.into_iter().map(|v| v as usize).collect(),
        heads: g.require("blk.0.attn_q.weight")?.dims[1] as usize / HEAD,
        hidden: g.u64("dflash.feed_forward_length")? as usize,
        windows: sliding.iter().map(|&s| (s == 1).then_some(window)).collect(),
        eps: g.f64("dflash.attention.layer_norm_rms_epsilon")? as f32,
        rope_base: g.f64("dflash.rope.freq_base")? as f32,
        softcap: g.f64("dflash.final_logit_softcapping")? as f32,
    })
}

pub fn size(path: &Path) -> Result<Size> {
    let g = Gguf::open(path)?;
    let weights = g.tensors.iter().map(|t| t.n_bytes as usize).sum();
    Ok(Size { weights, windows: shape(&g).with_context(|| path.display().to_string())?.windows })
}

impl DSpark {
    pub fn load(gpu: &Gpu, path: &Path, c: &Config, streams: usize) -> Result<(Self, Shape)> {
        let g = Gguf::open(path)?;
        let shape = shape(&g).with_context(|| path.display().to_string())?;
        ensure!(g.tensor("markov_ctx_mix.weight").is_some(), "{}: a DSpark of an older kind", path.display());
        let (l, tokens) = (Loader::new(gpu, &g, c), c.n_tokens);
        let mix = |name: &str| -> Result<[f32; 4]> { Ok(l.floats(name, 4)?.try_into().expect("4 values")) };
        let layer = |i: usize| -> Result<DLayer> {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            let (queries, hidden) = (shape.heads * HEAD, shape.hidden);
            let layer = Layer {
                q: l.matrices(&[(&n("attn_q"), queries)], WIDTH)?,
                kv: l.matrices(&[(&n("attn_k"), KV), (&n("attn_v"), KV)], WIDTH)?,
                out: l.matrices(&[(&n("attn_output"), WIDTH)], queries)?,
                q_norm: l.vector(&n("attn_q_norm"), HEAD)?,
                k_norm: l.vector(&n("attn_k_norm"), HEAD)?,
                gate_up: l.matrices(&[(&n("ffn_gate"), hidden), (&n("ffn_up"), hidden)], WIDTH)?,
                down: l.matrices(&[(&n("ffn_down"), WIDTH)], hidden)?,
            };
            Ok(DLayer {
                layer,
                norm: l.vector(&n("attn_norm"), WIDTH)?,
                ffn_norm: l.vector(&n("ffn_norm"), WIDTH)?,
                mix: mix(&n("ctx_mix"))?,
                mix_norm: l.vector(&n("ctx_norm"), WIDTH)?,
                remember: l.matrices(&[(&n("attn_k_ctx"), KV), (&n("attn_v_ctx"), KV)], WIDTH)?,
                remember_norm: l.vector(&n("attn_k_ctx_norm"), HEAD)?,
            })
        };
        let f = |n: usize| gpu.alloc(n * F32);
        let drafter = Self {
            layers: (0..shape.windows.len()).map(layer).collect::<Result<_>>()?,
            norm: l.vector("output_norm.weight", WIDTH)?,
            masks: l.vector("mask_embd.weight", MAX_DRAFT * WIDTH)?,
            joint: l.bf16("joint_proj.weight", JOINT * (2 * RANK + 2 * WIDTH))?,
            joint_bias: l.vector("joint_proj.bias", JOINT)?,
            mix: mix("markov_ctx_mix.weight")?,
            mix_norm: l.vector("markov_ctx_norm.weight", WIDTH)?,
            before: l.bf16("markov_w1.weight", tokens * RANK)?,
            after: l.bf16("markov_w2.weight", tokens * RANK)?,
            after_bias: l.vector("markov_w2.bias", tokens)?,
            context: PerStream::new(gpu, streams, ROW)?,
            context_copy: PerStream::new(gpu, streams, ROW)?,
            joined: f(JOINT)?,
            state: f(RANK)?,
            markov: f(RANK)?,
            corrected: f(c.n_vocab)?,
        };
        Ok((drafter, shape))
    }

    pub fn save(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        gpu.copy(self.context_copy.of(stream), self.context.of(stream), ROW)
    }

    pub fn restore(&self, gpu: &Gpu, stream: usize) -> Result<()> {
        gpu.copy(self.context.of(stream), self.context_copy.of(stream), ROW)
    }

    pub fn remember(&self, on: &Bench, b: &Block, row: usize, n: usize) -> Result<()> {
        let (gpu, eps, apart, spare) = (on.gpu, b.shape.eps, CHUNK as i32, on.room.spare());
        let Q8 { values, scales } = spare.narrow;
        for (i, l) in self.layers.iter().enumerate() {
            let [m0, m1, m2, m3] = l.mix;
            let taps = b.taps.at(row * ROW);
            let args = args![taps, apart, m0, m1, m2, m3, l.mix_norm.ptr, eps, spare.rows, values, scales];
            gpu.launch("ink_ds_mix4", n, 768, args)?;
            products(gpu, n, &[(&l.remember, spare.narrow, spare.keys_values, 2 * KV)], WIDTH)?;
            b.remember(on, i, &l.remember_norm, spare.keys_values, n)?;
        }
        let [m0, m1, m2, m3] = self.mix;
        let (last, to) = (b.taps.at((row + n - 1) * ROW), self.context.of(on.stream));
        let args = args![last, apart, m0, m1, m2, m3, self.mix_norm.ptr, eps, to, 0u64, 0u64];
        gpu.launch("ink_ds_mix4", 1, 768, args)
    }

    pub fn guess(&self, on: &Bench, b: &Block, k: usize) -> Result<()> {
        let (gpu, c, t) = (on.gpu, on.cfg, k + 1);
        embed(gpu, c, on.weights, b.tokens.ptr, 1, b.x.ptr)?;
        gpu.copy(b.x.at(ROW), self.masks.ptr, k * ROW)?;
        let add = || {
            let values = t * WIDTH;
            gpu.launch("ink_ds_add", values.div_ceil(256), 256, args![b.x.ptr, b.out.ptr, values as i32])
        };
        for (i, l) in self.layers.iter().enumerate() {
            b.normalize(on, &l.norm, t)?;
            // the token itself is in the window
            let window = b.shape.windows[i].map_or(0, |w| w as i32 - 1);
            b.attend(on, i, &l.layer, b.normed_q8.q8(), t, window)?;
            add()?;
            b.normalize(on, &l.ffn_norm, t)?;
            b.feed_forward(on, &l.layer, b.normed_q8.q8(), t)?;
            add()?;
        }
        b.head(on, &self.norm, t)?;
        let (state, joined, markov) = (self.state.ptr, self.joined.ptr, self.markov.ptr);
        for i in 1..=k {
            let first = i32::from(i == 1);
            let (token, row) = (b.tokens.at((i - 1) * 4), b.last.at(i * ROW));
            let args = args![
                state, first, self.before.ptr, token, row, self.context.of(on.stream), self.joint.ptr,
                self.joint_bias.ptr, joined,
            ];
            gpu.launch("ink_ds_joint", JOINT / 8, 256, args)?;
            gpu.launch("ink_ds_rnn", 1, RANK, args![state, first, joined, markov])?;
            let (logits, tokens) = (b.logits.at(i * c.n_vocab * F32), c.n_tokens as i32);
            let (after, bias, corrected) = (self.after.ptr, self.after_bias.ptr, self.corrected.ptr);
            let args = args![after, bias, markov, logits, b.shape.softcap, tokens, corrected];
            gpu.launch("ink_ds_bias", c.n_tokens.div_ceil(8), 256, args)?;
            on.sampler.greedy(gpu, corrected, c.n_tokens, b.tokens.at(i * 4), None)?;
        }
        Ok(())
    }
}
