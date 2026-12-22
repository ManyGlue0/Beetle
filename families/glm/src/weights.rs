//! The model's tensors on the GPU: all of them except the routed experts, which the store brings in, and the token
//! embeddings, of which a pass reads a few rows.

use std::cell::{Cell, RefCell};

use anyhow::{Context, Result, ensure};
use monopoly_core::{Gguf, TensorInfo, codecs};
use monopoly_cuda::ops::{PAD, Weights as Matrix};
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::{Config, DELTA, SMALL};
use crate::ops::{self, ExpertShape, HYPER, LATENT, MIX};

pub struct Hyper {
    pub mix: Matrix,
    pub learned: ops::Mix,
}

/// Addresses of F32 values have no matrix around them.
pub struct Delta {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    /// The convolutions of queries, keys and values.
    pub conv: [u64; 3],
    /// How much of the state each head keeps, from a low rank.
    pub keep: [Matrix; 2],
    pub keep_bias: u64,
    pub keep_scale: u64,
    pub beta: Matrix,
    /// The output gate, from a low rank.
    pub gate: [Matrix; 2],
    pub norm: u64,
    pub out: Matrix,
}

pub struct Latent {
    /// Queries, from a low rank.
    pub q_down: Matrix,
    pub q_norm: u64,
    pub q_up: Matrix,
    /// Keys and values, which are kept as one short vector per position. Its two projections have a matrix per head.
    pub latent: Matrix,
    pub latent_norm: u64,
    pub k_up: Matrix,
    pub v_up: Matrix,
    pub out: Matrix,
    pub index: Index,
}

/// What chooses the positions to attend to.
pub struct Index {
    pub q: Matrix,
    pub k: Matrix,
    pub k_norm: u64,
    pub k_bias: u64,
    /// The weight of each of its heads.
    pub heads: Matrix,
    /// How a pool of keys becomes one.
    pub gate: Matrix,
    pub positions: u64,
}

pub enum Mixer {
    Delta(Box<Delta>),
    Latent(Box<Latent>),
}

/// A gated feed-forward network: the dense one of the first layers, or the shared expert.
pub struct Dense {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    /// The limit of its activations; 0: none.
    pub clamp: f32,
}

pub struct Router {
    pub scores: Matrix,
    /// Added to an expert's score when choosing, but not in its weight. The choice is made on the CPU.
    pub bias: Vec<f32>,
    pub shape: ExpertShape,
    pub clamp: f32,
}

pub struct Layer {
    pub mixer_norm: u64,
    pub mixer: Mixer,
    pub dense_norm: u64,
    pub dense: Dense,
    /// None in a layer without routed experts.
    pub router: Option<Router>,
    /// Around the mixer and the feed-forward part. The layer that drafts has none and adds to its input.
    pub hyper: Option<[Hyper; 2]>,
}

/// The layer that drafts: from the state after a token and the token that follows it, the token after that.
pub struct Head {
    pub embedding_norm: u64,
    pub state_norm: u64,
    /// From an embedding, and from a state, to the layer's input: their sum.
    pub from_embedding: Matrix,
    pub from_state: Matrix,
    pub layer: Layer,
    pub norm: u64,
}

pub struct Weights {
    pub layers: Vec<Layer>,
    pub norm: u64,
    pub output: Matrix,
    pub head: Option<Head>,
    _memory: DevBuf,
}

/// The routed experts of a layer: what the store calls gate, up and down.
pub const EXPERTS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
pub const EMBEDDINGS: &str = "token_embd.weight";

/// Tensors start at multiples of this.
const ALIGN: usize = 256;

fn room(bytes: usize) -> usize {
    // some kernels read a little past the last row
    (bytes + PAD).next_multiple_of(ALIGN)
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Bytes of VRAM the weights take, with or without the layer that drafts.
pub fn vram_bytes(model: &[TensorInfo], cfg: &Config, head: bool) -> usize {
    let layers = cfg.n_layer + head as usize;
    let on_gpu = |t: &&TensorInfo| {
        t.name != EMBEDDINGS
            && !EXPERTS.iter().any(|e| t.name.ends_with(e))
            && layer_of(&t.name).is_none_or(|l| l < layers)
    };
    // one tensor of the layer that drafts becomes two
    model.iter().filter(on_gpu).map(|t| room(t.n_bytes as usize)).sum::<usize>() + room(0)
}

impl Weights {
    /// `head`: the layer that drafts too. `progress` is called with the number of layers done.
    pub fn load(gpu: &Gpu, model: &Gguf, cfg: &Config, head: bool, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let memory = gpu.alloc(vram_bytes(&model.tensors, cfg, head))?;
        let loader = Loader { gpu, model, cfg, memory: &memory, used: Cell::new(0), read: RefCell::default() };
        let embeddings = model.require(EMBEDDINGS)?;
        let fits = embeddings.dims == [cfg.n_embd as u64, cfg.n_vocab as u64];
        ensure!(fits && codecs::supported(embeddings.ty.id()), "{EMBEDDINGS} is {embeddings:?}");
        let norm = loader.values("output_norm.weight", cfg.n_embd)?;
        let output = loader.matrix("output.weight", cfg.n_embd, cfg.n_vocab)?;
        let layers = (0..cfg.n_layer).map(|l| {
            let layer = loader.layer(l, true).with_context(|| format!("layer {l}"));
            progress(l + 1);
            layer
        });
        let layers = layers.collect::<Result<_>>()?;
        let head = if head { Some(loader.head(norm).context("the layer that drafts")?) } else { None };
        Ok(Self { layers, norm, output, head, _memory: memory })
    }

    /// A layer of the trunk, or after them the one that drafts.
    pub fn layer(&self, l: usize) -> &Layer {
        self.layers.get(l).unwrap_or_else(|| &self.head.as_ref().expect("no such layer").layer)
    }
}

struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
    cfg: &'a Config,
    memory: &'a DevBuf,
    used: Cell<usize>,
    /// The last tensor, for its allocation.
    read: RefCell<Vec<u8>>,
}

impl Loader<'_> {
    /// A tensor's bytes as they are in the file.
    fn upload(&self, t: &TensorInfo) -> Result<u64> {
        let mut data = self.read.borrow_mut();
        self.model.read(t, &mut data)?;
        self.place(&data)
    }

    fn place(&self, data: &[u8]) -> Result<u64> {
        let start = self.used.get();
        ensure!(start + room(data.len()) <= self.memory.bytes, "the weights are larger than expected");
        self.used.set(start + room(data.len()));
        self.gpu.write(self.memory.at(start), data)?;
        // the data may be gone after this
        self.gpu.sync()?;
        Ok(self.memory.at(start))
    }

    /// `n` rows of `k` values, or `heads` such matrices, of which the first one is returned.
    fn matrices(&self, name: &str, k: usize, n: usize, heads: Option<usize>) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let expected: Vec<u64> = [Some(k), Some(n), heads].into_iter().flatten().map(|d| d as u64).collect();
        ensure!(t.dims == expected, "{name} is {:?}, expected {expected:?}", t.dims);
        ensure!(ops::supported(t.ty.id()), "{name}: there are no kernels for {}", t.ty);
        Ok(Matrix { ptr: self.upload(t)?, fmt: t.ty.id(), n, k })
    }

    fn matrix(&self, name: &str, k: usize, n: usize) -> Result<Matrix> {
        self.matrices(name, k, n, None)
    }

    /// Two matrices through a rank the file chooses.
    fn low_rank(&self, down: &str, up: &str, k: usize, n: usize) -> Result<[Matrix; 2]> {
        let rank = self.model.require(down)?.n_rows();
        ensure!(rank <= SMALL, "{down}: rank {rank}");
        Ok([self.matrix(down, k, rank)?, self.matrix(up, rank, n)?])
    }

    /// The left and right half of a matrix with `n` rows of `2 * k` values.
    fn halves(&self, name: &str, k: usize, n: usize) -> Result<[Matrix; 2]> {
        let t = self.model.require(name)?;
        let fmt = t.ty.id();
        let ok = t.dims == [2 * k as u64, n as u64] && ops::supported(fmt);
        ensure!(ok && 2 * codecs::row_bytes(fmt, k) == t.row_bytes(), "{name} is {t:?}");
        let half = |side: usize| {
            let halves = self.model.data(t).chunks(t.row_bytes() / 2).skip(side).step_by(2);
            anyhow::Ok(Matrix { ptr: self.place(&halves.collect::<Vec<_>>().concat())?, fmt, n, k })
        };
        Ok([half(0)?, half(1)?])
    }

    /// `n` F32 values.
    fn values(&self, name: &str, n: usize) -> Result<u64> {
        let t = self.model.require(name)?;
        let ok = t.ty.id() == codecs::F32 && t.n_elements() as usize == n;
        ensure!(ok, "{name}: {} values of {} where {n} of F32 are expected", t.n_elements(), t.ty);
        self.upload(t)
    }

    fn layer(&self, l: usize, hyper: bool) -> Result<Layer> {
        let c = self.cfg;
        let (d, name) = (c.n_embd, |s: &str| format!("blk.{l}.{s}"));
        let matrix = |s: &str, k, n| self.matrix(&name(s), k, n);
        let values = |s: &str, n| self.values(&name(s), n);
        let around = |s: &str| -> Result<Hyper> {
            Ok(Hyper {
                mix: matrix(&format!("hc_{s}_fn.weight"), HYPER * d, MIX)?,
                learned: ops::Mix {
                    scale: values(&format!("hc_{s}_scale.weight"), 3)?,
                    base: values(&format!("hc_{s}_base.weight"), MIX)?,
                },
            })
        };
        let mixer = if c.is_recurrent[l] {
            let n = c.delta();
            let conv = |s: &str| values(&format!("ssm_conv1d_{s}.weight"), c.conv * n);
            Mixer::Delta(Box::new(Delta {
                q: matrix("attn_q.weight", d, n)?,
                k: matrix("attn_k.weight", d, n)?,
                v: matrix("attn_v.weight", d, n)?,
                conv: [conv("q")?, conv("k")?, conv("v")?],
                keep: self.low_rank(&name("ssm_f_a.weight"), &name("ssm_f_b.weight"), d, n)?,
                keep_bias: values("ssm_dt.bias", n)?,
                keep_scale: values("ssm_a", c.n_head)?,
                beta: matrix("ssm_beta.weight", d, c.n_head)?,
                gate: self.low_rank(&name("ssm_g_a.weight"), &name("ssm_g_b.weight"), d, n)?,
                norm: values("ssm_norm.weight", DELTA)?,
                out: matrix("attn_output.weight", n, d)?,
            }))
        } else {
            let (heads, dim) = (c.n_head, c.idx_dim);
            Mixer::Latent(Box::new(Latent {
                q_down: matrix("attn_q_a.weight", d, c.q_rank)?,
                q_norm: values("attn_q_a_norm.weight", c.q_rank)?,
                q_up: matrix("attn_q_b.weight", c.q_rank, heads * c.head_k)?,
                latent: matrix("attn_kv_a_mqa.weight", d, LATENT)?,
                latent_norm: values("attn_kv_a_norm.weight", LATENT)?,
                k_up: self.matrices(&name("attn_k_b.weight"), c.head_k, LATENT, Some(heads))?,
                v_up: self.matrices(&name("attn_v_b.weight"), LATENT, c.head_v, Some(heads))?,
                out: matrix("attn_output.weight", heads * c.head_v, d)?,
                index: Index {
                    q: matrix("indexer.attn_q_b.weight", c.q_rank, c.idx_heads * dim)?,
                    k: matrix("indexer.attn_k.weight", d, dim)?,
                    k_norm: values("indexer.k_norm.weight", dim)?,
                    k_bias: values("indexer.k_norm.bias", dim)?,
                    heads: matrix("indexer.proj.weight", d, c.idx_heads)?,
                    gate: matrix("indexer_compressor_gate.weight", d, dim)?,
                    positions: values("indexer_compressor_ape.weight", dim * c.idx_pool)?,
                },
            }))
        };
        let experts = c.has_experts(l);
        let (part, n) = if experts { ("_shexp", c.n_ff_exp * c.n_expert_shared) } else { ("", c.n_ff) };
        ensure!(n <= c.wide(), "a shared expert of {n}");
        Ok(Layer {
            mixer_norm: values("attn_norm.weight", d)?,
            mixer,
            dense_norm: values("ffn_norm.weight", d)?,
            dense: Dense {
                gate: matrix(&format!("ffn_gate{part}.weight"), d, n)?,
                up: matrix(&format!("ffn_up{part}.weight"), d, n)?,
                down: matrix(&format!("ffn_down{part}.weight"), n, d)?,
                clamp: c.clamp_shared[l],
            },
            router: if experts { Some(self.router(l)?) } else { None },
            hyper: if hyper { Some([around("attn")?, around("ffn")?]) } else { None },
        })
    }

    fn router(&self, l: usize) -> Result<Router> {
        let c = self.cfg;
        let name = |s: &str| format!("blk.{l}.{s}");
        let bias = self.model.require(&name("exp_probs_b.bias"))?;
        let ok = codecs::is_float(bias.ty.id()) && bias.n_elements() as usize == c.n_expert;
        ensure!(ok, "{} is {bias:?}", bias.name);
        let format = |s: &str, k: usize, n: usize| -> Result<u32> {
            let t = self.model.require(&name(s))?;
            let expected = [k, n, c.n_expert].map(|d| d as u64);
            ensure!(t.dims == expected, "{} is {:?}, expected {expected:?}", t.name, t.dims);
            ensure!(ops::supported(t.ty.id()), "{}: there are no kernels for {}", t.name, t.ty);
            Ok(t.ty.id())
        };
        let gate = format(EXPERTS[0], c.n_embd, c.n_ff_exp)?;
        ensure!(gate == format(EXPERTS[1], c.n_embd, c.n_ff_exp)?, "the experts' gate and up formats differ");
        let down = format(EXPERTS[2], c.n_ff_exp, c.n_embd)?;
        Ok(Router {
            scores: self.matrix(&name("ffn_gate_inp.weight"), c.n_embd, c.n_expert)?,
            bias: codecs::dequant_row(bias.ty.id(), self.model.data(bias), c.n_expert),
            shape: ExpertShape { embd: c.n_embd, ff: c.n_ff_exp, gate_up: gate, down },
            clamp: c.clamp_routed[l],
        })
    }

    fn head(&self, output_norm: u64) -> Result<Head> {
        let (d, l) = (self.cfg.n_embd, self.cfg.n_layer);
        ensure!(!self.cfg.is_recurrent[l] && self.cfg.has_experts(l), "it is not one with latent attention and experts");
        let name = |s: &str| format!("blk.{l}.nextn.{s}.weight");
        let [from_embedding, from_state] = self.halves(&name("eh_proj"), d, d)?;
        let own_norm = self.model.tensor(&name("shared_head_norm")).is_some();
        Ok(Head {
            embedding_norm: self.values(&name("enorm"), d)?,
            state_norm: self.values(&name("hnorm"), d)?,
            from_embedding,
            from_state,
            layer: self.layer(l, false)?,
            norm: if own_norm { self.values(&name("shared_head_norm"), d)? } else { output_norm },
        })
    }
}
