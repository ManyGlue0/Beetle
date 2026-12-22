//! The model's tensors on the GPU: all of them except the routed experts, which the store brings in, and the token
//! embeddings, of which a pass reads a few rows.

use std::cell::{Cell, RefCell};

use anyhow::{Context, Result, ensure};
use monopoly_core::{Gguf, TensorInfo, codecs};
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::{Config, INDEXED};
use crate::ops::{BLOCK, HYPER, Hyper, MIX, Shape};

/// What makes rows of `Pool`s: matrices in f16, places [ratio][width] in f16, and a norm.
pub struct Compressor {
    pub keys: u64,
    pub scores: u64,
    pub places: u64,
    pub norm: u64,
}

/// What chooses the compressed rows to attend to.
pub struct Index {
    pub rows: Compressor,
    /// Queries, from the low rank of attention's, and the weight of each head, both in f16.
    pub q: u64,
    pub heads: u64,
}

/// Matrices are in Q8_0, norms in F32.
pub struct Attention {
    pub q_down: u64,
    pub q_norm: u64,
    pub q_up: u64,
    /// The row that is key and value.
    pub kv: u64,
    pub kv_norm: u64,
    pub sinks: u64,
    /// The output, through a low rank that the heads fill in groups.
    pub out_down: u64,
    pub out_up: u64,
    pub compressor: Option<Compressor>,
    pub index: Option<Index>,
}

pub struct Router {
    /// In f16.
    pub scores: u64,
    /// Added to an expert's score when choosing, but not in its weight. The choice is made on the CPU.
    pub bias: Vec<f32>,
    /// The experts of each token of the vocabulary, in the layers where the scores only make the weights.
    pub fixed: Option<Vec<u16>>,
}

pub struct Layer {
    pub attention_norm: u64,
    pub attention: Attention,
    pub dense_norm: u64,
    pub router: Router,
    /// The expert that every token uses: gate, up and down in Q8_0.
    pub shared: [u64; 3],
    pub shape: Shape,
    /// Around the attention and the experts.
    pub hyper: [Hyper; 2],
}

pub struct Weights {
    pub layers: Vec<Layer>,
    pub hyper: Hyper,
    pub norm: u64,
    pub output: u64,
    pub ranks: Ranks,
    _memory: DevBuf,
}

/// The low ranks in attention, which the metadata leaves to the tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ranks {
    pub q: usize,
    /// Of the output: a rank for each group of heads.
    pub out: usize,
    pub groups: usize,
}

/// The routed experts of a layer: what the store calls gate, up and down.
pub const EXPERTS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
pub const EMBEDDINGS: &str = "token_embd.weight";

/// Tensors start at multiples of this.
const ALIGN: usize = 256;

/// What the CPU keeps for itself.
fn on_gpu(name: &str) -> bool {
    let not = [EMBEDDINGS, "exp_probs_b.bias", "ffn_gate_tid2eid.weight"];
    !not.iter().chain(&EXPERTS).any(|n| name.ends_with(n))
}

/// Bytes of VRAM the weights take.
pub fn vram_bytes(model: &[TensorInfo]) -> usize {
    model.iter().filter(|t| on_gpu(&t.name)).map(|t| (t.n_bytes as usize).next_multiple_of(ALIGN)).sum()
}

impl Ranks {
    pub fn of(tensors: &[TensorInfo], c: &Config) -> Result<Self> {
        let dims = |name: &str| {
            let t = tensors.iter().find(|t| t.name == name).with_context(|| format!("the model has no {name}"))?;
            ensure!(t.dims.len() == 2 && t.dims.iter().all(|&d| d > 0), "{name} is {:?}", t.dims);
            anyhow::Ok([t.dims[0] as usize, t.dims[1] as usize])
        };
        let [_, q] = dims("blk.0.attn_q_a.weight")?;
        let [group, rows] = dims("blk.0.attn_output_a.weight")?;
        ensure!(c.heads().is_multiple_of(group), "output groups of {group} values from {}", c.heads());
        let groups = c.heads() / group;
        ensure!(rows.is_multiple_of(groups), "{rows} rows for {groups} groups");
        let blocks = [q, rows, group].iter().all(|n| n.is_multiple_of(BLOCK) && *n <= 1 << 16);
        ensure!(blocks, "attention with ranks {q} and {rows}");
        Ok(Self { q, out: rows / groups, groups })
    }
}

impl Weights {
    /// `progress` is called with the number of layers done.
    pub fn load(gpu: &Gpu, model: &Gguf, c: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        let memory = gpu.alloc(vram_bytes(&model.tensors))?;
        let ranks = Ranks::of(&model.tensors, c)?;
        let load = Loader { gpu, model, c, ranks, memory: &memory, used: Cell::new(0), read: RefCell::default() };
        let embeddings = model.require(EMBEDDINGS)?;
        let fits = embeddings.dims == [c.n_embd as u64, c.n_vocab as u64];
        ensure!(fits && codecs::supported(embeddings.ty.id()), "{EMBEDDINGS} is {embeddings:?}");
        let layers = (0..c.n_layer).map(|l| {
            let layer = load.layer(l).with_context(|| format!("layer {l}"));
            progress(l + 1);
            layer
        });
        let layers = layers.collect::<Result<_>>()?;
        let hyper = Hyper {
            mix: load.f16("output_hc_fn.weight", HYPER * c.n_embd, HYPER)?,
            base: load.values("output_hc_base.weight", HYPER)?,
            scale: load.values("output_hc_scale.weight", 1)?,
        };
        let norm = load.values("output_norm.weight", c.n_embd)?;
        let output = load.q8("output.weight", c.n_embd, c.n_vocab)?;
        Ok(Self { layers, hyper, norm, output, ranks, _memory: memory })
    }
}

struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
    c: &'a Config,
    ranks: Ranks,
    memory: &'a DevBuf,
    used: Cell<usize>,
    /// The last tensor, for its allocation.
    read: RefCell<Vec<u8>>,
}

impl Loader<'_> {
    /// The tensor `name` if it is `n` rows of `k` values in the format its kernels are written for.
    fn check(&self, name: &str, fmt: u32, dims: &[usize]) -> Result<&TensorInfo> {
        let t = self.model.require(name)?;
        let same = t.dims.iter().copied().eq(dims.iter().map(|&d| d as u64));
        ensure!(same, "{name} is {:?}, expected {dims:?}", t.dims);
        ensure!(t.ty.id() == fmt, "{name}: there are no kernels for {}", t.ty);
        Ok(t)
    }

    /// A tensor's bytes as they are in the file.
    fn upload(&self, t: &TensorInfo) -> Result<u64> {
        let mut data = self.read.borrow_mut();
        let data = self.model.read(t, &mut data)?;
        let start = self.used.get();
        ensure!(start + data.len() <= self.memory.bytes, "the weights are larger than expected");
        self.used.set((start + data.len()).next_multiple_of(ALIGN));
        self.gpu.write(self.memory.at(start), data)?;
        // the data may be gone after this
        self.gpu.sync()?;
        Ok(self.memory.at(start))
    }

    fn q8(&self, name: &str, k: usize, n: usize) -> Result<u64> {
        self.upload(self.check(name, codecs::Q8_0, &[k, n])?)
    }

    fn f16(&self, name: &str, k: usize, n: usize) -> Result<u64> {
        self.upload(self.check(name, codecs::F16, &[k, n])?)
    }

    /// `n` F32 values.
    fn values(&self, name: &str, n: usize) -> Result<u64> {
        self.upload(self.check(name, codecs::F32, &[n])?)
    }

    fn layer(&self, l: usize) -> Result<Layer> {
        let (c, d) = (self.c, self.c.n_embd);
        let name = |s: &str| format!("blk.{l}.{s}");
        let q8 = |s: &str, k, n| self.q8(&name(s), k, n);
        let f16 = |s: &str, k, n| self.f16(&name(s), k, n);
        let values = |s: &str, n| self.values(&name(s), n);
        let around = |s: &str| {
            anyhow::Ok(Hyper {
                mix: f16(&format!("hc_{s}_fn.weight"), HYPER * d, MIX)?,
                base: values(&format!("hc_{s}_base.weight"), MIX)?,
                scale: values(&format!("hc_{s}_scale.weight"), 3)?,
            })
        };
        let ratio = c.ratios[l];
        let compressor = |s: &str, dim: usize| {
            let width = dim * (1 + (ratio == INDEXED) as usize);
            anyhow::Ok(Compressor {
                keys: f16(&format!("{s}_compressor_kv.weight"), d, width)?,
                scores: f16(&format!("{s}_compressor_gate.weight"), d, width)?,
                places: f16(&format!("{s}_compressor_ape.weight"), width, ratio)?,
                norm: values(&format!("{s}_compressor_norm.weight"), dim)?,
            })
        };
        let Ranks { q, out, groups } = self.ranks;
        let attention = Attention {
            q_down: q8("attn_q_a.weight", d, q)?,
            q_norm: values("attn_q_a_norm.weight", q)?,
            q_up: q8("attn_q_b.weight", q, c.heads())?,
            kv: q8("attn_kv.weight", d, c.head)?,
            kv_norm: values("attn_kv_a_norm.weight", c.head)?,
            sinks: values("attn_sinks.weight", c.n_head)?,
            out_down: q8("attn_output_a.weight", c.heads() / groups, out * groups)?,
            out_up: q8("attn_output_b.weight", out * groups, d)?,
            compressor: if ratio > 0 { Some(compressor("attn", c.head)?) } else { None },
            index: if ratio == INDEXED {
                Some(Index {
                    rows: compressor("indexer", c.idx_dim)?,
                    q: f16("indexer.attn_q_b.weight", q, c.idx_heads * c.idx_dim)?,
                    heads: f16("indexer.proj.weight", d, c.idx_heads)?,
                })
            } else {
                None
            },
        };
        for (s, fmt, k, n) in [
            (EXPERTS[0], codecs::IQ2_XXS, d, c.n_ff),
            (EXPERTS[1], codecs::IQ2_XXS, d, c.n_ff),
            (EXPERTS[2], codecs::Q2_K, c.n_ff, d),
        ] {
            self.check(&name(s), fmt, &[k, n, c.n_expert])?;
        }
        Ok(Layer {
            attention_norm: values("attn_norm.weight", d)?,
            attention,
            dense_norm: values("ffn_norm.weight", d)?,
            router: self.router(l)?,
            shared: [
                q8("ffn_gate_shexp.weight", d, c.n_ff)?,
                q8("ffn_up_shexp.weight", d, c.n_ff)?,
                q8("ffn_down_shexp.weight", c.n_ff, d)?,
            ],
            shape: Shape { embd: d, ff: c.n_ff, clamp: c.clamp[l] },
            hyper: [around("attn")?, around("ffn")?],
        })
    }

    fn router(&self, l: usize) -> Result<Router> {
        let (c, model) = (self.c, self.model);
        let (bias, fixed) = (format!("blk.{l}.exp_probs_b.bias"), format!("blk.{l}.ffn_gate_tid2eid.weight"));
        let bias = if model.tensor(&bias).is_some() {
            let t = self.check(&bias, codecs::F32, &[c.n_expert])?;
            codecs::dequant_row(codecs::F32, model.data(t), c.n_expert)
        } else {
            vec![0.0; c.n_expert]
        };
        let fixed = if model.tensor(&fixed).is_some() {
            let t = self.check(&fixed, I32, &[c.n_expert_used, c.n_vocab])?;
            let ids = model.data(t).chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            let expert = |id: i32| u16::try_from(id).ok().filter(|&e| usize::from(e) < c.n_expert);
            let ids = ids.map(|id| expert(id).with_context(|| format!("{} has expert {id}", t.name)));
            Some(ids.collect::<Result<_>>()?)
        } else {
            None
        };
        Ok(Router { scores: self.f16(&format!("blk.{l}.ffn_gate_inp.weight"), c.n_embd, c.n_expert)?, bias, fixed })
    }
}

/// The GGUF format of whole numbers.
const I32: u32 = 26;
