//! The model's tensors on the GPU.

use std::borrow::Cow;
use std::cell::RefCell;

use anyhow::{Result, ensure};
use monopoly_core::{Gguf, Header, TensorInfo, codecs};
use monopoly_cuda::attention::{self, Gate};
use monopoly_cuda::gated::DeltaNet;
use monopoly_cuda::ops::{self, Matrix};
use monopoly_cuda::{DevBuf, Gpu};
use monopoly_runtime::Place;

use crate::config::Config;
use crate::offload::{self, Home, Packed};

/// A hyper-connection mix: the streams are normed, projected down to a low rank and back up to a gate per value.
pub struct Mix {
    pub norm: DevBuf,
    /// With `inject`, the rows after the low-rank ones give each stream's weight for the block's output.
    pub down: Matrix,
    pub up: Matrix,
    pub inject: bool,
}

pub struct Moe {
    /// F32: a row per expert, then the shared expert's gate.
    pub router: Matrix,
    /// The gate and up projections, of the routed experts and of the shared one. When their formats allow it there is
    /// one pair, with each expert's gate rows followed by its up rows, so that one launch computes both.
    pub gate_up: Vec<(Matrix, Matrix)>,
    pub down: Matrix,
    pub shared_down: Matrix,
}

pub struct Attention {
    pub gated: attention::Attention,
    /// The indexer, which chooses the cells to attend to.
    pub idx_k: Matrix,
    pub idx_q: Matrix,
    pub idx_k_norm: DevBuf,
    pub idx_q_norm: DevBuf,
}

pub enum Mixer {
    DeltaNet(DeltaNet),
    Attention(Attention),
}

pub struct EngramWeights {
    pub key: Matrix,
    pub value: Matrix,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub norm_conv: DevBuf,
    pub conv: DevBuf,
}

pub struct Layer {
    pub engram: Option<EngramWeights>,
    pub mix_mixer: Mix,
    pub mixer: Mixer,
    pub mix_moe: Mix,
    pub moe: Moe,
}

/// The drafting head (multi-token prediction): from the streams after a token and the token after it, one more layer
/// predicts the token after that.
pub struct Head {
    pub norm_embedding: DevBuf,
    pub norm_streams: DevBuf,
    /// From an embedding and a stream to the stream the layer reads.
    pub project: Matrix,
    pub layer: Layer,
    pub mix_out: Mix,
}

pub struct Weights {
    /// In pinned RAM: a step reads one row.
    pub embeddings: Matrix,
    pub layers: Vec<Layer>,
    pub mix_out: Mix,
    pub output: Matrix,
    pub head: Option<Head>,
    /// Where the routed experts of the layers are that do not have them in VRAM.
    pub homes: Vec<Option<Home>>,
}

pub const EXPERTS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

/// Bytes of a layer's routed experts.
pub fn expert_bytes(model: &Header, layer: usize) -> usize {
    let tensor = |name| model.tensor(&format!("blk.{layer}.{name}"));
    EXPERTS.into_iter().filter_map(tensor).map(|t| t.n_bytes as usize).sum()
}

const MIB: usize = 1 << 20;

/// Tensors that stay in RAM.
pub const EMBEDDINGS: &str = "token_embd.weight";
pub const ENGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Bytes of the tensors that go to VRAM, with or without the drafting head's.
pub fn vram_bytes(model: &Header, cfg: &Config, head: bool) -> usize {
    let of_head = format!("blk.{}.", cfg.n_layer);
    let on_gpu = |t: &&TensorInfo| {
        t.name != EMBEDDINGS && t.name != ENGRAM_TABLE && (head || !t.name.starts_with(&of_head))
    };
    // CUDA rounds large buffers up; this is what it came to on average for Qwen4-35B
    let room = |n: usize| if n < MIB { n } else { n + 2 * MIB / 5 };
    model.tensors.iter().filter(on_gpu).map(|t| room(t.n_bytes as usize)).sum()
}

impl Weights {
    /// `head`: the drafting head too. `places`: where the experts of each layer are, and `buffer`, where those that
    /// are not in VRAM will be when the GPU needs them. `progress` is called with the number of layers done.
    pub fn load(
        gpu: &Gpu,
        model: &Gguf,
        cfg: &Config,
        head: bool,
        (places, buffer): (&[Place], u64),
        progress: &mut dyn FnMut(usize),
    ) -> Result<Self> {
        let loader = Loader { gpu, model, cfg, read: RefCell::default() };
        let embeddings = loader.pinned(EMBEDDINGS)?;
        let mix_out = loader.mix("output_hc", false)?;
        let output = loader.quantized("output.weight")?;
        let (mut layers, mut homes) = (Vec::with_capacity(cfg.n_layer), Vec::with_capacity(cfg.n_layer));
        for l in 0..cfg.n_layer {
            let mut home = match places[l] {
                Place::Gpu => None,
                Place::Cpu => Some(Home::Ram(Packed::new(gpu, expert_bytes(model, l), EXPERTS.len(), buffer)?)),
                Place::Disk => Some(Home::Disk { next: buffer }),
            };
            layers.push(loader.layer(l, home.as_mut())?);
            homes.push(home);
            progress(l + 1);
        }
        let head = if head { Some(loader.head()?) } else { None };
        Ok(Self { embeddings, layers, mix_out, output, head, homes })
    }

    /// Whether all experts have kernels for batches: the matmuls have none for Q2_K, or for rows that are not a
    /// multiple of 128 values.
    pub fn batches(&self) -> bool {
        let q2_k = 10;
        self.layers.iter().chain(self.head.iter().map(|h| &h.layer)).all(|l| {
            let mut experts = l.moe.gate_up.iter().map(|(routed, _)| routed).chain([&l.moe.down]);
            experts.all(|m| m.fmt != q2_k && m.k % 128 == 0)
        })
    }
}

struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
    cfg: &'a Config,
    /// Memory for what is read.
    read: RefCell<[Vec<u8>; 2]>,
}

impl Loader<'_> {
    fn matrix(&self, name: &str) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let data = &mut self.read.borrow_mut()[0];
        Matrix::upload(self.gpu, t.ty.id(), t.row_len(), self.model.read(t, data)?)
    }

    /// A matrix whose kernels only exist for quantized formats; in Q8_0 if the file has it in a float format.
    fn quantized(&self, name: &str) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let data = &mut self.read.borrow_mut()[0];
        let (fmt, rows) = codecs::quantized(t.ty.id(), t.row_len(), self.model.read(t, data)?);
        Matrix::upload(self.gpu, fmt, t.row_len(), &rows)
    }

    fn pinned(&self, name: &str) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let matrix = Matrix::pin(self.gpu, t.ty.id(), t.row_len(), self.model.data(t))?;
        self.model.release(t);
        Ok(matrix)
    }

    /// `n` values as f32: norm weights, biases and conv kernels.
    fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        let t = self.model.require(name)?;
        ensure!(codecs::is_float(t.ty.id()), "{name}: {} where a float format is expected", t.ty);
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        self.gpu.upload(&codecs::dequant_row(t.ty.id(), self.model.data(t), n))
    }

    /// Tensors with rows of the same length and format as one matrix: for each of `experts` experts, its rows of every
    /// tensor in turn. It goes to VRAM or to `home`. Those of experts are quantized, whatever the file has.
    fn stacked(&self, tensors: &[&TensorInfo], experts: usize, home: Option<&mut Home>) -> Result<Matrix> {
        let (fmt, k) = (tensors[0].ty.id(), tensors[0].row_len());
        if let Some(Home::Disk { next }) = home {
            let n = tensors.iter().map(|t| t.n_rows()).sum();
            return Ok(offload::place(next, ops::Weights { ptr: 0, fmt, n, k }));
        }
        let mut read = self.read.borrow_mut();
        ensure!(tensors.len() <= read.len(), "{} tensors in one matrix", tensors.len());
        let read = tensors.iter().zip(read.iter_mut()).map(|(t, memory)| {
            let rows = self.model.read(t, memory)?;
            let router = t.name.contains("gate_inp");
            Ok(if router { (fmt, Cow::from(rows)) } else { codecs::quantized(fmt, k, rows) })
        });
        let read = read.collect::<Result<Vec<_>>>()?;
        let fmt = read[0].0;
        let of_expert = |rows: &'_ [u8], e: usize| {
            let size = rows.len() / experts;
            e * size..(e + 1) * size
        };
        let pieces = (0..experts).flat_map(|e| read.iter().map(move |(_, rows)| &rows[of_expert(rows, e)]));
        let pieces: Vec<&[u8]> = pieces.collect();
        match home {
            Some(Home::Ram(packed)) => packed.stack(fmt, k, &pieces),
            _ => Matrix::stack(self.gpu, fmt, k, &pieces),
        }
    }

    fn mix(&self, prefix: &str, inject: bool) -> Result<Mix> {
        let c = self.cfg;
        let down = if inject { "down_inject" } else { "down" };
        let mix = Mix {
            norm: self.vector(&format!("{prefix}_norm.weight"), c.hc_dim())?,
            down: self.matrix(&format!("{prefix}_{down}.weight"))?,
            up: self.matrix(&format!("{prefix}_up.weight"))?,
            inject,
        };
        let rows = c.hc_rank + if inject { c.hc } else { 0 };
        check(&mix.down, rows, c.hc_dim(), || format!("{prefix}_{down}"))?;
        check(&mix.up, c.hc_dim(), c.hc_rank, || format!("{prefix}_up"))?;
        Ok(mix)
    }

    /// `home`: where the routed experts go if not to VRAM.
    fn layer(&self, l: usize, home: Option<&mut Home>) -> Result<Layer> {
        let c = self.cfg;
        let name = |s: &str| format!("blk.{l}.{s}");
        let matrix = |s: &str| self.matrix(&name(s));
        let vector = |s: &str, n: usize| self.vector(&name(s), n);
        let engram = match &c.engram {
            Some(e) if e.layer == l => Some(EngramWeights {
                key: matrix("ple_key.weight")?,
                value: matrix("ple_value.weight")?,
                norm_key: vector("ple_norm_key.weight", c.hc_dim())?,
                norm_query: vector("ple_norm_query.weight", c.hc_dim())?,
                norm_conv: vector("ple_norm_conv.weight", c.hc_dim())?,
                conv: vector("ple_conv1d.weight", c.hc_dim() * e.conv_kernel)?,
            }),
            _ => None,
        };
        let mixer = if c.is_recurrent[l] {
            let m = DeltaNet {
                qkv: matrix("attn_qkv_gate.weight")?,
                z: None,
                beta_alpha: matrix("ssm_beta_alpha.weight")?,
                conv: vector("ssm_conv1d.weight", c.ssm_conv_dim() * c.ssm_conv)?,
                dt_bias: vector("ssm_dt.bias", c.ssm_v_heads)?,
                a: vector("ssm_a", c.ssm_v_heads)?,
                norm: vector("ssm_norm.weight", c.ssm_head_dim)?,
                out: self.quantized(&name("ssm_out.weight"))?,
            };
            check(&m.qkv, c.ssm_conv_dim() + c.ssm_value_dim(), c.n_embd, || name("attn_qkv_gate"))?;
            check(&m.beta_alpha, 2 * c.ssm_v_heads, c.n_embd, || name("ssm_beta_alpha"))?;
            check(&m.out, c.n_embd, c.ssm_value_dim(), || name("ssm_out"))?;
            Mixer::DeltaNet(m)
        } else {
            let g = attention::Attention {
                q: matrix("attn_q.weight")?,
                gate: Gate::PerHead,
                k: Some(matrix("attn_k.weight")?),
                v: Some(matrix("attn_v.weight")?),
                unit_values: false,
                q_norm: Some(vector("attn_q_norm.weight", c.head_dim)?),
                k_norm: Some(vector("attn_k_norm.weight", c.head_dim)?),
                out: matrix("attn_output.weight")?,
            };
            check(&g.q, 2 * c.n_head * c.head_dim, c.n_embd, || name("attn_q"))?;
            for m in g.k.iter().chain(&g.v) {
                check(m, c.n_head_kv * c.head_dim, c.n_embd, || name("attn_k or attn_v"))?;
            }
            check(&g.out, c.n_embd, c.n_head * c.head_dim, || name("attn_output"))?;
            let m = Attention {
                gated: g,
                idx_k: matrix("indexer.k_proj.weight")?,
                idx_q: matrix("indexer.q_proj.weight")?,
                idx_k_norm: vector("indexer.k_norm.weight", c.idx_head_dim)?,
                idx_q_norm: vector("indexer.q_norm.weight", c.idx_head_dim)?,
            };
            check(&m.idx_k, c.idx_head_dim, c.n_embd, || name("indexer.k_proj"))?;
            check(&m.idx_q, c.idx_n_head * c.idx_head_dim, c.n_embd, || name("indexer.q_proj"))?;
            Mixer::Attention(m)
        };
        let (mix_mixer, mix_moe) = (self.mix(&name("hc_attn"), true)?, self.mix(&name("hc_ffn"), true)?);
        Ok(Layer { engram, mix_mixer, mixer, mix_moe, moe: self.moe(l, home)? })
    }

    fn head(&self) -> Result<Head> {
        let (c, l) = (self.cfg, self.cfg.n_layer);
        let name = |s: &str| format!("blk.{l}.nextn.{s}");
        let project = self.quantized(&name("eh_proj.weight"))?;
        check(&project, c.n_embd, 2 * c.n_embd, || name("eh_proj"))?;
        Ok(Head {
            norm_embedding: self.vector(&name("enorm.weight"), c.n_embd)?,
            norm_streams: self.vector(&name("hnorm.weight"), c.hc_dim())?,
            project,
            layer: self.layer(l, None)?,
            mix_out: self.mix(&name("hc_head"), false)?,
        })
    }

    fn moe(&self, l: usize, mut home: Option<&mut Home>) -> Result<Moe> {
        let c = self.cfg;
        let (d, ff, experts) = (c.n_embd, c.n_ff_exp, c.n_expert);
        let tensor = |s: &str| self.model.require(&format!("blk.{l}.{s}.weight"));
        let (router, shared_gate) = (tensor("ffn_gate_inp")?, tensor("ffn_gate_inp_shexp")?);
        let f32s = [router, shared_gate].iter().all(|t| t.ty.id() == codecs::F32);
        ensure!(f32s, "the router of layer {l} is not F32");
        let router = self.stacked(&[router, shared_gate], 1, None)?;
        check(&router, experts + 1, d, || format!("the router of layer {l}"))?;

        let (gate, up) = (tensor("ffn_gate_exps")?, tensor("ffn_up_exps")?);
        let (shared_gate, shared_up) = (tensor("ffn_gate_shexp")?, tensor("ffn_up_shexp")?);
        let gate_up = if gate.ty == up.ty && shared_gate.ty == shared_up.ty {
            let routed = self.stacked(&[gate, up], experts, home.as_deref_mut())?;
            vec![(routed, self.stacked(&[shared_gate, shared_up], 1, None)?)]
        } else {
            let mut pair = |routed: &TensorInfo, shared: &TensorInfo| -> Result<_> {
                let routed = self.stacked(&[routed], experts, home.as_deref_mut())?;
                Ok((routed, self.stacked(&[shared], 1, None)?))
            };
            vec![pair(gate, shared_gate)?, pair(up, shared_up)?]
        };
        let n = 2 * ff / gate_up.len();
        for (routed, shared) in &gate_up {
            check(routed, n * experts, d, || format!("the experts of layer {l}"))?;
            check(shared, n, d, || format!("the shared expert of layer {l}"))?;
        }
        let down = self.stacked(&[tensor("ffn_down_exps")?], experts, home)?;
        let shared_down = self.stacked(&[tensor("ffn_down_shexp")?], 1, None)?;
        check(&down, d * experts, ff, || format!("the experts of layer {l}"))?;
        check(&shared_down, d, ff, || format!("the shared expert of layer {l}"))?;
        let all = gate_up.iter().flat_map(|(a, b)| [a, b]).chain([&down, &shared_down]);
        ensure!(all.into_iter().all(|m| !codecs::is_float(m.fmt)), "an expert of layer {l} is not quantized");
        Ok(Moe { router, gate_up, down, shared_down })
    }
}

fn check(m: &Matrix, n: usize, k: usize, name: impl Fn() -> String) -> Result<()> {
    ensure!(m.n == n && m.k == k, "{}: {} rows of {} values where {n} of {k} are expected", name(), m.n, m.k);
    Ok(())
}
