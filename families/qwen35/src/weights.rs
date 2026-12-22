//! The model's tensors on the GPU.

use std::cell::RefCell;

use anyhow::{Result, ensure};
use monopoly_core::{Gguf, Header, TensorInfo, codecs};
use monopoly_cuda::gated::{ATTENTION_HEAD, Attention, DELTA_HEAD, DeltaNet};
use monopoly_cuda::ops::Matrix;
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::Config;

pub enum Mixer {
    DeltaNet(DeltaNet),
    Attention(Attention),
}

pub struct FeedForward {
    /// The gate's rows and then those of up in one matrix, or two if they have different formats.
    pub gate_up: Vec<Matrix>,
    pub down: Matrix,
}

pub struct Layer {
    pub norm_mixer: DevBuf,
    pub mixer: Mixer,
    pub norm_ff: DevBuf,
    pub ff: FeedForward,
}

/// The drafting head: it guesses the token after the next one from the trunk's normed output and the next token.
pub struct Head {
    pub norm_embedding: DevBuf,
    pub norm_state: DevBuf,
    /// Both side by side to one row.
    pub project: Matrix,
    pub layer: Layer,
    /// Before the output matrix; the trunk's if there is none.
    pub norm: Option<DevBuf>,
}

pub struct Weights {
    /// In pinned RAM, as a step reads one row, unless they are the output matrix too.
    pub embeddings: Option<Matrix>,
    pub layers: Vec<Layer>,
    pub norm: DevBuf,
    pub output: Matrix,
    pub head: Option<Head>,
}

pub const EMBEDDINGS: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";
const MIB: usize = 1 << 20;

/// Bytes of the tensors that go to VRAM, with or without the drafting head.
pub fn vram_bytes(model: &Header, cfg: &Config, head: bool) -> usize {
    let tied = model.tensor(OUTPUT).is_none();
    let drafting: Vec<String> = (cfg.n_layer..cfg.n_layer + cfg.n_layer_mtp).map(|l| format!("blk.{l}.")).collect();
    let on_gpu = |t: &&TensorInfo| {
        (t.name != EMBEDDINGS || tied) && (head || !drafting.iter().any(|layer| t.name.starts_with(layer)))
    };
    // CUDA rounds large buffers up
    let room = |n: usize| if n < MIB { n } else { n + 2 * MIB / 5 };
    model.tensors.iter().filter(on_gpu).map(|t| room(t.n_bytes as usize)).sum()
}

/// Bytes that stay in RAM.
pub fn ram_bytes(model: &Header) -> usize {
    let embeddings = model.tensor(EMBEDDINGS).filter(|_| model.tensor(OUTPUT).is_some());
    embeddings.map_or(0, |t| t.n_bytes as usize)
}

impl Weights {
    /// `head`: with the drafting head. `progress` is called with the number of layers done.
    pub fn load(
        gpu: &Gpu,
        model: &Gguf,
        cfg: &Config,
        head: bool,
        progress: &mut dyn FnMut(usize),
    ) -> Result<Self> {
        let loader = Loader { gpu, model, cfg, read: RefCell::default() };
        let tied = model.tensor(OUTPUT).is_none();
        let embeddings = if tied { None } else { Some(loader.pinned(EMBEDDINGS)?) };
        let output = loader.quantized(if tied { EMBEDDINGS } else { OUTPUT }, cfg.n_vocab, cfg.n_embd)?;
        if let Some(m) = &embeddings {
            check(m, cfg.n_vocab, cfg.n_embd, EMBEDDINGS)?;
        }
        let norm = loader.vector("output_norm.weight", cfg.n_embd)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (l, &recurrent) in cfg.is_recurrent.iter().enumerate() {
            layers.push(loader.layer(l, recurrent)?);
            progress(l + 1);
        }
        let head = if head { Some(loader.head()?) } else { None };
        Ok(Self { embeddings, layers, norm, output, head })
    }

    pub fn embeddings(&self) -> &Matrix {
        self.embeddings.as_ref().unwrap_or(&self.output)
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
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let data = &mut self.read.borrow_mut()[0];
        let matrix = Matrix::upload(self.gpu, t.ty.id(), t.row_len(), self.model.read(t, data)?)?;
        check(&matrix, n, k, name)?;
        Ok(matrix)
    }

    /// A matrix whose kernels only exist for quantized formats here.
    fn quantized(&self, name: &str, n: usize, k: usize) -> Result<Matrix> {
        let t = self.model.require(name)?;
        ensure!(!codecs::is_float(t.ty.id()), "{name} is not quantized ({}): use a quantized model", t.ty);
        self.matrix(name, n, k)
    }

    fn pinned(&self, name: &str) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let matrix = Matrix::pin(self.gpu, t.ty.id(), t.row_len(), self.model.data(t))?;
        self.model.release(t);
        Ok(matrix)
    }

    /// Two tensors with `k` values to a row as one matrix, or None if their formats differ.
    fn stacked(&self, names: [&str; 2], rows: [usize; 2], k: usize) -> Result<Option<Matrix>> {
        let [a, b] = [self.model.require(names[0])?, self.model.require(names[1])?];
        if a.ty != b.ty {
            return Ok(None);
        }
        for ((t, n), name) in [a, b].into_iter().zip(rows).zip(names) {
            ensure!(t.n_rows() == n && t.row_len() == k, "{name} has {:?} values, not {k} by {n}", t.dims);
        }
        let [first, second] = &mut *self.read.borrow_mut();
        let pieces = [self.model.read(a, first)?, self.model.read(b, second)?];
        Matrix::stack(self.gpu, a.ty.id(), k, &pieces).map(Some)
    }

    /// `n` values as f32: norm weights, biases and conv kernels.
    fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        let t = self.model.require(name)?;
        ensure!(codecs::is_float(t.ty.id()), "{name}: {} where a float format is expected", t.ty);
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        self.gpu.upload(&codecs::dequant_row(t.ty.id(), self.model.data(t), n))
    }

    fn head(&self) -> Result<Head> {
        let (l, d) = (self.cfg.n_layer, self.cfg.n_embd);
        let name = |s: &str| format!("blk.{l}.nextn.{s}.weight");
        let norm = name("shared_head_norm");
        Ok(Head {
            norm_embedding: self.vector(&name("enorm"), d)?,
            norm_state: self.vector(&name("hnorm"), d)?,
            project: self.quantized(&name("eh_proj"), d, 2 * d)?,
            layer: self.layer(l, false)?,
            norm: self.model.tensor(&norm).map(|_| self.vector(&norm, d)).transpose()?,
        })
    }

    fn layer(&self, l: usize, recurrent: bool) -> Result<Layer> {
        let (c, d) = (self.cfg, self.cfg.n_embd);
        let name = |s: &str| format!("blk.{l}.{s}");
        let mixer = if recurrent { self.delta_net(&name)? } else { self.attention(&name)? };
        let (gate, up) = (name("ffn_gate.weight"), name("ffn_up.weight"));
        let gate_up = match self.stacked([&gate, &up], [c.n_ff; 2], d)? {
            Some(both) => vec![both],
            None => vec![self.matrix(&gate, c.n_ff, d)?, self.matrix(&up, c.n_ff, d)?],
        };
        Ok(Layer {
            norm_mixer: self.vector(&name("attn_norm.weight"), d)?,
            mixer,
            norm_ff: self.vector(&name("post_attention_norm.weight"), d)?,
            ff: FeedForward { gate_up, down: self.matrix(&name("ffn_down.weight"), d, c.n_ff)? },
        })
    }

    fn delta_net(&self, name: &dyn Fn(&str) -> String) -> Result<Mixer> {
        let (d, s) = (self.cfg.n_embd, &self.cfg.delta);
        let (qkv, gate) = (name("attn_qkv.weight"), name("attn_gate.weight"));
        let (qkv, z) = match self.stacked([&qkv, &gate], [s.channels(), s.values()], d)? {
            Some(both) => (both, None),
            None => (self.matrix(&qkv, s.channels(), d)?, Some(self.matrix(&gate, s.values(), d)?)),
        };
        let (beta, alpha) = (name("ssm_beta.weight"), name("ssm_alpha.weight"));
        let beta_alpha = self.stacked([&beta, &alpha], [s.v_heads; 2], d)?;
        let Some(beta_alpha) = beta_alpha else { anyhow::bail!("{beta} and {alpha} have different formats") };
        Ok(Mixer::DeltaNet(DeltaNet {
            qkv,
            z,
            beta_alpha,
            conv: self.vector(&name("ssm_conv1d.weight"), s.channels() * s.conv)?,
            dt_bias: self.vector(&name("ssm_dt.bias"), s.v_heads)?,
            a: self.vector(&name("ssm_a"), s.v_heads)?,
            norm: self.vector(&name("ssm_norm.weight"), DELTA_HEAD)?,
            out: self.quantized(&name("ssm_out.weight"), d, s.values())?,
        }))
    }

    fn attention(&self, name: &dyn Fn(&str) -> String) -> Result<Mixer> {
        let (d, h) = (self.cfg.n_embd, &self.cfg.heads);
        let (queries, kv) = (h.queries * ATTENTION_HEAD, h.kv * ATTENTION_HEAD);
        Ok(Mixer::Attention(Attention {
            q: self.matrix(&name("attn_q.weight"), 2 * queries, d)?,
            k: self.matrix(&name("attn_k.weight"), kv, d)?,
            v: self.matrix(&name("attn_v.weight"), kv, d)?,
            q_norm: self.vector(&name("attn_q_norm.weight"), ATTENTION_HEAD)?,
            k_norm: self.vector(&name("attn_k_norm.weight"), ATTENTION_HEAD)?,
            out: self.matrix(&name("attn_output.weight"), d, queries)?,
        }))
    }
}

fn check(m: &Matrix, n: usize, k: usize, name: &str) -> Result<()> {
    ensure!(m.n == n && m.k == k, "{name}: {} rows of {} values where {n} of {k} are expected", m.n, m.k);
    Ok(())
}
