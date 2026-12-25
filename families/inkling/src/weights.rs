//! The model's tensors, on the GPU except for the embeddings and for the experts of the layers that run on the CPU.

use std::cell::RefCell;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use beetle_core::codecs::{self, BF16, Q8_0};
use beetle_core::{Gguf, Header, TensorInfo};
use beetle_cuda::{DevBuf, Gpu, HostBuf};
use beetle_runtime::Place;
use half::f16;

use crate::config::{Config, EXPERT, HEADS, HEADS_KV, KV, QUERIES, RELATIVE, TAPS, WIDTH};
use crate::format::{Format, split};
use crate::lora::Adapter;
use crate::offload::{Desk, Offload};

/// Bytes after a matrix that is laid out as in the file: kernels read it in words, past the end of the last block.
pub const SLACK: usize = 64;

/// A matrix, or the experts of a layer one after the other.
pub struct Table {
    pub values: Memory,
    /// Unless they are among the values, as in the file.
    pub scales: Option<Memory>,
    pub format: Format,
    pub rows: usize,
    /// Values of a row.
    pub k: usize,
}

pub enum Memory {
    Gpu(DevBuf),
    /// Shared with the closures in which the CPU works with it.
    Ram(Arc<HostBuf>),
}

impl Memory {
    /// The address for kernels: 0 in RAM that is not pinned.
    pub fn ptr(&self) -> u64 {
        match self {
            Self::Gpu(b) => b.ptr,
            Self::Ram(b) => b.dev,
        }
    }
}

impl Table {
    pub fn values(&self) -> u64 {
        self.values.ptr()
    }

    pub fn scales(&self) -> u64 {
        self.scales.as_ref().map_or(0, Memory::ptr)
    }
}

/// Both matrices of all experts of a layer.
pub struct Experts {
    /// Rows for the gate, then as many for the values it is multiplied with.
    pub gate_up: Table,
    pub down: Table,
    /// A factor per expert, for each matrix.
    pub gate_up_scale: Option<Scale>,
    pub down_scale: Option<Scale>,
}

pub struct Scale {
    pub on_gpu: DevBuf,
    pub values: Vec<f32>,
}

/// What a looped layer mixes from earlier passes, for its queries, keys, values and experts in this order.
pub struct Loop {
    /// F32, a row for each: what to look for in the earlier blocks.
    pub query: DevBuf,
    /// F16, a low-rank gate for each.
    pub down: [DevBuf; 4],
    pub gain: [DevBuf; 4],
    pub forget: [DevBuf; 4],
}

pub struct Layer {
    /// Norms of the attention's input: layers without a window have one for each of queries, keys and values.
    pub norms: Norms,
    /// Queries, relative positions and the output's gate: one table if they are all Q8_0, else three.
    pub queries: Vec<Table>,
    pub k: Table,
    pub v: Table,
    pub out: Table,
    /// Projections with few rows, all BF16 or all F32: the sink's, and those of the convolutions' own taps.
    pub sink: DevBuf,
    pub k_taps: Option<DevBuf>,
    pub v_taps: Option<DevBuf>,
    pub small_f32: bool,
    pub q_clip: DevBuf,
    pub relative_clip: DevBuf,
    pub relative_bias: DevBuf,
    pub k_conv: DevBuf,
    pub v_conv: DevBuf,
    pub attention_conv: DevBuf,
    pub experts_conv: DevBuf,
    /// What to look for in the earlier blocks: in layers without a window a row each for queries, keys and values. The
    /// first layer has none before its attention.
    pub attention_query: Option<DevBuf>,
    pub experts_query: DevBuf,
    pub experts_norm: DevBuf,
    pub router: DevBuf,
    pub router_bias: Option<DevBuf>,
    pub experts: Experts,
    pub looped: Option<Loop>,
}

pub struct Norms {
    pub all: Option<DevBuf>,
    pub q: Option<DevBuf>,
    pub k: Option<DevBuf>,
    pub v: Option<DevBuf>,
}

pub struct Weights {
    /// As in the file. In pinned RAM, unless the system refuses: a token reads one row.
    pub embeddings: Memory,
    pub embeddings_format: u32,
    pub embeddings_norm: DevBuf,
    pub output: Table,
    pub output_norm: DevBuf,
    pub output_query: DevBuf,
    pub layers: Vec<Layer>,
    /// For the layers whose experts are in RAM, if there are any.
    pub offload: Option<Offload>,
    /// Changes what some of the projections above give.
    pub adapter: Option<Adapter>,
}

pub const EMBEDDINGS: &str = "token_embd.weight";

/// Whether there are kernels for embeddings in this format.
pub fn reads_embeddings(id: u32) -> bool {
    codecs::is_float(id) || Format::of(id).is_some_and(|f| f != Format::Nvfp4)
}
const EXPERTS: [&str; 2] = ["ffn_gate_up_exps", "ffn_down_exps"];

/// Bytes of a layer's experts.
pub fn expert_bytes(model: &Header, layer: usize) -> usize {
    let tensor = |name| model.tensor(&format!("blk.{layer}.{name}.weight"));
    EXPERTS.into_iter().filter_map(tensor).map(|t| t.n_bytes as usize).sum()
}

impl Weights {
    /// `places`: where the experts of each layer go, and the bytes of VRAM for the ones in RAM that were used lately.
    /// `progress` is called with the number of layers done.
    pub fn load(
        gpu: &Gpu,
        model: &Gguf,
        cfg: &Config,
        (places, recent): (&[Place], usize),
        progress: &mut dyn FnMut(usize),
    ) -> Result<Self> {
        let desk = if places.contains(&Place::Cpu) { Some(Desk::new(gpu, cfg)?) } else { None };
        let loader = Loader::new(gpu, model, cfg);
        let (embeddings, embeddings_format) = loader.embeddings()?;
        let embeddings_norm = loader.vector("token_embd_norm.weight", WIDTH)?;
        let output = loader.matrix("output.weight", cfg.n_vocab, WIDTH)?;
        let output_norm = loader.vector("output_norm.weight", WIDTH)?;
        let output_query = loader.vector("output_res_query.weight", WIDTH)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (l, &place) in places.iter().enumerate().take(cfg.n_layer) {
            layers.push(loader.layer(l, place).with_context(|| format!("loading layer {l}"))?);
            progress(l + 1);
        }
        ensure!(layers.len() == cfg.n_layer, "places for {} of {} layers", layers.len(), cfg.n_layer);
        let offload = desk.map(|desk| Offload::new(gpu, cfg, &layers, desk, recent)).transpose()?;
        Ok(Self {
            embeddings,
            embeddings_format,
            embeddings_norm,
            output,
            output_norm,
            output_query,
            layers,
            offload,
            adapter: None,
        })
    }
}

/// Memory to read tensors into and to lay them out in.
#[derive(Default)]
struct Scratch {
    read: Vec<u8>,
    values: Vec<u8>,
    scales: Vec<u8>,
}

pub struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
    cfg: &'a Config,
    scratch: RefCell<Scratch>,
}

impl<'a> Loader<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a Gguf, cfg: &'a Config) -> Self {
        Self { gpu, model, cfg, scratch: RefCell::default() }
    }

    fn embeddings(&self) -> Result<(Memory, u32)> {
        let t = self.model.require(EMBEDDINGS)?;
        let id = t.ty.id();
        check(t, self.cfg.n_vocab, WIDTH)?;
        ensure!(reads_embeddings(id), "{EMBEDDINGS}: no kernel for {}", t.ty);
        let bytes = t.n_bytes as usize;
        let data = self.model.data(t);
        let memory = match self.gpu.alloc_pinned(bytes + SLACK) {
            Ok(pinned) => {
                // SAFETY: the buffer is new, larger, and nothing else uses it
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), pinned.ptr, bytes) };
                Memory::Ram(Arc::new(pinned))
            }
            Err(_) => Memory::Gpu(self.gpu.upload(&[data, &[0; SLACK]].concat())?),
        };
        self.model.release(t);
        Ok((memory, id))
    }

    /// `n` values, whatever float or quantized format they are in.
    pub fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.model.require(name)?;
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        ensure!(codecs::supported(t.ty.id()), "{name}: {} is not supported", t.ty);
        let (id, k) = (t.ty.id(), t.row_len());
        let rows = self.model.data(t).chunks_exact(codecs::row_bytes(id, k));
        let mut out = Vec::with_capacity(n);
        rows.for_each(|row| codecs::dequant_row_into(id, row, k, &mut out));
        Ok(out)
    }

    pub fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        self.gpu.upload(&self.floats(name, n)?)
    }

    fn optional(&self, name: &str, n: usize) -> Result<Option<DevBuf>> {
        self.model.tensor(name).map(|_| self.vector(name, n)).transpose()
    }

    /// Values as F16.
    fn halves(&self, name: &str, n: usize) -> Result<DevBuf> {
        let halves: Vec<u16> = self.floats(name, n)?.into_iter().map(|x| f16::from_f32(x).to_bits()).collect();
        self.gpu.upload(&halves)
    }

    /// Tensors with rows of the same length and format as one table, in VRAM or in RAM.
    fn table(&self, tensors: &[&TensorInfo], format: Format, on_gpu: bool) -> Result<Table> {
        let scratch = &mut *self.scratch.borrow_mut();
        let k = tensors[0].row_len();
        let rows = tensors.iter().map(|t| t.n_elements() as usize / k).sum();
        let mut sizes = format.sizes(rows * k);
        if let Format::Stored(_) = format {
            sizes.0 += SLACK;
        }
        let mut home = Vec::new();
        let (values, scales): (&mut [u8], &mut [u8]) = if on_gpu {
            scratch.values.resize(sizes.0.max(scratch.values.len()), 0);
            scratch.scales.resize(sizes.1.max(scratch.scales.len()), 0);
            (&mut scratch.values[..sizes.0], &mut scratch.scales[..sizes.1])
        } else {
            home.push(self.gpu.alloc_host(sizes.0)?);
            home.push(self.gpu.alloc_host(sizes.1)?);
            // SAFETY: the buffers are new and nothing else uses them
            let bytes = |b: &HostBuf| unsafe { std::slice::from_raw_parts_mut(b.ptr, b.bytes) };
            (bytes(&home[0]), bytes(&home[1]))
        };
        let mut at = (0, 0);
        for t in tensors {
            let (_, data) = codecs::quantized(t.ty.id(), k, self.model.read(t, &mut scratch.read)?);
            let sizes = format.sizes(t.n_elements() as usize);
            let (values, scales) = (&mut values[at.0..][..sizes.0], &mut scales[at.1..][..sizes.1]);
            match format {
                Format::Stored(_) => values.copy_from_slice(&data),
                _ => split(format.id(), k, &data, values, scales).with_context(|| t.name.clone())?,
            }
            at = (at.0 + sizes.0, at.1 + sizes.1);
        }
        values[at.0..].fill(0);
        let mut home = home.into_iter();
        let mut memory = |data: &[u8]| match home.next() {
            Some(home) => Ok(Memory::Ram(Arc::new(home))),
            None => self.gpu.upload(data).map(Memory::Gpu),
        };
        let values = memory(values)?;
        let scales = if sizes.1 > 0 { Some(memory(scales)?) } else { None };
        Ok(Table { values, scales, format, rows, k })
    }

    /// `n` values as BF16, as in the file.
    pub fn bf16(&self, name: &str, n: usize) -> Result<DevBuf> {
        let t = self.model.require(name)?;
        ensure!(t.ty.id() == BF16 && t.n_elements() as usize == n, "{name}: expected {n} values in BF16");
        let data = self.gpu.upload(self.model.data(t));
        self.model.release(t);
        data
    }

    fn matrix(&self, name: &str, rows: usize, k: usize) -> Result<Table> {
        self.matrices(&[(name, rows)], k)
    }

    /// Matrices with rows of `k` values and the same format as one: names and rows. Those outside the experts have fast
    /// kernels for Q8_0, which floats are rounded to; other formats stay as in the file.
    pub fn matrices(&self, all: &[(&str, usize)], k: usize) -> Result<Table> {
        let mut tensors = Vec::new();
        for &(name, rows) in all {
            let t = self.model.require(name)?;
            check(t, rows, k)?;
            let same = tensors.first().is_none_or(|f: &&TensorInfo| f.ty == t.ty);
            ensure!(same, "{name}: not in the format of its pair");
            tensors.push(t);
        }
        let format = match Format::of(tensors[0].ty.id()) {
            Some(Format::Q8) => Format::Q8,
            None if codecs::is_float(tensors[0].ty.id()) && k % 32 == 0 => Format::Q8,
            Some(Format::Split(id) | Format::Stored(id)) => Format::Stored(id),
            Some(Format::Nvfp4) | None => bail!("{}: no kernel for a matrix in {}", all[0].0, tensors[0].ty),
        };
        self.table(&tensors, format, true)
    }

    fn scale(&self, name: &str) -> Result<Option<Scale>> {
        if self.model.tensor(name).is_none() {
            return Ok(None);
        }
        let values = self.floats(name, self.cfg.n_expert)?;
        Ok(Some(Scale { on_gpu: self.gpu.upload(&values)?, values }))
    }

    fn experts(&self, l: usize, place: Place) -> Result<Experts> {
        let on_gpu = match place {
            Place::Gpu => true,
            Place::Cpu => false,
            Place::Disk => bail!("Inkling models do not read experts from the disk"),
        };
        let n = self.cfg.n_expert;
        let table = |name: &str, rows: usize, k: usize| {
            let t = self.model.require(&format!("blk.{l}.{name}.weight"))?;
            check(t, rows, k)?;
            let format = Format::of(t.ty.id()).with_context(|| format!("{}: no kernel for {}", t.name, t.ty))?;
            // the CPU has kernels for the split layouts of these two only
            let format = if on_gpu || format.is_fused() { format } else { Format::Stored(format.id()) };
            self.table(&[t], format, on_gpu)
        };
        let [gate_up, down] = EXPERTS;
        Ok(Experts {
            gate_up: table(gate_up, 2 * EXPERT * n, WIDTH)?,
            down: table(down, WIDTH * n, EXPERT)?,
            gate_up_scale: self.scale(&format!("blk.{l}.{gate_up}.scale"))?,
            down_scale: self.scale(&format!("blk.{l}.{down}.scale"))?,
        })
    }

    fn looped(&self, l: usize) -> Result<Loop> {
        let (c, d) = (self.cfg, WIDTH);
        let name = format!("blk.{l}.loop_msg_query.weight");
        let merged = self.model.tensor(&name).is_some();
        let query = if merged {
            self.floats(&name, 4 * d)?
        } else {
            // the older layout has two tables for all looped layers: for attention and experts, for keys and values
            let n = 2 * c.looped.len() * d;
            let queries = self.floats("loop_res_query.weight", n)?;
            let keys_values = self.floats("loop_kv_res_query.weight", n)?;
            let at = 2 * (l - c.looped.start) * d;
            [&queries[at..at + d], &keys_values[at..at + 2 * d], &queries[at + d..at + 2 * d]].concat()
        };
        let names = if merged { ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"] } else { ["attn", "k", "v", "mlp"] };
        let gates = |kind: &str, n: usize| -> Result<[DevBuf; 4]> {
            let gate = |name| self.halves(&format!("blk.{l}.loop_{name}_{kind}.weight"), n);
            let [q, k, v, experts] = names;
            Ok([gate(q)?, gate(k)?, gate(v)?, gate(experts)?])
        };
        let r = c.gate_rank;
        Ok(Loop {
            query: self.gpu.upload(&query)?,
            down: gates("down", 2 * d * r)?,
            gain: gates("gain", d * r)?,
            forget: gates("forget", d * r)?,
        })
    }

    fn layer(&self, l: usize, place: Place) -> Result<Layer> {
        let c = self.cfg;
        let name = |s: &str| format!("blk.{l}.{s}");
        let vector = |s: &str, n: usize| self.vector(&name(s), n);
        let optional = |s: &str, n: usize| self.optional(&name(s), n);
        let matrix = |s: &str, rows: usize, k: usize| self.matrix(&name(s), rows, k);

        let queries =
            [("attn_q.weight", QUERIES), ("attn_rel.weight", HEADS * RELATIVE), ("attn_gate.weight", QUERIES)];
        let tensors = queries.map(|(s, _)| self.model.require(&name(s)));
        let [q, relative, gate] = tensors;
        let tensors = [q?, relative?, gate?];
        let queries = if tensors.iter().all(|t| t.ty.id() == Q8_0) {
            tensors.iter().zip(&queries).try_for_each(|(t, &(_, rows))| check(t, rows, WIDTH))?;
            vec![self.table(&tensors, Format::Q8, true)?]
        } else {
            queries.iter().map(|&(s, rows)| matrix(s, rows, WIDTH)).collect::<Result<_>>()?
        };

        let taps = HEADS_KV * TAPS;
        let small =
            [("attn_sink_proj.weight", HEADS), ("attn_k_conv_proj.weight", taps), ("attn_v_conv_proj.weight", taps)];
        let found = |s: &str| self.model.tensor(&name(s));
        let small_f32 = small.iter().any(|(s, _)| found(s).is_some_and(|t| t.ty.id() != BF16));
        let [sink, k_taps, v_taps] = small.map(|(s, rows)| -> Result<Option<DevBuf>> {
            match found(s) {
                Some(t) if !small_f32 => {
                    check(t, rows, WIDTH)?;
                    self.gpu.upload(self.model.data(t)).map(Some)
                }
                _ => optional(s, rows * WIDTH),
            }
        });

        let layer = Layer {
            norms: Norms {
                all: optional("attn_norm.weight", WIDTH)?,
                q: optional("attn_q_inp_norm.weight", WIDTH)?,
                k: optional("attn_k_inp_norm.weight", WIDTH)?,
                v: optional("attn_v_inp_norm.weight", WIDTH)?,
            },
            queries,
            k: matrix("attn_k.weight", KV, WIDTH)?,
            v: matrix("attn_v.weight", KV, WIDTH)?,
            out: matrix("attn_output.weight", WIDTH, QUERIES)?,
            sink: sink?.context("attn_sink_proj is missing")?,
            k_taps: k_taps?,
            v_taps: v_taps?,
            small_f32,
            q_clip: vector("attn_q_clip.weight", QUERIES)?,
            relative_clip: vector("attn_rel_clip.weight", HEADS * RELATIVE)?,
            relative_bias: vector("attn_rel_bias.weight", RELATIVE * c.distances)?,
            k_conv: vector("attn_k_conv.weight", TAPS * KV)?,
            v_conv: vector("attn_v_conv.weight", TAPS * KV)?,
            attention_conv: vector("attn_post_conv.weight", TAPS * WIDTH)?,
            experts_conv: vector("ffn_post_conv.weight", TAPS * WIDTH)?,
            attention_query: optional("attn_res_query.weight", if c.sliding[l] { WIDTH } else { 3 * WIDTH })?,
            experts_query: vector("ffn_res_query.weight", WIDTH)?,
            experts_norm: vector("ffn_norm.weight", WIDTH)?,
            router: vector("ffn_gate_inp.weight", c.n_expert * WIDTH)?,
            router_bias: optional("exp_probs_b.bias", c.n_expert)?,
            experts: self.experts(l, place)?,
            looped: if c.looped.contains(&l) { Some(self.looped(l)?) } else { None },
        };
        let prefix = name("");
        self.model.tensors.iter().filter(|t| t.name.starts_with(&prefix)).for_each(|t| self.model.release(t));
        Ok(layer)
    }
}

/// In q8: the values, and a scale (F16) for 32 of them.
pub fn q8(values: &[f32]) -> (Vec<i8>, Vec<u16>) {
    let (groups, rest) = values.as_chunks::<32>();
    assert!(rest.is_empty(), "{} values are not whole blocks", values.len());
    let (mut out, mut scales) = (Vec::with_capacity(values.len()), Vec::with_capacity(groups.len()));
    for group in groups {
        let scale = group.iter().fold(0f32, |most, x| most.max(x.abs())) / 127.0;
        let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.extend(group.iter().map(|x| (x * inverse).round().clamp(-127.0, 127.0) as i8));
        scales.push(f16::from_f32(scale).to_bits());
    }
    (out, scales)
}

fn check(t: &TensorInfo, rows: usize, k: usize) -> Result<()> {
    let (n, len) = (t.n_elements() as usize / t.row_len().max(1), t.row_len());
    ensure!(n == rows && len == k, "{}: {n} rows of {len} values where {rows} of {k} are expected", t.name);
    Ok(())
}
