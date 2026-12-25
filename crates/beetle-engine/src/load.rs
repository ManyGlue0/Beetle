//! Tensors to the GPU.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use anyhow::{Result, ensure};
use beetle_core::{Gguf, Header, Lora, TensorInfo, Value, codecs};
use beetle_cpu::{Dense, Gating};
use beetle_cuda::attention::{Attention, Gate, Heads};
use beetle_cuda::kept::Packed;
use beetle_cuda::lora::{self, Change};
use beetle_cuda::ops::Matrix;
use beetle_cuda::shortconv::ShortConv;
use beetle_cuda::{DevBuf, Gpu};

use crate::network::Shape;
use crate::offload::{self, Block, Homes};

/// What is around the layers of every model.
pub struct Trunk {
    /// In pinned RAM, as a step reads one row, unless they are the output matrix too.
    pub embeddings: Option<Matrix>,
    pub norm: DevBuf,
    pub output: Matrix,
    pub eps: f32,
    pub embed: Embed,
    pub logits: Option<Soften>,
    /// Tokens that must not be written, such as those that stand for parts of images.
    pub never: Option<DevBuf>,
}

/// What happens to the embeddings before the first layer.
#[derive(Clone, Copy)]
pub enum Embed {
    Nothing,
    /// Each is divided by its root mean square, those of images too.
    Norm,
    /// Those of tokens are multiplied by this, those of images not.
    Scale(f32),
}

/// The logits are `cap * tanh(scale / cap * x)`.
#[derive(Clone, Copy)]
pub struct Soften {
    pub scale: f32,
    pub cap: f32,
}

/// `down(act(gate x) * up x)`, or `down(act(up x))` where the function takes no gate.
pub struct FeedForward {
    /// The layer, if the weights stay in RAM.
    pub(crate) home: Option<usize>,
    /// The gate's rows and then those of up in one matrix, or two if they have different formats. Only up without a
    /// gate.
    pub gate_up: Vec<Matrix>,
    pub down: Matrix,
    pub gating: Gating,
}

/// What reads a matrix.
#[derive(Clone, Copy)]
enum Used {
    /// Only products with all of its rows, or the first ones.
    Whole,
    /// Also kernels that take rows out of it: those of an expert, or the embeddings of tokens.
    InParts,
}

const EMBEDDINGS: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";
/// More embeddings, which are no output matrix.
const MORE_EMBEDDINGS: &str = "per_layer_token_embd.weight";
/// The norm before it, with either name.
const OUTPUT_NORMS: [&str; 2] = ["output_norm.weight", "token_embd_norm.weight"];
/// Most tensors that become one matrix.
const TOGETHER: usize = 4;
const MIB: usize = 1 << 20;

/// Bytes that some tensors take in VRAM. CUDA rounds large buffers up.
pub fn room<'a>(tensors: impl Iterator<Item = &'a TensorInfo>) -> usize {
    let room = |n: usize| if n < MIB { n } else { n + 2 * MIB / 5 };
    tensors.map(|t| room(t.n_bytes as usize)).sum()
}

/// Bytes of the model's own tensors that go to VRAM.
pub(crate) fn vram_bytes(model: &Header, shape: &Shape) -> usize {
    let tied = model.tensor(OUTPUT).is_none();
    let in_ram = |name: &str| name == EMBEDDINGS && !tied || name == MORE_EMBEDDINGS;
    room(model.tensors.iter().filter(|t| !in_ram(&t.name) && !shape.is_drafting(&t.name)))
}

/// Bytes that stay in RAM.
pub(crate) fn ram_bytes(model: &Header) -> usize {
    let embeddings = model.tensor(EMBEDDINGS).filter(|_| model.tensor(OUTPUT).is_some());
    embeddings.into_iter().chain(model.tensor(MORE_EMBEDDINGS)).map(|t| t.n_bytes as usize).sum()
}

fn widest(lora: &Lora) -> usize {
    lora.pairs.iter().map(|p| p.rank).max().unwrap_or(0)
}

/// Bytes an adapter takes in VRAM, for up to `tokens` at once.
pub(crate) fn adapter_bytes(lora: &Lora, tokens: usize) -> usize {
    lora.pairs.iter().map(lora::bytes).sum::<usize>() + lora::room(widest(lora), tokens)
}

impl Trunk {
    pub fn embeddings(&self) -> &Matrix {
        self.embeddings.as_ref().unwrap_or(&self.output)
    }
}

/// Reads the tensors of a file.
pub struct Loader<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a Gguf,
    /// Memory for what is read.
    read: RefCell<[Vec<u8>; TOGETHER]>,
    adapter: Option<Adapter>,
    /// The layers that stay in RAM or on the disk.
    pub(crate) homes: Option<Homes>,
}

/// An adapter whose changes go to the matrices it is for.
struct Adapter {
    lora: Lora,
    /// For each pair, whether its matrix has it.
    used: Vec<Cell<bool>>,
    room: Arc<DevBuf>,
}

impl<'a> Loader<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a Gguf) -> Self {
        Self { gpu, model, read: RefCell::default(), adapter: None, homes: None }
    }

    /// Matrices loaded from now on get the changes of an adapter, for up to `tokens` at once.
    pub fn adapt(&mut self, lora: Lora, tokens: usize) -> Result<()> {
        let room = Arc::new(self.gpu.alloc(lora::room(widest(&lora), tokens))?);
        self.adapter = Some(Adapter { used: vec![Cell::new(false); lora.pairs.len()], lora, room });
        Ok(())
    }

    /// Whether the matrices that were loaded have taken all of the adapter, but for what only a drafter reads.
    pub(crate) fn check_adapter(&self, shape: &Shape) -> Result<()> {
        let Some(Adapter { lora, used, .. }) = &self.adapter else { return Ok(()) };
        let mut left = lora.pairs.iter().zip(used).filter(|(_, used)| !used.get());
        let left = left.find(|(pair, _)| !shape.is_drafting(&pair.target));
        ensure!(left.is_none(), "the adapter {} changes {}, which is not supported", lora.name, left.unwrap().0.target);
        Ok(())
    }

    /// Give a matrix what the adapter changes of the tensor whose rows start at row `first`.
    fn change(&self, matrix: &mut Matrix, name: &str, first: usize) -> Result<()> {
        let Some(Adapter { lora, used, room }) = &self.adapter else { return Ok(()) };
        for (pair, used) in lora.pairs.iter().zip(used).filter(|(pair, _)| pair.target == name) {
            matrix.changes.push(Change::new(self.gpu, pair, lora.read(pair)?, first, room)?);
            used.set(true);
        }
        Ok(())
    }

    /// The same for products on the CPU.
    fn change_on_cpu(&self, name: &str) -> Result<Vec<beetle_cpu::Change>> {
        let pairs = self.adapter.iter().flat_map(|a| &a.lora.pairs).filter(|pair| pair.target == name);
        let read = |pair| {
            let Adapter { lora, .. } = self.adapter.as_ref().expect("it has the pair");
            lora.read(pair).map(|[a, b]| beetle_cpu::Change { rank: pair.rank, scale: pair.scale, a, b })
        };
        pairs.map(read).collect()
    }

    /// Memory for the weights of layer `l`, if they stay in RAM.
    pub(crate) fn home(&self, l: usize) -> Result<Option<Packed>> {
        self.homes.as_ref().map_or(Ok(None), |homes| homes.of(self.gpu, self.model, l))
    }

    /// One matrix from pieces of `k` values to a row, in RAM if there is a home for it.
    fn put(&self, home: Option<&mut Packed>, fmt: u32, k: usize, pieces: &[&[u8]], used: Used) -> Result<Matrix> {
        match (home, used) {
            (Some(home), _) => home.stack(fmt, k, pieces),
            (None, Used::Whole) => Matrix::for_products(self.gpu, fmt, k, pieces),
            (None, Used::InParts) => Matrix::stack(self.gpu, fmt, k, pieces),
        }
    }

    /// The embeddings, the output and the norm before it.
    pub fn trunk(&self, vocab: usize, width: usize, eps: f32) -> Result<Trunk> {
        let tied = self.model.tensor(OUTPUT).is_none();
        let embeddings = if tied { None } else { Some(self.pinned(EMBEDDINGS)?) };
        if let Some(m) = &embeddings {
            check(m, vocab, width, EMBEDDINGS)?;
        }
        let output = if tied {
            self.quantized_parts(None, EMBEDDINGS, vocab, width)?
        } else {
            self.quantized(OUTPUT, vocab, width)?
        };
        let norm = OUTPUT_NORMS.iter().find(|name| self.model.tensor(name).is_some()).unwrap_or(&OUTPUT_NORMS[0]);
        let norm = self.vector(norm, width)?;
        let never = self.model.arr("tokenizer.ggml.suppress_tokens").unwrap_or(&[]).iter().filter_map(Value::as_u64);
        let never: Vec<i32> = never.filter(|&id| id < vocab as u64).map(|id| id as i32).collect();
        let never = (!never.is_empty()).then(|| self.gpu.upload(&never)).transpose()?;
        Ok(Trunk { embeddings, norm, output, eps, embed: Embed::Nothing, logits: None, never })
    }

    /// `n` rows of `k` values.
    pub fn matrix(&self, name: &str, n: usize, k: usize) -> Result<Matrix> {
        self.matrix_at(None, name, n, k)
    }

    pub(crate) fn matrix_at(&self, home: Option<&mut Packed>, name: &str, n: usize, k: usize) -> Result<Matrix> {
        self.matrix_in(home, name, n, k, false, Used::Whole)
    }

    /// `quantized`: not in a float format, whatever the file has.
    fn matrix_in(
        &self,
        home: Option<&mut Packed>,
        name: &str,
        n: usize,
        k: usize,
        quantized: bool,
        used: Used,
    ) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let data = &mut self.read.borrow_mut()[0];
        let rows = self.model.read(t, data)?;
        let (fmt, rows) = if quantized { quantized_rows(t, rows)? } else { (t.ty.id(), rows.into()) };
        let mut matrix = self.put(home, fmt, t.row_len(), &[&rows], used)?;
        check(&matrix, n, k, name)?;
        self.change(&mut matrix, name, 0)?;
        Ok(matrix)
    }

    /// A matrix whose kernels only exist for quantized formats here; in Q8_0 if the file has it in a float format.
    pub fn quantized(&self, name: &str, n: usize, k: usize) -> Result<Matrix> {
        self.matrix_in(None, name, n, k, true, Used::Whole)
    }

    /// The same for one of which some rows are read alone.
    pub(crate) fn quantized_parts(&self, home: Option<&mut Packed>, name: &str, n: usize, k: usize) -> Result<Matrix> {
        self.matrix_in(home, name, n, k, true, Used::InParts)
    }

    pub fn pinned(&self, name: &str) -> Result<Matrix> {
        let t = self.model.require(name)?;
        let matrix = Matrix::pin(self.gpu, t.ty.id(), t.row_len(), self.model.data(t))?;
        self.model.release(t);
        Ok(matrix)
    }

    /// Up to four tensors with `k` values to a row as one matrix, or None if their formats differ.
    pub fn stacked<const N: usize>(&self, names: [&str; N], rows: [usize; N], k: usize) -> Result<Option<Matrix>> {
        self.stacked_at(None, names, rows, k)
    }

    fn stacked_at<const N: usize>(
        &self,
        home: Option<&mut Packed>,
        names: [&str; N],
        rows: [usize; N],
        k: usize,
    ) -> Result<Option<Matrix>> {
        const { assert!(1 <= N && N <= TOGETHER) };
        let tensors = names.iter().map(|name| self.model.require(name)).collect::<Result<Vec<_>>>()?;
        let ty = tensors[0].ty;
        if tensors.iter().any(|t| t.ty != ty) {
            return Ok(None);
        }
        for ((t, n), name) in tensors.iter().zip(rows).zip(names) {
            ensure!(t.n_rows() == n && t.row_len() == k, "{name} has {:?} values, not {k} by {n}", t.dims);
        }
        let mut read = self.read.borrow_mut();
        let pieces = tensors.iter().zip(read.iter_mut()).map(|(t, data)| self.model.read(t, data));
        let mut matrix = self.put(home, ty.id(), k, &pieces.collect::<Result<Vec<_>>>()?, Used::Whole)?;
        for (i, name) in names.iter().enumerate() {
            self.change(&mut matrix, name, rows[..i].iter().sum())?;
        }
        Ok(Some(matrix))
    }

    /// Two tensors of experts as one matrix that has for each of the `count` experts its rows of the one and then those
    /// of the other; None if their formats differ.
    pub fn interleaved(&self, names: [&str; 2], count: usize) -> Result<Option<Matrix>> {
        self.interleaved_at(None, names, count)
    }

    pub(crate) fn interleaved_at(
        &self,
        home: Option<&mut Packed>,
        names: [&str; 2],
        count: usize,
    ) -> Result<Option<Matrix>> {
        let tensors = [self.model.require(names[0])?, self.model.require(names[1])?];
        let [a, b] = tensors;
        if a.ty != b.ty {
            return Ok(None);
        }
        for (t, name) in tensors.into_iter().zip(names) {
            let fits = t.row_len() == a.row_len() && t.n_rows() % count == 0;
            ensure!(fits, "{name} has {:?} values for {count} experts", t.dims);
        }
        let [first, second, ..] = &mut *self.read.borrow_mut();
        let (fmt, first) = quantized_rows(a, self.model.read(a, first)?)?;
        let (_, second) = quantized_rows(b, self.model.read(b, second)?)?;
        let experts = first.chunks_exact(first.len() / count).zip(second.chunks_exact(second.len() / count));
        let pieces: Vec<&[u8]> = experts.flat_map(|(a, b)| [a, b]).collect();
        Ok(Some(self.put(home, fmt, a.row_len(), &pieces, Used::InParts)?))
    }

    /// `n` values as f32: norm weights, biases and conv kernels.
    pub fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        let t = self.model.require(name)?;
        ensure!(codecs::is_float(t.ty.id()), "{name}: {} where a float format is expected", t.ty);
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        self.gpu.upload(&codecs::dequant_row(t.ty.id(), self.model.data(t), n))
    }

    /// `n` rows of `k` values as f32, value i of each times `factors[i]`: for an input that is not multiplied by them.
    pub fn matrix_times(&self, name: &str, n: usize, k: usize, factors: &[f32]) -> Result<Matrix> {
        let t = self.model.require(name)?;
        ensure!(t.n_rows() == n && t.row_len() == k && factors.len() == k, "{name} has {:?} values", t.dims);
        let mut values = Vec::with_capacity(n * k * 4);
        for row in self.model.data(t).chunks_exact(t.n_bytes as usize / n) {
            let row = codecs::dequant_row(t.ty.id(), row, k);
            values.extend(row.iter().zip(factors).flat_map(|(v, factor)| (v * factor).to_le_bytes()));
        }
        let mut matrix = Matrix::upload(self.gpu, codecs::F32, k, &values)?;
        let Some(Adapter { lora, used, room }) = &self.adapter else { return Ok(matrix) };
        for (pair, used) in lora.pairs.iter().zip(used).filter(|(pair, _)| pair.target == name) {
            let [mut a, b] = lora.read(pair)?;
            a.chunks_exact_mut(k).for_each(|row| row.iter_mut().zip(factors).for_each(|(v, factor)| *v *= factor));
            matrix.changes.push(Change::new(self.gpu, pair, [a, b], 0, room)?);
            used.set(true);
        }
        Ok(matrix)
    }

    /// The attention of layer `l`, whose tensors have their usual names; norms and a gate only if they are there.
    pub fn attention(&self, l: usize, width: usize, h: Heads) -> Result<Attention> {
        let attention = self.attention_with(l, width, h)?;
        ensure!(attention.k.is_some() && attention.v.is_some(), "layer {l} has no keys or no values");
        Ok(attention)
    }

    /// The same where keys and values can be missing too.
    pub fn attention_with(&self, l: usize, width: usize, h: Heads) -> Result<Attention> {
        let name = |s: &str| format!("blk.{l}.attn_{s}.weight");
        let (queries, kv) = (h.values(), h.kv * h.size);
        let has = |s: &str| self.model.tensor(&name(s)).is_some();
        let norm = |s: &str| has(s).then(|| self.vector(&name(s), h.size)).transpose();
        let q = || self.matrix(&name("q"), queries, width);
        let (q, gate) = match self.model.tensor(&name("gate")).map(|t| t.n_rows()) {
            None => (q()?, Gate::None),
            Some(n) if n == h.queries => (q()?, Gate::Heads(self.matrix(&name("gate"), n, width)?)),
            Some(_) => match self.stacked([&name("q"), &name("gate")], [queries; 2], width)? {
                Some(both) => (both, Gate::Behind),
                None => {
                    let gate = self.matrix(&name("gate"), queries, width)?;
                    (q()?, Gate::Own(gate))
                }
            },
        };
        Ok(Attention {
            q,
            gate,
            k: has("k").then(|| self.matrix(&name("k"), kv, width)).transpose()?,
            v: has("v").then(|| self.matrix(&name("v"), kv, width)).transpose()?,
            unit_values: false,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            out: self.matrix(&name("output"), width, queries)?,
        })
    }

    /// The short convolution of layer `l`, whose tensors have their usual names, over `kernel` tokens.
    pub fn short_conv(&self, l: usize, width: usize, kernel: usize) -> Result<ShortConv> {
        let name = |s: &str| format!("blk.{l}.shortconv.{s}.weight");
        Ok(ShortConv {
            input: self.matrix(&name("in_proj"), 3 * width, width)?,
            conv: self.vector(&name("conv"), width * kernel)?,
            kernel,
            out: self.quantized(&name("out_proj"), width, width)?,
        })
    }

    /// The feed-forward block of layer `l`, whose tensors have their usual names.
    pub fn feed_forward(&self, l: usize, width: usize, inner: usize, gating: Gating) -> Result<FeedForward> {
        self.feed_forward_named(l, "", width, inner, gating)
    }

    /// The expert of layer `l` that all tokens go to.
    pub fn shared_expert(&self, l: usize, width: usize, inner: usize, gating: Gating) -> Result<FeedForward> {
        self.feed_forward_named(l, "_shexp", width, inner, gating)
    }

    fn feed_forward_named(
        &self,
        l: usize,
        end: &str,
        width: usize,
        inner: usize,
        gating: Gating,
    ) -> Result<FeedForward> {
        let [gate, up, down] = ["gate", "up", "down"].map(|s| format!("blk.{l}.ffn_{s}{end}.weight"));
        // of a layer that has experts too only those can stay in RAM
        let mut home = if offload::has_experts(self.model, l) { None } else { self.home(l)? };
        let gate_up = if gating.is_gated() {
            match self.stacked_at(home.as_mut(), [&gate, &up], [inner; 2], width)? {
                Some(both) => vec![both],
                None => {
                    let mut one = |name| self.matrix_at(home.as_mut(), name, inner, width);
                    vec![one(&gate)?, one(&up)?]
                }
            }
        } else {
            vec![self.matrix_at(home.as_mut(), &up, inner, width)?]
        };
        let down_matrix = self.matrix_at(home.as_mut(), &down, width, inner)?;
        let ff = FeedForward { home: home.is_some().then_some(l), gate_up, down: down_matrix, gating };
        if let (Some(homes), Some(home)) = (&self.homes, home) {
            let (g, u) = match &ff.gate_up[..] {
                [up] if !gating.is_gated() => (None, (up, 0)),
                [both] => (Some((both, 0)), (both, inner)),
                [gate, up] => (Some((gate, 0)), (up, 0)),
                _ => unreachable!("gate and up are one or two matrices"),
            };
            let of_gate = if g.is_some() { self.change_on_cpu(&gate)? } else { Vec::new() };
            let dense = Dense {
                gate: g.map(|(w, first)| offload::rows(&home, w, first, inner)),
                up: offload::rows(&home, u.0, u.1, inner),
                down: offload::rows(&home, &ff.down, 0, width),
                gating,
                changes: [of_gate, self.change_on_cpu(&up)?, self.change_on_cpu(&down)?],
            };
            homes.left.borrow_mut().insert(l, (home, Block::Dense(dense)));
        }
        Ok(ff)
    }
}

/// The rows of a tensor in a quantized format, and which one.
fn quantized_rows<'a>(t: &TensorInfo, rows: &'a [u8]) -> Result<(u32, Cow<'a, [u8]>)> {
    let (fmt, rows) = codecs::quantized(t.ty.id(), t.row_len(), rows);
    ensure!(!codecs::is_float(fmt), "{} is not quantized ({}), and its rows have {} values", t.name, t.ty, t.row_len());
    Ok((fmt, rows))
}

/// Whether a matrix has the size it should have.
pub fn check(m: &Matrix, n: usize, k: usize, name: &str) -> Result<()> {
    ensure!(m.n == n && m.k == k, "{name}: {} rows of {} values where {n} of {k} are expected", m.n, m.k);
    Ok(())
}
