//! LoRA adapters: files with small matrices A and B, which add scale · B (A x) to what attention projections make of
//! x. They are not merged into the weights, because what they change is a few percent of one step of a quantized value
//! and would be rounded away.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use monopoly_core::{Gguf, Header};
use monopoly_cuda::ops::Q8;
use monopoly_cuda::{DevBuf, Gpu, args};

use crate::args::{Lora, LoraProduct};
use crate::config::Config;
use crate::format::Format;
use crate::state::CHUNK;
use crate::weights::{Loader, Memory, Table, q8};

/// The projections an adapter may change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Queries,
    Keys,
    Values,
    Output,
}

pub const TARGETS: [&str; 4] = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"];
pub const RANK: usize = 64;
/// Up to this many tokens, how long a launch takes matters more than how much it reads.
const FEW: usize = 8;

/// An adapter's file, which fits the model.
pub struct File {
    file: Gguf,
    name: String,
    rank: usize,
    scale: f32,
}

impl File {
    pub fn open(path: &Path, model: &Header) -> Result<Self> {
        Self::check(path, model).with_context(|| format!("the adapter {}", path.display()))
    }

    fn check(path: &Path, model: &Header) -> Result<Self> {
        let file = Gguf::open(path)?;
        let kind = [file.str("general.type"), file.str("adapter.type")].map(|s| s.unwrap_or_default());
        ensure!(kind == ["adapter", "lora"], "this is not a LoRA adapter");
        let (made_for, arch) = (file.arch()?, model.arch()?);
        ensure!(made_for == arch, "it was made for a model of the architecture {made_for}, and this one is {arch}");
        let mut rank = None;
        for a in &file.tensors {
            let Some(target) = a.name.strip_suffix(".lora_a") else {
                ensure!(a.name.ends_with(".lora_b"), "{} is not part of an adapter", a.name);
                continue;
            };
            let known = target.strip_prefix("blk.").and_then(|t| t.split_once('.')).map(|(_, name)| name);
            ensure!(
                known.is_some_and(|name| TARGETS.contains(&name)),
                "it changes {target}; only queries, keys, values and output of the attention can be adapted"
            );
            let (w, b) = (model.require(target)?, file.require(&format!("{target}.lora_b"))?);
            let size = |t: &monopoly_core::TensorInfo| (t.n_elements() as usize / t.row_len().max(1), t.row_len());
            let ((r, k), (n, r_b)) = (size(a), size(b));
            ensure!((n, k) == size(w) && r == r_b, "{target}: its matrices do not fit the model's");
            ensure!(*rank.get_or_insert(r) == r, "its matrices are of several ranks");
        }
        let Some(rank) = rank else { bail!("there is nothing in it") };
        ensure!(rank.is_multiple_of(2) && (2..=RANK).contains(&rank), "rank {rank} is not even and at most {RANK}");
        // as in llama.cpp
        let alpha = file.f64("adapter.lora.alpha").unwrap_or(0.0) as f32;
        let scale = if alpha > 0.0 { alpha / rank as f32 } else { 1.0 };
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        Ok(Self { file, name, rank, scale })
    }

    /// VRAM it takes, with the room to work in.
    pub fn bytes(&self) -> usize {
        let matrix = |t: &monopoly_core::TensorInfo| {
            let n = t.n_elements() as usize;
            // A is there a second time in q8
            2 * n + if t.name.ends_with(".lora_a") { n + n / 16 } else { 0 }
        };
        self.file.tensors.iter().map(matrix).sum::<usize>() + room(self.rank)
    }
}

/// Bytes of A x for the most products and tokens at once.
fn room(rank: usize) -> usize {
    CHUNK * TARGETS.len() * rank * 4
}

struct Matrices {
    /// F16, a row for each of the ranks.
    a: DevBuf,
    a_q8: Table,
    /// F16, transposed: a row for each of the ranks.
    b: DevBuf,
    rows: usize,
}

/// An adapter on the GPU.
pub struct Adapter {
    pub name: String,
    layers: Vec<[Option<Matrices>; TARGETS.len()]>,
    rank: usize,
    scale: f32,
    /// A x: for each token, for each product, a value for each of the ranks.
    room: DevBuf,
}

impl Adapter {
    pub fn load(gpu: &Gpu, cfg: &Config, file: File) -> Result<Self> {
        let File { file, name, rank, scale } = file;
        let loader = Loader::new(gpu, &file, cfg);
        let halves = |values: &[f32]| values.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let matrices = |target: String| -> Result<Option<Matrices>> {
            let parts = ["a", "b"].map(|part| format!("{target}.lora_{part}"));
            let [Some(a), Some(b)] = parts.each_ref().map(|name| file.tensor(name)) else { return Ok(None) };
            let k = a.row_len();
            let a = loader.floats(&a.name, k * rank)?;
            let rows = b.n_elements() as usize / rank;
            let b = loader.floats(&b.name, rows * rank)?;
            let transposed: Vec<f32> = (0..rank).flat_map(|r| b.iter().skip(r).step_by(rank).copied()).collect();
            let (values, scales) = q8(&a);
            let [values, scales] = [gpu.upload(&values)?, gpu.upload(&scales)?].map(Memory::Gpu);
            let a_q8 = Table { values, scales: Some(scales), format: Format::Q8, rows: rank, k };
            Ok(Some(Matrices { a: gpu.upload(&halves(&a))?, a_q8, b: gpu.upload(&halves(&transposed))?, rows }))
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let [q, k, v, out] = TARGETS.map(|target| matrices(format!("blk.{layer}.{target}")));
            layers.push([q?, k?, v?, out?]);
        }
        Ok(Self { name, layers, rank, scale, room: gpu.alloc(room(rank))? })
    }

    /// Add to the products of `n` tokens that are already there: which one, its input, where it is, and the values
    /// between its rows. All inputs have `width` values.
    pub fn add(
        &self,
        gpu: &Gpu,
        layer: usize,
        n: usize,
        products: &[(Target, Q8, u64, usize)],
        width: usize,
    ) -> Result<()> {
        ensure!(n <= CHUNK, "{n} tokens at once");
        let rank = self.rank;
        let sizes = Lora { width: width as i32, rank: rank as i32, scale: self.scale, ..Lora::default() };
        let mut a = Lora { room: self.room.ptr, ..sizes };
        let mut to_room = Vec::with_capacity(products.len());
        let mut rows = 0;
        for &(target, x, out, stride) in products {
            let Some(m) = &self.layers[layer][target as usize] else { continue };
            let at = to_room.len();
            to_room.push((&m.a_q8, x, self.room.at(at * rank * 4), TARGETS.len() * rank));
            let Q8 { values, scales } = x;
            let (n, stride) = (m.rows as i32, stride as i32);
            a.products[at] = LoraProduct { a: m.a.ptr, b: m.b.ptr, values, scales, out, rows: n, stride };
            rows = rows.max(m.rows);
        }
        let count = to_room.len();
        if count == 0 {
            return Ok(());
        }
        a.n = count as i32;
        let blocks = rows.div_ceil(256);
        if n <= FEW {
            gpu.launch("ink_lora_a", (count, rank, n), 128, args![a])?;
            return gpu.launch("ink_lora_b1", (blocks, count, n), 256, args![a]);
        }
        crate::chunk::products(gpu, n, &to_room, width)?;
        let kernel = if rank <= 32 { "ink_lora_b32" } else { "ink_lora_b64" };
        gpu.launch(kernel, (blocks, count, n.div_ceil(16)), 256, args![a, n as i32])
    }
}

