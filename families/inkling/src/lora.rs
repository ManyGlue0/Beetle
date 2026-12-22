//! LoRA adapters: files with small matrices A and B, which add scale · B (A x) to what attention projections make of
//! x. They are not merged into the weights, because what they change is a few percent of one step of a quantized value
//! and would be rounded away.

use std::path::Path;

use anyhow::{Result, ensure};
use half::f16;
use monopoly_core::lora::{self, Pair};
use monopoly_core::{Header, Lora};
use monopoly_cuda::ops::Q8;
use monopoly_cuda::{DevBuf, Gpu, args};

use crate::args::{Lora as Args, LoraProduct};
use crate::config::Config;
use crate::format::Format;
use crate::state::CHUNK;
use crate::weights::{Memory, Table, q8};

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

/// An adapter's file with changes the engine can make.
pub struct File {
    lora: Lora,
    rank: usize,
    scale: f32,
}

impl File {
    pub fn open(path: &Path, model: &Header) -> Result<Self> {
        let lora = Lora::open(path, model)?;
        let Pair { rank, scale, .. } = lora.pairs[0];
        for pair in &lora.pairs {
            let known = pair.target.strip_prefix("blk.").and_then(|t| t.split_once('.')).map(|(_, name)| name);
            ensure!(
                known.is_some_and(|name| TARGETS.contains(&name)),
                "{} changes {}; only queries, keys, values and output of the attention can be adapted",
                lora.name, pair.target
            );
            ensure!(pair.rank == rank, "the matrices of {} are of several ranks", lora.name);
        }
        ensure!(rank.is_multiple_of(2) && (2..=RANK).contains(&rank), "rank {rank} is not even and at most {RANK}");
        Ok(Self { lora, rank, scale })
    }

    /// VRAM it takes, with the room to work in.
    pub fn bytes(&self) -> usize {
        // A is there a second time in q8
        let matrices = |p: &Pair| p.rank * (2 * p.n + 2 * p.k + p.k + p.k / 16);
        self.lora.pairs.iter().map(matrices).sum::<usize>() + room(self.rank)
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
        let File { lora, rank, scale } = file;
        let halves = |values: &[f32]| values.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let matrices = |target: String| -> Result<Option<Matrices>> {
            let Some(pair) = lora.pairs.iter().find(|p| p.target == target) else { return Ok(None) };
            let ([a, b], rows, k) = (lora.read(pair)?, pair.n, pair.k);
            let b = lora::columns(&b, rank);
            let (values, scales) = q8(&a);
            let [values, scales] = [gpu.upload(&values)?, gpu.upload(&scales)?].map(Memory::Gpu);
            let a_q8 = Table { values, scales: Some(scales), format: Format::Q8, rows: rank, k };
            Ok(Some(Matrices { a: gpu.upload(&halves(&a))?, a_q8, b: gpu.upload(&halves(&b))?, rows }))
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let [q, k, v, out] = TARGETS.map(|target| matrices(format!("blk.{layer}.{target}")));
            layers.push([q?, k?, v?, out?]);
        }
        Ok(Self { name: lora.name, layers, rank, scale, room: gpu.alloc(room(rank))? })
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
        let sizes = Args { width: width as i32, rank: rank as i32, scale: self.scale, ..Args::default() };
        let mut a = Args { room: self.room.ptr, ..sizes };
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

