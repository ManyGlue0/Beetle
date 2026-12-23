//! What LoRA adapters add to products (`lora.cu`): every product of a `Step` with a matrix that has changes gets them.

use std::sync::Arc;

use anyhow::{Result, ensure};
use half::f16;
use monopoly_core::codecs;
use monopoly_core::lora::{self, Pair};

use crate::gated::Step;
use crate::ops::{self, Matrix, Rows, Weights};
use crate::{DevBuf, Gpu, Param, args};

/// Products that share a launch.
const TOGETHER: usize = 4;
/// Columns of B that a launch takes.
const COLUMNS: usize = 64;

/// scale * B (A x), for some rows of a matrix.
pub struct Change {
    first: usize,
    n: usize,
    rank: usize,
    scale: f32,
    a: Matrix,
    /// F16, B's columns as rows.
    b: DevBuf,
    /// For A x, shared by all changes: passes run one after the other.
    room: Arc<DevBuf>,
}

/// Bytes that hold A x of so many tokens for all products of a launch.
pub fn room(rank: usize, tokens: usize) -> usize {
    TOGETHER * rank * tokens * 4
}

/// Bytes a change takes on the GPU.
pub fn bytes(p: &Pair) -> usize {
    p.rank * (p.k + p.k / 16 + 2 * p.n)
}

impl Change {
    /// For the rows from `first` on. `ab` are the rows of A, and those of B.
    pub fn new(gpu: &Gpu, pair: &Pair, [mut a, b]: [Vec<f32>; 2], first: usize, room: &Arc<DevBuf>) -> Result<Self> {
        let Pair { k, n, rank, scale, .. } = *pair;
        ensure!(k % 64 == 0, "{}: rows of {k} values", pair.target);
        // the scales of small values would be rounded
        let largest = a.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
        a.iter_mut().for_each(|v| *v /= largest);
        let halves = |values: Vec<f32>| values.into_iter().map(|x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        Ok(Self {
            first,
            n,
            rank,
            scale: scale * largest,
            a: Matrix::upload(gpu, codecs::Q8_0, k, &codecs::quant_q8_0(&a))?,
            b: gpu.upload(&halves(lora::columns(&b, rank)))?,
            room: room.clone(),
        })
    }
}

/// `LoraPart` of the kernels.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Part {
    b: u64,
    u: u64,
    y: u64,
    n: i32,
    ldy: i32,
    stride: i32,
    count: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Parts([Part; TOGETHER]);

// SAFETY: it is laid out like the struct of the kernels
unsafe impl Param for Parts {}

impl Step<'_> {
    /// Add the changes of matrices to their products, which read the same activations.
    pub(crate) fn change(&self, products: &[(&Matrix, Rows)]) -> Result<()> {
        let mut changes = Vec::new();
        for &(w, y) in products {
            changes.extend(w.changes.iter().map(|c| (c, y.ptr + (c.first * 4) as u64, y.stride)));
        }
        changes.chunks(TOGETHER).try_for_each(|changes| self.change_some(changes))
    }

    fn change_some(&self, changes: &[(&Change, u64, usize)]) -> Result<()> {
        let (gpu, t) = (self.gpu, self.t);
        let rank = changes.iter().map(|(c, ..)| c.rank).max().unwrap_or(0);
        let room = &changes[0].0.room;
        ensure!(self::room(rank, t) <= room.bytes, "{t} tokens at once are too many for the adapter");
        let mut at = room.ptr;
        let mut inner: Vec<(Weights, u64)> = Vec::with_capacity(changes.len());
        for (c, ..) in changes {
            inner.push((*c.a, at));
            at += (c.rank * t * 4) as u64;
        }
        if self.single {
            ops::matvecs(gpu, &inner, 0, self.q8)?;
        } else {
            for (a, u) in &inner {
                ops::matmul(gpu, a, self.q8, Rows { ptr: *u, stride: a.n }, t, Some(self.parts))?;
            }
        }
        let rows = changes.iter().map(|(c, ..)| c.n).max().unwrap_or(0);
        for first in (0..rank).step_by(COLUMNS) {
            let mut parts = Parts::default();
            let left = changes.iter().zip(&inner).filter(|((c, ..), _)| c.rank > first);
            let (mut count, mut widest) = (0, 0);
            for (&(c, y, ldy), &(_, u)) in left {
                let columns = (c.rank - first).min(COLUMNS);
                parts.0[count] = Part {
                    b: c.b.at(first * c.n * 2),
                    u: u + (first * 4) as u64,
                    y,
                    n: c.n as i32,
                    ldy: ldy as i32,
                    stride: c.rank as i32,
                    count: columns as i32,
                    scale: c.scale,
                };
                (count, widest) = (count + 1, widest.max(columns));
            }
            let name = match widest {
                ..=16 => "mp_lora_16",
                17..=32 => "mp_lora_32",
                _ => "mp_lora_64",
            };
            gpu.launch(name, (rows.div_ceil(256), count, t.div_ceil(16)), 256, args![parts, t as i32])?;
        }
        Ok(())
    }
}
