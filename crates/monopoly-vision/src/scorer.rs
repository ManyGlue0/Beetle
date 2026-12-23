//! What some models that answer questions have in place of an output matrix: a small transformer over the text they
//! read, and a score for some of its places. The arithmetic is the encoders'.

use anyhow::{Result, ensure};
use half::f16;
use half::slice::HalfFloatSliceExt as _;
use monopoly_core::{Gguf, codecs};
use monopoly_cuda::{Gpu, args};

use crate::ops::{Normed, Then, norm, product};
use crate::weights::{Home, Linear, Norm, Packed, Part};
use crate::{F16, F32, ROWS};

/// The sizes of a scorer.
#[derive(Clone, Copy, Debug)]
pub struct ScorerShape {
    /// The number of its first block in the names of tensors, and of the one after its last.
    pub blocks: (usize, usize),
    /// Values of a row.
    pub width: usize,
    pub heads: usize,
    pub hidden: usize,
    /// What a text can be read for. Each has a row of its own that is added to all others.
    pub kinds: usize,
    pub epsilon: f32,
}

impl ScorerShape {
    /// Whether the kernels can run it.
    pub fn check(&self) -> Result<()> {
        let &Self { blocks, width, heads, hidden, kinds, .. } = self;
        ensure!(heads > 0 && width > 0 && width.is_multiple_of(32 * heads), "{heads} heads for {width} values");
        ensure!([64, 96, 128].contains(&(width / heads)), "heads of {} values", width / heads);
        ensure!(blocks.0 < blocks.1 && hidden > 0 && hidden.is_multiple_of(32) && kinds > 0, "{self:?}");
        Ok(())
    }
}

pub struct Scorer {
    shape: ScorerShape,
    part: Part<Tensors>,
    /// The weight of each value for the score, and what is added to it.
    last: (Vec<f32>, f32),
}

struct Tensors {
    kinds: u64,
    blocks: Vec<Block>,
    norm: Norm,
    /// Of the rows that get a score.
    inner: Linear,
}

struct Block {
    norm_attention: Norm,
    qkv: Linear,
    out: Linear,
    norm_mlp: Norm,
    up: Linear,
    down: Linear,
}

impl Scorer {
    pub fn load(gpu: &Gpu, model: &Gguf, shape: ScorerShape) -> Result<Self> {
        shape.check()?;
        let ScorerShape { blocks, width: d, hidden, kinds, .. } = shape;
        let tensors = Packed::new(model, |p| {
            let mut block = |l: usize| -> Result<Block> {
                let name = |s: &str| format!("blk.{l}.{s}");
                Ok(Block {
                    norm_attention: p.norm(&name("attn_norm"), d)?,
                    qkv: p.linear(&name("attn_qkv"), d, 3 * d)?,
                    out: p.linear(&name("attn_output"), d, d)?,
                    norm_mlp: p.norm(&name("ffn_norm"), d)?,
                    up: p.linear(&name("ffn_up"), d, hidden)?,
                    down: p.linear(&name("ffn_down"), hidden, d)?,
                })
            };
            Ok(Tensors {
                blocks: (blocks.0..blocks.1).map(&mut block).collect::<Result<_>>()?,
                kinds: p.vector("token_types.weight", kinds * d)?,
                norm: p.norm("cls.norm", d)?,
                inner: p.linear("cls", d, d)?,
            })
        })?;
        let values = |name: &str, n: usize| -> Result<Vec<f32>> {
            let t = model.require(name)?;
            ensure!(codecs::supported(t.ty.id()) && t.n_elements() as usize == n, "{name}: {} {:?}", t.ty, t.dims);
            Ok(codecs::dequant_row(t.ty.id(), model.data(t), n))
        };
        let last = (values("cls.output.weight", d)?, values("cls.output.bias", 1)?[0]);
        Ok(Self { shape, part: Part::new(gpu, Home::Vram, tensors)?, last })
    }

    /// The scores of some of the `n` rows of f32 at `x` when they are read for `kind`.
    pub fn scores(&self, gpu: &Gpu, x: u64, n: usize, kind: usize, places: &[usize]) -> Result<Vec<f32>> {
        let ScorerShape { width: d, heads, hidden, kinds, epsilon, .. } = self.shape;
        ensure!(kind < kinds && places.iter().all(|&at| at < n), "a place outside of the text, or kind {kind}");
        let sums = gpu.alloc(n * d * F32)?;
        // the weights are in VRAM and need no room
        let (base, t) = (self.part.bring(gpu, &sums)?, &self.part.tensors);
        let normed = gpu.alloc(n.max(places.len()) * d * F16)?;
        let qkv = gpu.alloc(3 * n * d * F16)?;
        let inner = gpu.alloc(n.min(ROWS) * hidden * F16)?;
        let normalize = |w: &Norm, x: u64, to: u64, n: usize| {
            norm(gpu, base, w, x, Normed::halves(to), (n, d), epsilon, false)
        };
        gpu.launch("vit_add_row", (d.div_ceil(256), n), 256, args![
            x, base + t.kinds + (kind * d * F32) as u64, sums.ptr, d as i32,
        ])?;
        for block in &t.blocks {
            normalize(&block.norm_attention, sums.ptr, normed.ptr, n)?;
            product(gpu, base, &block.qkv, None, normed.ptr, qkv.ptr, 3 * d, n, Then::Halves)?;
            gpu.launch(&format!("vit_attn_{}", d / heads), (n.div_ceil(64), heads), 128, args![
                qkv.ptr, normed.ptr, n as i32, d as i32,
            ])?;
            product(gpu, base, &block.out, None, normed.ptr, sums.ptr, d, n, Then::Add)?;
            normalize(&block.norm_mlp, sums.ptr, normed.ptr, n)?;
            for first in (0..n).step_by(ROWS) {
                let (n, x, sums) = (ROWS.min(n - first), normed.at(first * d * F16), sums.at(first * d * F32));
                product(gpu, base, &block.up, None, x, inner.ptr, hidden, n, Then::Relu)?;
                product(gpu, base, &block.down, None, inner.ptr, sums, d, n, Then::Add)?;
            }
        }
        for (i, &at) in places.iter().enumerate() {
            normalize(&t.norm, sums.at(at * d * F32), normed.at(i * d * F16), 1)?;
        }
        product(gpu, base, &t.inner, None, normed.ptr, qkv.ptr, d, places.len(), Then::Gelu)?;
        let halves: Vec<u16> = gpu.read(qkv.ptr, places.len() * d)?;
        let mut row = vec![0f32; d];
        let (weights, bias) = &self.last;
        let score = |halves: &[u16]| {
            half::slice::HalfBitsSliceExt::reinterpret_cast::<f16>(halves).convert_to_f32_slice(&mut row);
            row.iter().zip(weights).map(|(v, w)| v * w).sum::<f32>() + bias
        };
        Ok(halves.chunks_exact(d).map(score).collect())
    }
}
