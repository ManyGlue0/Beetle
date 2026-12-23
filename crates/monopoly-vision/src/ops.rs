//! The steps that the encoders of images and of sound and the scorer share.

use anyhow::{Result, ensure};
use monopoly_cuda::{Gpu, args};

use crate::weights::{Linear, Norm};

/// What `vit_mm` does with the products.
#[derive(Clone, Copy)]
pub(crate) enum Then {
    /// To f16, as they are or after an activation.
    Halves = 0,
    Gelu = 1,
    GeluTanh = 2,
    /// To f32, added to what is there or not.
    Add = 3,
    Floats = 4,
    /// To f16 again.
    Silu = 5,
    Relu = 6,
}

/// `t` rows from `x` on times a matrix of the part at `base`, to rows of `to` values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn product(
    gpu: &Gpu,
    base: u64,
    m: &Linear,
    scale: Option<u64>,
    x: u64,
    y: u64,
    to: usize,
    t: usize,
    then: Then,
) -> Result<()> {
    let [bias, scale] = [m.bias, scale].map(|p| p.map_or(0, |p| base + p));
    ensure!(m.n % 2 == 0, "a matrix of {} rows", m.n);
    let limit = |x: u64, floats: bool, row: usize, width: usize, pairs: u64, per: usize| {
        gpu.launch("vit_limit", (width.div_ceil(256), t), 256, args![
            x, i32::from(floats), row as i32, width as i32, pairs, per as i32,
        ])
    };
    if let Some(limits) = m.limits {
        ensure!(matches!(then, Then::Halves | Then::Floats), "limits before an activation or a sum");
        limit(x, false, m.k, m.k, base + limits.at, m.k)?;
    }
    gpu.launch("vit_mm", (m.n.div_ceil(128), t.div_ceil(128)), 256, args![
        x, m.k as i32, base + m.w, bias, scale, y, to as i32, t as i32, m.n as i32, m.k as i32, then as i32,
    ])?;
    if let Some(limits) = m.limits {
        limit(y, matches!(then, Then::Floats), to, m.n, base + limits.at + 8, limits.per)?;
    }
    Ok(())
}

/// `n` rows of `d` values from `x` on after a norm, as f16 (`halves`) or as f32 (`floats`), where it can be added.
#[derive(Clone, Copy)]
pub(crate) struct Normed {
    pub halves: u64,
    pub floats: u64,
    pub add: bool,
}

impl Normed {
    pub fn halves(to: u64) -> Self {
        Self { halves: to, floats: 0, add: false }
    }

    pub fn floats(to: u64) -> Self {
        Self { halves: 0, floats: to, add: false }
    }

    pub fn added(to: u64) -> Self {
        Self { halves: 0, floats: to, add: true }
    }
}

/// `rms`: the mean stays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm(
    gpu: &Gpu,
    base: u64,
    norm: &Norm,
    x: u64,
    to: Normed,
    (n, d): (usize, usize),
    epsilon: f32,
    rms: bool,
) -> Result<()> {
    gpu.launch("vit_norm", n, 256, args![
        x, base + norm.w, norm.bias.map_or(0, |b| base + b), to.halves, to.floats, d as i32, epsilon, i32::from(rms),
        i32::from(to.add),
    ])
}
