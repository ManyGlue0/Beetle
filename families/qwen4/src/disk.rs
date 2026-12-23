//! Routed experts that stay on the disk, with the ones used most in VRAM and RAM.

use anyhow::Result;
use monopoly_core::{Gguf, codecs};
use monopoly_cuda::{DevBuf, Gpu, ops};
use monopoly_store::{Buffered, Config, Stacked};

use crate::weights::{EXPERTS, Moe, Weights};

/// `count`: the experts of a layer. `buffer`: the one that the weights were loaded for. The drafting head comes after
/// the layers and has its experts in VRAM.
pub fn new(
    gpu: &Gpu,
    model: &Gguf,
    (weights, count): (&Weights, usize),
    buffer: DevBuf,
    config: Config,
) -> Result<Buffered> {
    let places = weights.layers.iter().enumerate().map(|(l, layer)| (l, places(&layer.moe, count)));
    Buffered::new(gpu, model, &EXPERTS, places.collect(), buffer, config)
}

/// Where a layer's gate, up and down matrices are.
fn places(moe: &Moe, experts: usize) -> Vec<Stacked> {
    let bytes = |w: &ops::Weights| w.n / experts * codecs::row_bytes(w.fmt, w.k);
    let one = |w: &ops::Weights| Stacked::new(w.ptr, bytes(w));
    let [gate, up] = match &moe.gate_up[..] {
        [(both, _)] => Stacked::in_turns(both.ptr, bytes(both) / 2),
        [(gate, _), (up, _)] => [one(gate), one(up)],
        _ => unreachable!("gate and up are one or two matrices"),
    };
    vec![gate, up, one(&moe.down)]
}
