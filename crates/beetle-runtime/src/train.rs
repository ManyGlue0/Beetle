//! What a family offers to train an adapter.

use std::ops::Range;

use anyhow::Result;

/// The adapter to train.
#[derive(Clone, Copy, Debug)]
pub struct Adapter {
    pub rank: usize,
    /// What the adapter's product is multiplied with.
    pub scale: f32,
}

/// Two matrices of an adapter, whose product is added to a matrix of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// The name of the model's matrix.
    pub name: String,
    pub inputs: usize,
    pub outputs: usize,
}

/// Tokens to learn from.
#[derive(Clone, Copy, Debug)]
pub struct Sequence<'a> {
    pub tokens: &'a [u32],
    /// The tokens the model should learn to write.
    pub learned: &'a [Range<usize>],
    /// What the sum of their losses is divided by: their number in the whole batch.
    pub total: usize,
}

/// Trains an adapter on the GPU.
///
/// The values of all pairs follow each other: of each pair first the matrix from `inputs` to the rank, row by row,
/// then the one from the rank to `outputs`.
pub trait Trainer {
    fn pairs(&self) -> &[Pair];

    /// Start from these values.
    fn set(&mut self, values: &[f32]) -> Result<()>;

    fn values(&self) -> Result<Vec<f32>>;

    /// Add the gradient of a sequence. Returns its loss.
    fn learn(&mut self, sequence: &Sequence) -> Result<f32>;

    fn loss(&mut self, sequence: &Sequence) -> Result<f32>;

    /// Change the values along the gradient, with AdamW, and forget the gradient. `step` counts from 1. Returns the
    /// norm of the gradient, which is made at most 1 before.
    fn update(&mut self, step: usize, rate: f32) -> Result<f32>;

    /// How many bytes of VRAM the training takes beside the model, and how many are still free.
    fn memory(&self) -> Result<(usize, usize)>;
}
