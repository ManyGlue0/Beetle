//! The selector of drafters that guess a block of tokens at once: of the best tokens for each place it takes the one
//! that fits best after the token before (`selector.cu`).

use anyhow::Result;

use crate::ops::Rows;
use crate::{DevBuf, Gpu, args};

/// Tokens it takes one of, and the values it compares them by.
pub const BEST: usize = 16;
pub const RANK: usize = 256;

pub struct Selector {
    width: usize,
    /// BF16: `RANK` rows of `width` values, and `RANK` values per token for the one before and the one to come.
    gate: DevBuf,
    before: DevBuf,
    after: DevBuf,
    ids: DevBuf,
    values: DevBuf,
    gates: DevBuf,
}

/// The rows a choice is made from, one for each guess.
#[derive(Clone, Copy)]
pub struct Guesses {
    pub logits: Rows,
    /// The first so many are of tokens.
    pub vocabulary: usize,
    /// The logits are multiplied by `scale`, and end at `cap` unless that is 0.
    pub scale: f32,
    pub cap: f32,
    /// What the logits were made from.
    pub hidden: u64,
    pub count: usize,
    /// Where to write how likely each is among the best tokens for its place (f32), unless 0.
    pub chances: u64,
}

/// The `BEST` best of the first `vocabulary` tokens for each of `n` rows, best first: their ids (i32) and logits, those
/// multiplied by `scale` and ending at `cap` unless that is 0.
pub fn best(
    gpu: &Gpu,
    logits: Rows,
    vocabulary: usize,
    n: usize,
    (scale, cap): (f32, f32),
    (ids, values): (u64, u64),
) -> Result<()> {
    let args = args![logits.ptr, logits.stride as i32, vocabulary as i32, scale, cap, ids, values];
    gpu.launch("bt_best", n, 512, args)
}

impl Selector {
    /// For up to `most` guesses. `gate`, `before`, `after`: the tensors, row after row, as the bits of BF16 values.
    pub fn new(gpu: &Gpu, gate: &[u16], before: &[u16], after: &[u16], most: usize) -> Result<Self> {
        let rows = |values: usize| gpu.alloc(most * values * 4);
        Ok(Self {
            width: gate.len() / RANK,
            gate: gpu.upload(gate)?,
            before: gpu.upload(before)?,
            after: gpu.upload(after)?,
            ids: rows(BEST)?,
            values: rows(BEST)?,
            gates: rows(RANK)?,
        })
    }

    /// VRAM for the scratch.
    pub fn bytes(most: usize) -> usize {
        most * (2 * BEST + RANK) * 4
    }

    /// Choose the tokens after the one at `tokens` (i32), and write them behind it.
    pub fn choose(&self, gpu: &Gpu, g: Guesses, tokens: u64) -> Result<()> {
        let (ids, values, gates, n) = (self.ids.ptr, self.values.ptr, self.gates.ptr, g.count);
        best(gpu, g.logits, g.vocabulary, n, (g.scale, g.cap), (ids, values))?;
        gpu.launch("bt_selector_gate", (RANK / 8, n), 256, args![self.gate.ptr, g.hidden, gates, self.width as i32])?;
        gpu.launch("bt_select", 1, 512, args![
            ids, values, gates, self.before.ptr, self.after.ptr, tokens, n as i32, g.chances,
        ])
    }
}
