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
        gpu.launch("mp_best", n, 512, args![
            g.logits.ptr, g.logits.stride as i32, g.vocabulary as i32, g.scale, g.cap, ids, values,
        ])?;
        gpu.launch("mp_selector_gate", (RANK / 8, n), 256, args![self.gate.ptr, g.hidden, gates, self.width as i32])?;
        gpu.launch("mp_select", 1, 512, args![ids, values, gates, self.before.ptr, self.after.ptr, tokens, n as i32])
    }
}
