//! The short convolutions of the LFM models (`shortconv.cu`): c * conv(b * x), for b, c and x from one product.

use anyhow::{Result, ensure};

use crate::gated::{Step, Tokens};
use crate::ops::Matrix;
use crate::{DevBuf, PerStream, args};

pub struct ShortConv {
    /// Three times as many rows as there are channels.
    pub input: Matrix,
    /// For each channel, a weight for each of the `kernel` tokens it spans, the token's own last.
    pub conv: DevBuf,
    pub kernel: usize,
    pub out: Matrix,
}

/// What the streams remember of it: a row of f32 per position.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub all: &'a PerStream,
    pub cells: usize,
    /// A position past the last cell takes the place of the oldest.
    pub ring: bool,
}

impl ShortConv {
    /// Values per token of each part of the scratch.
    pub fn scratch(channels: usize) -> [usize; 2] {
        [3 * channels, channels]
    }
}

impl Step<'_> {
    /// Over the rows at `x`, whose quantized form is in `q8`, from the first one's `position` on; the output at `y`.
    /// `m`: room for `ShortConv::scratch`.
    pub fn short_conv(&self, w: &ShortConv, rows: Rows, position: u64, m: [u64; 2], x: u64, y: u64) -> Result<()> {
        let (gpu, t, [product, out]) = (self.gpu, self.t, m);
        let (d, before) = (w.out.k, w.kernel - 1);
        ensure!(!rows.ring || rows.cells >= before, "{} rows for a conv over {}", rows.cells, w.kernel);
        self.products(x, &[(&w.input, product)])?;
        let (stream, table) = match self.tokens {
            Tokens::Next { stream } => (stream, 0),
            Tokens::OfStreams(table) => (0, table),
        };
        // whether none of the rows that the pass reads is one that it writes
        let keep = table != 0 || !rows.ring || t + before <= rows.cells;
        let (state, wrap) = (rows.all.of(stream), if rows.ring { rows.cells as i32 } else { 0 });
        gpu.launch("mp_short_conv", (d.div_ceil(256), t), 256, args![
            product, w.conv.ptr, state, position, table, rows.cells as i32, wrap, d as i32, w.kernel as i32,
            keep as i32, out, self.q8.values, self.q8.scales,
        ])?;
        if !keep {
            gpu.launch("mp_short_conv_keep", (d.div_ceil(256), t.min(rows.cells)), 256, args![
                product, state, position, wrap, d as i32, t as i32,
            ])?;
        }
        self.products(out, &[(&w.out, y)])
    }

    /// The same over a whole prompt, where a token's sum has as many tokens after it as before it. To the first
    /// `apart` of them there is nothing after those.
    pub fn centred_conv(&self, w: &ShortConv, apart: usize, [product, out]: [u64; 2], x: u64, y: u64) -> Result<()> {
        let d = w.out.k;
        ensure!(w.kernel % 2 == 1, "a conv over {} tokens has no middle", w.kernel);
        self.products(x, &[(&w.input, product)])?;
        self.gpu.launch("mp_centred_conv", (d.div_ceil(256), self.t), 256, args![
            product, w.conv.ptr, self.t as i32, apart as i32, d as i32, w.kernel as i32, out, self.q8.values,
            self.q8.scales,
        ])?;
        self.products(out, &[(&w.out, y)])
    }
}
