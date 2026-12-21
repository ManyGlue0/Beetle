//! Choosing the next token on the GPU (`kernels/sample.cu`).

use anyhow::Result;
use monopoly_core::sampling::{MAX_WINDOW, Sampling};

use crate::{DevBuf, Gpu, args};

/// Blocks that share the first pass over the logits.
const BLOCKS: usize = 128;

pub struct Sampler {
    /// Pairs of a penalized token and its count.
    penalties: DevBuf,
    /// Each block's best logit and its token.
    best: DevBuf,
    tokens: DevBuf,
}

impl Sampler {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            penalties: gpu.alloc(MAX_WINDOW * 8)?,
            best: gpu.alloc(BLOCKS * 4)?,
            tokens: gpu.alloc(BLOCKS * 4)?,
        })
    }

    /// Write the best of the `n` logits at `logits`, as an i32, to `out`. With `next`, the addresses of the next step's
    /// token and position, the token goes there too and the position moves on by one. Can be recorded.
    pub fn greedy(&self, gpu: &Gpu, logits: u64, n: usize, out: u64, next: Option<(u64, u64)>) -> Result<()> {
        gpu.launch("mp_argmax_part", BLOCKS, 256, args![logits, n as i32, self.best.ptr, self.tokens.ptr])?;
        let (token, position) = next.unwrap_or_default();
        let args = args![self.best.ptr, self.tokens.ptr, BLOCKS as i32, out, token, position];
        gpu.launch("mp_argmax_final", 1, 128, args)
    }

    /// Draw from the `n` logits at `logits`, which change, after the tokens `history`. `draw` numbers the draws of a
    /// request: its seed and this number decide the outcome. The token goes to `out`, and to `next` unless that is 0.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        gpu: &Gpu,
        logits: u64,
        n: usize,
        s: &Sampling,
        history: &[u32],
        draw: u64,
        out: u64,
        next: u64,
    ) -> Result<()> {
        let penalized: Vec<u32> = s.penalized(history).into_iter().flat_map(|(token, count)| [token, count]).collect();
        gpu.write(self.penalties.ptr, &penalized)?;
        let args = args![
            logits, n as i32, s.temperature, s.top_p, s.min_p, s.top_k as i32, s.seed as i64, draw as i64,
            self.penalties.ptr, (penalized.len() / 2) as i32, s.repeat_penalty, s.presence_penalty,
            s.frequency_penalty, s.ban.map_or(-1, |t| t as i32), out, next,
        ];
        gpu.launch("mp_sample", 1, 1024, args)
    }
}
