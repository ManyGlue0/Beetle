//! Choosing the next token on the GPU (`kernels/sample.cu`).

use anyhow::Result;
use beetle_core::sampling::{MAX_WINDOW, Sampling};

use crate::ops::Rows;
use crate::{DevBuf, Gpu, args};

/// Blocks that share the first pass over the logits.
const BLOCKS: usize = 128;

pub struct Sampler {
    /// Pairs of a penalized token and its count.
    penalties: DevBuf,
    /// Each block's best logit and its token.
    best: DevBuf,
    tokens: DevBuf,
    /// The sum of its `exp(logit - best)`.
    sums: DevBuf,
    /// For `check`, with the number of rows it has room for.
    checks: Option<(usize, DevBuf)>,
}

impl Sampler {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            penalties: gpu.alloc(MAX_WINDOW * 8)?,
            best: gpu.alloc(BLOCKS * 4)?,
            tokens: gpu.alloc(BLOCKS * 4)?,
            sums: gpu.alloc(BLOCKS * 4)?,
            checks: None,
        })
    }

    /// Write the best of the `n` logits at `logits`, as an i32, to `out`. With `next`, the addresses of the next step's
    /// token and position, the token goes there too and the position moves on by one. Can be recorded.
    pub fn greedy(&self, gpu: &Gpu, logits: u64, n: usize, out: u64, next: Option<(u64, u64)>) -> Result<()> {
        self.greedy_sure(gpu, logits, n, out, next, 0)
    }

    /// The same, with the token's probability at temperature 1, as an f32, to `chance` unless that is 0.
    pub fn greedy_sure(
        &self,
        gpu: &Gpu,
        logits: u64,
        n: usize,
        out: u64,
        next: Option<(u64, u64)>,
        chance: u64,
    ) -> Result<()> {
        let sums = if chance == 0 { 0 } else { self.sums.ptr };
        gpu.launch("bt_argmax_part", BLOCKS, 256, args![logits, n as i32, self.best.ptr, self.tokens.ptr, sums])?;
        let (token, position) = next.unwrap_or_default();
        let args = args![self.best.ptr, self.tokens.ptr, BLOCKS as i32, out, token, position, sums, chance];
        gpu.launch("bt_argmax_final", 1, 128, args)
    }

    /// The same for `rows` rows of logits at once, whose tokens go to `out` one after the other.
    pub fn greedy_rows(&self, gpu: &Gpu, logits: Rows, n: usize, rows: usize, out: u64) -> Result<()> {
        gpu.launch("bt_argmax_rows", rows, 1024, args![logits.ptr, logits.stride as i32, n as i32, out])
    }

    /// Draw from the `n` logits at `logits`, which change, after the tokens `history`. The seed and the
    /// length of `history` decide the outcome. The token goes to `out`, and to `next` unless that is 0.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        gpu: &Gpu,
        logits: u64,
        n: usize,
        s: &Sampling,
        history: &[u32],
        out: u64,
        next: u64,
    ) -> Result<()> {
        let penalized: Vec<u32> = s.penalized(history).into_iter().flat_map(|(token, count)| [token, count]).collect();
        gpu.write(self.penalties.ptr, &penalized)?;
        let args = args![
            logits, n as i32, s.temperature, s.top_p, s.min_p, s.top_k as i32, s.seed as i64, history.len() as i64,
            self.penalties.ptr, (penalized.len() / 2) as i32, s.repeat_penalty, s.presence_penalty,
            s.frequency_penalty, s.ban.map_or(-1, |t| t as i32), out, next,
        ];
        gpu.launch("bt_sample", 1, 1024, args)
    }

    /// Choose the tokens after each of `rows`, whose `n` logits are `stride` values apart and change. The tokens so far
    /// are `history`, which ends with those of the rows. Each row's token is a draft of the next one's: it is taken
    /// with the probability the rules give it, and otherwise one of the others is drawn. Returns how many drafts in a
    /// row were taken, and the token after them. The outcome is as likely as with a `draw` after each token.
    pub fn check(
        &mut self,
        gpu: &Gpu,
        logits: u64,
        (n, stride): (usize, usize),
        s: &Sampling,
        history: &[u32],
        rows: usize,
    ) -> Result<(usize, u32)> {
        let first = history.len() - rows;
        let pairs = MAX_WINDOW * 2;
        if self.checks.as_ref().is_none_or(|(most, _)| *most < rows) {
            self.checks = None;
            self.checks = Some((rows, gpu.alloc((4 + pairs) * rows * 4)?));
        }
        // for each row its draft, the number of penalized tokens, the token drawn and whether that is the draft; then
        // the rows' penalized tokens with their counts
        let buf = &self.checks.as_ref().expect("allocated above").1;
        let at = |i: usize| buf.at(i * rows * 4);
        let penalized: Vec<Vec<u32>> = (0..rows)
            .map(|i| s.penalized(&history[..first + i + 1]).into_iter().flat_map(|(t, count)| [t, count]).collect())
            .collect();
        for (i, p) in penalized.iter().enumerate() {
            gpu.write(at(4) + (i * pairs * 4) as u64, p)?;
        }
        let mut head: Vec<i32> = history[first + 1..].iter().map(|&t| t as i32).chain([-1]).collect();
        head.extend(penalized.iter().map(|p| (p.len() / 2) as i32));
        gpu.write(buf.ptr, &head)?;
        gpu.launch("bt_sample_rows", rows, 1024, args![
            logits, n as i32, stride as i64, s.temperature, s.top_p, s.min_p, s.top_k as i32, s.seed as i64,
            (first + 1) as i64, at(4), pairs as i32, at(1), s.repeat_penalty, s.presence_penalty,
            s.frequency_penalty, s.ban.map_or(-1, |t| t as i32), at(0), at(2), at(3),
        ])?;
        let out: Vec<i32> = gpu.read(at(2), 2 * rows)?;
        let (tokens, taken) = out.split_at(rows);
        let k = taken[..rows - 1].iter().take_while(|&&t| t == 1).count();
        Ok((k, tokens[k] as u32))
    }
}
