//! Passes with a drafter: it guesses tokens, the model reads them all at once, and what it would not have written is
//! taken back. For that the convolutions' inputs are kept, and their states move on only past the tokens that stay.

use std::path::Path;

use anyhow::Result;
use monopoly_cuda::ops::Rows;
use monopoly_cuda::{DevBuf, Gpu, Param, args};
use monopoly_runtime::Row;

use crate::chunk::{Chunk, FEW, History};
use crate::config::{Config, KV, WIDTH};
use crate::draft::{Bench, Drafter, MAX_DRAFT};
use crate::engine::{Engine, Work};

/// Tokens to guess, if nothing else is asked for.
pub const DRAFTS: usize = 3;

const _: () = assert!(MAX_DRAFT < FEW);

pub(crate) struct Drafting {
    pub drafter: Drafter,
    /// Tokens to guess per pass.
    pub count: usize,
    /// The inputs of the convolutions in a pass with drafts.
    history: DevBuf,
}

/// Convolutions whose states move on together.
const TOGETHER: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Commit {
    states: [u64; TOGETHER],
    inputs: [u64; TOGETHER],
    widths: [i32; TOGETHER],
}
// SAFETY: laid out as the kernels' struct ConvCommit
unsafe impl Param for Commit {}

impl Drafting {
    pub fn load(
        gpu: &Gpu,
        path: &Path,
        cfg: &Config,
        count: usize,
        context: usize,
        streams: usize,
    ) -> Result<Self> {
        let drafter = Drafter::load(gpu, path, cfg, context, streams)?;
        Ok(Self { drafter, count, history: gpu.alloc(history_bytes(cfg))? })
    }
}

/// The VRAM for the convolutions' inputs.
pub(crate) fn history_bytes(cfg: &Config) -> usize {
    cfg.visits().len() * History::bytes(FEW)
}

impl Engine {
    fn bench(&self, stream: usize, first: u64) -> Bench<'_> {
        let Self { gpu, cfg, weights, room, sampler, .. } = self;
        Bench { gpu, cfg, weights, room, sampler, stream, first }
    }

    /// Let the drafter, if there is one, take in `n` tokens that a pass has read, from its row `row` on. `first`:
    /// where the position of the first is, after another i32.
    pub(crate) fn remember(&self, stream: usize, first: u64, row: usize, n: usize) -> Result<()> {
        self.drafting.as_ref().map_or(Ok(()), |d| d.drafter.remember(&self.bench(stream, first), row, n))
    }

    /// A step that the drafter takes note of. The next token can be chosen after it as after any other.
    pub(crate) fn step_noted(&mut self, stream: usize, token: u32) -> Result<()> {
        self.leave_step();
        let position = self.streams[stream].tokens.len();
        self.room.set(&self.gpu, &[token], position)?;
        self.streams[stream].tokens.push(token);
        self.logits_of = Some((stream, position + 1));
        self.run(Work::Noted(stream), || {
            let (pass, logits) = (self.pass(stream, 1, None), self.single.logits.ptr);
            pass.run()?;
            self.logits_after(&pass, logits)?;
            self.sampler.greedy(&self.gpu, logits, self.cfg.n_tokens, self.next.ptr, None)?;
            self.remember(stream, self.room.first.ptr, 0, 1)
        })
    }

    /// How many tokens to guess in the next pass of a row.
    pub(crate) fn drafts_for(&self, row: &Row) -> usize {
        let Some(drafting) = self.drafting.as_ref().filter(|_| row.allowed.is_none()) else { return 0 };
        // the guesses take positions too, even those that are taken back
        let left = self.state.positions.saturating_sub(self.streams[row.stream].tokens.len() + 1);
        // a pass gives one token more than it has guessed right
        drafting.count.min(left).min(row.most.saturating_sub(1))
    }

    /// A pass over the next token of a stream and `k` guesses after it. `each` gets the tokens until it returns false.
    pub(crate) fn step_drafted(&mut self, row: &Row, k: usize, each: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        let (s, t) = (row.stream, k + 1);
        self.leave_step();
        let next = self.streams[s].next.take().expect("no token to read");
        let first = self.streams[s].tokens.len();
        let drafter = &self.drafting.as_ref().expect("no drafter").drafter;
        self.gpu.write(self.room.first.ptr, &[0i32, first as i32, 0, 0])?;
        self.gpu.write(drafter.last_token(), &[next])?;
        let (n, stride) = (self.cfg.n_tokens, self.cfg.n_vocab);
        let (logits, best) = (&self.together.logits, &self.together.next);
        self.run(Work::Drafted { stream: s, k }, || {
            drafter.guess(&self.bench(s, self.room.first.ptr), k)?;
            let pass = Chunk { history: Some(self.history()), ..self.pass(s, t, None) };
            pass.run()?;
            self.logits_after(&pass, logits.ptr)?;
            self.sampler.greedy_rows(&self.gpu, Rows { ptr: logits.ptr, stride }, n, t, best.ptr)
        })?;
        let read: Vec<u32> = self.gpu.read(self.room.tokens.ptr, t)?;
        self.check_cpu()?;
        let drafts = &read[1..];
        self.streams[s].tokens.extend_from_slice(&read);
        let (right, after) = if row.sampling.is_greedy() {
            let best: Vec<u32> = self.gpu.read(best.ptr, t)?;
            let right = drafts.iter().zip(&best).take_while(|(a, b)| a == b).count();
            (right, best[right])
        } else {
            let (size, history) = ((n, self.cfg.n_vocab), &self.streams[s].tokens);
            self.sampler.check(&self.gpu, logits.ptr, size, row.sampling, history, t)?
        };

        let stream = &mut self.streams[s];
        stream.drafted.passes += 1;
        stream.drafted.drafts += k;
        stream.drafted.accepted += right;
        // the tokens to give; the pass has read the one before each
        let mut given = 0;
        for &token in drafts[..right].iter().chain([&after]) {
            given += 1;
            stream.next = Some(token);
            if !each(token) || given == row.most {
                break;
            }
        }
        stream.tokens.truncate(first + given);
        self.keep(s, given)
    }

    fn history(&self) -> History {
        History { at: self.drafting.as_ref().expect("no drafter").history.ptr, rows: FEW }
    }

    /// Of the last pass with drafts, only the first `n` tokens stay.
    fn keep(&self, s: usize, n: usize) -> Result<()> {
        self.run(Work::Keep { stream: s, n }, || {
            let mut all = Vec::new();
            for (slot, cache) in self.state.caches.iter().enumerate() {
                let convs = cache.convs(s);
                let states = [(convs.k, KV), (convs.v, KV), (convs.attention, WIDTH), (convs.experts, WIDTH)];
                all.extend(states.into_iter().zip(self.history().of(slot)));
            }
            for some in all.chunks(TOGETHER) {
                let mut a = Commit { states: [0; TOGETHER], inputs: [0; TOGETHER], widths: [0; TOGETHER] };
                for (i, &((state, width), inputs)) in some.iter().enumerate() {
                    (a.states[i], a.inputs[i], a.widths[i]) = (state, inputs, width as i32);
                }
                self.gpu.launch("ink_conv_commit", (WIDTH.div_ceil(256), some.len()), 256, args![a, n as i32])?;
            }
            self.remember(s, self.room.first.ptr, 0, n)
        })
    }
}
