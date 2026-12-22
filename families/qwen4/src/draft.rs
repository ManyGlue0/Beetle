//! Drafting. The head guesses the tokens after the next one, and the trunk reads them all in one pass. The guesses that
//! are what it would have chosen itself stay, so drafts change the speed and not the text (but for rounding: a pass
//! over several tokens can add up in another order than single steps, like the chunks of a prompt).
//!
//! The drafts are chained on the GPU, and the start of the pass that checks them is queued right behind, before the CPU
//! knows them: it needs them only for the engram.

use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use monopoly_core::sampling::sample_allowed;
use monopoly_cuda::{DevBuf, Gpu, HostBuf, args};
use monopoly_runtime::Row;

use crate::config::Config;
use crate::engine::{Engine, Work};
use crate::pass::{Pass, Tokens};
use crate::state::{LayerState, Slots, State};

/// The drafts are chosen among the first tokens of the vocabulary, which are the common ones in English and in code:
/// with all of them the output matrix takes a fifth of the time of a checking pass.
const COMMON: usize = 100_000;
/// But not in a text where more than this share of the last tokens are others: each of those is a draft lost.
const RARE: f32 = 0.03;
/// Tokens that share looks back at, roughly.
const MEMORY: f32 = 64.0;

/// The values the GPU leaves for the CPU: the drafts, and a flag after them.
const LANDING: usize = 16;

pub struct Drafting {
    /// Drafts per pass.
    pub count: usize,
    slots: Slots,
    drafts: DevBuf,
    logits: DevBuf,
    /// The head's ring of indexer keys while it runs over its own drafts.
    ring: DevBuf,
    landing: HostBuf,
}

impl Drafting {
    pub fn new(gpu: &Gpu, c: &Config, state: &State, count: usize) -> Result<Self> {
        Ok(Self {
            count,
            slots: Slots::new(gpu, c, state, count)?,
            drafts: gpu.alloc(LANDING * 4)?,
            logits: gpu.alloc(c.n_vocab * 4)?,
            ring: gpu.alloc(c.idx_block * c.idx_head_dim * 4)?,
            landing: gpu.alloc_pinned(LANDING * 4)?,
        })
    }
}

/// How common the tokens of a text are.
#[derive(Clone, Copy)]
pub struct Rarity(f32);

impl Rarity {
    /// Of the end of a prompt. Special tokens say nothing about its text.
    pub fn of(tokens: &[u32], n_vocab: usize) -> Self {
        let mut rarity = Self(RARE);
        let text = |t: &&u32| (**t as usize) < n_vocab.saturating_sub(1024);
        tokens[tokens.len().saturating_sub(256)..].iter().filter(text).for_each(|&t| rarity.add(t));
        rarity
    }

    pub fn add(&mut self, token: u32) {
        let rare = if token as usize >= COMMON { 1.0 } else { 0.0 };
        self.0 += (rare - self.0) / MEMORY;
    }
}

impl Default for Rarity {
    fn default() -> Self {
        Self(RARE)
    }
}

impl Engine {
    /// Whether the next pass of a row can be one with drafts.
    pub(crate) fn can_draft(&self, row: &Row) -> bool {
        // the drafts are positions too, even those that are taken back
        let room = |count| self.streams[row.stream].tokens.len() + 1 + count <= self.state.positions;
        row.most > 1 && row.allowed.is_none() && self.drafting.as_ref().is_some_and(|d| room(d.count))
    }

    /// A pass over the next token of a stream and drafts after it. `go_on`: draft for the pass after it too, if the
    /// caller wants more tokens. `each` gets the tokens until it returns false.
    pub(crate) fn step_drafted(&mut self, row: &Row, go_on: bool, each: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        let s = row.stream;
        self.leave_step();
        let next = self.streams[s].next.take().expect("no token to read");
        let drafts = match self.streams[s].drafts.take() {
            Some(drafts) => drafts,
            None => {
                let (residual, size) = self.residual(s);
                self.gpu.copy(self.residuals().ptr, residual, size)?;
                self.draft(s, &[next])?
            }
        };
        let first = self.streams[s].tokens.len();
        let t = 1 + drafts.len();
        let (accepted, after) = self.check_drafts(row, next, &drafts)?;
        let stream = &mut self.streams[s];
        stream.drafted.passes += 1;
        stream.drafted.drafts += drafts.len();
        stream.drafted.accepted += accepted;

        // the tokens to give; the pass has read the one before each
        let mut given = Vec::with_capacity(t);
        let mut more = true;
        for &token in drafts[..accepted].iter().chain([&after]) {
            stream.rarity.add(token);
            given.push(token);
            more = each(token) && given.len() < row.most;
            if !more {
                break;
            }
        }
        let read = given.len();
        stream.tokens.truncate(first + read);
        stream.next = given.last().copied();
        if read < t {
            self.keep(s, read)?;
        }
        if more && go_on && self.can_draft(row) {
            let drafts = self.draft(s, &given)?;
            self.streams[s].drafts = Some(drafts);
            return Ok(());
        }
        self.keep_residual(s, read)
    }

    /// Finish the pass that has been started for a stream, keeping only the token that was already given.
    pub(crate) fn settle(&mut self, s: usize) -> Result<()> {
        let Some(drafts) = self.streams[s].drafts.take() else { return Ok(()) };
        let next = self.streams[s].next.take().expect("drafts without a token before them");
        self.leave_step();
        self.finish_check(s, next, &drafts)?;
        let first = self.streams[s].tokens.len() - drafts.len();
        self.streams[s].tokens.truncate(first);
        self.keep(s, 1)?;
        self.keep_residual(s, 1)
    }

    fn residuals(&self) -> &DevBuf {
        &self.short.scratch.head.as_ref().expect("no room for the drafting head").residuals
    }

    /// The streams after the first `n` tokens of the last pass are the ones the head reads with the next token.
    fn keep_residual(&self, s: usize, n: usize) -> Result<()> {
        let (residual, size) = self.residual(s);
        self.gpu.copy(residual, self.residuals().at((n - 1) * size), size)
    }

    /// Guess the tokens after `rows`, the last ones given: all but the last have been read, by the last pass, and the
    /// residuals of that pass belong to them. Then start the pass over the last one and the guesses.
    fn draft(&self, s: usize, rows: &[u32]) -> Result<Vec<u32>> {
        let (b, one, gpu) = (&self.short.scratch, &self.single, &self.gpu);
        let d = self.drafting.as_ref().expect("no drafting head");
        let head = self.weights.head.as_ref().expect("no drafting head");
        let (t, n) = (rows.len(), d.count);
        let next = self.streams[s].tokens.len();
        gpu.write(b.tokens.ptr, rows)?;
        gpu.write(b.position.ptr, &[(next + 1 - t) as i32])?;
        let landing = d.landing.ptr.cast::<i32>();
        // SAFETY: the buffer has room for LANDING values, and the GPU is done with the last drafts
        unsafe { landing.add(LANDING - 1).write_volatile(0) };

        let common = self.streams[s].rarity.0 < RARE;
        let vocabulary = if common { COMMON.min(self.cfg.n_vocab) } else { self.cfg.n_vocab };
        let choose = |pass: Pass, i: usize, position: u64| {
            pass.head_logits(head, vocabulary, d.logits.ptr)?;
            let input = Some((one.tokens.ptr, position));
            self.sampler.greedy(gpu, d.logits.ptr, vocabulary, d.drafts.at(i * 4), input)
        };
        self.run(Work::Draft { stream: s, rows: t, vocabulary }, || {
            let pass = self.next_tokens(b, s, t, None);
            pass.head(head, self.residuals().ptr)?;
            // no position yet: it is set below
            choose(pass, 0, 0)?;
            let (residual, size) = self.residual(s);
            if n > 1 {
                // from here on the head reads its own streams and drafts, one at a time
                gpu.copy(one.h.ptr, b.h.at((t - 1) * size), size)?;
                gpu.launch("qw_add_i32", 1, 32, args![b.position.ptr, t as i32, one.position.ptr])?;
                let LayerState::Attention { idx_ring, .. } = &self.state.layers[self.cfg.n_layer] else {
                    unreachable!("the drafting head's layer has attention")
                };
                gpu.copy(d.ring.ptr, idx_ring.of(s), idx_ring.part)?;
                for i in 1..n {
                    let pass = self.next_tokens(one, s, 1, None);
                    pass.head(head, one.h.ptr)?;
                    choose(pass, i, one.position.ptr)?;
                }
                gpu.copy(idx_ring.of(s), d.ring.ptr, idx_ring.part)?;
            }
            gpu.launch("qw_draft_tokens", 1, 32, args![
                b.tokens.ptr, t as i32, d.drafts.ptr, n as i32, d.landing.dev,
            ])?;
            gpu.copy(residual, self.residuals().at((t - 1) * size), size)
        })?;

        self.queue_check(s, n + 1)?;
        let start = Instant::now();
        // SAFETY: as above; the GPU sets the flag after the drafts
        while unsafe { landing.add(LANDING - 1).read_volatile() } == 0 {
            std::hint::spin_loop();
            if start.elapsed() > Duration::from_secs(10) {
                gpu.sync()?;
                ensure!(unsafe { landing.add(LANDING - 1).read_volatile() } != 0, "the drafts never arrived");
            }
        }
        fence(Ordering::Acquire);
        Ok((0..n).map(|i| unsafe { landing.add(i).read_volatile() } as u32).collect())
    }

    /// Start the pass over the `t` tokens in the scratch, the next ones of a stream.
    fn queue_check(&self, s: usize, t: usize) -> Result<()> {
        let next = self.streams[s].tokens.len();
        self.gpu.write(self.short.scratch.position.ptr, &[next as i32])?;
        self.run(Work::CheckStart { stream: s, t }, || self.checking(s, t).before_engram())
    }

    /// Check these drafts in the next pass.
    #[cfg(test)]
    pub(crate) fn start_check(&mut self, s: usize, drafts: &[u32]) -> Result<()> {
        let next = self.streams[s].next.expect("no token to read");
        self.gpu.write(self.short.scratch.tokens.ptr, &[&[next], drafts].concat())?;
        self.queue_check(s, 1 + drafts.len())?;
        self.streams[s].drafts = Some(drafts.to_vec());
        Ok(())
    }

    /// The pass over a token and the drafts after it, which can be taken back.
    fn checking(&self, s: usize, t: usize) -> Pass<'_> {
        let slots = self.drafting.as_ref().map(|d| &d.slots);
        self.pass(&self.short.scratch, t, Tokens::Next { stream: s, first: None, slots })
    }

    /// The rest of the pass that `draft` has started. The stream then has all of its tokens.
    fn finish_check(&mut self, s: usize, next: u32, drafts: &[u32]) -> Result<()> {
        let first = self.streams[s].tokens.len();
        self.streams[s].tokens.push(next);
        self.streams[s].tokens.extend_from_slice(drafts);
        let t = 1 + drafts.len();
        self.write_engram(&self.short.scratch, self.positions(s, first, t))?;
        self.run(Work::CheckEnd { stream: s, t }, || {
            let (short, pass) = (&self.short, self.checking(s, t));
            pass.after_engram()?;
            pass.all_logits(short.logits.ptr)?;
            self.best_of_rows(t)?;
            let (_, size) = self.residual(s);
            self.gpu.copy(self.residuals().ptr, short.scratch.h.ptr, t * size)
        })
    }

    /// The best token for each of `t` rows of the short passes' logits.
    pub(crate) fn best_of_rows(&self, t: usize) -> Result<()> {
        let (short, n) = (&self.short, self.cfg.n_vocab);
        (0..t).try_for_each(|i| {
            self.sampler.greedy(&self.gpu, short.logits.at(i * n * 4), n, short.next.at(i * 4), None)
        })
    }

    /// Finish the pass and compare: how many drafts are right, and the token after them.
    fn check_drafts(&mut self, row: &Row, next: u32, drafts: &[u32]) -> Result<(usize, u32)> {
        let (s, sampling, t) = (row.stream, row.sampling, 1 + drafts.len());
        self.finish_check(s, next, drafts)?;
        if let Some(allowed) = row.allowed {
            // the drafts are from before there was a limit
            let history = &self.streams[s].tokens;
            let mut logits = self.gpu.read(self.short.logits.ptr, self.cfg.n_vocab)?;
            return Ok((0, sample_allowed(&mut logits, sampling, &history[..history.len() - drafts.len()], allowed)));
        }
        if sampling.is_greedy() {
            let best: Vec<u32> = self.gpu.read(self.short.next.ptr, t)?;
            let right = drafts.iter().zip(&best).take_while(|(a, b)| a == b).count();
            return Ok((right, best[right]));
        }
        let (logits, n) = (self.short.logits.ptr, self.cfg.n_vocab);
        self.sampler.check(&self.gpu, logits, (n, n), sampling, &self.streams[s].tokens, t)
    }

    /// Bring a stream's state back to after the first `n` tokens of the pass.
    fn keep(&self, s: usize, n: usize) -> Result<()> {
        let slots = &self.drafting.as_ref().expect("no drafting head").slots;
        ensure!((1..=slots.count).contains(&n), "cannot keep {n} tokens of a pass");
        self.run(Work::Keep { stream: s, n }, || {
            let pieces = self.state.recurrent(&self.cfg, s, true);
            pieces.iter().zip(&slots.pieces).try_for_each(|(&(state, size), copies)| {
                self.gpu.copy(state, copies.at((n - 1) * size), size)
            })
        })
    }
}
