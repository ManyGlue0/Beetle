//! Drafting. The head guesses the tokens after the next one, and the trunk reads them all in one pass. The guesses that
//! are what it would have chosen itself stay, so drafts change the speed and not the text (but for rounding: a pass
//! over several tokens can add up in another order than single steps, like the chunks of a prompt).
//!
//! How many there are depends on how the last ones went. They are chained on the GPU, and the pass that checks them is queued
//! right behind, so the CPU sees them only when it reads the outcome.

use anyhow::{Result, ensure};
use monopoly_core::sampling::sample_allowed;
use monopoly_cuda::{DevBuf, Gpu};
use monopoly_runtime::Row;

use crate::config::Config;
use crate::engine::{Engine, SHORT, Work};
use crate::pass::{Pass, Tokens};
use crate::state::{Slots, State};

/// How long a pass takes without drafts, in units of what each draft adds: on an RTX 3090, 25 ms and 3.4 for a model of
/// 17 GB. Most of the first is reading the weights, and most of the second computing with them.
const PASS: f32 = 7.5;
/// And what one more stream in a pass adds to it, which needs no drafting head.
const ROW: f32 = 0.5;

pub struct Drafting {
    /// Most drafts per pass.
    pub most: usize,
    /// Always as many, instead of as many as pay.
    pub fixed: bool,
    slots: Slots,
    drafts: DevBuf,
    logits: DevBuf,
}

impl Drafting {
    pub fn new(gpu: &Gpu, c: &Config, state: &State, most: usize, fixed: bool) -> Result<Self> {
        let (drafts, logits) = (gpu.alloc(SHORT * 4)?, gpu.alloc(c.n_vocab * 4)?);
        Ok(Self { most, fixed, slots: Slots::new(gpu, state, most)?, drafts, logits })
    }
}

impl Engine {
    /// Whether the next pass of a row can be one with drafts.
    pub(crate) fn can_draft(&self, row: &Row) -> bool {
        // the drafts are positions too, even those that are taken back
        let room = |count| self.streams[row.stream].tokens.len() + 1 + count <= self.state.positions;
        row.most > 1 && row.allowed.is_none() && self.drafting.as_ref().is_some_and(|d| room(d.most))
    }

    /// Whether these rows get more tokens for the time from a pass with drafts each than from one pass for all.
    pub(crate) fn drafts_pay(&self, rows: &[Row]) -> bool {
        let Some(d) = self.drafting.as_ref().filter(|_| rows.iter().all(|row| self.can_draft(row))) else {
            return false;
        };
        let expected = rows.iter().map(|row| self.streams[row.stream].pace.drafts(d.most, PASS));
        let (tokens, time) = expected.fold((0.0, 0.0), |(tokens, time), (drafts, more)| {
            (tokens + more, time + PASS + drafts as f32)
        });
        let together = rows.len() as f32;
        tokens / time > together / (PASS + ROW * together)
    }

    /// A pass over the next token of a stream and drafts after it. `go_on`: start the pass after it too, if the caller
    /// wants more tokens. `each` gets the tokens until it returns false.
    pub(crate) fn step_drafted(&mut self, row: &Row, go_on: bool, each: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        let s = row.stream;
        self.leave_step();
        let next = self.streams[s].next.take().expect("no token to read");
        if self.streams[s].started == 0 {
            let (before, size) = self.before(s);
            self.gpu.copy(self.short.scratch.x.ptr, before, size)?;
            self.draft(s, &[next])?;
        }
        let drafts = self.end_check(s, next)?;
        let first = self.streams[s].tokens.len() - drafts.len() - 1;
        let (accepted, after) = self.outcome(row, &drafts)?;
        let stream = &mut self.streams[s];
        stream.drafted.passes += 1;
        stream.drafted.drafts += drafts.len();
        stream.drafted.accepted += accepted;
        stream.pace.learn(drafts.len(), accepted);

        // the tokens to give; the pass has read the one before each
        let mut given = Vec::with_capacity(accepted + 1);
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
        if read <= drafts.len() {
            self.keep(s, read)?;
        }
        if more && go_on && self.can_draft(row) {
            return self.draft(s, &given);
        }
        self.keep_before(s, read)
    }

    /// Finish the pass that has been started for a stream, keeping only the token that was already given.
    pub(crate) fn settle(&mut self, s: usize) -> Result<()> {
        if self.streams[s].started == 0 {
            return Ok(());
        }
        let next = self.streams[s].next.take().expect("a pass without a token to read");
        self.leave_step();
        let drafts = self.end_check(s, next)?.len();
        let read = self.streams[s].tokens.len() - drafts;
        self.streams[s].tokens.truncate(read);
        self.keep(s, 1)?;
        self.keep_before(s, 1)
    }

    /// The trunk's output at token `n` of the last pass is what the head reads with the next token.
    fn keep_before(&self, s: usize, n: usize) -> Result<()> {
        let (before, size) = self.before(s);
        self.gpu.copy(before, self.short.scratch.x.at((n - 1) * size), size)
    }

    /// Guess the tokens after `rows`, the last ones given: all but the last have been read, by the last pass, and what
    /// the head reads with them is still where that pass left it. Then start the pass over the last one and the guesses.
    fn draft(&mut self, s: usize, rows: &[u32]) -> Result<()> {
        let (b, one, gpu) = (&self.short.scratch, &self.single, &self.gpu);
        let d = self.drafting.as_ref().expect("no drafting head");
        let head = self.weights.head.as_ref().expect("no drafting head");
        let (t, stream) = (rows.len(), &self.streams[s]);
        let n = if d.fixed { d.most } else { stream.pace.drafts(d.most, PASS).0 };
        let next = stream.tokens.len();
        gpu.write(b.tokens.ptr, rows)?;
        gpu.write(b.position.ptr, &[(next + 1 - t) as i32])?;
        gpu.write(one.position.ptr, &[(next + 1) as i32])?;

        let vocabulary = stream.rarity.vocabulary(self.cfg.n_vocab);
        let next_tokens = Tokens::Next { stream: s, first: None, slots: None };
        let choose = |pass: Pass, i: usize, position: u64| {
            pass.head_logits(head, vocabulary, d.logits.ptr)?;
            let input = Some((one.tokens.ptr, position));
            self.sampler.greedy(gpu, d.logits.ptr, vocabulary, d.drafts.at(i * 4), input)
        };
        self.run(Work::Draft { stream: s, rows: t, vocabulary }, || {
            let (_, size) = self.before(s);
            let pass = self.pass(b, t, next_tokens);
            pass.head(head, b.x.ptr, b.x.at(size))?;
            choose(pass, 0, 0)?;
            gpu.copy(one.x.ptr, b.x.ptr, size)
        })?;
        // from here on the head reads its own output and drafts, one at a time
        for i in 1..n {
            self.run(Work::DraftMore { stream: s, i, vocabulary }, || {
                let pass = self.pass(one, 1, next_tokens);
                pass.head(head, one.x.ptr, 0)?;
                choose(pass, i, one.position.ptr)
            })?;
        }
        self.start_check(s, rows[t - 1], n)
    }

    /// Start the pass over the next token of a stream and `n` drafts, which can be taken back.
    fn start_check(&mut self, s: usize, next: u32, n: usize) -> Result<()> {
        let (short, t) = (&self.short, 1 + n);
        let d = self.drafting.as_ref().expect("no drafting head");
        self.gpu.write(short.scratch.tokens.ptr, &[next])?;
        self.gpu.write(short.scratch.position.ptr, &[self.streams[s].tokens.len() as i32])?;
        self.run(Work::Check { stream: s, t }, || {
            self.gpu.copy(short.scratch.tokens.at(4), d.drafts.ptr, n * 4)?;
            let slots = Some(&d.slots);
            let pass = self.pass(&short.scratch, t, Tokens::Next { stream: s, first: None, slots });
            pass.layers()?;
            pass.all_logits(short.logits.ptr)?;
            self.best_of_rows(t)
        })?;
        self.streams[s].started = n;
        Ok(())
    }

    /// Check these drafts in the next pass, whatever the head thinks.
    #[doc(hidden)]
    pub fn check_these(&mut self, s: usize, drafts: &[u32]) -> Result<()> {
        self.settle(s)?;
        self.leave_step();
        let next = self.streams[s].next.expect("no token to read");
        let d = self.drafting.as_ref().expect("no drafting head");
        ensure!((1..=d.most).contains(&drafts.len()), "{} drafts (1 to {} are possible)", drafts.len(), d.most);
        self.gpu.write(d.drafts.ptr, drafts)?;
        self.start_check(s, next, drafts.len())
    }

    /// Wait for the pass that has been started. The stream then has all of its tokens. Returns the drafts.
    fn end_check(&mut self, s: usize, next: u32) -> Result<Vec<u32>> {
        let d = self.drafting.as_ref().expect("no drafting head");
        let stream = &mut self.streams[s];
        let drafts: Vec<u32> = self.gpu.read(d.drafts.ptr, std::mem::take(&mut stream.started))?;
        stream.tokens.push(next);
        stream.tokens.extend_from_slice(&drafts);
        Ok(drafts)
    }

    /// The best token for each of `t` rows of the short passes' logits.
    pub(crate) fn best_of_rows(&self, t: usize) -> Result<()> {
        let (short, n) = (&self.short, self.cfg.n_vocab);
        (0..t).try_for_each(|i| {
            self.sampler.greedy(&self.gpu, short.logits.at(i * n * 4), n, short.next.at(i * 4), None)
        })
    }

    /// How many drafts of the last pass are right, and the token after them.
    fn outcome(&mut self, row: &Row, drafts: &[u32]) -> Result<(usize, u32)> {
        let (sampling, t, n) = (row.sampling, 1 + drafts.len(), self.cfg.n_vocab);
        let history = &self.streams[row.stream].tokens;
        if let Some(allowed) = row.allowed {
            // the drafts are from before there was a limit
            let mut logits = self.gpu.read(self.short.logits.ptr, n)?;
            return Ok((0, sample_allowed(&mut logits, sampling, &history[..history.len() - drafts.len()], allowed)));
        }
        if sampling.is_greedy() {
            let best: Vec<u32> = self.gpu.read(self.short.next.ptr, t)?;
            let right = drafts.iter().zip(&best).take_while(|(a, b)| a == b).count();
            return Ok((right, best[right]));
        }
        self.sampler.check(&self.gpu, self.short.logits.ptr, (n, n), sampling, history, t)
    }

    /// Bring a stream's state back to after the first `n` tokens of the pass.
    fn keep(&self, s: usize, n: usize) -> Result<()> {
        let slots = &self.drafting.as_ref().expect("no drafting head").slots;
        ensure!((1..=slots.count).contains(&n), "cannot keep {n} tokens of a pass");
        self.run(Work::Keep { stream: s, n }, || {
            let pieces = self.state.recurrent(s);
            pieces.iter().zip(&slots.pieces).try_for_each(|(&(state, size), copies)| {
                self.gpu.copy(state, copies.at((n - 1) * size), size)
            })
        })
    }
}
