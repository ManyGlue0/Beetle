//! Drafting. Another model guesses the tokens after the next one, and this one reads them all in one pass. The guesses
//! that are what it would have chosen itself stay, so drafts change the speed and not the text (but for rounding: a
//! pass over several tokens can add up in another order than single steps, like the chunks of a prompt).
//!
//! How many there are depends on how the last ones went. They are made on the GPU. If the drafter tells how sure it is
//! of them, the CPU leaves out those that are not worth checking; otherwise the pass over all of them is queued right
//! behind, and the CPU sees them only when it reads the outcome.

use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use beetle_core::sampling::sample_allowed;
use beetle_cuda::ops::Rows;
use beetle_cuda::{DevBuf, Gpu, HostBuf, args};
use beetle_runtime::{Row, worth_checking};

use crate::engine::{Engine, Work};
use crate::network::Network;
use crate::pass::{Pass, Tokens};
use crate::state::{Scratch, Slots};

/// What one more stream in a pass adds to its time, in units of what a draft adds.
const ROW: f32 = 0.5;

/// A model that guesses the tokens after the next one from what the engine's own model computed for the ones before.
pub trait Drafter<N: Network> {
    /// Whether `read` needs all tokens of a prompt, and not only the last one.
    fn reads_all(&self) -> bool {
        true
    }

    /// Read a chunk of a prompt, which `pass` has just taken through the layers and `Pass::finish`. It can overwrite
    /// the scratch of the pass.
    fn read(&self, e: &Engine<N>, stream: usize, pass: &Pass<N>) -> Result<()>;

    /// Take what is needed of `rows` of a pass, the last ones read of a stream, for later. Also recorded.
    fn after(&self, e: &Engine<N>, stream: usize, rows: PassRows) -> Result<()>;

    /// Guess `n` tokens after `rows`, the last ones given, and write them to `Drafting::drafts`. All of `rows` but the
    /// last have been read. `fresh`: what is known of them is what `after` took; otherwise the last pass has them as
    /// its first tokens, and is still in `Engine::short`.
    fn draft(&self, e: &Engine<N>, stream: usize, rows: &[u32], n: usize, fresh: bool) -> Result<()>;
}

/// Some tokens of a pass.
#[derive(Clone, Copy)]
pub struct PassRows<'a> {
    pub b: &'a Scratch,
    pub first: usize,
    pub n: usize,
    /// Where the position of the first is, on the device.
    pub position: u64,
}

pub struct Drafting<N: Network> {
    pub drafter: Box<dyn Drafter<N>>,
    /// Most drafts per pass.
    pub most: usize,
    /// The numbers of drafts to choose from.
    pub counts: Vec<usize>,
    /// How long a pass takes without drafts, in units of what each draft adds.
    pub pass: f32,
    pub slots: Slots,
    pub drafts: DevBuf,
    /// For a drafter that tells how sure it is.
    pub landing: Option<Landing>,
}

/// Where the CPU sees the drafts before they are checked, to leave out those that are not worth it.
pub struct Landing {
    /// How sure the drafter is of each, f32.
    pub chances: DevBuf,
    /// `DrafterShape::check`.
    check: f32,
    /// Room for so many drafts, then for their chances, and a flag that the GPU sets after them.
    most: usize,
    host: HostBuf,
}

impl Landing {
    pub fn new(gpu: &Gpu, most: usize, check: f32) -> Result<Self> {
        Ok(Self { chances: gpu.alloc(most * 4)?, check, most, host: gpu.alloc_pinned((2 * most + 1) * 4)? })
    }

    /// How many of the `n` drafts at `drafts`, which the GPU may still be making, are worth checking.
    fn worth(&self, gpu: &Gpu, drafts: u64, n: usize) -> Result<usize> {
        let host = self.host.ptr.cast::<u32>();
        // SAFETY: the buffer has room for that, and the GPU is done with the last drafts
        let flag = unsafe { host.add(2 * self.most) };
        unsafe { flag.write_volatile(0) };
        let args = args![drafts, self.chances.ptr, n as i32, self.most as i32, self.host.dev];
        gpu.launch("bt_land", 1, 32, args)?;
        let start = Instant::now();
        // SAFETY: as above
        while unsafe { flag.read_volatile() } == 0 {
            std::hint::spin_loop();
            if start.elapsed() > Duration::from_secs(10) {
                gpu.sync()?;
                ensure!(unsafe { flag.read_volatile() } != 0, "the drafts never arrived");
            }
        }
        fence(Ordering::Acquire);
        // SAFETY: as above
        let chance = |i: usize| f32::from_bits(unsafe { host.add(self.most + i).read_volatile() });
        let chances: Vec<f32> = (0..n).map(chance).collect();
        Ok(worth_checking(&chances, self.check))
    }
}

impl<N: Network> Engine<N> {
    /// Whether the next pass of a row can be one with drafts.
    pub(crate) fn can_draft(&self, row: &Row) -> bool {
        // the drafts are positions too, even those that are taken back
        let room = |count| self.streams[row.stream].tokens.len() + 1 + count <= self.state.rooms.positions;
        row.most > 1 && row.allowed.is_none() && self.drafting.as_ref().is_some_and(|d| room(d.most))
    }

    /// Whether these rows get more tokens for the time from a pass with drafts each than from one pass for all.
    pub(crate) fn drafts_pay(&self, rows: &[Row]) -> bool {
        let Some(d) = self.drafting.as_ref().filter(|_| rows.iter().all(|row| self.can_draft(row))) else {
            return false;
        };
        let expected = rows.iter().map(|row| self.streams[row.stream].pace.drafts(&d.counts, d.pass));
        let (tokens, time) = expected.fold((0.0, 0.0), |(tokens, time), (drafts, more)| {
            (tokens + more, time + d.pass + drafts as f32)
        });
        let together = rows.len() as f32;
        tokens / time > together / (d.pass + ROW * together)
    }

    /// A pass over the next token of a stream and drafts after it. `go_on`: start the pass after it too, if the caller
    /// wants more tokens. `each` gets the tokens until it returns false.
    pub(crate) fn step_drafted(&mut self, row: &Row, go_on: bool, each: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        let s = row.stream;
        self.leave_step();
        let next = self.streams[s].next.take().expect("no token to read");
        if self.streams[s].started == 0 {
            self.draft(s, &[next], true)?;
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
            return self.draft(s, &given, false);
        }
        self.drafted_until(s, read)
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
        self.drafted_until(s, 1)
    }

    fn drafting(&self) -> &Drafting<N> {
        self.drafting.as_ref().expect("no drafter")
    }

    /// The drafter goes on after token `n` of the last pass.
    fn drafted_until(&self, s: usize, n: usize) -> Result<()> {
        let b = &self.short.scratch;
        self.drafting().drafter.after(self, s, PassRows { b, first: 0, n, position: b.position.ptr })
    }

    /// Guess the tokens after `rows`, and start the pass over the last one and the guesses.
    fn draft(&mut self, s: usize, rows: &[u32], fresh: bool) -> Result<()> {
        let d = self.drafting();
        let n = self.streams[s].pace.drafts(&d.counts, d.pass).0;
        d.drafter.draft(self, s, rows, n, fresh)?;
        let n = d.landing.as_ref().map_or(Ok(n), |landing| landing.worth(&self.gpu, d.drafts.ptr, n))?;
        self.start_check(s, *rows.last().expect("no token to go on from"), n)
    }

    /// Start the pass over the next token of a stream and `n` drafts, which can be taken back.
    fn start_check(&mut self, s: usize, next: u32, n: usize) -> Result<()> {
        let (short, t, d) = (&self.short, 1 + n, self.drafting());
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

    /// Check these drafts in the next pass, whatever the drafter thinks.
    #[doc(hidden)]
    pub fn check_these(&mut self, s: usize, drafts: &[u32]) -> Result<()> {
        self.settle(s)?;
        self.leave_step();
        let next = self.streams[s].next.expect("no token to read");
        let d = self.drafting();
        ensure!((1..=d.most).contains(&drafts.len()), "{} drafts (1 to {} are possible)", drafts.len(), d.most);
        self.gpu.write(d.drafts.ptr, drafts)?;
        self.start_check(s, next, drafts.len())
    }

    /// What the drafter would try after `next`: `n` tokens.
    #[doc(hidden)]
    pub fn guesses(&mut self, s: usize, next: u32, n: usize) -> Result<Vec<u32>> {
        self.settle(s)?;
        self.leave_step();
        let d = self.drafting();
        d.drafter.draft(self, s, &[next], n, true)?;
        self.gpu.read(d.drafts.ptr, n)
    }

    /// Wait for the pass that has been started. The stream then has all of its tokens. Returns the drafts.
    fn end_check(&mut self, s: usize, next: u32) -> Result<Vec<u32>> {
        let drafts: Vec<u32> = self.gpu.read(self.drafting().drafts.ptr, self.streams[s].started)?;
        let stream = &mut self.streams[s];
        stream.started = 0;
        stream.add(&[next]);
        stream.add(&drafts);
        Ok(drafts)
    }

    /// The best token for each of `t` rows of the short passes' logits.
    pub(crate) fn best_of_rows(&self, t: usize) -> Result<()> {
        let (short, n) = (&self.short, self.shape.vocab);
        self.sampler.greedy_rows(&self.gpu, Rows { ptr: short.logits.ptr, stride: n }, n, t, short.next.ptr)
    }

    /// How many drafts of the last pass are right, and the token after them.
    fn outcome(&mut self, row: &Row, drafts: &[u32]) -> Result<(usize, u32)> {
        let (sampling, t, n) = (row.sampling, 1 + drafts.len(), self.shape.vocab);
        self.gpu.sync()?;
        self.check_cpu()?;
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
        let slots = &self.drafting().slots;
        ensure!((1..=slots.count).contains(&n), "cannot keep {n} tokens of a pass");
        if slots.pieces.is_empty() {
            return Ok(());
        }
        self.run(Work::Keep { stream: s, n }, || {
            let pieces = self.state.changing(s);
            pieces.iter().zip(&slots.pieces).try_for_each(|(&(state, size), copies)| {
                self.gpu.copy(state, copies.at((n - 1) * size), size)
            })
        })
    }
}
