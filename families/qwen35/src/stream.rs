//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! Most of a stream's state is per position, and a prefix of it stays valid. The recurrent part cannot be rewound, so a
//! copy of it is kept after each prompt. A later prompt goes on from the last token, if it starts with everything read
//! so far, or from that copy: in a chat the last answer often comes back a little different from how it was written.

use anyhow::{Context, Result, ensure};
use monopoly_core::sampling::sample_allowed;
use monopoly_cuda::DevBuf;
use monopoly_runtime::{Begun, Drafted, Input, Model, Pace, Rarity, Row};

use crate::engine::{Engine, Work};
use crate::pass::Tokens;

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// The pass over that one and so many drafts after it has been started; 0: none.
    pub started: usize,
    /// The copy to come back to, and how many of the tokens it is after; 0: none.
    copy: Option<DevBuf>,
    copied: usize,
    pub drafted: Drafted,
    pub rarity: Rarity,
    pub pace: Pace,
}

impl Engine {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        self.settle(stream)?;
        let state = &mut self.streams[stream];
        state.tokens.clear();
        (state.next, state.copied) = (None, 0);
        self.leave_step();
        // positions not written yet are never read, so only the recurrent state is cleared
        self.changing(stream).into_iter().try_for_each(|(piece, bytes)| self.gpu.clear_at(piece, bytes))
    }

    /// What every token changes: the recurrent state, and what the drafting head reads with the next token.
    fn changing(&self, stream: usize) -> Vec<(u64, usize)> {
        let mut pieces = self.state.recurrent(stream);
        pieces.extend(self.drafting.as_ref().map(|_| self.before(stream)));
        pieces
    }

    /// The pieces a copy consists of: what every token changes, and the logits after the last token with the best one.
    fn copied(&self, stream: usize) -> Vec<(u64, usize)> {
        let mut pieces = self.changing(stream);
        pieces.extend([&self.logits, &self.next].map(|b| (b.ptr, b.bytes)));
        pieces
    }

    /// Keep a copy of a stream after its last token, whose logits are the last ones.
    fn save(&mut self, stream: usize) -> Result<()> {
        let pieces = self.copied(stream);
        if self.streams[stream].copy.is_none() {
            let bytes = pieces.iter().map(|&(_, bytes)| bytes).sum();
            self.streams[stream].copy = Some(self.gpu.alloc(bytes)?);
        }
        let state = &mut self.streams[stream];
        let copy = state.copy.as_ref().expect("allocated above");
        let mut offset = 0;
        for (piece, bytes) in pieces {
            self.gpu.copy(copy.at(offset), piece, bytes)?;
            offset += bytes;
        }
        state.copied = state.tokens.len();
        Ok(())
    }

    /// Back to the copy.
    fn restore(&mut self, stream: usize) -> Result<()> {
        self.leave_step();
        let state = &self.streams[stream];
        let copy = state.copy.as_ref().context("there is no copy")?;
        let mut offset = 0;
        for (piece, bytes) in self.copied(stream) {
            self.gpu.copy(piece, copy.at(offset), bytes)?;
            offset += bytes;
        }
        let n = state.copied;
        self.streams[stream].tokens.truncate(n);
        self.logits_of = Some((stream, n));
        Ok(())
    }

    /// Whether the first `n` tokens of a stream, of which there are some, are the first ones of `prompt`.
    fn agrees(&self, stream: usize, n: usize, prompt: &Input) -> bool {
        n > 0 && prompt.tokens.starts_with(&self.streams[stream].tokens[..n])
    }

    /// Whether a stream can go on from its last token to `prompt`.
    fn goes_on(&self, stream: usize, prompt: &Input) -> bool {
        let n = self.streams[stream].tokens.len();
        // with nothing left to read, the logits must be there
        self.agrees(stream, n, prompt) && (n < prompt.len() || self.logits_of == Some((stream, n)))
    }

    /// Bring a stream to a prefix of `prompt`, the longest it still knows. Returns its length.
    fn rewind(&mut self, stream: usize, prompt: &Input) -> Result<usize> {
        let copied = self.streams[stream].copied;
        if self.goes_on(stream, prompt) {
            return Ok(self.streams[stream].tokens.len());
        }
        if self.agrees(stream, copied, prompt) {
            self.restore(stream)?;
            return Ok(copied);
        }
        self.reset(stream)?;
        Ok(0)
    }

    fn try_begin(
        &mut self,
        row: Row,
        prompt: &Input,
        keep: bool,
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Begun>> {
        let s = row.stream;
        let reused = self.rewind(s, prompt)?;
        if reused < prompt.len() && !self.prefill(s, &prompt.tokens[reused..], &mut |n| reading(reused + n))? {
            return Ok(None);
        }
        if keep && self.streams[s].copied != prompt.len() {
            self.save(s)?;
        }
        let token = self.choose(s, row.sampling, row.allowed)?;
        let stream = &mut self.streams[s];
        stream.next = Some(token);
        stream.rarity = Rarity::of(&stream.tokens, self.cfg.n_vocab);
        stream.rarity.add(token);
        Ok(Some(Begun { reused, token }))
    }

    /// One token of several streams in one pass.
    fn step_together(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        let t = rows.len();
        self.leave_step();
        let (mut table, mut tokens) = (Vec::with_capacity(2 * t), Vec::with_capacity(t));
        for row in rows {
            let stream = &mut self.streams[row.stream];
            table.extend([row.stream as i32, stream.tokens.len() as i32]);
            let next = stream.next.take().expect("no token to read");
            stream.tokens.push(next);
            tokens.push(next);
        }
        let (short, gpu, n) = (&self.short, &self.gpu, self.cfg.n_vocab);
        let logits = |i: usize| short.logits.at(i * n * 4);
        gpu.write(short.rows.ptr, &table)?;
        gpu.write(short.scratch.tokens.ptr, &tokens)?;
        self.run(Work::Together(t), || {
            let pass = self.pass(&short.scratch, t, Tokens::OfStreams(&short.rows));
            pass.layers()?;
            pass.all_logits(short.logits.ptr)?;
            self.best_of_rows(t)
        })?;

        for (i, row) in rows.iter().enumerate() {
            if self.drafting.is_some() {
                let (before, size) = self.before(row.stream);
                gpu.copy(before, short.scratch.x.at(i * size), size)?;
            }
            let history = &self.streams[row.stream].tokens;
            if row.allowed.is_none() && !row.sampling.is_greedy() {
                self.sampler.draw(gpu, logits(i), n, row.sampling, history, short.next.at(i * 4), 0)?;
            }
        }
        let mut chosen: Vec<u32> = gpu.read(short.next.ptr, t)?;
        for (i, row) in rows.iter().enumerate() {
            if let Some(allowed) = row.allowed {
                let history = &self.streams[row.stream].tokens;
                chosen[i] = sample_allowed(&mut gpu.read(logits(i), n)?, row.sampling, history, allowed);
            }
        }
        for (i, (row, token)) in rows.iter().zip(chosen).enumerate() {
            let stream = &mut self.streams[row.stream];
            stream.next = Some(token);
            stream.rarity.add(token);
            each(i, token);
        }
        Ok(())
    }
}

impl Model for Engine {
    fn warm(&mut self) -> Result<bool> {
        Ok(false)
    }

    fn streams(&self) -> usize {
        self.streams.len()
    }

    fn context(&self) -> usize {
        self.state.positions
    }

    fn tokens(&self, stream: usize) -> &[u32] {
        &self.streams[stream].tokens
    }

    fn reusable(&self, stream: usize, prompt: &Input) -> usize {
        let state = &self.streams[stream];
        if self.goes_on(stream, prompt) {
            return state.tokens.len();
        }
        if self.agrees(stream, state.copied, prompt) { state.copied } else { 0 }
    }

    fn begin(
        &mut self,
        row: Row,
        prompt: &Input,
        keep: bool,
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Begun>> {
        let s = row.stream;
        ensure!(s < self.streams.len(), "there is no stream {s}");
        ensure!(!prompt.is_empty(), "an empty prompt");
        ensure!(prompt.images.is_empty(), "this model was loaded without images");
        let context = self.state.positions;
        ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
        self.settle(s)?;
        self.streams[s].next = None;
        self.try_begin(row, prompt, keep, reading)
    }

    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        for (i, row) in rows.iter().enumerate() {
            let s = row.stream;
            ensure!(rows[..i].iter().all(|r| r.stream != s), "stream {s} twice in a pass");
            let next = self.streams.get(s).and_then(|s| s.next).with_context(|| format!("stream {s} has no prompt"))?;
            self.check(s, &[next])?;
        }
        // a pass that has been started goes first
        if let Some(s) = self.streams.iter().position(|s| s.started > 0) {
            if let Some(i) = rows.iter().position(|r| r.stream == s) {
                return self.step_drafted(&rows[i], rows.len() == 1, &mut |token| each(i, token));
            }
            self.settle(s)?;
        }
        let [row] = rows else {
            if rows.is_empty() {
                return Ok(());
            }
            if !self.drafts_pay(rows) {
                return self.step_together(rows, each);
            }
            let mut rows = rows.iter().enumerate();
            return rows.try_for_each(|(i, row)| self.step_drafted(row, false, &mut |token| each(i, token)));
        };
        if self.can_draft(row) {
            return self.step_drafted(row, true, &mut |token| each(0, token));
        }
        let next = self.streams[row.stream].next.take().expect("checked above");
        self.step(row.stream, next)?;
        let token = self.choose(row.stream, row.sampling, row.allowed)?;
        let stream = &mut self.streams[row.stream];
        stream.next = Some(token);
        stream.rarity.add(token);
        each(0, token);
        Ok(())
    }

    fn drafted(&mut self, stream: usize) -> Drafted {
        std::mem::take(&mut self.streams[stream].drafted)
    }
}
