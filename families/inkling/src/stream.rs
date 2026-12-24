//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! What the convolutions keep cannot be rewound, so a copy of it is made after each prompt. A later prompt goes on from
//! the last token, if it starts with everything read so far, or from that copy: in a chat the last answer often comes
//! back a little different from how it was written. The layers with a window forget what is far back, so the copy is of
//! no use any more once too much has been read after it.

use anyhow::{Context, Result, ensure};
use beetle_core::sampling::sample_allowed;
use beetle_cuda::DevBuf;
use beetle_runtime::{Begun, Drafted, Input, Model, Rarity, Row, Span};

use crate::draft::MAX_DRAFT;
use crate::engine::{Engine, Work};

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The images among them. When reading was stopped, some can be past the last token.
    images: Vec<Span>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// The copy to come back to, and how many of the tokens it is after; 0: none.
    copy: Option<DevBuf>,
    copied: usize,
    /// What came of the guesses since the last time that was asked for.
    pub drafted: Drafted,
    /// How common the last tokens are.
    pub rarity: Rarity,
}

impl Engine {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        let state = &mut self.streams[stream];
        state.tokens.clear();
        state.images.clear();
        (state.next, state.copied) = (None, 0);
        self.leave_step();
        // positions not written yet are never read
        for cache in &self.state.caches {
            self.gpu.clear_at(cache.convs.of(stream), cache.convs.part)?;
        }
        Ok(())
    }

    /// The pieces a copy consists of: what the convolutions keep, and the logits after the last token with the best
    /// one.
    fn copied(&self, stream: usize) -> Vec<(u64, usize)> {
        let convs = self.state.caches.iter().map(|cache| (cache.convs.of(stream), cache.convs.part));
        convs.chain([&self.single.logits, &self.next].map(|b| (b.ptr, b.bytes))).collect()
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
        self.drafting.as_ref().map_or(Ok(()), |d| d.drafter.save(&self.gpu, stream))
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
        if let Some(d) = &self.drafting {
            d.drafter.restore(&self.gpu, stream)?;
        }
        let n = state.copied;
        self.streams[stream].tokens.truncate(n);
        self.logits_of = Some((stream, n));
        Ok(())
    }

    /// Whether a stream can go on from its last token to `prompt`.
    fn goes_on(&self, stream: usize, prompt: &Input) -> bool {
        let Stream { tokens, images, .. } = &self.streams[stream];
        let n = tokens.len();
        // with nothing left to read, the logits must be there
        let ready = n < prompt.len() || self.logits_of == Some((stream, n));
        n > 0 && ready && prompt.starts_with(tokens, images)
    }

    /// Whether it can go on from its copy.
    fn comes_back(&self, stream: usize, prompt: &Input) -> bool {
        let Stream { tokens, images, copied, .. } = &self.streams[stream];
        let kept = *copied > 0 && tokens.len() - copied <= self.stays();
        kept && prompt.starts_with(&tokens[..*copied], images)
    }

    /// How many tokens can be read after a copy before it is of no use.
    fn stays(&self) -> usize {
        let model = self.state.stays(&self.cfg);
        // guesses that were taken back have overwritten something too
        self.drafting.as_ref().map_or(model, |d| model.saturating_sub(MAX_DRAFT).min(d.drafter.stays()))
    }

    /// One token of several streams in one pass.
    fn step_together(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        let t = rows.len();
        self.leave_step();
        let mut table = Vec::with_capacity(2 * t);
        let mut tokens = Vec::with_capacity(t);
        for row in rows {
            let stream = &mut self.streams[row.stream];
            table.extend([row.stream as i32, stream.tokens.len() as i32]);
            let next = stream.next.take().expect("no token to read");
            stream.tokens.push(next);
            tokens.push(next);
        }
        let (b, gpu, n) = (&self.together, &self.gpu, self.cfg.n_tokens);
        let logits = |i: usize| b.logits.at(i * self.cfg.n_vocab * 4);
        gpu.write(b.rows.ptr, &table)?;
        self.room.set(gpu, &tokens, 0)?;
        self.run(Work::Together(t), || {
            let pass = self.pass(0, t, Some(b.rows.ptr));
            pass.run()?;
            self.logits_after(&pass, b.logits.ptr)?;
            (0..t).try_for_each(|i| self.sampler.greedy(gpu, logits(i), n, b.next.at(i * 4), None))
        })?;
        if self.drafting.is_some() {
            for (i, &Row { stream, .. }) in rows.iter().enumerate() {
                self.run(Work::Remember { row: i, stream }, || self.remember(stream, b.rows.at(i * 8), i, 1))?;
            }
        }
        for (i, row) in rows.iter().enumerate() {
            let history = &self.streams[row.stream].tokens;
            let best = row.sampling.is_greedy() && row.sampling.penalized(history).is_empty();
            if row.allowed.is_none() && !(best && row.sampling.ban.is_none()) {
                self.sampler.draw(gpu, logits(i), n, row.sampling, history, b.next.at(i * 4), 0)?;
            }
        }
        let mut chosen: Vec<u32> = gpu.read(b.next.ptr, t)?;
        self.check_cpu()?;
        for (i, row) in rows.iter().enumerate() {
            if let Some(allowed) = row.allowed {
                let history = &self.streams[row.stream].tokens;
                chosen[i] = sample_allowed(&mut gpu.read(logits(i), n)?, row.sampling, history, allowed);
            }
        }
        for (i, (row, token)) in rows.iter().zip(chosen).enumerate() {
            let stream = &mut self.streams[row.stream];
            stream.rarity.add(token);
            stream.next = Some(token);
            each(i, token);
        }
        Ok(())
    }
}

impl Model for Engine {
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
        if self.comes_back(stream, prompt) { state.copied } else { 0 }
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
        prompt.check_images(self.images().into())?;
        // the last token is read in a step, which takes no embeddings
        let end = prompt.spans().last().map_or(0, |image| image.end());
        ensure!(end < prompt.len(), "there is nothing after the last image");
        let context = self.state.positions;
        ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
        self.streams[s].next = None;
        let reused = self.reusable(s, prompt);
        if reused == 0 {
            self.reset(s)?;
        } else if reused < self.streams[s].tokens.len() || !self.goes_on(s, prompt) {
            self.restore(s)?;
        }
        let rest = &prompt.tokens[reused..];
        self.streams[s].images = prompt.spans().collect();
        if !rest.is_empty() {
            let images = self.encode_images(&prompt.images, reused)?;
            if !self.prefill_with(s, rest, &images, &mut |n| reading(reused + n))? {
                return Ok(None);
            }
        }
        if keep && self.streams[s].copied != prompt.len() {
            self.save(s)?;
        }
        let token = self.choose(s, row.sampling, row.allowed)?;
        let stream = &mut self.streams[s];
        stream.rarity = Rarity::of(&stream.tokens, self.cfg.n_tokens);
        stream.rarity.add(token);
        stream.next = Some(token);
        Ok(Some(Begun { reused, token }))
    }

    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        for (i, row) in rows.iter().enumerate() {
            let s = row.stream;
            ensure!(rows[..i].iter().all(|r| r.stream != s), "stream {s} twice in a pass");
            let next = self.streams.get(s).and_then(|s| s.next).with_context(|| format!("stream {s} has no prompt"))?;
            self.check(s, &[next])?;
        }
        let [row] = rows else { return self.step_together(rows, each) };
        let k = self.drafts_for(row);
        if k > 0 {
            return self.step_drafted(row, k, &mut |token| each(0, token));
        }
        let next = self.streams[row.stream].next.take().expect("checked above");
        self.step(row.stream, next)?;
        let token = self.choose(row.stream, row.sampling, row.allowed)?;
        let stream = &mut self.streams[row.stream];
        stream.rarity.add(token);
        stream.next = Some(token);
        each(0, token);
        Ok(())
    }

    fn drafted(&mut self, stream: usize) -> Drafted {
        std::mem::take(&mut self.streams[stream].drafted)
    }
}
