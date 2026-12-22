//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! Most of a stream's state is per position, and a prefix of it stays valid. The recurrent part cannot be rewound, so a
//! copy of it is kept after each prompt. A later prompt goes on from the last token, if it starts with everything read
//! so far, or from that copy: in a chat the last answer often comes back a little different from how it was written.

use anyhow::{Context, Result, ensure};
use monopoly_core::sampling::sample_allowed;
use monopoly_cuda::DevBuf;
use monopoly_runtime::{Begun, Drafted, ImageReader, Input, Model, Placed, Row};

use crate::draft::Rarity;
use crate::engine::{Engine, Work};
use crate::pass::Tokens;
use crate::vision::Span;

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The images among them. When reading was stopped, some can be past the last token.
    images: Vec<Span>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// Drafts after that one; the pass over them all has been started.
    pub drafts: Option<Vec<u32>>,
    /// The copy to come back to, and how many of the tokens it is after; 0: none.
    copy: Option<DevBuf>,
    copied: usize,
    pub drafted: Drafted,
    pub rarity: Rarity,
}

fn spans(prompt: &Input) -> impl Iterator<Item = Span> {
    prompt.images.iter().map(|Placed { first, image }| Span {
        first: *first,
        columns: image.columns,
        rows: image.rows,
        hash: image.hash,
    })
}

impl Engine {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        self.settle(stream)?;
        let state = &mut self.streams[stream];
        state.tokens.clear();
        (state.next, state.copied) = (None, 0);
        if !std::mem::take(&mut state.images).is_empty() {
            self.state.place_images(&self.gpu, &self.cfg, stream, &[])?;
        }
        self.leave_step();
        // positions not written yet are never read, so only the recurrent state is cleared
        for (piece, bytes) in self.state.recurrent(&self.cfg, stream, false) {
            self.gpu.clear_at(piece, bytes)?;
        }
        Ok(())
    }

    /// The pieces a copy consists of: the recurrent state, and the logits after the last token with the best one.
    fn copied(&self, stream: usize) -> Vec<(u64, usize)> {
        let mut pieces = self.state.recurrent(&self.cfg, stream, false);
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
        let Stream { tokens, images, .. } = &self.streams[stream];
        // the tokens of all images are the same
        let known = images.iter().copied().filter(|image| image.first < n);
        n > 0 && prompt.tokens.starts_with(&tokens[..n]) && known.eq(spans(prompt).filter(|image| image.first < n))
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

    /// Whether the images of a prompt are where it says.
    fn check_images(&self, prompt: &Input) -> Result<()> {
        if prompt.images.is_empty() {
            return Ok(());
        }
        let reader = self.images().context("the model was loaded without its image encoder")?;
        let mut end = 0;
        for image in spans(prompt) {
            let tokens = prompt.tokens.get(image.first..image.end());
            let placeholders = |tokens: &[u32]| tokens.iter().all(|&t| t == reader.placeholder());
            let ok = image.first >= end && image.end() > image.first && tokens.is_some_and(placeholders);
            ensure!(ok, "there are no places for the image at token {}", image.first);
            end = image.end();
        }
        Ok(())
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
        let (short, gpu, n) = (&self.short, &self.gpu, self.cfg.n_vocab);
        gpu.write(short.rows.ptr, &table)?;
        gpu.write(short.scratch.tokens.ptr, &tokens)?;
        let pass = || self.pass(&short.scratch, t, Tokens::OfStreams(&short.rows));
        self.run(Work::TogetherStart(t), || pass().before_engram())?;
        let last = rows.iter().map(|row| {
            let tokens = &self.streams[row.stream].tokens[..];
            (tokens, tokens.len() - 1)
        });
        self.write_engram(&short.scratch, last)?;
        self.run(Work::TogetherEnd(t), || {
            pass().after_engram()?;
            pass().all_logits(short.logits.ptr)?;
            self.best_of_rows(t)
        })?;

        let logits = |i: usize| short.logits.at(i * n * 4);
        for (i, row) in rows.iter().enumerate() {
            if self.drafting.is_some() {
                let (residual, size) = self.residual(row.stream);
                gpu.copy(residual, short.scratch.h.at(i * size), size)?;
            }
            if row.allowed.is_none() && !row.sampling.is_greedy() {
                let history = &self.streams[row.stream].tokens;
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
        let context = self.state.positions;
        ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
        self.check_images(prompt)?;
        self.settle(s)?;
        self.streams[s].next = None;
        let reused = self.rewind(s, prompt)?;
        let images: Vec<Span> = spans(prompt).collect();
        if self.streams[s].images != images {
            self.state.place_images(&self.gpu, &self.cfg, s, &images)?;
            self.streams[s].images = images;
        }
        if reused < prompt.len() {
            let rows = self.encode_images(&prompt.images, reused)?;
            if !self.prefill_with(s, &prompt.tokens[reused..], &rows, &mut |n| reading(reused + n))? {
                return Ok(None);
            }
        }
        if keep && self.streams[s].copied != prompt.len() {
            self.save(s)?;
        }
        let token = self.choose(s, row.sampling, row.allowed)?;
        self.check_experts()?;
        let stream = &mut self.streams[s];
        stream.next = Some(token);
        stream.rarity = Rarity::of(&stream.tokens, self.cfg.n_vocab);
        stream.rarity.add(token);
        Ok(Some(Begun { reused, token }))
    }

    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        for (i, row) in rows.iter().enumerate() {
            let s = row.stream;
            ensure!(rows[..i].iter().all(|r| r.stream != s), "stream {s} twice in a pass");
            let next = self.streams.get(s).and_then(|s| s.next).with_context(|| format!("stream {s} has no prompt"))?;
            self.check(s, &[next])?;
        }
        // a pass that has been started goes first
        if let Some(s) = self.streams.iter().position(|s| s.drafts.is_some()) {
            if let Some(i) = rows.iter().position(|r| r.stream == s) {
                self.step_drafted(&rows[i], rows.len() == 1, &mut |token| each(i, token))?;
                return self.check_experts();
            }
            self.settle(s)?;
        }
        if rows.len() > 1 && self.batches {
            self.step_together(rows, each)?;
            return self.check_experts();
        }
        for (i, row) in rows.iter().enumerate() {
            if self.can_draft(row) {
                self.step_drafted(row, rows.len() == 1, &mut |token| each(i, token))?;
                continue;
            }
            let next = self.streams[row.stream].next.take().expect("checked above");
            self.step(row.stream, next)?;
            let token = self.choose(row.stream, row.sampling, row.allowed)?;
            self.streams[row.stream].next = Some(token);
            each(i, token);
        }
        self.check_experts()
    }

    fn drafted(&mut self, stream: usize) -> Drafted {
        std::mem::take(&mut self.streams[stream].drafted)
    }
}
