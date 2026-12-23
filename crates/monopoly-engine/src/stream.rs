//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! Most of a stream's state is per position, and a prefix of it stays valid. Recurrent state cannot be rewound, and
//! windows not by much, so a copy of those is kept for each prompt. A later prompt goes on from the last token that
//! both have, if the state after it is still there, or from that copy. In a chat the last answer often comes back
//! without its reasoning, or a little different from how it was written, so the copy is of the state before the
//! reasoning starts, at the end of the prompt.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::sampling::sample_allowed;
use monopoly_core::{Gguf, Tokenizer};
use monopoly_core::gib;
use monopoly_cuda::{DevBuf, Gpu};
use monopoly_runtime::{Begun, ChatFormat, Drafted, Input, Model, Pace, Rarity, Reading, Row, Scores, Span, Spoken};
use monopoly_store::Buffered;
use monopoly_vision::Mouth;

use crate::draft::PassRows;
use crate::engine::{Engine, Work};
use crate::network::{Config, Network};
use crate::pass::Tokens;
use crate::speech::{Talk, add_moment};

/// How far from the end of a prompt the reasoning can start: what an answer without any begins with is longer.
const START: usize = 8;

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// How many there were at most since the last start or copy: later ones are gone, but can have left their traces.
    written: usize,
    /// The images among them. When reading was stopped, some can be past the last token.
    images: Vec<Span>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// The pass over that one and so many drafts after it has been started; 0: none.
    pub started: usize,
    /// The copy to come back to, and how many of the tokens it is after; 0: none.
    copy: Option<DevBuf>,
    copied: usize,
    /// What it speaks with, once it has.
    pub(crate) mouth: Option<Mouth>,
    /// The answer is spoken.
    pub(crate) talk: Option<Talk>,
    pub drafted: Drafted,
    pub rarity: Rarity,
    pub pace: Pace,
}

impl Stream {
    pub fn add(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
        self.written = self.written.max(self.tokens.len());
    }

    /// A moment of speech with these codes is read next.
    pub(crate) fn hear(&mut self, codes: &[u16]) {
        add_moment(&mut self.images, self.tokens.len(), codes);
    }
}

impl<N: Network> Engine<N> {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        self.settle(stream)?;
        let state = &mut self.streams[stream];
        state.tokens.clear();
        (state.next, state.copied, state.written) = (None, 0, 0);
        if !std::mem::take(&mut state.images).is_empty() {
            N::place_images(&self.gpu, &self.state, stream, &[])?;
        }
        self.leave_step();
        // positions not written yet are never read, so only the recurrent state is cleared
        self.state.all_changing(stream).into_iter().try_for_each(|(piece, bytes)| self.gpu.clear_at(piece, bytes))
    }

    /// The pieces a copy consists of: what later tokens overwrite, and the logits after the last token with the best
    /// one and what they are made from.
    fn copied(&self, stream: usize) -> Vec<(u64, usize)> {
        let mut pieces = self.state.overwritten(stream);
        pieces.extend([&self.logits, &self.next].into_iter().chain(&self.hidden).map(|b| (b.ptr, b.bytes)));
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
        self.streams[stream].written = n;
        self.logits_of = Some((stream, n));
        Ok(())
    }

    /// Whether the first `n` tokens of a stream, of which there are some, are the first ones of `prompt`.
    fn agrees(&self, stream: usize, n: usize, prompt: &Input) -> bool {
        let Stream { tokens, images, .. } = &self.streams[stream];
        n > 0 && prompt.starts_with(&tokens[..n], images)
    }

    /// How many of the tokens a stream has it can go on from to `prompt`.
    fn kept(&self, stream: usize, prompt: &Input) -> usize {
        let Stream { tokens, images, written, .. } = &self.streams[stream];
        let n = tokens.len();
        // with nothing left to read, the logits must be there
        if self.agrees(stream, n, prompt) && (n < prompt.len() || self.logits_of == Some((stream, n))) {
            return n;
        }
        let same = tokens.iter().zip(&prompt.tokens).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        // up to the first image that is not the same in both
        let ends = |known: &[Span], others: &[Span]| known.iter().find(|i| !others.contains(i)).map_or(same, |i| i.first);
        let theirs: Vec<Span> = prompt.spans().collect();
        let same = same.min(ends(images, &theirs)).min(ends(&theirs, images));
        if self.state.holds(*written, same) { same } else { 0 }
    }

    /// How many tokens of a prompt the ones that go on from it will have too.
    fn stays(&self, prompt: &Input) -> usize {
        let tokens = &prompt.tokens;
        let from = tokens.len().saturating_sub(START).max(1);
        let think = (from..tokens.len()).rfind(|&i| Some(tokens[i]) == self.think);
        think.unwrap_or(tokens.len())
    }

    /// Bring a stream to a prefix of `prompt`, the longest it still knows. Returns its length.
    fn rewind(&mut self, stream: usize, prompt: &Input) -> Result<usize> {
        let (copied, kept) = (self.streams[stream].copied, self.kept(stream, prompt));
        if self.agrees(stream, copied, prompt) && copied > kept {
            self.restore(stream)?;
            return Ok(copied);
        }
        if kept > 0 {
            if kept < self.streams[stream].tokens.len() {
                self.leave_step();
                self.streams[stream].tokens.truncate(kept);
            }
            return Ok(kept);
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
        let images: Vec<Span> = prompt.spans().collect();
        if self.streams[s].images != images {
            N::place_images(&self.gpu, &self.state, s, &images)?;
            self.streams[s].images = images;
        }
        if reused < prompt.len() {
            let rows = self.encode_images(&prompt.images, reused)?;
            let stays = if keep { self.stays(prompt) } else { prompt.len() };
            for part in [reused..stays, reused.max(stays)..prompt.len()] {
                let first = part.start;
                if part.is_empty() {
                    continue;
                }
                if !self.prefill_with(s, &prompt.tokens[part], &rows, &mut |n| reading(first + n))? {
                    return Ok(None);
                }
                if keep && self.streams[s].tokens.len() == stays {
                    self.save(s)?;
                }
            }
        }
        self.begin_speech(&row)?;
        let token = self.next_of(&row)?;
        let stream = &mut self.streams[s];
        stream.next = Some(token);
        stream.rarity = Rarity::of(&stream.tokens, self.shape.vocab);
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
            stream.add(&[next]);
            tokens.push(next);
        }
        let (short, gpu, n) = (&self.short, &self.gpu, self.shape.vocab);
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
            if let Some(d) = &self.drafting {
                let position = short.rows.at((2 * i + 1) * 4);
                d.drafter.after(self, row.stream, PassRows { b: &short.scratch, first: i, n: 1, position })?;
            }
            let history = &self.streams[row.stream].tokens;
            if row.allowed.is_none() && !row.sampling.is_greedy() {
                self.sampler.draw(gpu, logits(i), n, row.sampling, history, short.next.at(i * 4), 0)?;
            }
        }
        let mut chosen: Vec<u32> = gpu.read(short.next.ptr, t)?;
        self.check_cpu()?;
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

impl<N: Network> Model for Engine<N> {
    fn warm(&mut self) -> Result<bool> {
        self.disk.as_ref().map_or(Ok(false), Buffered::warm)
    }

    fn streams(&self) -> usize {
        self.streams.len()
    }

    fn context(&self) -> usize {
        self.state.rooms.positions
    }

    fn tokens(&self, stream: usize) -> &[u32] {
        &self.streams[stream].tokens
    }

    fn reusable(&self, stream: usize, prompt: &Input) -> usize {
        let copied = self.streams[stream].copied;
        self.kept(stream, prompt).max(if self.agrees(stream, copied, prompt) { copied } else { 0 })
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
        ensure!(!self.config().both_ways(), "this model answers questions and writes nothing");
        ensure!(!prompt.is_empty(), "an empty prompt");
        let context = self.state.rooms.positions;
        ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
        prompt.check_images(self.readers())?;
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
            // those that speak go one after the other
            let speaks = |i: &usize| self.streams[rows[*i].stream].talk.is_some();
            let (aloud, others): (Vec<usize>, Vec<usize>) = (0..rows.len()).partition(speaks);
            if !aloud.is_empty() {
                for i in aloud {
                    self.decode(&rows[i..=i], &mut |_, token| each(i, token))?;
                }
                let rows: Vec<Row> = others.iter().map(|&i| rows[i]).collect();
                return self.decode(&rows, &mut |i, token| each(others[i], token));
            }
            if !self.drafts_pay(rows) {
                return self.step_together(rows, each);
            }
            let mut rows = rows.iter().enumerate();
            return rows.try_for_each(|(i, row)| self.step_drafted(row, false, &mut |token| each(i, token)));
        };
        if self.streams[row.stream].talk.is_none() && self.can_draft(row) {
            return self.step_drafted(row, true, &mut |token| each(0, token));
        }
        self.read_next(row.stream)?;
        let token = self.next_of(row)?;
        let stream = &mut self.streams[row.stream];
        stream.next = Some(token);
        stream.rarity.add(token);
        each(0, token);
        Ok(())
    }

    fn decide(&mut self, readings: &[Reading]) -> Result<Scores> {
        self.decide_all(readings)
    }

    fn spoken(&mut self, stream: usize) -> Spoken {
        self.take_spoken(stream)
    }

    fn drafted(&mut self, stream: usize) -> Drafted {
        std::mem::take(&mut self.streams[stream].drafted)
    }
}

impl<N: Network> monopoly_runtime::Engine for Engine<N> {
    fn file(&self) -> &Gguf {
        self.model()
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        self.tokenizer()
    }

    fn chat(&self) -> Result<Arc<dyn ChatFormat>> {
        self.chat()
    }

    fn gpu(&self) -> &Gpu {
        self.gpu()
    }

    fn drafts(&self) -> usize {
        self.drafts()
    }

    fn summary(&self) -> String {
        let adapter = self.adapted_by().map_or(String::new(), |name| format!(", adapted by {name}"));
        let readers = self.readers();
        let speaks = if self.marks.is_some() { ", speaks" } else { "" };
        let images = match (readers.images.is_some(), readers.sounds.is_some()) {
            (true, true) => ", takes images and sound",
            (true, false) => ", takes images",
            (false, true) => ", takes sound",
            _ => "",
        };
        let on_cpu = match self.cpu_layers() {
            0 => String::new(),
            1 => ", 1 layer on the CPU".to_owned(),
            n => format!(", {n} layers on the CPU"),
        };
        let on_disk = self.disk.as_ref().map_or(String::new(), |disk| {
            let [vram, ram] = disk.store().capacity().map(|(_, bytes)| gib(bytes));
            format!(", {vram:.1} GiB of the experts in VRAM and {ram:.1} GiB in RAM")
        });
        format!("{} KV cache{on_cpu}{on_disk}{adapter}{images}{speaks}", self.state.kv)
    }

    fn report(&mut self) -> Option<String> {
        self.disk.as_ref()?.store().report()
    }

    fn remember(&self) -> Result<()> {
        self.remember()
    }

    fn reset(&mut self, stream: usize) -> Result<()> {
        self.reset(stream)
    }

    fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>> {
        self.reset(0)?;
        if !steps {
            return self.prefill_logits(tokens);
        }
        let mut all = Vec::new();
        for &token in tokens {
            self.step(0, token)?;
            all.extend(self.logits()?);
        }
        Ok(all)
    }

    fn last_logits(&self) -> Result<Vec<f32>> {
        self.logits()
    }
}
