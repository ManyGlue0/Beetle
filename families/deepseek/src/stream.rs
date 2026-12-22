//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! The window and the rows that are not complete yet are overwritten as a stream goes on, so after prompts a copy of
//! them is kept in RAM. A later prompt goes on from the last token, if it starts with everything read so far, or from
//! the last copy they have in common. Compressed rows are per position, and those that both have in common stay valid.

use anyhow::{Context, Result, ensure};
use monopoly_runtime::{Begun, Drafted, Input, Model, Row};

use crate::engine::{Choice, Engine};
use crate::pass::Part;

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// Copies to come back to, each after a prefix of `tokens`.
    copies: Vec<Copy>,
}

struct Copy {
    tokens: usize,
    /// When it was last used, compared with others.
    used: u64,
    pieces: Vec<Vec<u8>>,
}

impl Engine {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        self.lose(stream);
        self.state.clear(&self.gpu, stream)
    }

    /// What a stream knows is no longer valid.
    fn lose(&mut self, stream: usize) {
        self.streams[stream] = Stream::default();
    }

    /// Keep a copy of a stream after its last token.
    fn save(&mut self, stream: usize) -> Result<()> {
        let used = self.last_used() + 1;
        let tokens = self.streams[stream].tokens.len();
        if let Some(copy) = self.streams[stream].copies.iter_mut().find(|c| c.tokens == tokens) {
            copy.used = used;
            return Ok(());
        }
        if self.copies == 0 {
            return Ok(());
        }
        while self.streams.iter().map(|s| s.copies.len()).sum::<usize>() >= self.copies {
            let copies = self.streams.iter_mut().flat_map(|s| &mut s.copies);
            let oldest = copies.map(|c| c.used).min().expect("there are some");
            self.streams.iter_mut().for_each(|s| s.copies.retain(|c| c.used != oldest));
        }
        let pieces = self.state.changing(stream);
        let pieces = pieces.into_iter().map(|(piece, bytes)| self.gpu.read(piece, bytes)).collect::<Result<_>>()?;
        let state = &mut self.streams[stream];
        state.copies.push(Copy { tokens, used, pieces });
        Ok(())
    }

    fn last_used(&self) -> u64 {
        self.streams.iter().flat_map(|s| &s.copies).map(|c| c.used).max().unwrap_or(0)
    }

    /// How many tokens of `prompt` a stream has in common with it and can go on from.
    fn known(&self, stream: usize, prompt: &Input) -> usize {
        let Stream { tokens, copies, .. } = &self.streams[stream];
        let common = tokens.iter().zip(&prompt.tokens).take_while(|(a, b)| a == b).count();
        if common == tokens.len() {
            return common;
        }
        copies.iter().map(|c| c.tokens).filter(|&n| n <= common).max().unwrap_or(0)
    }

    /// Bring a stream to a prefix of `prompt`, the longest it still knows. Returns its length.
    fn rewind(&mut self, stream: usize, prompt: &Input) -> Result<usize> {
        let known = self.known(stream, prompt);
        if known == 0 {
            self.reset(stream)?;
            return Ok(0);
        }
        if known == self.streams[stream].tokens.len() {
            return Ok(known);
        }
        let used = self.last_used() + 1;
        let pieces = self.state.changing(stream);
        let state = &mut self.streams[stream];
        state.tokens.truncate(known);
        // the others are after tokens that differ
        state.copies.retain(|c| c.tokens <= known);
        let copy = state.copies.iter_mut().find(|c| c.tokens == known).context("there is no copy")?;
        copy.used = used;
        for ((piece, _), data) in pieces.into_iter().zip(&copy.pieces) {
            self.gpu.write(piece, data)?;
        }
        Ok(known)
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
        if keep {
            self.save(s)?;
        }
        self.logits_of(&[s])?;
        let history = &self.streams[s].tokens;
        let choice = Choice { row: 0, sampling: row.sampling, allowed: row.allowed, history };
        let token = self.choose(&[choice])?[0];
        self.streams[s].next = Some(token);
        Ok(Some(Begun { reused, token }))
    }

    fn try_decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        let (mut parts, mut tokens) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for (i, row) in rows.iter().enumerate() {
            let stream = &mut self.streams[row.stream];
            let next = stream.next.take().expect("checked");
            parts.push(Part { stream: row.stream, at: stream.tokens.len(), row: i, n: 1 });
            stream.tokens.push(next);
            tokens.push(next);
        }
        self.read(&parts, &tokens)?;
        self.logits_of(&rows.iter().map(|row| row.stream).collect::<Vec<_>>())?;

        let choices = rows.iter().enumerate().map(|(i, row)| Choice {
            row: i,
            sampling: row.sampling,
            allowed: row.allowed,
            history: &self.streams[row.stream].tokens,
        });
        let chosen = self.choose(&choices.collect::<Vec<_>>())?;
        for (i, (row, &next)) in rows.iter().zip(&chosen).enumerate() {
            self.streams[row.stream].next = Some(next);
            each(i, next);
        }
        Ok(())
    }
}

impl Model for Engine {
    fn warm(&mut self) -> Result<bool> {
        self.warm()
    }

    fn streams(&self) -> usize {
        self.streams.len()
    }

    fn context(&self) -> usize {
        self.state.shape.positions
    }

    fn tokens(&self, stream: usize) -> &[u32] {
        &self.streams[stream].tokens
    }

    fn reusable(&self, stream: usize, prompt: &Input) -> usize {
        self.known(stream, prompt)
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
        ensure!(prompt.images.is_empty(), "this model takes no images");
        let context = self.state.shape.positions;
        ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
        self.streams[s].next = None;
        // a pass that stopped halfway leaves some layers a token further than others
        self.try_begin(row, prompt, keep, reading).inspect_err(|_| self.lose(s))
    }

    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        for (i, row) in rows.iter().enumerate() {
            let s = row.stream;
            ensure!(rows[..i].iter().all(|r| r.stream != s), "stream {s} twice in a pass");
            let next = self.streams.get(s).and_then(|s| s.next).with_context(|| format!("stream {s} has no prompt"))?;
            self.check(s, &[next])?;
        }
        if rows.is_empty() {
            return Ok(());
        }
        self.try_decode(rows, each).inspect_err(|_| rows.iter().for_each(|row| self.lose(row.stream)))
    }

    fn drafted(&mut self, _: usize) -> Drafted {
        Drafted::default()
    }
}
