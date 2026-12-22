//! What the streams do: read a prompt, reusing what they know of it, and write on, alone or together.
//!
//! Linear attention cannot be rewound, so after prompts a copy of its state is kept in RAM. A later prompt goes on from
//! the last token, if it starts with everything read so far, or from the last copy they have in common. What latent
//! attention remembers is per position, and positions that both have in common stay valid.
//!
//! The layer that drafts reads each state of the trunk with the token that follows it. So it is always behind by at
//! least one token, and the states it has not read wait. It catches up when its draft is wanted, or when the room for
//! them runs out.

use anyhow::{Context, Result, ensure};
use monopoly_runtime::{Begun, Drafted, Input, Model, Row};

use crate::engine::{Choice, Engine};
use crate::ops::SHORT;
use crate::pass::Part;

#[derive(Default)]
pub struct Stream {
    /// The tokens read.
    pub tokens: Vec<u32>,
    /// The token given last, which is not read yet.
    pub next: Option<u32>,
    /// States after the last tokens that wait in `State::waiting`.
    pub waiting: usize,
    /// Copies to come back to, each after a prefix of `tokens`.
    copies: Vec<Copy>,
    drafted: Drafted,
}

struct Copy {
    tokens: usize,
    waiting: usize,
    /// When it was last used, compared with others.
    used: u64,
    pieces: Vec<Vec<u8>>,
}

impl Engine {
    /// Start a new sequence.
    pub fn reset(&mut self, stream: usize) -> Result<()> {
        self.lose(stream);
        // positions not written yet are never read, so only the recurrent state is cleared
        for (piece, bytes) in self.state.changing(stream) {
            self.gpu.clear_at(piece, bytes)?;
        }
        Ok(())
    }

    /// What a stream knows is no longer valid.
    fn lose(&mut self, stream: usize) {
        let drafted = self.streams[stream].drafted;
        self.streams[stream] = Stream { drafted, ..Stream::default() };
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
        state.copies.push(Copy { tokens, waiting: state.waiting, used, pieces });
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
        (copy.used, state.waiting) = (used, copy.waiting);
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
        self.logits_of(s)?;
        let history = &self.streams[s].tokens;
        let choice = Choice { row: 0, sampling: row.sampling, allowed: row.allowed, history };
        let token = self.choose(&[choice])?[0];
        self.streams[s].next = Some(token);
        Ok(Some(Begun { reused, token }))
    }

    /// Drafts for those rows that can use one: after the token each stream reads next.
    fn draft(&mut self, rows: &[Row]) -> Result<Vec<Option<u32>>> {
        let mut drafts = vec![None; rows.len()];
        if self.weights.head.is_none() {
            return Ok(drafts);
        }
        let mut wanted = Vec::new();
        let (mut waiting, mut reads) = (0, rows.len());
        for (i, row) in rows.iter().enumerate() {
            let stream = &self.streams[row.stream];
            let useful = row.allowed.is_none() && row.most > 1;
            let fits = stream.tokens.len() + 2 <= self.state.shape.positions;
            if useful && fits && waiting + stream.waiting <= SHORT && reads < SHORT {
                (waiting, reads) = (waiting + stream.waiting, reads + 1);
                wanted.push(i);
            } else if stream.waiting + 1 > SHORT {
                let next = stream.next.expect("checked");
                self.read_waiting(&[(row.stream, next)])?;
            }
        }
        if !wanted.is_empty() {
            let next = |&i: &usize| (rows[i].stream, self.streams[rows[i].stream].next.expect("checked"));
            let streams: Vec<_> = wanted.iter().map(next).collect();
            let last: Vec<_> = self.read_waiting(&streams)?.iter().map(|end| end - 1).collect();
            let best = self.best_drafts(&last)?;
            wanted.iter().zip(best).for_each(|(&i, token)| drafts[i] = Some(token));
        }
        Ok(drafts)
    }

    fn try_decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        let drafts = self.draft(rows)?;
        let (mut parts, mut tokens) = (Vec::with_capacity(rows.len()), Vec::new());
        for (row, &draft) in rows.iter().zip(&drafts) {
            let stream = &mut self.streams[row.stream];
            let next = stream.next.take().expect("checked");
            let (at, first) = (stream.tokens.len(), tokens.len());
            tokens.extend([next].into_iter().chain(draft));
            stream.tokens.extend_from_slice(&tokens[first..]);
            parts.push(Part { stream: row.stream, at, row: first, n: tokens.len() - first, save: draft.is_some() });
        }
        self.read_few(&parts, &tokens)?;

        let choices = rows.iter().zip(&parts).flat_map(|(row, part)| {
            let history = &self.streams[row.stream].tokens;
            (0..part.n).map(move |i| Choice {
                row: part.row + i,
                sampling: row.sampling,
                allowed: row.allowed,
                history: &history[..part.at + i + 1],
            })
        });
        let chosen = self.choose(&choices.collect::<Vec<_>>())?;
        for (i, (part, &draft)) in parts.iter().zip(&drafts).enumerate() {
            let mut next = chosen[part.row];
            let mut read = 1;
            let more = each(i, next);
            if let Some(draft) = draft {
                let stream = &mut self.streams[part.stream];
                stream.drafted.passes += 1;
                stream.drafted.drafts += 1;
                stream.drafted.accepted += (next == draft) as usize;
                if next == draft && more {
                    (next, read) = (chosen[part.row + 1], 2);
                    each(i, next);
                } else {
                    stream.tokens.pop();
                    self.state.take_back(&self.gpu, part.stream)?;
                }
            }
            let stream = &mut self.streams[part.stream];
            stream.next = Some(next);
            stream.waiting = if self.weights.head.is_some() { stream.waiting + read } else { 1 };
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

    fn drafted(&mut self, stream: usize) -> Drafted {
        std::mem::take(&mut self.streams[stream].drafted)
    }
}
