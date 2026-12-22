//! A drafter that guesses one token at a time: a head on the model that reads a token together with what the model, or
//! the head itself, computed for the token before it.

use anyhow::Result;
use monopoly_cuda::DevBuf;

use crate::draft::Drafter;
use crate::engine::{Engine, Work};
use crate::network::Network;
use crate::pass::{Pass, Tokens};
use crate::state::Scratch;

/// The head's own part of it.
pub trait Head<N: Network> {
    /// Take the tokens of `pass` through the head. It reads each with the output at the token before it: `before` for
    /// the first, and then the rows of `states`, which can be `b.x`.
    fn pass(&self, pass: &Pass<N>, before: u64, states: u64) -> Result<()>;

    /// After `pass`: the logits of the first `vocabulary` tokens after the last one, and in the first row of `b.x`
    /// what the head reads with the token after that.
    fn logits(&self, pass: &Pass<N>, vocabulary: usize, logits: u64) -> Result<()>;
}

/// The last of `State::drafter` is what the head reads with the next token.
pub struct Chain<H> {
    pub head: H,
    /// The logits of the drafts.
    pub logits: DevBuf,
}

impl<H> Chain<H> {
    /// Where the output at a stream's last token is kept, and its size.
    fn before<N: Network>(&self, e: &Engine<N>, stream: usize) -> (u64, usize) {
        let before = &e.state().drafter.last().expect("a head keeps the output before a token").all;
        (before.of(stream), before.part)
    }
}

impl<N: Network, H: Head<N>> Drafter<N> for Chain<H> {
    fn read(&self, e: &Engine<N>, stream: usize, pass: &Pass<N>) -> Result<()> {
        // the last output is for the next token, and has to be out of the way before the head's own
        let (before, size) = self.before(e, stream);
        let (gpu, kept) = (e.gpu(), e.single().x.ptr);
        gpu.copy(kept, pass.b.x.at((pass.t - 1) * size), size)?;
        self.head.pass(pass, before, pass.b.x.ptr)?;
        gpu.copy(before, kept, size)
    }

    fn after(&self, e: &Engine<N>, stream: usize, b: &Scratch, first: usize, n: usize) -> Result<()> {
        let (before, size) = self.before(e, stream);
        e.gpu().copy(before, b.x.at((first + n - 1) * size), size)
    }

    fn draft(&self, e: &Engine<N>, s: usize, rows: &[u32], n: usize, fresh: bool) -> Result<()> {
        let (b, one, gpu) = (&e.short().scratch, e.single(), e.gpu());
        let (before, size) = self.before(e, s);
        if fresh {
            gpu.copy(b.x.ptr, before, size)?;
        }
        let (t, next) = (rows.len(), e.read(s).len());
        gpu.write(b.tokens.ptr, rows)?;
        gpu.write(b.position.ptr, &[(next + 1 - t) as i32])?;
        gpu.write(one.position.ptr, &[(next + 1) as i32])?;

        let vocabulary = e.vocabulary(s);
        let next_tokens = Tokens::Next { stream: s, first: None, slots: None };
        let choose = |pass: Pass<N>, i: usize, position: u64| {
            self.head.logits(&pass, vocabulary, self.logits.ptr)?;
            let input = Some((one.tokens.ptr, position));
            e.sampler().greedy(gpu, self.logits.ptr, vocabulary, e.drafts_at(i), input)
        };
        e.run(Work::Draft { stream: s, rows: t, vocabulary }, || {
            let pass = e.pass(b, t, next_tokens);
            self.head.pass(&pass, b.x.ptr, b.x.at(size))?;
            choose(pass, 0, 0)?;
            gpu.copy(one.x.ptr, b.x.ptr, size)
        })?;
        // from here on the head reads its own output and drafts, one at a time
        for i in 1..n {
            e.run(Work::DraftMore { stream: s, i, vocabulary }, || {
                let pass = e.pass(one, 1, next_tokens);
                self.head.pass(&pass, one.x.ptr, 0)?;
                choose(pass, i, one.position.ptr)
            })?;
        }
        Ok(())
    }
}
