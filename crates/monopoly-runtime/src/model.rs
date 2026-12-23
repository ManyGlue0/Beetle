//! A loaded model, as the server and the terminal use it.

use anyhow::{Result, bail};
use monopoly_core::Sampling;

use crate::{Aloud, Input, Reading, Scores, Spoken};

/// A stream that writes, and how its next tokens are chosen.
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub stream: usize,
    pub sampling: &'a Sampling,
    /// The only tokens allowed next, a bit each.
    pub allowed: Option<&'a [u32]>,
    /// The answer is to be spoken. This counts when the prompt is read; the tokens of moments of speech only say that
    /// there is something new for `Model::spoken`.
    pub aloud: Option<Aloud>,
    /// Tokens still wanted, at least 1.
    pub most: usize,
}

/// A prompt that has been read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Begun {
    /// How many of its tokens the stream still knew.
    pub reused: usize,
    /// The token after it.
    pub token: u32,
}

/// How drafting went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drafted {
    /// Passes that checked drafts.
    pub passes: usize,
    pub drafts: usize,
    pub accepted: usize,
}

/// A loaded model with one or more streams: independent sequences of tokens, each with a context of its own.
///
/// The calls are per pass, not per layer, so that a family can run a pass however it is fastest, with drafts for
/// instance. A token that a call gives is not read yet: the next `decode` of its stream reads it.
pub trait Model {
    fn streams(&self) -> usize;

    /// Tokens each stream has room for.
    fn context(&self) -> usize;

    /// The tokens a stream has read.
    fn tokens(&self, stream: usize) -> &[u32];

    /// How many tokens of `prompt` a stream would not have to read again.
    fn reusable(&self, stream: usize, prompt: &Input) -> usize;

    /// Make `prompt` the sequence of a stream, reading only what it does not know yet, and choose the token after it.
    /// With `keep` the stream can come back to this prompt when a later one goes on differently. `reading` is called
    /// with the tokens read so far; if it returns false, reading stops and there is no result.
    fn begin(
        &mut self,
        row: Row,
        prompt: &Input,
        keep: bool,
        reading: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Begun>>;

    /// One pass: read the last chosen token of the streams in `rows`, all different, and choose the next ones. `each`
    /// gets the index of the row and the token. There can be several for a row, until it returns false for one, and
    /// none if other rows had to go first. A stream that is left out has to `begin` again before it can go on.
    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()>;

    /// Read these prompts and tell how likely their answers are, if the model is made for that
    /// (`ChatFormat::decisions`). The first stream is used for it.
    fn decide(&mut self, _readings: &[Reading]) -> Result<Scores> {
        bail!("this model writes, it does not answer questions by itself")
    }

    /// What a stream has said since this was last asked.
    fn spoken(&mut self, _stream: usize) -> Spoken {
        Spoken::default()
    }

    /// How drafting went on a stream since this was last asked.
    fn drafted(&mut self, stream: usize) -> Drafted;

    /// While there is nothing else to do: go on for a moment with loading what a model can start without. Returns
    /// whether some of that is left.
    fn warm(&mut self) -> Result<bool> {
        Ok(false)
    }
}
