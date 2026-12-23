//! Questions with a fixed set of answers. A model that is made for them writes nothing: its answer is how likely it
//! finds some tokens at some places of the prompt.

use std::sync::Arc;

use anyhow::Result;
use serde_json::Value;

use crate::Input;

/// A place in a prompt where the model answers.
#[derive(Clone, Debug)]
pub struct Slot {
    /// The token after which it does.
    pub at: usize,
    /// The tokens that stand for each answer. For a model that makes its scores in another way it is the number of the
    /// score at this place.
    pub labels: Arc<[Vec<u32>]>,
}

impl Slot {
    /// The score of each answer: the best of its tokens'.
    pub fn scores(&self, logits: &[f32]) -> Vec<f32> {
        let best = |tokens: &Vec<u32>| tokens.iter().map(|&t| logits[t as usize]).fold(f32::MIN, f32::max);
        self.labels.iter().map(best).collect()
    }
}

/// A prompt and where to look for the answers. It starts with what all of its questions are about.
#[derive(Clone, Debug)]
pub struct Reading {
    pub prompt: Input,
    /// How many tokens that has; only a model that reads prompts whole can do without.
    pub shared: usize,
    /// Where each question ends. They follow each other and do not read each other. A model that reads from left to
    /// right takes one per prompt, with its slot at the end.
    pub ends: Vec<usize>,
    pub slots: Vec<Slot>,
}

/// The scores of the answers at each slot of each reading.
pub type Scores = Vec<Vec<Vec<f32>>>;

/// What a request comes to.
pub struct Asked {
    pub readings: Vec<Reading>,
    /// Makes the answers of the scores.
    pub answers: Box<dyn FnOnce(Scores) -> Value + Send>,
}

impl Asked {
    /// Tokens of all prompts.
    pub fn tokens(&self) -> usize {
        self.readings.iter().map(|r| r.prompt.len()).sum()
    }
}

/// How a family puts questions to a model that is made for them.
pub trait Decisions: Send + Sync {
    /// A request as the System One API writes it: a `state`, `questions` and maybe `images`. No prompt may have more
    /// tokens than `context`.
    fn ask(&self, request: &Value, context: usize) -> Result<Asked>;
}
