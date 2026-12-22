//! How a family writes conversations.

use anyhow::Result;
use monopoly_core::chat::{Effort, Event, Message, Prompt};
use serde_json::Value;

use crate::ImageReader;

/// Tokens with a meaning of their own in an answer.
#[derive(Clone, Debug)]
pub struct Markers {
    /// Opens the reasoning.
    pub think: u32,
    /// Closes it; the answer follows.
    pub think_end: u32,
    /// Opens a tool call.
    pub call: u32,
    /// End a turn; the first is the one the format writes.
    pub ends: Vec<u32>,
}

/// A family's chat format. Tools are function schemas as the OpenAI API writes them.
pub trait ChatFormat: Send + Sync {
    /// The efforts it knows, ascending. The functions below take only these.
    fn efforts(&self) -> &[Effort];

    /// What the model does if it is told nothing else.
    fn default_effort(&self) -> Effort;

    /// The effort of this family that comes closest to `wanted`: the next higher one, if there is one.
    fn closest_effort(&self, wanted: Effort) -> Effort {
        let known = self.efforts();
        if wanted == Effort::Off {
            return known[0];
        }
        known.iter().copied().find(|&e| e >= wanted).unwrap_or(known[known.len() - 1])
    }

    /// The prompt for the next answer in a conversation.
    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt>;

    /// The prompt that goes on after an answer the model has just written, up to but without its end token.
    /// `thinking`: it was stopped before it finished thinking.
    fn next_turn(&self, messages: &[Message], effort: Effort, thinking: bool) -> Prompt;

    /// Reads the answer to a prompt with these tools and this effort.
    fn parser(&self, tools: &[Value], effort: Effort) -> Box<dyn AnswerParser>;

    fn markers(&self) -> &Markers;

    /// How it takes images, if the model was loaded with its image encoder.
    fn images(&self) -> Option<&dyn ImageReader>;
}

/// Reads an answer token by token.
pub trait AnswerParser: Send {
    /// The events a token completes.
    fn push(&mut self, token: u32) -> Vec<Event>;

    /// What is left of an answer that was cut off.
    fn finish(&mut self) -> Vec<Event>;

    fn thinking(&self) -> bool;
}
