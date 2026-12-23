//! How a family writes conversations.

use anyhow::Result;
use monopoly_core::chat::{Effort, Event, Message, Prompt};
use serde_json::Value;

use crate::{Decisions, ImageReader, Readers, SoundReader, Speaker};

/// Tokens with a meaning of their own in an answer.
#[derive(Clone, Debug)]
pub struct Markers {
    /// Opens the reasoning, in formats that have a token for it.
    pub think: Option<u32>,
    /// The model opens the reasoning itself, right at the start, or leaves it out.
    pub may_think: bool,
    /// Closes it.
    pub think_end: u32,
    /// What to write to end the reasoning early, so that the answer follows: `think_end`, and what opens the answer.
    pub close: Vec<u32>,
    /// Around the text of an answer, in formats where the model opens each part itself. In the others the prompt opens
    /// the reasoning or the answer, and the answer follows the reasoning.
    pub text: Option<Block>,
    /// Opens a tool call, in formats that have a token for it.
    pub call: Option<u32>,
    /// What the format has right before it, in formats where the token does not come first.
    pub before_call: Vec<u32>,
    /// End a turn; the first is the one the format writes.
    pub ends: Vec<u32>,
}

impl Markers {
    /// What ends the reasoning early. Without `tools` to call there is nothing but the answer to go on with, so that is
    /// opened too: a model held back from reasoning might write its thoughts where no part is open.
    pub fn closing(&self, tools: bool) -> Vec<u32> {
        let text = self.text.iter().filter(|_| !tools).flat_map(|text| &text.open);
        self.close.iter().chain(text).copied().collect()
    }
}

/// The tokens that open and close a part of an answer.
#[derive(Clone, Debug)]
pub struct Block {
    pub open: Vec<u32>,
    /// Which of `open` tells it from the other parts: the ones before it can open those too.
    pub tells: usize,
    pub close: u32,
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
    /// `open`: it was stopped in a part that has to be closed, as `AnswerParser::open` tells.
    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt;

    /// Whether this prompt opens the reasoning, in formats where `Markers::may_think` says that the model does.
    fn opened(&self, _prompt: &Prompt) -> bool {
        false
    }

    /// Reads the answer to a prompt with these tools and this effort. `opened`: as above.
    fn parser(&self, tools: &[Value], effort: Effort, opened: bool) -> Box<dyn AnswerParser>;

    fn markers(&self) -> &Markers;

    /// The ways a call of one of `tools` can start, in place of an answer.
    fn calls(&self, _tools: &[Value]) -> Vec<Vec<u32>> {
        let markers = self.markers();
        vec![markers.before_call.iter().copied().chain(markers.call).collect()]
    }

    /// How it takes images, if the model was loaded with its image encoder.
    fn images(&self) -> Option<&dyn ImageReader>;

    /// How the model takes sounds, if it does.
    fn sounds(&self) -> Option<&dyn SoundReader> {
        None
    }

    fn readers(&self) -> Readers<'_> {
        Readers { images: self.images(), sounds: self.sounds(), speech: self.speech_token() }
    }

    /// The token that stands for a moment of speech, if the model was loaded with its voice.
    fn speech_token(&self) -> Option<u32> {
        None
    }

    /// How the model is asked to speak, if it can.
    fn speaker(&self) -> Option<&dyn Speaker> {
        None
    }

    /// How it answers questions, if that is all the model does.
    fn decisions(&self) -> Option<&dyn Decisions> {
        None
    }
}

/// Reads an answer token by token.
pub trait AnswerParser: Send {
    /// The events a token completes.
    fn push(&mut self, token: u32) -> Vec<Event>;

    /// What is left of an answer that was cut off.
    fn finish(&mut self) -> Vec<Event>;

    fn thinking(&self) -> bool;

    /// Whether the answer so far is in a part that has to be closed before the next turn.
    fn open(&self) -> bool {
        self.thinking()
    }
}
