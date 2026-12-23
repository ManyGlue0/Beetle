//! The chat format of Gemma 4, as the templates in its GGUF files write it:
//!
//! ```text
//! <bos><|turn>system
//! [<|think|>
//! ]TEXT[<|tool>declaration:...<tool|>]<turn|>
//! <|turn>user
//! TEXT<turn|>
//! <|turn>model
//! [<|channel>thought
//! REASONING
//! <channel|>]TEXT[<|tool_call>call:...<tool_call|>]<turn|>
//! ```
//!
//! The model waits for the results of its calls by writing `<|tool_response>`. They follow in the same turn,
//! `<|tool_response>response:...<tool_response|>`, and the model goes on after them. It opens its reasoning itself, but
//! after a result the prompt does. The larger models are given an empty one if they are not to reason.
//!
//! An image is `<|image><|image|>...<image|>`.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::chat::{Effort, Event, Marks, Message, Prompt, Role, in_call_order};
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{AnswerParser, CallForm, ChatFormat, ImageReader, Markers, SoundReader, TagParser};
use monopoly_vision::{Listener, Reader, Viewer, Words};
use serde_json::Value;

use crate::calls;

/// What stands for a part of an image.
pub const IMAGE_TOKEN: &str = "<|image|>";
/// What stands for a part of a sound.
pub const SOUND_TOKEN: &str = "<|audio|>";
/// What a video becomes says itself where each image starts and ends.
const MARKS: Marks =
    Marks { image: "<|image><|image|><image|>", sound: "<|audio><|audio|><audio|>", video: IMAGE_TOKEN, speech: "" };
/// The time in minutes and seconds before each frame.
const FRAMES: Words = Words { before: |i, [at, _]| before_frame(i, at as usize), after: "<image|>" };
const THINK: &str = "<|channel>";
const THINK_END: &str = "<channel|>";
/// What the model writes after `THINK`.
const CHANNEL: &str = "thought";
const END: &str = "<turn|>";
const RESULT: &str = "<|tool_response>";
const MODEL: &str = "<|turn>model\n";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    call_end: u32,
    images: Option<Viewer>,
    sounds: Option<Listener>,
    /// The prompt has an empty reasoning if there is to be none.
    closes: bool,
}

impl Chat {
    /// `images` and `sounds`: how the model takes them, if it does.
    pub fn new(
        model: &Header,
        tokenizer: Arc<Tokenizer>,
        images: Option<Reader>,
        sounds: Option<Listener>,
    ) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let template = model.str("tokenizer.chat_template").unwrap_or_default();
        let think_end = id(THINK_END)?;
        let markers = Markers {
            think: Some(id(THINK)?),
            may_think: true,
            think_end,
            close: vec![think_end],
            text: None,
            call: Some(id("<|tool_call>")?),
            before_call: Vec::new(),
            ends: [vec![id(END)?, id(RESULT)?], tokenizer.id("<eos>").into_iter().collect()].concat(),
        };
        let closes = template.contains("if not enable_thinking");
        let images = images.map(|reader| Viewer::new(reader, tokenizer.clone(), FRAMES));
        Ok(Self { call_end: id("<tool_call|>")?, markers, images, sounds, closes, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Off, Effort::High]
    }

    fn default_effort(&self) -> Effort {
        Effort::High
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        Ok(prompt(self.closes, messages, tools, effort))
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        next_turn(self.closes, messages, effort, open)
    }

    fn opened(&self, prompt: &Prompt) -> bool {
        prompt.text.ends_with(&opening())
    }

    fn parser(&self, tools: &[Value], _: Effort, opened: bool) -> Box<dyn AnswerParser> {
        let form = CallForm { end: self.call_end, parse: calls::parse };
        Box::new(Parser {
            tags: TagParser::new(self.tokenizer.clone(), &self.markers, form, tools, opened),
            tokenizer: self.tokenizer.clone(),
            think: self.markers.think,
            named: None,
        })
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_ref().map(|images| images as _)
    }

    fn sounds(&self) -> Option<&dyn SoundReader> {
        self.sounds.as_ref().map(|sounds| sounds as _)
    }
}

/// Leaves out the name of the channel at the start of the reasoning.
struct Parser {
    tags: TagParser,
    tokenizer: Arc<Tokenizer>,
    think: Option<u32>,
    /// What has been written after the token that opens the reasoning, as long as it can be the name.
    named: Option<(Vec<u8>, Vec<u32>)>,
}

impl AnswerParser for Parser {
    fn push(&mut self, token: u32) -> Vec<Event> {
        if let Some((mut written, mut tokens)) = self.named.take() {
            written.extend(self.tokenizer.token_bytes(token));
            tokens.push(token);
            let name = format!("{CHANNEL}\n");
            if written == name.as_bytes() {
                return Vec::new();
            }
            if name.as_bytes().starts_with(&written) {
                self.named = Some((written, tokens));
                return Vec::new();
            }
            return tokens.into_iter().flat_map(|token| self.tags.push(token)).collect();
        }
        if Some(token) == self.think && !self.tags.thinking() {
            self.named = Some((Vec::new(), Vec::new()));
        }
        self.tags.push(token)
    }

    fn finish(&mut self) -> Vec<Event> {
        self.tags.finish()
    }

    fn thinking(&self) -> bool {
        self.tags.thinking()
    }
}

fn opening() -> String {
    format!("{THINK}{CHANNEL}\n")
}

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
fn prompt(closes: bool, messages: &[Message], tools: &[Value], effort: Effort) -> Prompt {
    let mut p = Prompt::default();
    p.format("<bos>");
    let (system, messages) = match messages {
        [first, rest @ ..] if first.role == Role::System => (Some(first.text.trim()), rest),
        _ => (None, messages),
    };
    let thinks = effort != Effort::Off;
    if thinks || system.is_some() || !tools.is_empty() {
        p.format("<|turn>system\n");
        p.format(if thinks { "<|think|>\n" } else { "" });
        p.words(system.unwrap_or_default());
        tools.iter().for_each(|tool| calls::declare(&mut p, tool));
        p.format(END);
        p.format("\n");
    }
    let last = write_messages(&mut p, messages);
    start_answer(&mut p, last, closes, thinks);
    p
}

/// The prompt that goes on after an answer the model has just written, up to but without its end token. `thinking`: it
/// was stopped before it finished thinking.
fn next_turn(closes: bool, messages: &[Message], effort: Effort, thinking: bool) -> Prompt {
    let mut p = Prompt::default();
    if thinking {
        p.format("\n");
        p.format(THINK_END);
    }
    let results = messages.iter().take_while(|m| m.role == Role::Tool).count();
    let mut last = Last::Turn;
    if results > 0 {
        messages[..results].iter().for_each(|m| write_result(&mut p, m, "unknown"));
        last = Last::Result;
    } else {
        p.format(END);
        p.format("\n");
    }
    if results < messages.len() {
        if results > 0 {
            p.format(END);
            p.format("\n");
        }
        last = write_messages(&mut p, &messages[results..]);
    }
    start_answer(&mut p, last, closes, effort != Effort::Off);
    p
}

/// What a prompt ends with so far.
#[derive(Clone, Copy, PartialEq)]
enum Last {
    Turn,
    Call,
    Result,
}

fn start_answer(p: &mut Prompt, last: Last, closes: bool, thinks: bool) {
    match last {
        Last::Turn => {
            p.format(MODEL);
            if closes && !thinks {
                p.format(&opening());
                p.format(THINK_END);
            }
        }
        Last::Result if thinks => p.format(&opening()),
        Last::Result | Last::Call => {}
    }
}

fn before_frame(i: usize, second: usize) -> String {
    format!("{}{:02}:{:02} <|image>", if i > 0 { " " } else { "" }, second / 60, second % 60)
}

/// The text of a message, with its images, sounds and videos. The template takes the white space from around each
/// piece.
fn content(p: &mut Prompt, m: &Message) {
    let mut done = 0;
    for file in &m.media {
        p.words(m.text[done..file.at].trim());
        p.format(MARKS.of(file));
        p.media.push(file.clone());
        done = file.at;
    }
    p.words(m.text[done..].trim());
}

/// `name`: of the tool.
fn write_result(p: &mut Prompt, m: &Message, name: &str) {
    calls::write_result(p, name, &m.text);
    for file in &m.media {
        p.format(MARKS.of(file));
        p.media.push(file.clone());
    }
}

fn write_messages(p: &mut Prompt, messages: &[Message]) -> Last {
    let messages = in_call_order(messages);
    let asked = messages.iter().rposition(|m| m.role == Role::User);
    let mut last = Last::Turn;
    // of the last message that was not a result
    let mut before = None;
    for (i, m) in messages.iter().enumerate().filter(|(_, m)| m.role != Role::Tool) {
        last = Last::Turn;
        let model = m.role == Role::Assistant;
        if !(model && before == Some(Role::Assistant)) {
            p.format(match m.role {
                Role::Assistant => MODEL,
                Role::System => "<|turn>system\n",
                _ => "<|turn>user\n",
            });
        }
        // only the reasoning after the last question stays
        if model && !m.reasoning.is_empty() && asked.is_none_or(|asked| i > asked) {
            p.format(&opening());
            p.words(&m.reasoning);
            p.format("\n");
            p.format(THINK_END);
        }
        m.calls.iter().for_each(|call| calls::write(p, call));
        let results = messages[i + 1..].iter().take_while(|m| m.role == Role::Tool && !messages[i].calls.is_empty());
        for result in results {
            let call = m.calls.iter().find(|c| result.call_id.is_some() && c.id == result.call_id);
            write_result(p, result, call.map_or("unknown", |call| &call.name));
            last = Last::Result;
        }
        if last == Last::Turn && !m.calls.is_empty() {
            last = Last::Call;
        }
        content(p, m);
        let empty = m.text.trim().is_empty() && m.media.is_empty();
        let next = messages[i + 1..].iter().find(|m| m.role != Role::Tool).map(|m| m.role);
        match last {
            Last::Call => p.format(RESULT),
            _ if model && next == Some(Role::Assistant) => {}
            Last::Result if empty && next.is_none() => {}
            _ => {
                p.format(END);
                p.format("\n");
            }
        }
        before = Some(m.role);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_of_frames() {
        assert_eq!((FRAMES.before)(0, [0.0; 2]), "00:00 <|image>");
        assert_eq!((FRAMES.before)(3, [75.9; 2]), " 01:15 <|image>");
    }
}
