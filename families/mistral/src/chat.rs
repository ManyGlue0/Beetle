//! The chat format of Mistral 5, as the template in its GGUF files writes it:
//!
//! ```text
//! <s>[SYSTEM_PROMPT]TEXT[/SYSTEM_PROMPT]
//! [AVAILABLE_TOOLS][{"type": "function", ...}, ...][/AVAILABLE_TOOLS]
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//! [INST]TEXT[/INST]
//! [THINK]REASONING[/THINK]TEXT[TOOL_CALLS]NAME[ARGS]{...}</s>
//! [TOOL_RESULTS]TEXT[/TOOL_RESULTS]
//! ```
//!
//! without the line breaks. The tools and the settings come before the first question. The model opens its reasoning
//! itself or leaves it out; it cannot be told not to reason. Nothing closes a call but the next one or the end. An
//! image is `[IMG]`, after which the engine puts `[IMG_END]`.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::chat::{Effort, Message, Prompt, Role, ToolCall, in_call_order};
use monopoly_core::python::python_json;
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{AnswerParser, CallForm, ChatFormat, ImageReader, Markers, ParameterTypes, TagParser};
use monopoly_vision::Reader;
use serde_json::{Value, json};

/// What stands for a part of an image.
pub const IMAGE_TOKEN: &str = "[IMG]";
/// An image, whose rows but the last end with an embedding from the encoder's file.
const IMAGE: &str = "[IMG][IMG_END]";
const START: &str = "<s>";
const END: &str = "</s>";
const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const CALL: &str = "[TOOL_CALLS]";
const ARGUMENTS: &str = "[ARGS]";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    call: u32,
    images: Option<Reader>,
}

impl Chat {
    /// `images`: how the model takes images, if it does.
    pub fn new(_: &Header, tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let (think_end, call) = (id(THINK_END)?, id(CALL)?);
        id(ARGUMENTS)?;
        let markers = Markers {
            think: Some(id(THINK)?),
            may_think: true,
            think_end,
            close: vec![think_end],
            text: None,
            call: Some(call),
            before_call: Vec::new(),
            ends: vec![id(END)?],
        };
        Ok(Self { markers, call, images, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Low, Effort::High, Effort::Xhigh]
    }

    fn default_effort(&self) -> Effort {
        Effort::High
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        let mut p = Prompt::default();
        p.format(START);
        write(&mut p, messages, Some((tools, effort)));
        Ok(p)
    }

    fn next_turn(&self, messages: &[Message], _: Effort, open: bool) -> Prompt {
        let mut p = Prompt::default();
        p.format(if open { THINK_END } else { "" });
        p.format(END);
        write(&mut p, messages, None);
        p
    }

    fn parser(&self, tools: &[Value], _: Effort, opened: bool) -> Box<dyn AnswerParser> {
        // the next call is what closes one
        let form = CallForm { end: self.call, parse };
        Box::new(TagParser::new(self.tokenizer.clone(), &self.markers, form, tools, opened))
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_ref().map(|images| images as _)
    }
}

/// A call as the model writes it, without the token that opens it.
fn parse(body: &str, _: &ParameterTypes) -> Vec<ToolCall> {
    let call = || {
        let (name, arguments) = body.split_once(ARGUMENTS)?;
        let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) else { return None };
        let name = name.trim().to_owned();
        (!name.is_empty()).then_some(ToolCall { id: None, name, arguments })
    };
    call().into_iter().collect()
}

/// What comes before the first question.
fn settings(p: &mut Prompt, tools: &[Value], effort: Effort) {
    if !tools.is_empty() {
        p.format("[AVAILABLE_TOOLS]");
        let tools = tools.iter().map(|tool| {
            let f = tool.get("function").unwrap_or(tool);
            let or = |key: &str, empty: Value| if f[key].is_null() { empty } else { f[key].clone() };
            let (description, parameters) = (or("description", json!("")), or("parameters", json!({})));
            let f = json!({ "name": f["name"], "description": description, "parameters": parameters });
            json!({ "type": "function", "function": f })
        });
        p.words(&python_json(&tools.collect()));
        p.format("[/AVAILABLE_TOOLS]");
    }
    let effort = match effort {
        Effort::Off | Effort::Low => "low",
        Effort::Medium | Effort::High => "high",
        Effort::Xhigh => "max",
    };
    p.format("[MODEL_SETTINGS]");
    p.words(&python_json(&json!({ "reasoning_effort": effort })));
    p.format("[/MODEL_SETTINGS]");
}

/// Texts of messages that follow each other with the same role.
#[derive(Default)]
struct Run {
    /// The last thing was a text: a message that starts with another one has an empty line before it.
    text: bool,
    /// The only image, which was last, has been written before the first text.
    moved: bool,
}

impl Run {
    fn words(&mut self, p: &mut Prompt, words: &str, first: bool) {
        if words.is_empty() {
            return;
        }
        p.format(if first && self.text { "\n\n" } else { "" });
        p.words(words);
        self.text = true;
    }

    fn content(&mut self, p: &mut Prompt, m: &Message) {
        let (mut done, mut first) = (0, true);
        for image in &m.images {
            let words = &m.text[done..image.at];
            self.words(p, words, first);
            first &= words.is_empty();
            done = image.at;
            if !self.moved {
                p.format(IMAGE);
                p.images.push(image.data.clone());
                (self.text, first) = (false, false);
            }
        }
        self.words(p, &m.text[done..], first);
    }
}

/// `before`: the tools and the effort, if the first question is still to come.
fn write(p: &mut Prompt, messages: &[Message], mut before: Option<(&[Value], Effort)>) {
    let messages = in_call_order(messages);
    for run in messages.chunk_by(|a, b| a.role == b.role) {
        match run[0].role {
            Role::System => {
                for m in run {
                    p.format("[SYSTEM_PROMPT]");
                    p.words(&m.text);
                    p.format("[/SYSTEM_PROMPT]");
                }
            }
            Role::User => {
                if let Some((tools, effort)) = before.take() {
                    settings(p, tools, effort);
                }
                p.format("[INST]");
                let mut state = Run { moved: image_goes_first(run), ..Run::default() };
                if state.moved {
                    p.format(IMAGE);
                    p.images.extend(run.iter().flat_map(|m| &m.images).map(|image| image.data.clone()));
                }
                run.iter().for_each(|m| state.content(p, m));
                p.format("[/INST]");
            }
            Role::Assistant => {
                answer(p, run);
                p.format(END);
            }
            Role::Tool => {
                for m in run {
                    p.format("[TOOL_RESULTS]");
                    Run::default().content(p, m);
                    p.format("[/TOOL_RESULTS]");
                }
            }
        }
    }
}

/// Whether the messages of a turn have one image, and it comes after all of their texts.
fn image_goes_first(run: &[&Message]) -> bool {
    let mut images = run.iter().flat_map(|m| &m.images);
    let one = images.next().is_some() && images.next().is_none();
    let last = run.iter().rfind(|m| !m.text.is_empty() || !m.images.is_empty());
    let ends = last.is_some_and(|m| m.images.last().is_some_and(|image| image.at == m.text.len()));
    one && ends && run.iter().any(|m| !m.text.is_empty())
}

fn answer(p: &mut Prompt, run: &[&Message]) {
    let mut state = Run::default();
    // the last text of an answer without reasoning loses the spaces at its end
    let reasons = run.iter().any(|m| !m.reasoning.is_empty());
    let strip = run.iter().rposition(|m| !m.text.is_empty()).filter(|_| !reasons);
    for (i, m) in run.iter().enumerate() {
        if !m.reasoning.is_empty() {
            p.format(THINK);
            p.words(&m.reasoning);
            p.format(THINK_END);
            state.text = false;
        }
        let text = if strip == Some(i) { m.text.trim_end_matches(' ') } else { &m.text };
        state.words(p, text, true);
    }
    for call in run.iter().flat_map(|m| &m.calls) {
        p.format(CALL);
        p.words(&call.name);
        p.format(ARGUMENTS);
        p.words(&python_json(&Value::Object(call.arguments.clone())));
    }
}
