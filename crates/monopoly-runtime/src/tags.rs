//! Answers in which special tokens enclose the reasoning and the tool calls.

use std::collections::HashMap;
use std::sync::Arc;

use monopoly_core::Tokenizer;
use monopoly_core::chat::{Event, ToolCall, Utf8Stream};
use serde_json::Value;

use crate::{AnswerParser, Markers};

/// The type of every parameter of every tool, where the schema has one.
pub type ParameterTypes = HashMap<String, HashMap<String, String>>;

/// How a family writes tool calls.
#[derive(Clone, Copy)]
pub struct CallForm {
    /// The token that closes one.
    pub end: u32,
    /// Reads what is between the tokens; nothing if it does not have the family's form.
    pub parse: fn(&str, &ParameterTypes) -> Vec<ToolCall>,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Reasoning,
    Text,
    Call,
}

/// Reads answers whose reasoning and calls are between tokens of their own.
pub struct TagParser {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    form: CallForm,
    part: Part,
    /// Nothing but white space so far in this part, which is left out.
    fresh: bool,
    text: Utf8Stream,
    body: Vec<u8>,
    types: ParameterTypes,
}

impl AnswerParser for TagParser {
    fn push(&mut self, token: u32) -> Vec<Event> {
        let mut out = Vec::new();
        if self.markers.ends.contains(&token) {
            self.enter(Part::Text, &mut out);
            out.push(Event::End);
        } else if self.part == Part::Call && token != self.form.end {
            self.body.extend(self.tokenizer.token_bytes(token));
        } else if Some(token) == self.markers.call {
            self.enter(Part::Call, &mut out);
        } else if Some(token) == self.markers.think {
            self.enter(Part::Reasoning, &mut out);
        } else if token == self.markers.think_end || token == self.form.end {
            self.enter(Part::Text, &mut out);
        } else if !self.tokenizer.is_special(token) {
            let text = self.text.push(&self.tokenizer.token_bytes(token));
            self.emit(text, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if self.part == Part::Call {
            // even if it can be read, arguments may be missing
            out.push(Event::BadCall(String::from_utf8_lossy(&std::mem::take(&mut self.body)).into_owned()));
            self.part = Part::Text;
        }
        self.enter(self.part, &mut out);
        out
    }

    fn thinking(&self) -> bool {
        self.part == Part::Reasoning
    }
}

impl TagParser {
    /// `thinking`: the prompt has opened the reasoning.
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        markers: &Markers,
        form: CallForm,
        tools: &[Value],
        thinking: bool,
    ) -> Self {
        Self {
            tokenizer,
            markers: markers.clone(),
            form,
            part: if thinking { Part::Reasoning } else { Part::Text },
            fresh: true,
            text: Utf8Stream::default(),
            body: Vec::new(),
            types: parameter_types(tools),
        }
    }

    /// Finish the current part and start the next.
    fn enter(&mut self, next: Part, out: &mut Vec<Event>) {
        if self.part == Part::Call {
            let body = String::from_utf8_lossy(&std::mem::take(&mut self.body)).trim().to_owned();
            let calls = (self.form.parse)(&body, &self.types);
            if calls.is_empty() {
                out.push(Event::BadCall(body));
            }
            out.extend(calls.into_iter().map(Event::Call));
        } else {
            let rest = self.text.finish();
            self.emit(rest, out);
        }
        (self.part, self.fresh) = (next, true);
    }

    fn emit(&mut self, text: String, out: &mut Vec<Event>) {
        let text = if self.fresh { text.trim_start().to_owned() } else { text };
        if text.is_empty() {
            return;
        }
        self.fresh = false;
        out.push(if self.part == Part::Reasoning { Event::Reasoning(text) } else { Event::Text(text) });
    }
}

/// The types of the parameters in function schemas.
pub fn parameter_types(tools: &[Value]) -> ParameterTypes {
    let function = |tool: &Value| {
        let f = tool.get("function").unwrap_or(tool);
        let mut types = HashMap::new();
        for (name, schema) in f["parameters"]["properties"].as_object().into_iter().flatten() {
            let kind = match &schema["type"] {
                Value::String(s) => Some(s.as_str()),
                Value::Array(all) if all.iter().any(|t| t == "string") => Some("string"),
                Value::Array(all) => all.iter().find_map(Value::as_str),
                _ => None,
            };
            if let Some(kind) = kind {
                types.insert(name.clone(), kind.to_owned());
            }
        }
        Some((f["name"].as_str()?.to_owned(), types))
    };
    tools.iter().filter_map(function).collect()
}

/// The value of a parameter of type `kind`, in formats that write strings as they are and everything else as JSON.
pub fn parse_value(value: &str, kind: Option<&str>) -> Value {
    let text = || Value::from(value);
    if kind == Some("string") { text() } else { serde_json::from_str(value.trim()).unwrap_or_else(|_| text()) }
}
