//! Inkling's chat format, as the template in its GGUF files writes it. A turn is a series of blocks:
//!
//! ```text
//! <|message_system|>tool_declare<|content_xml|>THE TOOLS<|end_message|>
//! <|message_system|><|content_text|>Thinking effort level: EFFORT<|end_message|>
//! <|message_user|><|content_text|>TEXT<|end_message|>
//! <|message_model|><|content_thinking|>REASONING<|end_message|>
//! <|message_model|><|content_text|>TEXT<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! without the line breaks. The prompt opens nothing for the model: it writes its own `<|message_model|>`.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Effort, Event, Message, Prompt, Role, ToolCall, Utf8Stream, in_call_order};
use monopoly_runtime::{AnswerParser, Block, ChatFormat, ImageReader, Markers};
use monopoly_vision::Reader;
use serde_json::{Map, Value, json};


const IMAGE: &str = "<|content_image|><|unused_200054|>";
/// Stands for an image's tokens, whose embeddings come from the image encoder.
const IMAGE_TOKEN: &str = "<|unused_200054|>";
const END: &str = "<|end_message|>";
const END_TURN: &str = "<|content_model_end_sampling|>";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    images: Option<Reader>,
    ids: Ids,
}

#[derive(Clone, Copy)]
struct Ids {
    model: u32,
    thinking: u32,
    text: u32,
    call: u32,
    end: u32,
    end_turn: u32,
}

impl Chat {
    /// `images`: how the model takes images, if it does.
    pub fn new(tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let id = |s: &str| id(&tokenizer, s);
        let ids = Ids {
            model: id("<|message_model|>")?,
            thinking: id("<|content_thinking|>")?,
            text: id("<|content_text|>")?,
            call: id("<|content_invoke_tool_json|>")?,
            end: id(END)?,
            end_turn: id(END_TURN)?,
        };
        let markers = Markers {
            think: Some(ids.thinking),
            may_think: false,
            think_end: ids.end,
            close: vec![ids.end, ids.model],
            text: Some(Block { open: vec![ids.text], tells: 0, close: ids.end }),
            call: Some(ids.call),
            before_call: Vec::new(),
            ends: vec![ids.end_turn],
        };
        Ok(Self { tokenizer, markers, images, ids })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Off, Effort::Low, Effort::Medium, Effort::High, Effort::Xhigh]
    }

    fn default_effort(&self) -> Effort {
        Effort::High
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        prompt(messages, tools, effort)
    }

    fn next_turn(&self, messages: &[Message], _: Effort, open: bool) -> Prompt {
        next_turn(messages, open)
    }

    fn parser(&self, _: &[Value], _: Effort, _: bool) -> Box<dyn AnswerParser> {
        let (tokenizer, ids) = (self.tokenizer.clone(), self.ids);
        let (part, name, body, text) = (Part::Between, Vec::new(), Vec::new(), Utf8Stream::default());
        Box::new(Parser { tokenizer, ids, part, name, body, text })
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_ref().map(|reader| reader as _)
    }
}

/// The token that stands for an image.
pub fn image_token(tokenizer: &Tokenizer) -> Result<u32> {
    id(tokenizer, IMAGE_TOKEN)
}

fn id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer.id(token).with_context(|| format!("the tokenizer has no {token}"))
}

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
pub fn prompt(messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
    let mut p = Prompt::default();
    if !tools.is_empty() {
        let specs = tools.iter().map(tool_spec).collect::<Result<Vec<_>>>()?;
        p.format("<|message_system|>tool_declare<|content_xml|>");
        p.words(&sorted(&Value::from(specs)).to_string());
        p.format(END);
    }
    // the effort comes after the system messages at the start
    let system = messages.iter().take_while(|m| m.role == Role::System).count();
    write_messages(&mut p, &messages[..system]);
    let level = match effort {
        Effort::Off => "0",
        Effort::Low => "0.2",
        Effort::Medium => "0.7",
        Effort::High => "0.9",
        Effort::Xhigh => "0.99",
    };
    p.format(&format!("<|message_system|><|content_text|>Thinking effort level: {level}{END}"));
    write_messages(&mut p, &messages[system..]);
    Ok(p)
}

/// The prompt that goes on after an answer the model has just written, up to but without its end token. `open`: it
/// was stopped in the middle of a block.
fn next_turn(messages: &[Message], open: bool) -> Prompt {
    let mut p = Prompt::default();
    if open {
        p.format(END);
    }
    p.format(END_TURN);
    write_messages(&mut p, messages);
    p
}

fn tool_spec(tool: &Value) -> Result<Value> {
    let function = tool.get("function").unwrap_or(tool);
    let Some(name) = function.get("name") else { bail!("a tool has no name") };
    let given = |v: &Value, key: &str, or: Value| {
        let empty = |v: &Value| match v {
            Value::Null | Value::Bool(false) => true,
            Value::String(s) => s.is_empty(),
            Value::Object(m) => m.is_empty(),
            Value::Array(a) => a.is_empty(),
            _ => false,
        };
        v.get(key).filter(|v| !empty(v)).cloned().unwrap_or(or)
    };
    Ok(json!({
        "description": given(function, "description", "".into()),
        "name": name,
        "parameters": given(function, "parameters", json!({})),
        "type": given(tool, "type", "function".into()),
    }))
}

/// With the keys of every object in order.
fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut items: Vec<_> = m.iter().map(|(k, v)| (k.clone(), sorted(v))).collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(items.into_iter().collect())
        }
        Value::Array(a) => a.iter().map(sorted).collect(),
        _ => v.clone(),
    }
}

fn write_messages(p: &mut Prompt, messages: &[Message]) {
    for m in in_call_order(messages) {
        let start = p.text.len();
        let role = match m.role {
            Role::System => "<|message_system|>",
            Role::User => "<|message_user|>",
            Role::Assistant => "<|message_model|>",
            Role::Tool => "<|message_tool|>",
        };
        // a tool's result has the name of the tool
        let calls = messages.iter().flat_map(|m| &m.calls);
        let called = |c: &&ToolCall| m.role == Role::Tool && m.call_id.is_some() && c.id == m.call_id;
        let name = calls.clone().find(called).map_or("", |c| &c.name);
        let block = |p: &mut Prompt, kind: &str, words: &str| {
            p.format(role);
            write_words(p, name);
            p.format(kind);
            write_words(p, words);
            p.format(END);
        };
        if m.role == Role::Assistant && !m.reasoning.is_empty() {
            block(p, "<|content_thinking|>", &m.reasoning);
        }
        let mut done = 0;
        for image in &m.images {
            if image.at > done {
                block(p, "<|content_text|>", &m.text[done..image.at]);
            }
            block(p, IMAGE, "");
            p.images.push(image.data.clone());
            done = image.at;
        }
        let alone = m.images.is_empty() && m.calls.is_empty() && m.reasoning.is_empty();
        if done < m.text.len() || alone {
            block(p, "<|content_text|>", &m.text[done..]);
        }
        if m.role == Role::Assistant {
            m.calls.iter().for_each(|call| write_call(p, call));
            p.format(END_TURN);
            p.answers.push(start..p.text.len());
        }
    }
}

fn write_words(p: &mut Prompt, words: &str) {
    if !words.is_empty() {
        p.words(words);
    }
}

fn write_call(p: &mut Prompt, call: &ToolCall) {
    let mut arguments: Vec<_> = call.arguments.iter().collect();
    arguments.sort_by_key(|(key, _)| *key);
    let arguments: Vec<_> = arguments.iter().map(|(k, v)| format!("{}:{v}", Value::from(k.as_str()))).collect();
    p.format("<|message_model|>");
    write_words(p, &call.name);
    p.format("<|content_invoke_tool_json|>");
    p.words(&format!("{{\"name\":{},\"args\":{{{}}}}}", Value::from(call.name.as_str()), arguments.join(",")));
    p.format(END);
}

/// `header`: the name before the call, which counts if the call itself has none.
fn parse_call(header: &str, body: &str) -> Option<ToolCall> {
    let call: Map<String, Value> = serde_json::from_str(body).ok()?;
    let name = call.get("name").and_then(Value::as_str).unwrap_or(header).to_owned();
    let arguments = match call.get("args").or(call.get("arguments")) {
        None => Map::new(),
        Some(arguments) => arguments.as_object()?.clone(),
    };
    (!name.is_empty()).then_some(ToolCall { id: None, name, arguments })
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Between,
    /// After `<|message_model|>`: a name may come before the kind of the block.
    Header,
    Reasoning,
    Text,
    Call,
}

struct Parser {
    tokenizer: Arc<Tokenizer>,
    ids: Ids,
    part: Part,
    name: Vec<u8>,
    body: Vec<u8>,
    text: Utf8Stream,
}

impl Parser {
    /// Finish the current part and start the next.
    fn enter(&mut self, next: Part, out: &mut Vec<Event>) {
        if self.part == Part::Call {
            let text = |bytes: &mut Vec<u8>| String::from_utf8_lossy(&std::mem::take(bytes)).trim().to_owned();
            let (name, body) = (text(&mut self.name), text(&mut self.body));
            out.push(parse_call(&name, &body).map_or(Event::BadCall(body), Event::Call));
        } else {
            let rest = self.text.finish();
            self.emit(rest, out);
        }
        if next == Part::Header {
            self.name.clear();
        }
        self.part = next;
    }

    fn emit(&self, text: String, out: &mut Vec<Event>) {
        if !text.is_empty() {
            out.push(if self.part == Part::Reasoning { Event::Reasoning(text) } else { Event::Text(text) });
        }
    }
}

impl AnswerParser for Parser {
    fn push(&mut self, token: u32) -> Vec<Event> {
        let (ids, mut out) = (self.ids, Vec::new());
        match token {
            t if t == ids.model => self.enter(Part::Header, &mut out),
            t if t == ids.thinking => self.enter(Part::Reasoning, &mut out),
            t if t == ids.text => self.enter(Part::Text, &mut out),
            t if t == ids.call => self.enter(Part::Call, &mut out),
            t if t == ids.end => self.enter(Part::Between, &mut out),
            t if t == ids.end_turn => {
                self.enter(Part::Between, &mut out);
                out.push(Event::End);
            }
            _ => {
                let bytes = self.tokenizer.token_bytes(token);
                match self.part {
                    Part::Header => self.name.extend(bytes),
                    Part::Call => self.body.extend(bytes),
                    Part::Between | Part::Reasoning | Part::Text => {
                        let text = self.text.push(&bytes);
                        self.emit(text, &mut out);
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        self.enter(Part::Between, &mut out);
        out
    }

    fn thinking(&self) -> bool {
        self.part == Part::Reasoning
    }

    fn open(&self) -> bool {
        self.part != Part::Between
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIGH: &str = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

    fn user(text: &str) -> Message {
        Message::new(Role::User, text)
    }

    #[test]
    fn a_short_conversation() {
        let mut answer = Message::new(Role::Assistant, "Hello.");
        answer.reasoning = "A greeting.".into();
        let messages = [Message::new(Role::System, "Be brief."), user("Hi"), answer, user(END)];
        let p = prompt(&messages, &[], Effort::High).unwrap();
        let expected = format!(
            "<|message_system|><|content_text|>Be brief.<|end_message|>{HIGH}\
             <|message_user|><|content_text|>Hi<|end_message|>\
             <|message_model|><|content_thinking|>A greeting.<|end_message|>\
             <|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|>\
             <|message_user|><|content_text|><|end_message|><|end_message|>"
        );
        assert_eq!(p.text, expected);
        assert_eq!(&p.text[p.literal.last().unwrap().clone()], END);
        // without a turn the effort is still told
        let p = prompt(&messages[..1], &[], Effort::Off).unwrap();
        let end = "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
        assert!(p.text.ends_with(&format!("Be brief.{end}")));
    }

    /// Going on after an answer gives the same prompt as writing the whole conversation again.
    #[test]
    fn next_turns() {
        let mut messages = vec![user("Hi")];
        let mut text = prompt(&messages, &[], Effort::Low).unwrap().text;
        text += "<|message_model|><|content_text|>Hello.";
        text += &next_turn(&[user("Bye")], true).text;
        messages.extend([Message::new(Role::Assistant, "Hello."), user("Bye")]);
        assert_eq!(text, prompt(&messages, &[], Effort::Low).unwrap().text);
        assert!(next_turn(&[user("Bye")], false).text.starts_with("<|content_model_end_sampling|><|message_user|>"));
    }

    #[test]
    fn tools() {
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object",
            "properties": {"b": {"type": "string"}, "a": {}}}}});
        let arguments = json!({"b": {"z": 1, "a": [1, "é"]}, "a": "x"}).as_object().unwrap().clone();
        let call = ToolCall { id: Some("1".into()), name: "f".into(), arguments };
        let mut answer = Message::new(Role::Assistant, "");
        answer.calls = vec![call.clone()];
        let mut result = Message::new(Role::Tool, "42");
        result.call_id = Some("1".into());
        let p = prompt(&[user("?"), answer, result], &[tool], Effort::High).unwrap();
        let body = r#"{"name":"f","args":{"a":"x","b":{"z":1,"a":[1,"é"]}}}"#;
        let expected = format!(
            "<|message_system|>tool_declare<|content_xml|>[{{\"description\":\"\",\"name\":\"f\",\"parameters\":\
             {{\"properties\":{{\"a\":{{}},\"b\":{{\"type\":\"string\"}}}},\"type\":\"object\"}},\
             \"type\":\"function\"}}]<|end_message|>{HIGH}<|message_user|><|content_text|>?<|end_message|>\
             <|message_model|>f<|content_invoke_tool_json|>{body}<|end_message|><|content_model_end_sampling|>\
             <|message_tool|>f<|content_text|>42<|end_message|>"
        );
        assert_eq!(p.text, expected);
        let parsed = parse_call("", body).unwrap();
        assert_eq!((parsed.name, parsed.arguments), (call.name, call.arguments));
        assert_eq!(parse_call("g", r#"{"args":{}}"#).unwrap().name, "g");
        for bad in ["", "{}", r#"{"name":"f","args":1}"#, r#"{"name":"f""#] {
            assert_eq!(parse_call("", bad), None);
        }
    }
}
