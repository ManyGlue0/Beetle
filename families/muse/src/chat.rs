//! The chat format of Muse Glimmer, as the template in its GGUF files writes it. Every message says whom it is for:
//!
//! ```text
//! <|start|>system<|message|>WHO IT IS, THE DATE, THE SYSTEM MESSAGE, THE TOOLS, THE EFFORT<|eot|>
//! <|start|>user<|message|>TEXT<|eot|>
//! <|start|>assistant to=self<|message|>REASONING<|eom|>
//! <|start|>assistant to=commentary<|message|>TEXT BEFORE A CALL<|eom|>
//! <|start|>assistant to=NAME<|message|><atem:function_calls>…</atem:function_calls><|eot|>
//! <|start|>tool NAME<|message|><tool_output name="NAME">…</tool_output><|eot|>
//! <|start|>assistant to=user<|message|>TEXT<|eot|>
//! ```
//!
//! without the line breaks. A turn ends with `<|eot|>`, and a message that is not the last of its turn with `<|eom|>`.
//! The prompt ends with `<|start|>assistant`, and the model writes the rest.
//!
//! This is the format of 1.5. In 1.0 the system message differs (`first.rs`), and nothing is written to `commentary`.

use std::sync::Arc;
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use monopoly_core::{Header, Tokenizer};
use monopoly_core::chat::{
    Effort, Event, Marks, Message, Prompt, Role, ToolCall, Utf8Stream, in_call_order, python_json,
};
use monopoly_runtime::{AnswerParser, Block, ChatFormat, ImageReader, Markers, ParameterTypes};
use monopoly_vision::{Reader, Viewer, Words};
use monopoly_runtime::{parameter_types, parse_value};
use serde_json::{Map, Value};

use crate::first;

/// Stands for an image's tokens, whose embeddings come from the image encoder.
pub const IMAGE_TOKEN: &str = "<|patch|>";
/// An image in a prompt. The template has only the token, and the code around the original model adds the rest.
pub(crate) const MARKS: Marks = Marks {
    image: "<|image_start|><|patch|><|image_end|>",
    sound: "",
    video: "<|vid_start|><|patch|><|vid_end|>",
    speech: "",
};
/// The time of the first one before each pair of frames.
const FRAMES: Words = Words {
    before: |i, [first, _]| format!("{}Time: {first:.1}s", if i > 0 { "<|vid_frame_separator|>" } else { "" }),
    after: "",
};
const END: &str = "<|eom|>";
pub(crate) const END_TURN: &str = "<|eot|>";

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Version {
    /// 1.0.
    First,
    /// 1.5.
    Second,
}

pub struct Chat {
    version: Version,
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    ids: Ids,
    images: Option<Viewer>,
}

#[derive(Clone, Copy)]
struct Ids {
    start: u32,
    message: u32,
    end: u32,
    end_turn: u32,
    end_text: u32,
}

impl Chat {
    pub fn new(model: &Header, tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let template = model.str("tokenizer.chat_template").unwrap_or_default();
        let old = template.contains("Valid recipients") && !template.contains("commentary");
        let version = if old { Version::First } else { Version::Second };
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let ids = Ids {
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            end: id(END)?,
            end_turn: id(END_TURN)?,
            end_text: id("<|end_of_text|>")?,
        };
        let user = [tokenizer.encode_text(" to=user")?, vec![ids.message]].concat();
        // the first token that not every header has
        let tells = tokenizer.encode_text(" to=self")?.iter().zip(&user).take_while(|(a, b)| a == b).count();
        let markers = Markers {
            think: None,
            may_think: false,
            think_end: ids.end,
            close: [vec![ids.end, ids.start], tokenizer.encode_text("assistant")?].concat(),
            text: Some(Block { open: user, tells, close: ids.end_turn }),
            call: None,
            before_call: Vec::new(),
            ends: vec![ids.end_turn, ids.end_text],
        };
        let images = images.map(|reader| Viewer::new(reader, tokenizer.clone(), FRAMES));
        Ok(Self { version, tokenizer, markers, ids, images })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Low, Effort::Medium, Effort::High, Effort::Xhigh]
    }

    fn default_effort(&self) -> Effort {
        if self.version == Version::First { Effort::High } else { Effort::Xhigh }
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        match self.version {
            Version::First => first::prompt(messages, tools, effort, &today()),
            Version::Second => prompt(messages, tools, effort, &today()),
        }
    }

    fn next_turn(&self, messages: &[Message], _: Effort, _: bool) -> Prompt {
        let mut p = Prompt::default();
        p.format(END_TURN);
        write_messages(&mut p, self.version, messages, &write_system);
        p.format("<|start|>assistant");
        p
    }

    fn parser(&self, tools: &[Value], _: Effort, _: bool) -> Box<dyn AnswerParser> {
        Box::new(Parser {
            tokenizer: self.tokenizer.clone(),
            ids: self.ids,
            // the prompt has begun one
            part: Part::Header,
            bytes: Vec::new(),
            name: String::new(),
            text: Utf8Stream::default(),
            wrote: false,
            types: parameter_types(tools),
        })
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_ref().map(|r| r as _)
    }

    fn calls(&self, tools: &[Value]) -> Vec<Vec<u32>> {
        let names = tools.iter().filter_map(|tool| function(tool)["name"].as_str());
        let start = |name: &str| {
            let header = self.tokenizer.encode_text(&format!(" to={name}"))?;
            anyhow::Ok([header, vec![self.ids.message]].concat())
        };
        names.filter_map(|name| start(name).ok()).collect()
    }
}

/// What the template asks for as the current date.
fn today() -> String {
    let days = SystemTime::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs() / 86400);
    let (year, month, day) = date(days);
    format!("{year}-{month:02}-{day:02}")
}

/// The date so many days after 1970-01-01. A year starts in March here, so that a leap day is its last.
fn date(days: u64) -> (u64, u64, u64) {
    let days = days + 719_468;
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day = day - (153 * month + 2) / 5 + 1;
    let (month, next) = if month < 10 { (month + 3, 0) } else { (month - 9, 1) };
    (era * 400 + year + next, month, day)
}

pub(crate) fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
pub fn prompt(messages: &[Message], tools: &[Value], effort: Effort, date: &str) -> Result<Prompt> {
    let mut p = Prompt::default();
    let (system, rest) = match messages {
        [first, rest @ ..] if first.role == Role::System => (first.text.as_str(), rest),
        _ => ("", messages),
    };
    p.format("<|begin_of_text|><|start|>system<|message|>");
    p.format("You are an open source large language model trained by Meta Superintelligence Labs\n\n");
    p.format(&format!("Knowledge cutoff: 2026-02-28.\n\nCurrent date: {date}.\n\n"));
    let mut system = system.to_owned();
    for (from, to) in [
        ("Reasoning effort", "Reasoning strength"),
        ("Reasoning Effort", "Reasoning Strength"),
        ("reasoning effort", "reasoning strength"),
        ("REASONING EFFORT", "REASONING STRENGTH"),
    ] {
        system = system.replace(from, to);
    }
    if !system.is_empty() {
        p.words(&system);
        p.format("\n\n");
    }
    if !tools.is_empty() {
        write_tools(&mut p, tools)?;
        p.format("\n\n");
    }
    if !system.to_lowercase().contains("reasoning strength:") {
        let strength = match effort {
            Effort::Off | Effort::Low => 8,
            Effort::Medium => 32,
            Effort::High => 256,
            Effort::Xhigh => 512,
        };
        p.format(&format!("Reasoning strength: {strength}.\n\n"));
    }
    write_recipients(&mut p, tools);
    p.format(END_TURN);
    write_messages(&mut p, Version::Second, rest, &write_system);
    p.format("<|start|>assistant");
    Ok(p)
}

pub(crate) const CALLS: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that "#;
pub(crate) const CALLS_REST: &str = "spaces for string values are not stripped. The output is not expected to be valid XML and is \
                          parsed with regular expressions.\n\
                          Here are the functions available in JSONSchema format:\n";
const EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own "#;
const EXAMPLES_REST: &str = r#"message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "#;
const EXAMPLES_END: &str = r#"`example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "#;
const CONSTRAINTS_END: &str = "separate messages in the same assistant turn, one per message.";

fn write_tools(p: &mut Prompt, tools: &[Value]) -> Result<()> {
    p.format(CALLS);
    p.format(CALLS_REST);
    p.format("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for tool in tools {
        let f = function(tool);
        let Some(name) = f.get("name") else { bail!("a tool has no name") };
        let empty = Value::from("");
        let description = f.get("description").filter(|d| !d.is_null()).unwrap_or(&empty);
        let parameters = match f.get("parameters") {
            Some(Value::Object(m)) if m.contains_key("additionalProperties") => python_json(&f["parameters"]),
            Some(Value::Object(m)) if !m.is_empty() => {
                let all = python_json(&f["parameters"]);
                format!("{}, \"additionalProperties\": false}}", &all[..all.len() - 1])
            }
            _ => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_owned(),
        };
        p.format("\n{\"name\": ");
        p.words(&python_json(name));
        p.format(", \"description\": ");
        p.words(&python_json(description));
        p.format(", \"parameters\": ");
        p.words(&parameters);
        p.format("}");
    }
    [EXAMPLES, EXAMPLES_REST, EXAMPLES_END, CONSTRAINTS_END].iter().for_each(|s| p.format(s));
    Ok(())
}

fn write_recipients(p: &mut Prompt, tools: &[Value]) {
    p.format(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including \
         messages sent to the user before or between tool calls.\n",
    );
    if !tools.is_empty() {
        p.format("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    p.format(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question \
         that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: \"self\", \"commentary\", ",
    );
    if let Some(name) = tools.first().and_then(|tool| function(tool)["name"].as_str()) {
        p.format("\"[func_name] (e.g., ");
        p.words(name);
        p.format(")\", ");
    }
    p.format("\"user\".");
}

fn write_system(p: &mut Prompt, m: &Message) {
    p.format("<|start|>system<|message|>");
    p.content_with(m, MARKS);
    p.format(END_TURN);
}

/// `system` writes a system message.
pub(crate) fn write_messages(p: &mut Prompt, v: Version, messages: &[Message], system: &dyn Fn(&mut Prompt, &Message)) {
    let messages = in_call_order(messages);
    for (i, m) in messages.iter().enumerate() {
        let start = p.text.len();
        match m.role {
            Role::System => system(p, m),
            Role::User => {
                p.format("<|start|>user<|message|>");
                p.content_with(m, MARKS);
                p.format(END_TURN);
            }
            Role::Tool => {
                let mut calls = messages[..i].iter().rev().flat_map(|m| &m.calls);
                let call = calls.find(|c| m.call_id.is_some() && c.id == m.call_id);
                let id = m.call_id.as_deref().filter(|_| v == Version::First).unwrap_or_default();
                let name = call.map_or(id, |c| &c.name);
                p.format("<|start|>tool ");
                p.words(name);
                p.format("<|message|><tool_output name=\"");
                p.words(&attribute(v, name));
                p.format("\">\n");
                p.content_with(m, MARKS);
                p.format("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                write_answer(p, v, m, messages.get(i + 1).is_some_and(|next| next.role == Role::Assistant));
                p.answers.push(start..p.text.len());
            }
        }
    }
}

/// `goes_on`: another message of the model follows.
fn write_answer(p: &mut Prompt, v: Version, m: &Message, goes_on: bool) {
    if !m.reasoning.is_empty() {
        p.format("<|start|>assistant to=self<|message|>");
        p.words(&m.reasoning);
        p.format(END);
    }
    let last = m.calls.is_empty();
    // 1.0 has an empty text too. Its template leaves out the text that comes with a call, but the model has written it.
    if !m.text.is_empty() || !m.media.is_empty() || last && (v == Version::First || m.reasoning.is_empty()) {
        let to = if last || v == Version::First { "user" } else { "commentary" };
        p.format(&format!("<|start|>assistant to={to}<|message|>"));
        p.content_with(m, MARKS);
        p.format(if last { END_TURN } else { END });
    }
    for (i, call) in m.calls.iter().enumerate() {
        p.format("<|start|>assistant to=");
        p.words(&call.name);
        p.format("<|message|><atem:function_calls>\n<atem:invoke name=\"");
        p.words(&attribute(v, &call.name));
        p.format("\">\n");
        for (key, value) in &call.arguments {
            p.format("<atem:parameter name=\"");
            p.words(&attribute(v, key));
            p.format("\">");
            p.words(&value.as_str().map_or_else(|| python_json(value), str::to_owned));
            p.format("</atem:parameter>\n");
        }
        p.format("</atem:invoke>\n</atem:function_calls>");
        p.format(if i + 1 < m.calls.len() || goes_on { END } else { END_TURN });
    }
}

const ESCAPES: [(&str, &str); 5] = [("&", "&amp;"), ("\"", "&quot;"), ("'", "&#39;"), ("<", "&lt;"), (">", "&gt;")];

/// As the value of an attribute, which 1.0 does not write in any special way.
fn attribute(v: Version, s: &str) -> String {
    if v == Version::First {
        return s.to_owned();
    }
    ESCAPES.iter().fold(s.replace(['\r', '\n'], " "), |s, (from, to)| s.replace(from, to))
}

fn unescaped(s: &str) -> String {
    ESCAPES.iter().rev().fold(s.to_owned(), |s, (to, from)| s.replace(from, to))
}

/// Read a call. `header`: whom the message is for, which is the name if the call itself has none.
fn parse_call(header: &str, body: &str, types: &ParameterTypes) -> Option<ToolCall> {
    let (name, mut rest) = body.split_once("<atem:invoke name=\"")?.1.split_once("\">")?;
    let name = if name.is_empty() { header.to_owned() } else { unescaped(name) };
    let mut arguments = Map::new();
    while let Some((_, after)) = rest.split_once("<atem:parameter name=\"") {
        let (key, after) = after.split_once("\">")?;
        let (value, after) = after.split_once("</atem:parameter>")?;
        let key = unescaped(key);
        let kind = types.get(&name).and_then(|t| t.get(&key)).map(String::as_str);
        arguments.insert(key, parse_value(value, kind));
        rest = after;
    }
    (rest.contains("</atem:invoke>") && !name.is_empty()).then_some(ToolCall { id: None, name, arguments })
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Between,
    /// After `<|start|>`: who writes to whom.
    Header,
    Reasoning,
    Text,
    Call,
}

struct Parser {
    tokenizer: Arc<Tokenizer>,
    ids: Ids,
    part: Part,
    /// Of the header or the call.
    bytes: Vec<u8>,
    /// Whom the message is for.
    name: String,
    text: Utf8Stream,
    /// There has been text.
    wrote: bool,
    types: ParameterTypes,
}

impl Parser {
    fn take(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).trim().to_owned()
    }

    /// Finish the current part and start the next.
    fn enter(&mut self, next: Part, out: &mut Vec<Event>) {
        if self.part == Part::Call {
            let body = self.take();
            out.push(parse_call(&self.name, &body, &self.types).map_or(Event::BadCall(body), Event::Call));
        } else {
            let rest = self.text.finish();
            self.emit(rest, out);
        }
        self.bytes.clear();
        self.part = next;
    }

    fn emit(&mut self, text: String, out: &mut Vec<Event>) {
        if !text.is_empty() {
            self.wrote |= self.part == Part::Text;
            out.push(if self.part == Part::Reasoning { Event::Reasoning(text) } else { Event::Text(text) });
        }
    }

    /// The message after a header.
    fn message(&mut self, out: &mut Vec<Event>) {
        let header = self.take();
        self.name = header.split_once("to=").map_or("user", |(_, to)| to.trim()).to_owned();
        let part = match self.name.as_str() {
            "self" => Part::Reasoning,
            "user" | "commentary" => Part::Text,
            _ => Part::Call,
        };
        self.enter(part, out);
        if part == Part::Text && self.wrote {
            self.emit("\n\n".to_owned(), out);
        }
    }
}

impl AnswerParser for Parser {
    fn push(&mut self, token: u32) -> Vec<Event> {
        let (ids, mut out) = (self.ids, Vec::new());
        match token {
            t if t == ids.start => self.enter(Part::Header, &mut out),
            t if t == ids.message && self.part == Part::Header => self.message(&mut out),
            t if t == ids.end => self.enter(Part::Between, &mut out),
            t if t == ids.end_turn || t == ids.end_text => {
                self.enter(Part::Between, &mut out);
                out.push(Event::End);
            }
            _ => {
                let bytes = self.tokenizer.token_bytes(token);
                if matches!(self.part, Part::Header | Part::Call) {
                    self.bytes.extend(bytes);
                } else {
                    let text = self.text.push(&bytes);
                    self.emit(text, &mut out);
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
    use serde_json::json;

    use super::*;

    #[test]
    fn dates() {
        for (days, want) in [(0, (1970, 1, 1)), (11_016, (2000, 2, 29)), (20_809, (2026, 12, 22)), (20_819, (2027, 1, 1))] {
            assert_eq!(date(days), want);
        }
    }

    #[test]
    fn a_short_conversation() {
        let mut answer = Message::new(Role::Assistant, "Hello.");
        answer.reasoning = "A greeting.".into();
        let messages =
            [Message::new(Role::System, "Be brief."), Message::new(Role::User, "Hi"), answer, Message::new(Role::User, END)];
        let p = prompt(&messages, &[], Effort::High, "2026-12-22").unwrap();
        let (system, rest) = p.text.split_once(END_TURN).unwrap();
        assert!(system.contains("Current date: 2026-12-22.\n\nBe brief.\n\nReasoning strength: 256.\n\nUse the"));
        assert!(system.ends_with("\n\n# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert_eq!(
            rest,
            "<|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>A greeting.<|eom|>\
             <|start|>assistant to=user<|message|>Hello.<|eot|><|start|>user<|message|><|eom|><|eot|><|start|>assistant"
        );
        assert_eq!(&p.text[p.literal.last().unwrap().clone()], END);
    }

    #[test]
    fn calls() {
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object",
            "properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}});
        let arguments = json!({"s": "4\n2 ", "n": 42, "o<": {"a": [1, true]}}).as_object().unwrap().clone();
        let call = ToolCall { id: Some("1".into()), name: "f".into(), arguments };
        let mut answer = Message::new(Role::Assistant, "Look:");
        answer.calls = vec![call.clone(), call.clone()];
        let mut result = Message::new(Role::Tool, "42");
        result.call_id = Some("1".into());
        let p = prompt(&[answer, result], &[tool.clone()], Effort::Low, "2026-12-22").unwrap();
        assert!(p.text.contains(
            "\n{\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": \
             {\"s\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}, \"additionalProperties\": false}}\n\n"
        ));
        assert!(p.text.contains("\"commentary\", \"[func_name] (e.g., f)\", \"user\".<|eot|>"));
        let body = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">4\n2 </atem:parameter>\n\
                    <atem:parameter name=\"n\">42</atem:parameter>\n<atem:parameter name=\"o&lt;\">{\"a\": [1, true]}\
                    </atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let end = format!(
            "<|start|>assistant to=commentary<|message|>Look:<|eom|><|start|>assistant to=f<|message|>{body}<|eom|>\
             <|start|>assistant to=f<|message|>{body}<|eot|><|start|>tool f<|message|><tool_output name=\"f\">\n42\n\
             </tool_output><|eot|><|start|>assistant"
        );
        assert!(p.text.ends_with(&end), "{}", p.text);
        let types = parameter_types(&[tool]);
        assert_eq!(parse_call("f", body, &types), Some(ToolCall { id: None, ..call }));
        for bad in ["", "f(1)", "<atem:invoke name=\"f\">\n", "<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">1"] {
            assert_eq!(parse_call("f", bad, &types), None);
        }
    }

    #[test]
    fn times_of_frames() {
        assert_eq!((FRAMES.before)(0, [0.0, 0.5]), "Time: 0.0s");
        assert_eq!((FRAMES.before)(1, [12.04, 12.5]), "<|vid_frame_separator|>Time: 12.0s");
    }
}
