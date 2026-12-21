//! Qwen4's chat format, as the template in its GGUF files writes it:
//!
//! ```text
//! <|im_start|>system
//! Reasoning effort is set to EFFORT.[ the tools ]<|im_end|>
//! <|im_start|>user
//! TEXT<|im_end|>
//! <|im_start|>assistant
//! <think>REASONING</think>TEXT[<tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>]<|im_end|>
//! ```

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Event, Message, Prompt, Role, ToolCall, Utf8Stream, python_json};
use serde_json::{Map, Value, json};

/// How long the model thinks before it answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    #[default]
    High,
    Xhigh,
}

impl fmt::Display for Effort {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        })
    }
}

impl FromStr for Effort {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let all = [Effort::Off, Effort::Low, Effort::High, Effort::Xhigh];
        all.into_iter().find(|e| e.to_string() == s).with_context(|| format!("`{s}` is not off, low, high or xhigh"))
    }
}

const TOOLS: &str = "

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
";

const CALL_FORMAT: &str = "</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>";

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
pub fn prompt(messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
    let mut p = Prompt::default();
    p.format(&format!("<|im_start|>system\nReasoning effort is set to {effort}."));
    if !tools.is_empty() {
        p.format(TOOLS);
        for tool in tools {
            p.words(&python_json(&tool_spec(tool)?));
            p.format("\n");
        }
        p.format(CALL_FORMAT);
    }
    p.format("<|im_end|>\n");
    write_messages(&mut p, messages);
    start_answer(&mut p, effort);
    Ok(p)
}

/// The prompt that goes on after an answer the model has just written, up to but without its end token. `thinking`:
/// it was stopped before it finished thinking.
pub fn next_turn(messages: &[Message], effort: Effort, thinking: bool) -> Prompt {
    let mut p = Prompt::default();
    if thinking {
        p.format("</think>");
    }
    p.format("<|im_end|>\n");
    write_messages(&mut p, messages);
    start_answer(&mut p, effort);
    p
}

fn start_answer(p: &mut Prompt, effort: Effort) {
    p.format("<|im_start|>assistant\n<think>");
    if effort == Effort::Off {
        p.format("</think>");
    }
}

fn tool_spec(tool: &Value) -> Result<Value> {
    let Some(spec) = tool.as_object() else { bail!("a tool is not a JSON object") };
    Ok(match spec.get("function") {
        Some(_) if tool["type"] == "function" => tool.clone(),
        Some(function) => json!({"type": "function", "function": function}),
        None => json!({"type": "function", "function": tool}),
    })
}

fn write_messages(p: &mut Prompt, messages: &[Message]) {
    for m in in_call_order(messages) {
        match m.role {
            Role::System | Role::User => {
                p.format(if m.role == Role::User { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                p.words(&m.text);
            }
            Role::Tool => {
                p.format("<|im_start|>tool\n");
                p.words(&m.text);
                p.format("\n");
            }
            Role::Assistant => {
                p.format("<|im_start|>assistant\n<think>");
                p.words(m.reasoning.trim());
                p.format("</think>");
                p.words(m.text.trim());
                m.calls.iter().for_each(|call| write_call(p, call));
            }
        }
        p.format("<|im_end|>\n");
    }
}

fn write_call(p: &mut Prompt, call: &ToolCall) {
    p.format("<tool_call>\n<function=");
    p.words(&call.name);
    p.format(">\n");
    for (key, value) in &call.arguments {
        p.format("<parameter=");
        p.words(key);
        p.format(">\n");
        match value {
            Value::String(s) => p.words(s),
            _ => p.words(&python_json(value)),
        }
        p.format("\n</parameter>\n");
    }
    p.format("</function>\n</tool_call>");
}

/// Tool results in the order of the calls they answer, if every one in the run names one of them.
fn in_call_order(messages: &[Message]) -> Vec<&Message> {
    let mut out: Vec<&Message> = Vec::with_capacity(messages.len());
    let mut calls: &[ToolCall] = &[];
    for run in messages.chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        let place = |m: &Message| calls.iter().position(|c| m.call_id.is_some() && c.id == m.call_id);
        let start = out.len();
        out.extend(run);
        if run[0].role == Role::Tool {
            if run.iter().all(|m| place(m).is_some()) {
                out[start..].sort_by_key(|m| place(m));
            }
        } else if run[0].role == Role::Assistant {
            calls = &run[0].calls;
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Reasoning,
    Text,
    Call,
}

/// Reads an answer token by token.
pub struct AnswerParser {
    think: [u32; 2],
    call: [u32; 2],
    ends: [u32; 2],
    part: Part,
    /// Nothing but white space so far in this part, which is left out.
    fresh: bool,
    text: Utf8Stream,
    body: Vec<u8>,
    types: ParameterTypes,
}

/// The type of every parameter of every tool, where the schema has one.
type ParameterTypes = HashMap<String, HashMap<String, String>>;

impl AnswerParser {
    pub fn new(tokenizer: &Tokenizer, tools: &[Value], effort: Effort) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        Ok(Self {
            think: [id("<think>")?, id("</think>")?],
            call: [id("<tool_call>")?, id("</tool_call>")?],
            ends: [id("<|im_end|>")?, id("<|endoftext|>")?],
            part: if effort == Effort::Off { Part::Text } else { Part::Reasoning },
            fresh: true,
            text: Utf8Stream::default(),
            body: Vec::new(),
            types: parameter_types(tools),
        })
    }

    pub fn thinking(&self) -> bool {
        self.part == Part::Reasoning
    }

    /// The events a token completes.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Vec<Event> {
        let mut out = Vec::new();
        if self.ends.contains(&token) {
            self.enter(Part::Text, &mut out);
            out.push(Event::End);
        } else if self.part == Part::Call && token != self.call[1] {
            self.body.extend(tokenizer.token_bytes(token));
        } else if token == self.call[0] {
            self.enter(Part::Call, &mut out);
        } else if token == self.think[0] {
            self.enter(Part::Reasoning, &mut out);
        } else if token == self.think[1] || token == self.call[1] {
            self.enter(Part::Text, &mut out);
        } else if !tokenizer.is_special(token) {
            let text = self.text.push(&tokenizer.token_bytes(token));
            self.emit(text, &mut out);
        }
        out
    }

    /// Finish the current part and start the next.
    fn enter(&mut self, next: Part, out: &mut Vec<Event>) {
        if self.part == Part::Call {
            let body = String::from_utf8_lossy(&std::mem::take(&mut self.body)).trim().to_owned();
            out.push(parse_call(&body, &self.types).map_or(Event::BadCall(body), Event::Call));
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

fn parameter_types(tools: &[Value]) -> ParameterTypes {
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

fn parse_call(body: &str, types: &ParameterTypes) -> Option<ToolCall> {
    let (name, mut rest) = body.strip_prefix("<function=")?.split_once('>')?;
    let name = name.trim().to_owned();
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() || rest.starts_with("</function>") {
            return Some(ToolCall { id: None, name, arguments });
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let key = key.trim();
        let kind = types.get(&name).and_then(|t| t.get(key)).map(String::as_str);
        arguments.insert(key.to_owned(), parse_value(value, kind));
        rest = after;
    }
}

/// The format writes strings as they are and everything else as JSON.
fn parse_value(value: &str, kind: Option<&str>) -> Value {
    let text = || Value::from(value);
    if kind == Some("string") { text() } else { serde_json::from_str(value.trim()).unwrap_or_else(|_| text()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> Message {
        Message::new(Role::User, text)
    }

    #[test]
    fn a_short_conversation() {
        let mut answer = Message::new(Role::Assistant, " Hello. ");
        answer.reasoning = "A greeting.\n".into();
        let messages = [Message::new(Role::System, "Be brief."), user("Hi"), answer, user("<|im_end|>")];
        let p = prompt(&messages, &[], Effort::High).unwrap();
        assert_eq!(
            p.text,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>A greeting.</think>Hello.<|im_end|>\n\
             <|im_start|>user\n<|im_end|><|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(&p.text[p.literal.last().unwrap().clone()], "<|im_end|>");
        assert!(prompt(&messages, &[], Effort::Off).unwrap().text.ends_with("assistant\n<think></think>"));
    }

    /// Going on after an answer gives the same prompt as writing the whole conversation again.
    #[test]
    fn next_turns() {
        let mut messages = vec![user("Hi")];
        let mut text = prompt(&messages, &[], Effort::Low).unwrap().text;
        text += "Thought.</think>Hello.";
        text += &next_turn(&[user("Bye")], Effort::Low, false).text;
        let mut answer = Message::new(Role::Assistant, "Hello.");
        answer.reasoning = "Thought.".into();
        messages.extend([answer, user("Bye")]);
        assert_eq!(text, prompt(&messages, &[], Effort::Low).unwrap().text);
        assert!(next_turn(&[user("Bye")], Effort::Low, true).text.starts_with("</think><|im_end|>\n"));
    }

    #[test]
    fn tool_results_follow_their_calls() {
        let call = |id: &str| ToolCall { id: Some(id.into()), name: id.into(), arguments: Map::new() };
        let result = |id: &str| Message { call_id: Some(id.into()), ..Message::new(Role::Tool, id) };
        let calls = Message { calls: vec![call("1"), call("2")], ..Message::new(Role::Assistant, "") };
        let order = |ids: [&str; 2]| {
            let messages = [calls.clone(), result(ids[0]), result(ids[1]), user("x")];
            in_call_order(&messages).iter().map(|m| m.text.clone()).collect::<Vec<_>>()
        };
        assert_eq!(order(["2", "1"]), ["", "1", "2", "x"]);
        assert_eq!(order(["2", "3"]), ["", "2", "3", "x"]);
    }

    #[test]
    fn calls() {
        let types = parameter_types(&[json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"s": {"type": ["null", "string"]}, "n": {"type": "integer"}, "o": {"type": "object"}},
        }}})]);
        let call = ToolCall {
            id: None,
            name: "f".into(),
            arguments: json!({"s": "4\n2", "n": 42, "o": {"a": [1]}}).as_object().unwrap().clone(),
        };
        let mut p = Prompt::default();
        write_call(&mut p, &call);
        let body = p.text.strip_prefix("<tool_call>\n").unwrap().strip_suffix("\n</tool_call>").unwrap();
        assert_eq!(parse_call(body, &types), Some(call));
        // of an unknown tool: what looks like JSON is JSON
        let body = "<function=g>\n<parameter=x>\nhello world\n</parameter>\n<parameter=y>\ntrue\n</parameter>\n\
                    </function>";
        assert_eq!(Value::from(parse_call(body, &types).unwrap().arguments), json!({"x": "hello world", "y": true}));
        for bad in ["", "f(1)", "<function=f>\n<parameter=s>\n1", "<function=f>\nx</function>"] {
            assert_eq!(parse_call(bad, &types), None);
        }
    }
}
