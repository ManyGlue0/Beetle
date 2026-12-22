//! Makes conversations of the rows of a dataset.
//!
//! Inside the messages, `<think>` blocks become reasoning, the JSON in `<tool_call>` tool calls, and the `<tools>` of
//! a system prompt tools, so that the model learns all of them in its own format.

use std::collections::VecDeque;

use monopoly_core::chat::{Message, Role, ToolCall};
use serde_json::{Map, Value};

use crate::format::{Format, Keys};
use crate::template;

/// Something to learn from.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Chat { messages: Vec<Message>, tools: Vec<Value> },
    Text(String),
}

/// Why a row cannot be used. Rows with the same reason are counted together.
pub type Skip = String;

const BAD_CALL: &str = "a tool call is not valid JSON";
const BAD_TOOLS: &str = "the tools are not valid JSON";
/// How other models write tool calls, which this one should not learn.
const FOREIGN: [&str; 7] = [
    "<start_function_call>",
    "<|python_tag|>",
    "[TOOL_CALLS]",
    "<functioncall>",
    "<function_call>",
    "<|tool_call|>",
    "<tool_code>",
];

pub fn convert(format: &Format, row: &Value) -> Result<Item, Skip> {
    if !row.is_object() {
        return Err("not a JSON object".into());
    }
    let tools = |column: &Option<String>| column.as_ref().map_or(Ok(Vec::new()), |column| tools(&row[column]));
    let string = |column: &str| row[column].as_str().unwrap_or_default();
    match format {
        Format::Turns { column, keys, tools: defined } => {
            let mut chat = Chat { tools: tools(defined)?, ..Chat::default() };
            chat.turns(&row[column], keys)?;
            chat.finish()
        }
        Format::Split { prompt, answer, keys, tools: defined } => {
            let mut chat = Chat { tools: tools(defined)?, ..Chat::default() };
            chat.turns(&row[prompt], keys)?;
            chat.turns(&row[answer], keys)?;
            chat.finish()
        }
        Format::Pair { system, prompt, input, answer } => {
            let mut request = string(prompt).trim().to_owned();
            if let Some(input) = input.as_ref().map(|input| string(input).trim()).filter(|s| !s.is_empty()) {
                request = format!("{request}\n\n{input}");
            }
            if request.is_empty() {
                return Err("an empty request".into());
            }
            // of several answers the first
            let answer = row[answer].as_str().or(row[answer][0].as_str()).unwrap_or_default();
            let mut chat = Chat::default();
            if let Some(system) = system.as_ref().map(|system| string(system).trim()).filter(|s| !s.is_empty()) {
                chat.turn("system", system, &Value::Null)?;
            }
            chat.turn("user", &request, &Value::Null)?;
            chat.turn("assistant", answer, &Value::Null)?;
            chat.finish()
        }
        Format::Templated { column, template } => {
            let mut chat = Chat::default();
            for (role, text) in template::turns(*template, string(column))? {
                chat.turn(&role, &text, &Value::Null)?;
            }
            chat.finish()
        }
        Format::Text { column } => match string(column) {
            text if text.trim().is_empty() => Err("an empty text".into()),
            text => Ok(Item::Text(text.into())),
        },
    }
}

/// A conversation under construction.
#[derive(Default)]
struct Chat {
    messages: Vec<Message>,
    tools: Vec<Value>,
    /// The id and name of the calls that have no result yet.
    waiting: VecDeque<(String, String)>,
    calls: usize,
}

impl Chat {
    fn turns(&mut self, turns: &Value, keys: &Keys) -> Result<(), Skip> {
        for turn in turns.as_array().ok_or("no conversation")? {
            let role = turn[&keys.role].as_str().ok_or("a turn without a role")?;
            self.turn(role, &content(&turn[&keys.content])?, turn)?;
        }
        Ok(())
    }

    /// `turn`: the whole turn, for what else it says.
    fn turn(&mut self, role: &str, text: &str, turn: &Value) -> Result<(), Skip> {
        match role.trim().to_ascii_lowercase().as_str() {
            "system" | "developer" | "sys" => {
                if let Some(text) = self.system(&clean(text))? {
                    self.messages.push(Message::new(Role::System, text));
                }
            }
            "user" | "human" | "prompter" | "question" | "customer" | "usr" => {
                self.messages.push(Message::new(Role::User, clean(text)));
            }
            "assistant" | "gpt" | "model" | "bot" | "chatgpt" | "bing" | "bard" | "ai" | "answer" | "character"
            | "char" | "gpt4" | "claude" => self.answer(text, turn)?,
            "function_call" | "tool_call" | "tool_calls" | "function-call" => {
                let calls = self.calls(&json(text).ok_or(BAD_CALL)?)?;
                match self.messages.last_mut().filter(|m| m.role == Role::Assistant) {
                    Some(answer) => answer.calls.extend(calls),
                    None => self.messages.push(Message { calls, ..Message::new(Role::Assistant, "") }),
                }
            }
            "tool" | "observation" | "function_response" | "function" | "ipython" | "tool_response"
            | "tool_result" | "function-response" => {
                let id = turn["tool_call_id"].as_str();
                if !text.contains("<tool_response>") {
                    self.result(id, turn["name"].as_str(), clean(text));
                }
                // Hermes: one block for each call
                for block in text.split("<tool_response>").skip(1) {
                    let block = block.split("</tool_response>").next().unwrap_or_default().trim();
                    let value: Value = serde_json::from_str(block).unwrap_or_default();
                    self.result(id, value["name"].as_str(), block.into());
                }
            }
            _ => return Err(format!("unknown role `{role}`")),
        }
        Ok(())
    }

    /// Takes the tools out of a system prompt. A prompt that only explains how to write calls in XML goes with them:
    /// the model has a format of its own for that.
    fn system(&mut self, text: &str) -> Result<Option<String>, Skip> {
        // the prompt may also mention the tags in a sentence
        let blocks = text.match_indices("<tools>").filter_map(|(at, tag)| {
            let start = at + tag.len();
            let end = start + text[start..].find("</tools>")?;
            Some((at, text[start..end].trim(), end + "</tools>".len()))
        });
        let mut blocks = blocks.filter(|(_, body, _)| body.starts_with(['[', '{']));
        let Some((start, body, end)) = blocks.next() else { return Ok(Some(text.into())) };
        let name = |tool: &Value| function(tool)["name"].clone();
        for tool in tools(&body.into())? {
            if !self.tools.iter().any(|known| name(known) == name(&tool)) {
                self.tools.push(tool);
            }
        }
        let rest = format!("{}{}", &text[..start], &text[end..]);
        let explains = ["<tool_call>", "<tools>", "function calling ai model", "function signatures"];
        let lower = rest.to_ascii_lowercase();
        let keep = !explains.iter().any(|s| lower.contains(s)) && !rest.trim().is_empty();
        Ok(keep.then(|| rest.trim().into()))
    }

    fn answer(&mut self, text: &str, turn: &Value) -> Result<(), Skip> {
        let mut message = Message::new(Role::Assistant, "");
        let mut text = clean(text);
        for (open, close) in [("<think>", "</think>"), ("<thinking>", "</thinking>")] {
            if let Some((reasoning, rest)) = text.strip_prefix(open).and_then(|s| s.split_once(close)) {
                message.reasoning = reasoning.trim().into();
                text = rest.trim().into();
                break;
            }
        }
        let mut calls = Vec::new();
        while let Some((before, call)) = text.split_once("<tool_call>") {
            let (call, after) = call.split_once("</tool_call>").unwrap_or((call, ""));
            calls.extend(json(call).ok_or(BAD_CALL)?);
            text = format!("{}{after}", before.trim_end()).trim().into();
        }
        if let Some(syntax) = FOREIGN.iter().find(|syntax| text.contains(**syntax)) {
            return Err(format!("a tool call as another model writes it ({syntax})"));
        }
        message.text = text;
        calls.extend(turn["tool_calls"].as_array().into_iter().flatten().cloned());
        message.calls = self.calls(&calls)?;
        for key in ["reasoning_content", "reasoning", "thinking"] {
            if let Some(reasoning) = turn[key].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                message.reasoning = reasoning.into();
            }
        }
        self.messages.push(message);
        Ok(())
    }

    /// Calls as OpenAI, Glaive or Hermes write them, which now wait for their results.
    fn calls(&mut self, calls: &[Value]) -> Result<Vec<ToolCall>, Skip> {
        let calls = calls.iter().map(|call| {
            let called = function(call);
            let name = called["name"].as_str().ok_or(BAD_CALL)?.to_owned();
            let given = ["arguments", "parameters", "args", "input"].iter().map(|key| &called[*key]);
            let arguments = match given.into_iter().find(|v| !v.is_null()) {
                None => Map::new(),
                Some(Value::Object(arguments)) => arguments.clone(),
                Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
                Some(Value::String(s)) => serde_json::from_str(s).map_err(|_| BAD_CALL)?,
                Some(_) => return Err(BAD_CALL.into()),
            };
            self.calls += 1;
            // the format has to find the call a result belongs to
            let id = call["id"].as_str().map_or_else(|| format!("call_{}", self.calls), Into::into);
            self.waiting.push_back((id.clone(), name.clone()));
            Ok(ToolCall { id: Some(id), name, arguments })
        });
        calls.collect()
    }

    /// The result of the call with this id, else of the first one of this tool, else of the first.
    fn result(&mut self, id: Option<&str>, name: Option<&str>, text: String) {
        let by_id = self.waiting.iter().position(|call| Some(call.0.as_str()) == id);
        let by_name = || self.waiting.iter().position(|call| Some(call.1.as_str()) == name);
        let call = self.waiting.remove(by_id.or_else(by_name).unwrap_or(0));
        self.messages.push(Message { call_id: call.map(|(id, _)| id), ..Message::new(Role::Tool, text) });
    }

    fn finish(mut self) -> Result<Item, Skip> {
        // what comes after the last answer teaches nothing
        let answers = self.messages.iter().rposition(|m| m.role == Role::Assistant).ok_or("no answer")?;
        self.messages.truncate(answers + 1);
        let empty = |m: &Message| m.text.trim().is_empty() && m.reasoning.is_empty() && m.calls.is_empty();
        if self.messages.iter().any(|m| m.role == Role::Assistant && empty(m)) {
            return Err("an empty answer".into());
        }
        Ok(Item::Chat { messages: self.messages, tools: self.tools })
    }
}

/// Without the marks that other formats leave at the end of a turn.
pub fn clean(text: &str) -> String {
    const ENDS: [&str; 7] =
        ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|endoftext|>", "<|end|>", "<eos>"];
    let mut text = text.trim();
    for end in ENDS {
        text = text.trim_end_matches(end).trim_end();
    }
    text.into()
}

/// The text of a message's content: a string, or a list of parts.
fn content(content: &Value) -> Result<String, Skip> {
    let Value::Array(parts) = content else {
        return Ok(match content {
            Value::Null => String::new(),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        });
    };
    let mut text = String::new();
    for part in parts {
        let kind = part["type"].as_str().unwrap_or("text");
        if ["image", "audio", "video"].iter().any(|other| kind.contains(other)) {
            return Err("it has images or sound, and only text can be learned".into());
        }
        text += part.as_str().or(part["text"].as_str()).unwrap_or_default();
    }
    Ok(text)
}

fn function(v: &Value) -> &Value {
    v.get("function").filter(|v| v.is_object()).unwrap_or(v)
}

/// Definitions of tools: JSON, or a string that holds it.
fn tools(v: &Value) -> Result<Vec<Value>, Skip> {
    let tools = match v {
        Value::Null => return Ok(Vec::new()),
        Value::String(s) if s.trim().is_empty() => return Ok(Vec::new()),
        Value::String(s) => json(s).ok_or(BAD_TOOLS)?,
        Value::Array(tools) => tools.clone(),
        Value::Object(_) => vec![v.clone()],
        _ => return Err(BAD_TOOLS.into()),
    };
    let tools = tools.into_iter().map(|tool| {
        let tool = match &tool {
            Value::String(s) => serde_json::from_str(s).map_err(|_| BAD_TOOLS)?,
            _ => tool,
        };
        if function(&tool)["name"].is_string() { Ok(tool) } else { Err("a tool without a name".into()) }
    });
    tools.collect()
}

/// The JSON values of a text, which are in a list or follow each other.
fn json(text: &str) -> Option<Vec<Value>> {
    let mut values = Vec::new();
    for value in serde_json::Deserializer::from_str(text).into_iter() {
        match value.ok()? {
            Value::Array(list) => values.extend(list),
            value => values.push(value),
        }
    }
    let list = text.trim_start().starts_with('[');
    (list || !values.is_empty()).then_some(values)
}
