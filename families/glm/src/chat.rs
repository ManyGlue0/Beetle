//! GLM's chat format, as the template in its GGUF files writes it (all on one line but for the tools):
//!
//! ```text
//! [gMASK]<sop><|system|>Reasoning Effort: EFFORT[<|system|>THE TOOLS]<|system|>TEXT<|user|>TEXT
//! <|assistant|><think>REASONING</think>TEXT
//! [<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>]
//! <|observation|><tool_response>TEXT</tool_response>
//! ```
//!
//! Nothing ends a turn but the token that starts the next one.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Effort, Message, Prompt, Role, ToolCall, in_call_order, python_json};
use monopoly_runtime::{
    AnswerParser, CallForm, ChatFormat, ImageReader, Markers, ParameterTypes, TagParser, parse_value,
};
use serde_json::{Map, Value};

const TOOLS: &str = "<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
";

const CALL_FORMAT: &str = "</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}\
</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    call_end: u32,
}

impl Chat {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let markers = Markers {
            think: Some(id("<think>")?),
            may_think: false,
            think_end: id("</think>")?,
            close: vec![id("</think>")?],
            text: None,
            call: Some(id("<tool_call>")?),
            before_call: Vec::new(),
            ends: vec![id("<|user|>")?, id("<|observation|>")?, id("<|endoftext|>")?],
        };
        Ok(Self { call_end: id("</tool_call>")?, markers, tokenizer })
    }
}

impl ChatFormat for Chat {
    /// It always thinks.
    fn efforts(&self) -> &[Effort] {
        &[Effort::Low, Effort::High, Effort::Xhigh]
    }

    fn default_effort(&self) -> Effort {
        Effort::Xhigh
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        prompt(messages, tools, effort)
    }

    fn next_turn(&self, messages: &[Message], _: Effort, thinking: bool) -> Prompt {
        next_turn(messages, thinking)
    }

    fn parser(&self, tools: &[Value], _: Effort, _: bool) -> Box<dyn AnswerParser> {
        let form = CallForm { end: self.call_end, parse: |body, types| parse_call(body, types).into_iter().collect() };
        Box::new(TagParser::new(self.tokenizer.clone(), &self.markers, form, tools, true))
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        None
    }
}

fn prompt(messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
    let mut p = Prompt::default();
    p.format("[gMASK]<sop><|system|>Reasoning Effort: ");
    p.format(match effort {
        Effort::Off | Effort::Low => "Low",
        Effort::Medium | Effort::High => "High",
        Effort::Xhigh => "Max",
    });
    if !tools.is_empty() {
        p.format(TOOLS);
        for tool in tools {
            let tool = tool.get("function").unwrap_or(tool);
            let mut tool = tool.as_object().context("a tool is not a JSON object")?.clone();
            tool.shift_remove("strict");
            p.words(&python_json(&tool.into()));
            p.format("\n");
        }
        p.format(CALL_FORMAT);
    }
    write_messages(&mut p, messages);
    p.format("<|assistant|><think>");
    Ok(p)
}

fn next_turn(messages: &[Message], thinking: bool) -> Prompt {
    let mut p = Prompt::default();
    if thinking {
        p.format("</think>");
    }
    write_messages(&mut p, messages);
    p.format("<|assistant|><think>");
    p
}

fn write_messages(p: &mut Prompt, messages: &[Message]) {
    // all results of an answer's calls follow one marker
    let mut results = false;
    for m in in_call_order(messages) {
        match m.role {
            Role::System | Role::User => {
                p.format(if m.role == Role::User { "<|user|>" } else { "<|system|>" });
                p.words(&m.text);
            }
            Role::Tool => {
                p.format(if results { "<tool_response>" } else { "<|observation|><tool_response>" });
                p.words(&m.text);
                p.format("</tool_response>");
            }
            Role::Assistant => {
                p.format("<|assistant|><think>");
                p.words(&m.reasoning);
                p.format("</think>");
                p.words(m.text.trim());
                m.calls.iter().for_each(|call| write_call(p, call));
            }
        }
        results = m.role == Role::Tool;
    }
}

fn write_call(p: &mut Prompt, call: &ToolCall) {
    p.format("<tool_call>");
    p.words(&call.name);
    for (key, value) in &call.arguments {
        p.format("<arg_key>");
        p.words(key);
        p.format("</arg_key><arg_value>");
        match value {
            Value::String(s) => p.words(s),
            _ => p.words(&python_json(value)),
        }
        p.format("</arg_value>");
    }
    p.format("</tool_call>");
}

fn parse_call(body: &str, types: &ParameterTypes) -> Option<ToolCall> {
    let (name, mut rest) = body.split_at(body.find("<arg_key>").unwrap_or(body.len()));
    let name = name.trim().to_owned();
    if name.is_empty() || name.contains(['<', '>', '\n']) {
        return None;
    }
    let mut arguments = Map::new();
    while !rest.trim_start().is_empty() {
        let (key, after) = rest.trim_start().strip_prefix("<arg_key>")?.split_once("</arg_key>")?;
        let (value, after) = after.trim_start().strip_prefix("<arg_value>")?.split_once("</arg_value>")?;
        let key = key.trim();
        let kind = types.get(&name).and_then(|t| t.get(key)).map(String::as_str);
        arguments.insert(key.to_owned(), parse_value(value, kind));
        rest = after;
    }
    Some(ToolCall { id: None, name, arguments })
}

#[cfg(test)]
mod tests {
    use monopoly_runtime::parameter_types;
    use serde_json::json;

    use super::*;

    fn message(m: Value) -> Message {
        Message::from_json(&m).unwrap()
    }

    /// The prompts are what the template in the model file gives for the same conversations.
    #[test]
    fn conversations() {
        let mut messages = vec![
            message(json!({"role": "system", "content": "Be brief."})),
            message(json!({"role": "user", "content": " Hi "})),
        ];
        assert_eq!(
            prompt(&messages, &[], Effort::Low).unwrap().text,
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>Be brief.<|user|> Hi <|assistant|><think>"
        );
        let call = |id: &str, arguments: Value| {
            json!({"id": id, "type": "function", "function": {"name": "weather", "arguments": arguments.to_string()}})
        };
        messages.extend([
            message(json!({
                "role": "assistant", "content": "\nLet me look. ", "reasoning_content": "Hm.\n",
                "tool_calls": [call("1", json!({"city": "Rome", "days": 2})), call("2", json!({"city": "\"Oslo\""}))],
            })),
            message(json!({"role": "tool", "tool_call_id": "2", "content": "cold"})),
            message(json!({"role": "tool", "tool_call_id": "1", "content": "warm"})),
            message(json!({"role": "assistant", "content": "Done."})),
            message(json!({"role": "user", "content": "Bye"})),
        ]);
        let tools = [json!({"type": "function", "function": {
            "name": "weather", "description": "Get it", "strict": true, "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"},
            }},
        }})];
        let answer = concat!(
            "<|system|>Be brief.<|user|> Hi <|assistant|><think>Hm.\n</think>Let me look.",
            "<tool_call>weather<arg_key>city</arg_key><arg_value>Rome</arg_value>",
            "<arg_key>days</arg_key><arg_value>2</arg_value></tool_call>",
            "<tool_call>weather<arg_key>city</arg_key><arg_value>\"Oslo\"</arg_value></tool_call>",
            "<|observation|><tool_response>warm</tool_response><tool_response>cold</tool_response>",
            "<|assistant|><think></think>Done.<|user|>Bye<|assistant|><think>",
        );
        let schema = r#"{"name": "weather", "description": "Get it", "parameters": {"type": "object", "properties": {"#
            .to_owned()
            + r#""city": {"type": "string"}, "days": {"type": "integer"}}}}"#;
        let expected = format!("[gMASK]<sop><|system|>Reasoning Effort: Max{TOOLS}{schema}\n{CALL_FORMAT}{answer}");
        let written = prompt(&messages, &tools, Effort::Xhigh).unwrap();
        assert_eq!(written.text, expected);
        assert_eq!(&written.text[written.literal.last().unwrap().clone()], "Bye");
    }

    /// Going on after an answer gives the same prompt as writing the whole conversation again.
    #[test]
    fn next_turns() {
        let hi = message(json!({"role": "user", "content": "Hi"}));
        let bye = message(json!({"role": "user", "content": "Bye"}));
        let mut text = prompt(std::slice::from_ref(&hi), &[], Effort::High).unwrap().text;
        text += "Thought.</think>Hello.";
        text += &next_turn(std::slice::from_ref(&bye), false).text;
        let answer = message(json!({"role": "assistant", "content": "Hello.", "reasoning_content": "Thought."}));
        assert_eq!(text, prompt(&[hi, answer, bye.clone()], &[], Effort::High).unwrap().text);
        assert!(next_turn(&[bye], true).text.starts_with("</think><|user|>"));
    }

    #[test]
    fn calls() {
        let types = parameter_types(&[json!({"name": "f", "parameters": {
            "properties": {"s": {"type": "string"}, "n": {"type": "integer"}},
        }})]);
        let arguments = json!({"s": "4\n2 ", "n": 42, "unknown": [1]}).as_object().unwrap().clone();
        let call = ToolCall { id: None, name: "f".into(), arguments };
        let mut p = Prompt::default();
        write_call(&mut p, &call);
        let body = p.text.strip_prefix("<tool_call>").unwrap().strip_suffix("</tool_call>").unwrap();
        assert_eq!(parse_call(body, &types), Some(call));
        let spread = "f\n<arg_key>n</arg_key>\n<arg_value>1</arg_value>\n";
        assert_eq!(Value::from(parse_call(spread, &types).unwrap().arguments), json!({"n": 1}));
        assert!(parse_call("now", &types).unwrap().arguments.is_empty());
        for bad in ["", "f<arg_key>n</arg_key>", "f<arg_key>n</arg_key><arg_value>1", "f\n{\"n\": 1}"] {
            assert_eq!(parse_call(bad, &types), None);
        }
    }
}
