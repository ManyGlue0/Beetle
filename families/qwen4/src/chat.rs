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

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Effort, Message, Prompt, Role, ToolCall, in_call_order, python_json};
use monopoly_runtime::{
    AnswerParser, CallForm, ChatFormat, ImageReader, Markers, ParameterTypes, TagParser, parse_value,
};
use serde_json::{Map, Value, json};

use crate::vision::Reader;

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

const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    images: Option<Reader>,
    markers: Markers,
    call_end: u32,
}

impl Chat {
    /// `images`: how the model takes images, if it does.
    pub fn new(tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let markers = Markers {
            think: id("<think>")?,
            think_end: id("</think>")?,
            close: vec![id("</think>")?],
            text: None,
            call: id("<tool_call>")?,
            before_call: Vec::new(),
            ends: vec![id("<|im_end|>")?, id("<|endoftext|>")?],
        };
        Ok(Self { call_end: id("</tool_call>")?, markers, images, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Off, Effort::Low, Effort::High, Effort::Xhigh]
    }

    fn default_effort(&self) -> Effort {
        Effort::High
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        prompt(messages, tools, effort)
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        next_turn(messages, effort, open)
    }

    fn parser(&self, tools: &[Value], effort: Effort) -> Box<dyn AnswerParser> {
        let form = CallForm { end: self.call_end, parse: parse_call };
        Box::new(TagParser::new(self.tokenizer.clone(), &self.markers, form, tools, effort != Effort::Off))
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_ref().map(|reader| reader as _)
    }
}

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
fn next_turn(messages: &[Message], effort: Effort, thinking: bool) -> Prompt {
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
                p.content(m, IMAGE);
            }
            Role::Tool => {
                p.format("<|im_start|>tool\n");
                p.content(m, IMAGE);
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

#[cfg(test)]
mod tests {
    use monopoly_runtime::parameter_types;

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
