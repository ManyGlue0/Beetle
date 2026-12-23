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
use monopoly_core::chat::{Effort, Marks, Message, Prompt, Role, in_call_order, python_json};
use monopoly_runtime::{AnswerParser, CallForm, ChatFormat, ImageReader, Markers, TagParser, function_tags};
use monopoly_vision::{Reader, Viewer, Words};
use serde_json::{Value, json};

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

/// What a video becomes says itself where each image starts and ends.
const MARKS: Marks =
    Marks { image: "<|vision_start|><|image_pad|><|vision_end|>", sound: "", video: "<|image_pad|>", speech: "" };
/// The time in the middle before each pair of frames.
const FRAMES: Words = Words {
    before: |_, [first, last]| format!("<{:.1} seconds><|vision_start|>", (first + last) / 2.0),
    after: "<|vision_end|>",
};

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    images: Option<Viewer>,
    markers: Markers,
    call_end: u32,
}

impl Chat {
    /// `images`: how the model takes images, if it does.
    pub fn new(tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let markers = Markers {
            think: Some(id("<think>")?),
            may_think: false,
            think_end: id("</think>")?,
            close: vec![id("</think>")?],
            text: None,
            call: Some(id("<tool_call>")?),
            before_call: Vec::new(),
            ends: vec![id("<|im_end|>")?, id("<|endoftext|>")?],
        };
        let images = images.map(|reader| Viewer::new(reader, tokenizer.clone(), FRAMES));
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

    fn parser(&self, tools: &[Value], effort: Effort, _: bool) -> Box<dyn AnswerParser> {
        let form = CallForm { end: self.call_end, parse: function_tags::parse };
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

/// The value of a tool call's parameter: strings as they are, everything else as JSON.
fn argument(value: &Value) -> String {
    value.as_str().map_or_else(|| python_json(value), str::to_owned)
}

fn write_messages(p: &mut Prompt, messages: &[Message]) {
    for m in in_call_order(messages) {
        match m.role {
            Role::System | Role::User => {
                p.format(if m.role == Role::User { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                p.content_with(m, MARKS);
            }
            Role::Tool => {
                p.format("<|im_start|>tool\n");
                p.content_with(m, MARKS);
                p.format("\n");
            }
            Role::Assistant => {
                p.format("<|im_start|>assistant\n<think>");
                p.words(m.reasoning.trim());
                p.format("</think>");
                p.words(m.text.trim());
                m.calls.iter().for_each(|call| function_tags::write(p, call, argument));
            }
        }
        p.format("<|im_end|>\n");
    }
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
}
