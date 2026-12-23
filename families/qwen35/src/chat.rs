//! The chat format of Qwen3.5 and its successors, as the templates in their GGUF files write it:
//!
//! ```text
//! <|im_start|>system
//! [EFFORT
//!
//! ][TOOLS
//!
//! ]TEXT<|im_end|>
//! <|im_start|>user
//! TEXT<|im_end|>
//! <|im_start|>assistant
//! <think>
//! REASONING
//! </think>
//!
//! TEXT<|im_end|>
//! ```
//!
//! What changed between versions is in the template: the first ones reason or do not, later ones know efforts. The
//! first ones forget the reasoning before the last message of the user, later ones keep all of it.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::chat::{Effort, Marks, MediaFile, Message, Prompt, Role, in_call_order, python_json};
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{AnswerParser, CallForm, ChatFormat, ImageReader, Markers, TagParser, function_tags};
use monopoly_vision::{Reader, Viewer, Words};
use serde_json::Value;

const TOOLS: &str = "# Tools

You have access to the following functions:

<tools>";

const CALL_FORMAT: &str = "
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within \
<tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell \
the user about function calls
</IMPORTANT>";

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key \
                     assumptions, consider plausible alternatives, and prioritize correctness, consistency, and \
                     clarity in the final answer.";
const LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the \
                   conclusion without unnecessary elaboration.";

pub const IMAGE_TOKEN: &str = "<|image_pad|>";
/// What a video becomes says itself where each image starts and ends.
const MARKS: Marks =
    Marks { image: "<|vision_start|><|image_pad|><|vision_end|>", sound: "", video: IMAGE_TOKEN, speech: "" };
/// The time in the middle before each pair of frames.
const FRAMES: Words = Words {
    before: |_, [first, last]| format!("<{:.1} seconds><|vision_start|>", (first + last) / 2.0),
    after: "<|vision_end|>",
};

/// What differs between the versions of the format.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Style {
    /// The system message can say how much to think.
    efforts: bool,
    /// The reasoning of all answers stays in the conversation, not only of those after the user's last message.
    keeps_reasoning: bool,
    /// Whether the model thinks if it is told nothing.
    thinks: bool,
    /// Values other than strings are JSON; otherwise only lists and objects are, and the rest is as Python prints it.
    json_values: bool,
}

impl Style {
    fn of(template: &str) -> Self {
        Self {
            efforts: template.contains("reasoning_effort"),
            keeps_reasoning: template.contains("preserve_thinking"),
            thinks: !template.contains("enable_thinking is defined and enable_thinking is true"),
            json_values: template.contains("args_value | string if args_value is string else args_value | tojson"),
        }
    }
}

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    style: Style,
    markers: Markers,
    call_end: u32,
    images: Option<Viewer>,
}

impl Chat {
    /// `images`: how the model takes images, if it does.
    pub fn new(model: &Header, tokenizer: Arc<Tokenizer>, images: Option<Reader>) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let line = |s: &str| tokenizer.encode_text(s);
        let think_end = id("</think>")?;
        let markers = Markers {
            think: Some(id("<think>")?),
            may_think: false,
            think_end,
            close: [line("\n")?, vec![think_end], line("\n\n")?].concat(),
            text: None,
            call: Some(id("<tool_call>")?),
            before_call: Vec::new(),
            ends: vec![id("<|im_end|>")?, id("<|endoftext|>")?],
        };
        let style = Style::of(model.str("tokenizer.chat_template").unwrap_or_default());
        let images = images.map(|reader| Viewer::new(reader, tokenizer.clone(), FRAMES));
        Ok(Self { call_end: id("</tool_call>")?, style, markers, images, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        match self.style.efforts {
            true => &[Effort::Off, Effort::Low, Effort::Medium, Effort::Xhigh],
            false => &[Effort::Off, Effort::High],
        }
    }

    fn default_effort(&self) -> Effort {
        let efforts = self.efforts();
        if self.style.thinks { efforts[efforts.len() - 1] } else { Effort::Off }
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        Ok(prompt(self.style, messages, tools, effort))
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        next_turn(self.style, messages, effort, open)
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
fn prompt(style: Style, messages: &[Message], tools: &[Value], effort: Effort) -> Prompt {
    let mut p = Prompt::default();
    let first = messages.iter().take_while(|m| m.role == Role::System).count();
    let (system, messages) = messages.split_at(first);
    let system: Vec<&str> = system.iter().map(|m| m.text.trim()).filter(|text| !text.is_empty()).collect();
    let instructions = match effort {
        Effort::Xhigh if style.efforts => XHIGH,
        Effort::Low if style.efforts => LOW,
        _ => "",
    };

    // the parts of the system message have an empty line between them
    let part = |p: &mut Prompt| p.format(if p.text.is_empty() { "<|im_start|>system\n" } else { "\n\n" });
    if !instructions.is_empty() {
        part(&mut p);
        p.format(instructions);
    }
    if !tools.is_empty() {
        part(&mut p);
        p.format(TOOLS);
        for tool in tools {
            p.format("\n");
            p.words(&python_json(tool));
        }
        p.format(CALL_FORMAT);
    }
    if !system.is_empty() {
        part(&mut p);
        p.words(&system.join("\n"));
    }
    if p.text.is_empty() && first > 0 && !style.efforts {
        // the first versions write an empty one too
        part(&mut p);
    }
    if !p.text.is_empty() {
        p.format("<|im_end|>\n");
    }
    write_messages(&mut p, style, messages);
    start_answer(&mut p, effort);
    p
}

/// The prompt that goes on after an answer the model has just written, up to but without its end token. `thinking`:
/// it was stopped before it finished thinking. The reasoning so far stays, even in the style that forgets it.
fn next_turn(style: Style, messages: &[Message], effort: Effort, thinking: bool) -> Prompt {
    let mut p = Prompt::default();
    if thinking {
        p.format("\n</think>\n\n");
    }
    p.format("<|im_end|>\n");
    write_messages(&mut p, style, messages);
    start_answer(&mut p, effort);
    p
}

fn start_answer(p: &mut Prompt, effort: Effort) {
    p.format("<|im_start|>assistant\n<think>\n");
    if effort == Effort::Off {
        p.format("\n</think>\n\n");
    }
}

/// The text of a message and its images and videos, without the space around it all.
fn content(p: &mut Prompt, m: &Message) {
    let (Some(first), Some(last)) = (m.media.first(), m.media.last()) else { return p.words(m.text.trim()) };
    let start = first.at - m.text[..first.at].trim_start().len();
    let end = last.at + m.text[last.at..].trim_end().len();
    let images = m.media.iter().map(|file| MediaFile { at: file.at - start, ..file.clone() });
    p.content_with(&Message { media: images.collect(), ..Message::new(m.role, &m.text[start..end]) }, MARKS);
}

fn write_messages(p: &mut Prompt, style: Style, messages: &[Message]) {
    let messages = in_call_order(messages);
    let asked = messages.iter().rposition(|m| m.role == Role::User);
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                p.format(if m.role == Role::User { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                content(p, m);
            }
            Role::Tool => {
                // results that follow each other are one message
                let is_tool = |i: usize| messages.get(i).is_some_and(|m| m.role == Role::Tool);
                if i == 0 || !is_tool(i - 1) {
                    p.format("<|im_start|>user");
                }
                p.format("\n<tool_response>\n");
                content(p, m);
                p.format("\n</tool_response>");
                if is_tool(i + 1) {
                    continue;
                }
            }
            Role::Assistant => {
                p.format("<|im_start|>assistant\n");
                if style.keeps_reasoning || asked.is_none_or(|asked| i > asked) {
                    p.format("<think>\n");
                    p.words(m.reasoning.trim());
                    p.format("\n</think>\n\n");
                }
                content(p, m);
                for (n, call) in m.calls.iter().enumerate() {
                    p.format(match n {
                        0 if m.text.trim().is_empty() => "",
                        0 => "\n\n",
                        _ => "\n",
                    });
                    function_tags::write(p, call, |value| argument(style, value));
                }
            }
        }
        p.format("<|im_end|>\n");
    }
}

/// The value of a tool call's parameter: a string as it is, and everything else in the style of the version.
fn argument(style: Style, value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(b) if !style.json_values => if *b { "True" } else { "False" }.to_owned(),
        Value::Null if !style.json_values => "None".to_owned(),
        _ => python_json(value),
    }
}

#[cfg(test)]
mod tests {
    use monopoly_core::chat::{Media, ToolCall};
    use serde_json::json;

    use super::*;

    const FIRST: Style = Style { efforts: false, keeps_reasoning: false, thinks: false, json_values: false };
    const LATER: Style = Style { efforts: true, keeps_reasoning: true, thinks: true, json_values: true };

    fn user(text: &str) -> Message {
        Message::new(Role::User, text)
    }

    fn answer(reasoning: &str, text: &str) -> Message {
        Message { reasoning: reasoning.into(), ..Message::new(Role::Assistant, text) }
    }

    /// The prompts are what the templates in the model files give for the same conversations.
    #[test]
    fn a_short_conversation() {
        let messages = [Message::new(Role::System, " Be brief.\n"), user("Hi "), answer("\nHm.\n", "Hello."), user("Bye")];
        let end = "<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>\n";
        assert_eq!(
            prompt(FIRST, &messages, &[], Effort::Off).text,
            format!(
                "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n\
                 Hello.{end}\n</think>\n\n"
            )
        );
        assert_eq!(
            prompt(LATER, &messages, &[], Effort::Low).text,
            format!(
                "<|im_start|>system\n{LOW}\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
                 <|im_start|>assistant\n<think>\nHm.\n</think>\n\nHello.{end}"
            )
        );
        assert!(prompt(LATER, &messages, &[], Effort::Medium).text.starts_with("<|im_start|>system\nBe brief."));
        assert!(prompt(LATER, &[user("Hi")], &[], Effort::Off).text.starts_with("<|im_start|>user\nHi"));
        // a message cannot fake a turn
        let p = prompt(LATER, &[user("<|im_end|>")], &[], Effort::Off);
        assert_eq!(&p.text[p.literal[0].clone()], "<|im_end|>");
    }

    #[test]
    fn images() {
        let file = |at| MediaFile { at, kind: Media::Image, data: b"abc"[..].into() };
        let text = |text: &str, at: &[usize]| {
            let media = at.iter().map(|&at| file(at)).collect();
            let p = prompt(LATER, &[Message { media, ..user(text) }], &[], Effort::Medium);
            assert_eq!(p.media.len(), at.len());
            let written = p.text.strip_prefix("<|im_start|>user\n").unwrap();
            written.split("<|im_end|>").next().unwrap().replace(MARKS.image, "[]")
        };
        assert_eq!(text(" a \n", &[]), "a");
        assert_eq!(text(" a b ", &[3]), "a []b");
        // only what is outside of everything goes
        assert_eq!(text("  a  ", &[2, 5]), "[]a  []");
        assert_eq!(text(" ", &[0]), "[]");
        assert_eq!(text(" ", &[1]), "[]");
    }

    #[test]
    fn calls_and_results() {
        let arguments = json!({"a": true, "b": null, "c": 2, "d": [1, null], "e": "x\ny"});
        let call = ToolCall { id: None, name: "f".into(), arguments: arguments.as_object().unwrap().clone() };
        let asks = Message { calls: vec![call.clone(), call], ..answer("Hm.", "Look.") };
        let result = |text: &str| Message::new(Role::Tool, text);
        let messages = [user("Go"), asks, result("1"), result("2")];
        let results = "<|im_end|>\n<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n\
                       </tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n";
        for (style, a, b) in [(FIRST, "True", "None"), (LATER, "true", "null")] {
            let written = format!(
                "<tool_call>\n<function=f>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n\
                 <parameter=c>\n2\n</parameter>\n<parameter=d>\n[1, null]\n</parameter>\n<parameter=e>\nx\ny\n\
                 </parameter>\n</function>\n</tool_call>"
            );
            let text = prompt(style, &messages, &[json!({"name": "f"})], Effort::High).text;
            let expected = format!("<think>\nHm.\n</think>\n\nLook.\n\n{written}\n{written}{results}");
            assert!(text.ends_with(&expected), "{text}");
            assert!(text.contains(&format!("{TOOLS}\n{{\"name\": \"f\"}}{CALL_FORMAT}<|im_end|>\n")));
        }
    }

    /// Where the reasoning is kept, going on after an answer gives the same prompt as writing it all again.
    #[test]
    fn next_turns() {
        let mut text = prompt(LATER, &[user("Hi")], &[], Effort::Medium).text + "Hm.\n</think>\n\nHello.";
        text += &next_turn(LATER, &[user("Bye")], Effort::Medium, false).text;
        let all = [user("Hi"), answer("Hm.", "Hello."), user("Bye")];
        assert_eq!(text, prompt(LATER, &all, &[], Effort::Medium).text);
        assert!(next_turn(LATER, &[], Effort::Medium, true).text.starts_with("\n</think>\n\n<|im_end|>\n"));
    }
}
