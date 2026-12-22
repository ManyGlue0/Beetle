//! DeepSeek's chat format, as the template in its GGUF files writes it (`|` stands for a wide bar here):
//!
//! ```text
//! <|begin of sentence|>THE SYSTEM MESSAGES[THE TOOLS]<|User|>TEXT<|Assistant|><think>REASONING</think>TEXT
//!
//! <|DSML|tool_calls>
//! <|DSML|invoke name="NAME">
//! <|DSML|parameter name="KEY" string="true">VALUE</|DSML|parameter>
//! </|DSML|invoke>
//! </|DSML|tool_calls><|end of sentence|><|User|><tool_result>TEXT</tool_result><|Assistant|>...
//! ```
//!
//! Only `|DSML|` is a token of its own there. Without reasoning an answer starts with `</think>`.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Effort, Event, Message, Prompt, Role, ToolCall, Utf8Stream, in_call_order, python_json};
use monopoly_runtime::{
    AnswerParser, ChatFormat, ImageReader, Markers, ParameterTypes, parameter_types, parse_value,
};
use serde_json::{Map, Value};

const BEGIN: &str = "<｜begin▁of▁sentence｜>";
const END: &str = "<｜end▁of▁sentence｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const DSML: &str = "｜DSML｜";

const TOOLS: &str = "## Tools

You have access to a set of tools to help answer the user question. You can invoke tools by writing a \
\"<｜DSML｜tool_calls>\" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name=\"$TOOL_NAME\">
<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name=\"$TOOL_NAME2\">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, \
objects), pass the value in JSON format and set `string=\"false\"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside \
<think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

";

const TOOLS_END: &str =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.";

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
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
            call: Some(id(DSML)?),
            before_call: tokenizer.encode_text("\n\n<")?,
            ends: vec![id(END)?, id(USER)?],
        };
        Ok(Self { markers, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        &[Effort::Off, Effort::High]
    }

    fn default_effort(&self) -> Effort {
        Effort::Off
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        prompt(messages, tools, effort != Effort::Off)
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        next_turn(messages, effort != Effort::Off, open)
    }

    fn parser(&self, tools: &[Value], effort: Effort, _: bool) -> Box<dyn AnswerParser> {
        Box::new(Parser {
            tokenizer: self.tokenizer.clone(),
            markers: self.markers.clone(),
            types: parameter_types(tools),
            answer: Answer::new(effort != Effort::Off),
        })
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        None
    }
}

fn prompt(messages: &[Message], tools: &[Value], think: bool) -> Result<Prompt> {
    let mut p = Prompt::default();
    p.format(BEGIN);
    // all of them come first, wherever they are in the conversation
    let system: Vec<&Message> = messages.iter().filter(|m| m.role == Role::System).collect();
    let any = system.len() > 1 || system.iter().any(|m| !m.text.is_empty());
    for (i, m) in system.into_iter().enumerate() {
        if i > 0 {
            p.format("\n\n");
        }
        p.words(&m.text);
    }
    if !tools.is_empty() {
        if any {
            p.format("\n\n");
        }
        p.format(TOOLS);
        for tool in tools {
            p.words(&python_json(tool.get("function").unwrap_or(tool)));
            p.format("\n");
        }
        p.format(TOOLS_END);
    }
    write_messages(&mut p, messages, think);
    Ok(p)
}

fn next_turn(messages: &[Message], think: bool, open: bool) -> Prompt {
    let mut p = Prompt::default();
    if open {
        p.format("</think>");
    }
    p.format(END);
    write_messages(&mut p, messages, think);
    p
}

/// The messages but those of the system, and the start of the next answer.
fn write_messages(p: &mut Prompt, messages: &[Message], think: bool) {
    let mut last = Role::Assistant;
    for m in in_call_order(messages) {
        match m.role {
            Role::System => continue,
            Role::User => {
                p.format(USER);
                p.words(&m.text);
            }
            Role::Tool => {
                // all results of an answer's calls follow one marker
                p.format(if last == Role::Tool { "<tool_result>" } else { "<｜User｜><tool_result>" });
                p.words(&m.text);
                p.format("</tool_result>");
            }
            Role::Assistant => {
                if last != Role::Assistant {
                    p.format(ASSISTANT);
                    if think && !m.reasoning.is_empty() {
                        p.format("<think>");
                        p.words(&m.reasoning);
                    }
                    p.format("</think>");
                }
                p.words(&m.text);
                if !m.calls.is_empty() {
                    p.format("\n\n<｜DSML｜tool_calls>\n");
                    m.calls.iter().for_each(|call| write_call(p, call));
                    p.format("</｜DSML｜tool_calls>");
                }
                p.format(END);
            }
        }
        last = m.role;
    }
    p.format(ASSISTANT);
    p.format(if think { "<think>" } else { "</think>" });
}

fn write_call(p: &mut Prompt, call: &ToolCall) {
    p.format("<｜DSML｜invoke name=\"");
    p.words(&call.name);
    p.format("\">\n");
    for (key, value) in &call.arguments {
        p.format("<｜DSML｜parameter name=\"");
        p.words(key);
        match value {
            Value::String(s) => {
                p.format("\" string=\"true\">");
                p.words(s);
            }
            _ => {
                p.format("\" string=\"false\">");
                p.words(&python_json(value));
            }
        }
        p.format("</｜DSML｜parameter>\n");
    }
    p.format("</｜DSML｜invoke>\n");
}

const CALL_END: &str = "</｜DSML｜invoke>";
const CALLS_END: &str = "</｜DSML｜tool_calls>";

/// Reads a call from its `<|DSML|invoke` on, up to but without `CALL_END`.
fn parse_call(body: &str, types: &ParameterTypes) -> Option<ToolCall> {
    let (name, mut rest) = body.trim_start().strip_prefix("<｜DSML｜invoke name=\"")?.split_once("\">")?;
    if name.is_empty() || name.contains(['<', '>', '\n']) {
        return None;
    }
    let mut arguments = Map::new();
    while !rest.trim_start().is_empty() {
        let (key, after) = rest.trim_start().strip_prefix("<｜DSML｜parameter name=\"")?.split_once('"')?;
        let (kind, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</｜DSML｜parameter>")?;
        let known = types.get(name).and_then(|t| t.get(key)).map(String::as_str);
        let kind = if kind.contains("string=\"true\"") { Some("string") } else { known };
        arguments.insert(key.to_owned(), parse_value(value, kind));
        rest = after;
    }
    Some(ToolCall { id: None, name: name.to_owned(), arguments })
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Reasoning,
    Text,
    Calls,
}

/// An answer as far as it is written.
struct Answer {
    part: Part,
    /// Nothing but white space so far in this part, which is left out.
    fresh: bool,
    text: Utf8Stream,
    /// The end of the text while it may belong to a block of calls, or what was written of the block.
    held: String,
}

struct Parser {
    tokenizer: Arc<Tokenizer>,
    markers: Markers,
    types: ParameterTypes,
    answer: Answer,
}

impl AnswerParser for Parser {
    fn push(&mut self, token: u32) -> Vec<Event> {
        let mut out = Vec::new();
        let answer = &mut self.answer;
        if self.markers.ends.contains(&token) {
            answer.enter(Part::Text, &mut out);
            out.push(Event::End);
        } else if Some(token) == self.markers.call {
            answer.dsml(&mut out);
            answer.read(&self.types, &mut out);
        } else if answer.part != Part::Calls && Some(token) == self.markers.think {
            answer.enter(Part::Reasoning, &mut out);
        } else if answer.part != Part::Calls && token == self.markers.think_end {
            answer.enter(Part::Text, &mut out);
        } else if answer.part == Part::Calls || !self.tokenizer.is_special(token) {
            let text = answer.text.push(&self.tokenizer.token_bytes(token));
            answer.write(&text, &self.types, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        self.answer.enter(Part::Text, &mut out);
        out
    }

    fn thinking(&self) -> bool {
        self.answer.part == Part::Reasoning
    }
}

impl Answer {
    fn new(think: bool) -> Self {
        let part = if think { Part::Reasoning } else { Part::Text };
        Self { part, fresh: true, text: Utf8Stream::default(), held: String::new() }
    }

    /// Finish the current part and start the next.
    fn enter(&mut self, next: Part, out: &mut Vec<Event>) {
        let rest = std::mem::take(&mut self.held) + &self.text.finish();
        if self.part != Part::Calls {
            self.emit(&rest, out);
        } else if !rest.trim().is_empty() {
            // even if it can be read, arguments may be missing
            out.push(Event::BadCall(rest));
        }
        (self.part, self.fresh) = (next, true);
    }

    /// The token that is in every tag of a block of calls.
    fn dsml(&mut self, out: &mut Vec<Event>) {
        if self.part != Part::Calls {
            // the tag has started already, after an empty line
            let tag = self.held.ends_with('<');
            if tag {
                self.held.clear();
            }
            self.enter(Part::Calls, out);
            self.held.push_str(if tag { "<" } else { "" });
        }
        self.held.push_str(DSML);
    }

    fn write(&mut self, text: &str, types: &ParameterTypes, out: &mut Vec<Event>) {
        self.held.push_str(text);
        if self.part == Part::Calls {
            return self.read(types, out);
        }
        let start = self.held.strip_suffix('<').unwrap_or(&self.held).trim_end().len();
        let held = self.held.split_off(start);
        let text = std::mem::replace(&mut self.held, held);
        self.emit(&text, out);
    }

    /// Take the calls that are complete out of the block.
    fn read(&mut self, types: &ParameterTypes, out: &mut Vec<Event>) {
        if let Some(rest) = self.held.trim_start().strip_prefix("<｜DSML｜tool_calls>") {
            self.held = rest.to_owned();
        }
        while let Some((body, rest)) = self.held.split_once(CALL_END) {
            let call = parse_call(body, types);
            out.push(call.map_or_else(|| Event::BadCall(body.trim().to_owned()), Event::Call));
            self.held = rest.to_owned();
        }
        if let Some((body, rest)) = self.held.split_once(CALLS_END) {
            let (body, rest) = (body.trim().to_owned(), rest.to_owned());
            if !body.is_empty() {
                out.push(Event::BadCall(body));
            }
            (self.held, self.part, self.fresh) = (rest, Part::Text, true);
        }
    }

    fn emit(&mut self, text: &str, out: &mut Vec<Event>) {
        let text = if self.fresh { text.trim_start() } else { text };
        if text.is_empty() {
            return;
        }
        self.fresh = false;
        let text = text.to_owned();
        out.push(if self.part == Part::Reasoning { Event::Reasoning(text) } else { Event::Text(text) });
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn message(m: Value) -> Message {
        Message::from_json(&m).unwrap()
    }

    fn weather() -> Value {
        json!({"type": "function", "function": {"name": "weather", "parameters": {"properties": {
            "city": {"type": "string"}, "days": {"type": "integer"},
        }}}})
    }

    /// The prompts are what the template in the model file gives for the same conversations.
    #[test]
    fn conversations() {
        let call = |city: &str| {
            let arguments = json!({"city": city, "days": 2}).to_string();
            json!({"id": city, "type": "function", "function": {"name": "weather", "arguments": arguments}})
        };
        let messages = [
            message(json!({"role": "system", "content": "Be brief."})),
            message(json!({"role": "user", "content": " Hi "})),
            message(json!({
                "role": "assistant", "content": "I look.", "reasoning_content": "Hm.",
                "tool_calls": [call("Rome"), call("Oslo")],
            })),
            message(json!({"role": "tool", "tool_call_id": "Oslo", "content": "cold"})),
            message(json!({"role": "tool", "tool_call_id": "Rome", "content": "warm"})),
            message(json!({"role": "assistant", "content": "Done."})),
            message(json!({"role": "system", "content": "Be kind."})),
            message(json!({"role": "user", "content": "Bye"})),
        ];
        let text = |n: usize, think| prompt(&messages[..n], &[], think).unwrap().text;
        assert_eq!(text(2, true), "<｜begin▁of▁sentence｜>Be brief.<｜User｜> Hi <｜Assistant｜><think>");
        assert_eq!(text(2, false), "<｜begin▁of▁sentence｜>Be brief.<｜User｜> Hi <｜Assistant｜></think>");
        let invoke = |city: &str| {
            format!(
                "<｜DSML｜invoke name=\"weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">{city}\
                 </｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n\
                 </｜DSML｜invoke>\n"
            )
        };
        let rest = format!(
            "<｜User｜> Hi <｜Assistant｜><think>Hm.</think>I look.\n\n<｜DSML｜tool_calls>\n{}{}</｜DSML｜tool_calls>\
             <｜end▁of▁sentence｜><｜User｜><tool_result>warm</tool_result><tool_result>cold</tool_result>\
             <｜Assistant｜></think>Done.<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>",
            invoke("Rome"),
            invoke("Oslo")
        );
        let schema = python_json(&weather()["function"]);
        let written = prompt(&messages, &[weather()], true).unwrap();
        let start = "<｜begin▁of▁sentence｜>Be brief.\n\nBe kind.\n\n";
        assert_eq!(written.text, format!("{start}{TOOLS}{schema}\n{TOOLS_END}{rest}"));
        assert_eq!(&written.text[written.literal.last().unwrap().clone()], "Bye");
    }

    /// Going on after an answer gives the same prompt as writing the whole conversation again.
    #[test]
    fn next_turns() {
        let hi = message(json!({"role": "user", "content": "Hi"}));
        let bye = message(json!({"role": "user", "content": "Bye"}));
        let answer = message(json!({"role": "assistant", "content": "Hello.", "reasoning_content": "Thought."}));
        for (think, written) in [(true, "Thought.</think>Hello."), (false, "Hello.")] {
            let mut text = prompt(std::slice::from_ref(&hi), &[], think).unwrap().text + written;
            text += &next_turn(std::slice::from_ref(&bye), think, false).text;
            assert_eq!(text, prompt(&[hi.clone(), answer.clone(), bye.clone()], &[], think).unwrap().text);
        }
        assert!(next_turn(&[bye], true, true).text.starts_with("</think><｜end▁of▁sentence｜><｜User｜>"));
    }

    /// The events of an answer that comes in these pieces, of which `DSML` is the token.
    fn events(pieces: &[&str]) -> Vec<Event> {
        let (types, mut answer, mut out) = (parameter_types(&[weather()]), Answer::new(false), Vec::new());
        for &piece in pieces {
            if piece == DSML {
                answer.dsml(&mut out);
                answer.read(&types, &mut out);
            } else {
                answer.write(piece, &types, &mut out);
            }
        }
        answer.enter(Part::Text, &mut out);
        out
    }

    #[test]
    fn calls() {
        let call = |city: &str, days: Value| {
            let arguments = json!({"city": city, "days": days}).as_object().unwrap().clone();
            ToolCall { id: None, name: "weather".into(), arguments }
        };
        let calls = [call("4\n <b>", json!(2)), call("\"Oslo\"", json!([1, {"a": null}]))];
        let mut p = Prompt::default();
        p.format("\n\n<｜DSML｜tool_calls>\n");
        calls.iter().for_each(|call| write_call(&mut p, call));
        p.format("</｜DSML｜tool_calls>");
        let mut pieces = vec!["I", " look."];
        for (i, piece) in p.text.split(DSML).enumerate() {
            pieces.extend((i > 0).then_some(DSML));
            // as tokens cut it
            let (a, b) = piece.split_at(piece.len() / 2);
            pieces.extend([a, b]);
        }
        let text = |s: &str| Event::Text(s.into());
        let [first, second] = calls.map(Event::Call);
        assert_eq!(events(&pieces), [text("I"), text(" look."), first.clone(), second]);

        // cut off in the second call
        let end = pieces.len() - 12;
        let cut = events(&pieces[..end]);
        assert_eq!(cut[2], first);
        assert!(matches!(&cut[3..], [Event::BadCall(_)]), "{cut:?}");
        // not a call
        let plain = events(&["\n", "a <", " b", "\n\n", "<", "i>\n"]);
        assert_eq!(plain, [text("a"), text(" < b"), text("\n\n<i>"), text("\n")]);
        assert_eq!(parse_call("<｜DSML｜invoke name=\"f\">\nx", &ParameterTypes::new()), None);
    }
}
