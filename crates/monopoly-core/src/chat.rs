//! Conversations, as every family's chat format takes and gives them.

use std::fmt;
use std::ops::Range;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use serde_json::{Map, Value};

use crate::Tokenizer;
pub use crate::python::python_json;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool call.
    Tool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub text: String,
    pub media: Vec<MediaFile>,
    /// What the assistant thought before its answer.
    pub reasoning: String,
    /// The tools the assistant called.
    pub calls: Vec<ToolCall>,
    /// The call a tool result answers.
    pub call_id: Option<String>,
}

/// An image, a sound or a video in a message.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaFile {
    /// Where it is in the text, in bytes.
    pub at: usize,
    pub kind: Media,
    pub data: Arc<[u8]>,
}

/// What a file has to be read as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Media {
    Image,
    Sound,
    Video,
    /// An answer that was spoken, as `monopoly_runtime::Answer` writes it.
    Speech,
}

/// What stands for each kind of file in a prompt, with one token that its own take the place of. Nothing for a kind
/// that the model does not take.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Marks {
    pub image: &'static str,
    pub sound: &'static str,
    pub video: &'static str,
    pub speech: &'static str,
}

impl Marks {
    pub fn of(&self, file: &MediaFile) -> &'static str {
        match file.kind {
            Media::Image => self.image,
            Media::Sound => self.sound,
            Media::Video => self.video,
            Media::Speech => self.speech,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl Message {
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            media: Vec::new(),
            reasoning: String::new(),
            calls: Vec::new(),
            call_id: None,
        }
    }

    /// A message as the OpenAI API writes it.
    pub fn from_json(m: &Value) -> Result<Self> {
        let role = match m["role"].as_str().context("a message without a role")? {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => bail!("unknown message role `{other}`"),
        };
        // the key a client uses says which one it means, even when it is null
        let reasoning = m.get("reasoning_content").unwrap_or(&m["reasoning"]);
        let calls = match &m["tool_calls"] {
            Value::Null => Vec::new(),
            Value::Array(calls) => calls.iter().map(ToolCall::from_json).collect::<Result<_>>()?,
            _ => bail!("tool_calls is not a list"),
        };
        let call_id = m["tool_call_id"].as_str().map(str::to_owned);
        let (text, media) = content(&m["content"])?;
        ensure!(media.is_empty() || role != Role::Assistant, "an image, a sound or a video in an answer");
        let (reasoning, in_reasoning) = content(reasoning)?;
        ensure!(in_reasoning.is_empty(), "an image, a sound or a video in the reasoning");
        Ok(Self { role, text, media, reasoning, calls, call_id })
    }
}

/// The text of a message's content, and its images, sounds and videos: a string or a list of parts.
fn content(content: &Value) -> Result<(String, Vec<MediaFile>)> {
    let parts = match content {
        Value::Null => return Ok(Default::default()),
        Value::String(s) => return Ok((s.clone(), Vec::new())),
        Value::Array(parts) => parts,
        _ => bail!("content is neither text nor a list of parts"),
    };
    let (mut text, mut media) = (String::new(), Vec::new());
    for part in parts {
        match (part, part["type"].as_str()) {
            (Value::String(s), _) => text += s,
            (_, None | Some("text" | "input_text")) => {
                text += part["text"].as_str().context("a text part without text")?;
            }
            (_, Some("image_url" | "input_image" | "image")) => {
                media.push(MediaFile { at: text.len(), kind: Media::Image, data: image(part)?.into() });
            }
            (_, Some("input_audio" | "audio_url" | "audio")) => {
                media.push(MediaFile { at: text.len(), kind: Media::Sound, data: sound(part)?.into() });
            }
            (_, Some("video_url" | "input_video" | "video")) => {
                media.push(MediaFile { at: text.len(), kind: Media::Video, data: video(part)?.into() });
            }
            (_, Some(kind)) => bail!("content of type `{kind}` is not supported"),
        }
    }
    Ok((text, media))
}

/// The file in an image part. It has to be in the request itself: fetching whatever a client names would let it reach
/// machines that only this one can.
fn image(part: &Value) -> Result<Vec<u8>> {
    let place = [&part["image_url"], &part["image"], &part["url"]].into_iter().find(|v| !v.is_null());
    let place = place.context("an image part without an image_url")?;
    data_url(place["url"].as_str().or(place.as_str()).context("an image_url without a url")?)
}

/// The file in a part with a sound: its base64 in `data`, as OpenAI has it, or a `data:` URL.
pub fn sound(part: &Value) -> Result<Vec<u8>> {
    inside(part, ["input_audio", "audio_url", "audio"]).context("a part with a sound without input_audio and its data")?
}

/// The same for a video.
pub fn video(part: &Value) -> Result<Vec<u8>> {
    inside(part, ["video_url", "input_video", "video"]).context("a part with a video without video_url and its url")?
}

/// What is under the first of these names that is there.
fn inside(part: &Value, names: [&str; 3]) -> Option<Result<Vec<u8>>> {
    let place = names.iter().map(|name| &part[*name]).find(|v| !v.is_null())?;
    let data = [&place["data"], &place["url"], place].into_iter().find_map(Value::as_str)?;
    Some(if data.starts_with("data:") { data_url(data) } else { base64(data) })
}

/// The file in a `data:` URL.
pub fn data_url(url: &str) -> Result<Vec<u8>> {
    let data = url.strip_prefix("data:").context("a file that is not in a data: URL; others are not fetched")?;
    let (kind, data) = data.split_once(',').context("a data: URL without data")?;
    ensure!(kind.ends_with(";base64"), "a data: URL that is not in base64");
    base64(data)
}

fn base64(data: &str) -> Result<Vec<u8>> {
    let data: String = data.split_ascii_whitespace().collect();
    base64::engine::general_purpose::STANDARD.decode(data).context("the base64 of a file")
}

impl ToolCall {
    fn from_json(call: &Value) -> Result<Self> {
        let function = if call["function"].is_object() { &call["function"] } else { call };
        let arguments = match &function["arguments"] {
            Value::Null => Map::new(),
            Value::String(s) if s.trim().is_empty() => Map::new(),
            Value::String(s) => serde_json::from_str(s).context("a tool call's arguments are not a JSON object")?,
            Value::Object(m) => m.clone(),
            _ => bail!("a tool call's arguments are not a JSON object"),
        };
        let name = function["name"].as_str().context("a tool call without a name")?.to_owned();
        ensure!(!name.is_empty(), "a tool call without a name");
        Ok(Self { id: call["id"].as_str().map(str::to_owned), name, arguments })
    }
}

/// How long a model thinks before it answers. Not every family knows all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Effort {
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl fmt::Display for Effort {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        })
    }
}

impl FromStr for Effort {
    type Err = anyhow::Error;

    /// Also takes the other names the OpenAI API and its clients use.
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "off" | "none" => Effort::Off,
            "low" | "minimal" => Effort::Low,
            "medium" => Effort::Medium,
            "high" => Effort::High,
            "xhigh" | "max" => Effort::Xhigh,
            _ => bail!("`{s}` is not off, low, medium, high or xhigh"),
        })
    }
}

/// A piece of a parsed answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Text(String),
    Call(ToolCall),
    /// A tool call that does not have the family's form, as the model wrote it.
    BadCall(String),
    /// The end of the turn.
    End,
}

/// A prompt under construction: its text, and which parts of it are somebody's words, where the strings of control
/// tokens are only text. Without that a message could fake a turn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prompt {
    pub text: String,
    pub literal: Vec<Range<usize>>,
    /// The images, sounds and videos, whose `at` counts in their messages. The text has a placeholder for each.
    pub media: Vec<MediaFile>,
    /// What the model writes itself in every answer, which is what training teaches it. Families without training
    /// leave it empty.
    pub answers: Vec<Range<usize>>,
}

impl Prompt {
    /// Text of the format itself.
    pub fn format(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// Words of a user, tool or model.
    pub fn words(&mut self, s: &str) {
        let start = self.text.len();
        self.text.push_str(s);
        self.literal.push(start..self.text.len());
    }

    /// The text of a message with `image` where its images are, for models that take nothing else.
    pub fn content(&mut self, m: &Message, image: &'static str) {
        self.content_with(m, Marks { image, ..Marks::default() });
    }

    /// The text of a message with the marks of its images, sounds and videos in their places.
    pub fn content_with(&mut self, m: &Message, marks: Marks) {
        let mut done = 0;
        for file in &m.media {
            self.words(&m.text[done..file.at]);
            self.format(marks.of(file));
            self.media.push(file.clone());
            done = file.at;
        }
        self.words(&m.text[done..]);
    }

    /// Of the text; an image, a sound or a video still has one token.
    pub fn tokens(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        tokenizer.encode_prompt(&self.text, &self.literal)
    }
}

/// Tool results in the order of the calls they answer, if every one in the run names one of them.
pub fn in_call_order(messages: &[Message]) -> Vec<&Message> {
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

/// Joins the bytes of tokens into text: a token can end in the middle of a character.
#[derive(Default)]
pub struct Utf8Stream(Vec<u8>);

impl Utf8Stream {
    /// The text up to the last whole character.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend(bytes);
        let mut whole = 0;
        while let Err(e) = std::str::from_utf8(&self.0[whole..]) {
            whole += e.valid_up_to();
            match e.error_len() {
                // no further byte can complete these
                Some(n) => whole += n,
                None => return self.take(whole),
            }
        }
        self.take(self.0.len())
    }

    /// What is left at the end.
    pub fn finish(&mut self) -> String {
        self.take(self.0.len())
    }

    fn take(&mut self, n: usize) -> String {
        let text = String::from_utf8_lossy(&self.0[..n]).into_owned();
        self.0.drain(..n);
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn messages_from_json() {
        let m = Message::from_json(&json!({"role": "user", "content": ["a", {"type": "text", "text": "b"}]})).unwrap();
        assert_eq!(m, Message::new(Role::User, "ab"));
        let m = Message::from_json(&json!({
            "role": "assistant", "content": null, "reasoning_content": "hm",
            "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{\"b\": 1, \"a\": 2}"}}],
        }))
        .unwrap();
        assert_eq!((m.text.as_str(), m.reasoning.as_str(), m.calls[0].name.as_str()), ("", "hm", "f"));
        assert!(m.calls[0].arguments.keys().eq(["b", "a"]));
        for bad in [
            json!({"content": "x"}),
            json!({"role": "king", "content": "x"}),
            json!({"role": "user", "content": 5}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": "data:image/png;base64,?"}]}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png,abc"}}]}),
            json!({"role": "user", "content": [{"type": "image_url"}]}),
            json!({"role": "assistant", "content": [{"type": "image", "image": "data:image/png;base64,YWJj"}]}),
            json!({"role": "user", "content": [{"type": "input_audio"}]}),
            json!({"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}),
        ] {
            assert!(Message::from_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn images_in_messages() {
        let url = "data:image/png;base64,YWJj";
        let m = Message::from_json(&json!({"role": "user", "content": [
            {"type": "text", "text": "é"}, {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "b"}, {"type": "input_image", "image_url": url},
        ]}))
        .unwrap();
        let file = |at| MediaFile { at, kind: Media::Image, data: b"abc"[..].into() };
        assert_eq!((m.text.as_str(), &m.media[..]), ("éb", &[file(2), file(3)][..]));
        let mut p = Prompt::default();
        p.format("<user>");
        p.content(&m, "<image>");
        assert_eq!((p.text.as_str(), p.media.len()), ("<user>é<image>b<image>", 2));
        assert_eq!(p.literal, [6..8, 15..16, 23..23]);

        for part in [
            json!({"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}}),
            json!({"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,YWJj"}}),
            json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YWJj"}}),
            json!({"type": "input_video", "input_video": {"data": "YWJj"}}),
        ] {
            let kind = if part["type"].as_str().unwrap().contains("video") { Media::Video } else { Media::Sound };
            let m = Message::from_json(&json!({"role": "user", "content": [part, {"type": "text", "text": "b"}]}));
            let m = m.unwrap();
            assert_eq!(m.media, [MediaFile { at: 0, kind, data: b"abc"[..].into() }]);
            let mut p = Prompt::default();
            p.content_with(&m, Marks { image: "<image>", sound: "<sound>", video: "<video>", speech: "" });
            assert_eq!(p.text, if kind == Media::Video { "<video>b" } else { "<sound>b" });
        }
    }

    #[test]
    fn json_as_python_writes_it() {
        let v = json!({"b": [1, 2.5, "é\n\"", {}], "a": null, "c": []});
        assert_eq!(python_json(&v), r#"{"b": [1, 2.5, "é\n\"", {}], "a": null, "c": []}"#);
    }

    #[test]
    fn characters_over_several_tokens() {
        let mut s = Utf8Stream::default();
        let bytes = "a🙂é".as_bytes();
        let parts = [&bytes[..3], &bytes[3..6], &bytes[6..]].map(|b| s.push(b));
        assert_eq!(parts, ["a", "🙂", "é"]);
        // a byte that cannot start a character, then one that waits for the rest
        assert_eq!(s.push(b"\xffb\xc3"), "\u{fffd}b");
        assert_eq!((s.finish(), s.finish()), ("\u{fffd}".into(), String::new()));
    }

    #[test]
    fn tool_results_follow_their_calls() {
        let call = |id: &str| ToolCall { id: Some(id.into()), name: id.into(), arguments: Map::new() };
        let result = |id: &str| Message { call_id: Some(id.into()), ..Message::new(Role::Tool, id) };
        let calls = Message { calls: vec![call("1"), call("2")], ..Message::new(Role::Assistant, "") };
        let order = |ids: [&str; 2]| {
            let messages = [calls.clone(), result(ids[0]), result(ids[1]), Message::new(Role::User, "x")];
            in_call_order(&messages).iter().map(|m| m.text.clone()).collect::<Vec<_>>()
        };
        assert_eq!(order(["2", "1"]), ["", "1", "2", "x"]);
        assert_eq!(order(["2", "3"]), ["", "2", "3", "x"]);
    }
}
