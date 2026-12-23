//! The chat formats of the LFM models, as the templates in their GGUF files write them. What they share:
//!
//! ```text
//! <|startoftext|><|im_start|>system
//! TEXT[
//! TOOLS]<|im_end|>
//! <|im_start|>user
//! TEXT<|im_end|>
//! <|im_start|>assistant
//! [<think>REASONING</think>]TEXT[CALLS]<|im_end|>
//! <|im_start|>tool
//! RESULT<|im_end|>
//! ```
//!
//! LFM2 and 2.5 list tools as JSON and write calls as Python would, `<|tool_call_start|>[f(a='x')]<|tool_call_end|>`.
//! Some of those models reason, but nothing in the prompt turns it on or off. LFM3 has tags for tools like Qwen's, and
//! the prompt opens the reasoning or closes it.
//!
//! An image is `<|vision_start|><|image|>...<|vision_end|>` in LFM3 and `<|image_start|><image>...<|image_end|>`
//! before. There a large one is cut into tiles, with a token before each that tells its row and column, and a small
//! copy of the whole image comes last.

use std::sync::Arc;

use anyhow::{Context, Result};
use monopoly_core::chat::{Effort, Marks, Message, Prompt, Role, in_call_order, python_json};
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{
    AnswerParser, CallForm, ChatFormat, Decisions, Film, Image, ImageReader, Markers, Parts, Prepared, SoundReader,
    Speaker, TagParser, Tone, function_tags, python_calls,
};
use monopoly_vision::{Listener, Reader, Tiles, Viewer, Words};
use serde_json::Value;

use crate::decisions::{self, Hears};
pub use crate::speech::SPEECH;
use crate::speech::Voice;

/// What stands for a part of an image: LFM3's token, and the one before, which LFM3 has too.
pub const IMAGE_TOKENS: [&str; 2] = ["<|image|>", "<image>"];
/// The same for a sound: LFM3's token, and one that LFM2.5 has and its prompts do not use.
pub const SOUND_TOKENS: [&str; 2] = ["<|audio|>", "<|file_start|>"];
const START: &str = "<|startoftext|>";
const THINK: &str = "<think>";
const THINK_END: &str = "</think>";

/// What differs between the versions.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Style {
    pub(crate) tools: Tools,
    pub(crate) reasoning: Reasoning,
    /// What stands for a sound.
    pub(crate) sound: &'static str,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Tools {
    /// LFM2: the list and each result are between tokens of their own.
    Enclosed,
    /// LFM2.5. `escaped`: strings in calls are written with escapes.
    Listed { escaped: bool },
    /// LFM3.
    Tags,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Reasoning {
    /// The model does not reason, or decides by itself.
    Own,
    /// The prompt always opens it.
    Always,
    /// The prompt opens it, or opens and closes it.
    Switched,
}

impl Style {
    fn of(template: &str, tokenizer: &Tokenizer) -> Self {
        let tools = if template.contains("<function=") {
            Tools::Tags
        } else if tokenizer.id("<|tool_response_start|>").is_some() && !template.contains("List of tools: [") {
            Tools::Enclosed
        } else {
            Tools::Listed { escaped: !template.contains(r#""'" + arg_value + "'""#) }
        };
        let reasoning = if template.contains("enable_thinking") {
            Reasoning::Switched
        } else if template.contains("<|im_start|>assistant\\n<think>") {
            Reasoning::Always
        } else {
            Reasoning::Own
        };
        // only the template of models that see too puts something around a sound
        let sound = match tokenizer.id(SOUND_TOKENS[0]) {
            Some(_) if template.contains("<|vision_start|><|audio|>") => "<|vision_start|><|audio|><|vision_end|>",
            Some(_) => SOUND_TOKENS[0],
            None => SOUND_TOKENS[1],
        };
        Self { tools, reasoning, sound }
    }

    /// What stands for an image.
    fn image(self) -> &'static str {
        match self.tools {
            Tools::Tags => "<|vision_start|><|image|><|vision_end|>",
            _ => "<|image_start|><image><|image_end|>",
        }
    }

    /// What stands for an answer that was spoken.
    fn speech(self) -> &'static str {
        SPEECH.moment[usize::from(self.tools != Tools::Tags)]
    }

    fn marks(self) -> Marks {
        Marks { image: self.image(), sound: self.sound, video: self.image(), speech: self.speech() }
    }

    /// Whether the prompt opens the reasoning.
    fn opens(self, effort: Effort) -> bool {
        match self.reasoning {
            Reasoning::Own => false,
            Reasoning::Always => true,
            Reasoning::Switched => effort != Effort::Off,
        }
    }
}

pub struct Chat {
    tokenizer: Arc<Tokenizer>,
    style: Style,
    markers: Markers,
    call_end: u32,
    images: Option<Arc<Images>>,
    sounds: Option<Listener>,
    judge: Option<Box<dyn Decisions>>,
    voice: Option<Voice>,
    /// What stands for a moment of speech.
    moment: Option<u32>,
}

/// The time in the middle before each pair of frames.
const FRAMES: Words = Words {
    before: |_, [first, last]| format!("<{:.1} seconds><|vision_start|>", (first + last) / 2.0),
    after: "<|vision_end|>",
};
/// Most frames that a model looks at which hears too.
const FRAMES_WITH_SOUND: usize = 384;

/// How the model takes images.
struct Images {
    viewer: Viewer,
    tokenizer: Arc<Tokenizer>,
}

impl ImageReader for Images {
    fn placeholder(&self) -> u32 {
        self.viewer.placeholder()
    }

    fn prepare(&self, image: &Image) -> Prepared {
        self.viewer.prepare(image)
    }

    fn parts(&self, image: &Image) -> Vec<(Vec<u32>, Prepared)> {
        let Some(Tiles { columns, tiles, whole, marked }) = self.viewer.reader().tiles(image) else {
            return self.viewer.parts(image);
        };
        let mark = |name: String| self.tokenizer.id(&name).filter(|_| marked).into_iter().collect();
        let tiles = tiles.into_iter().enumerate();
        let place = |i: usize| format!("<|img_row_{}_col_{}|>", i / columns + 1, i % columns + 1);
        let mut parts: Vec<_> = tiles.map(|(i, tile)| (mark(place(i)), tile)).collect();
        parts.push((mark("<|img_thumbnail|>".to_owned()), whole));
        parts
    }

    fn films(&self) -> bool {
        self.viewer.films()
    }

    fn film(&self, film: &Film) -> Result<Parts> {
        self.viewer.film(film)
    }
}

impl Chat {
    /// `images` and `sounds`: how the model takes them, if it does. `voice`: how its files say it is to sound, if they
    /// do, for a model that speaks.
    pub fn new(
        model: &Header,
        tokenizer: Arc<Tokenizer>,
        images: Option<Reader>,
        sounds: Option<Listener>,
        voice: Option<Option<Tone>>,
    ) -> Result<Self> {
        let id = |s: &str| tokenizer.id(s).with_context(|| format!("the tokenizer has no {s}"));
        let style = Style::of(model.str("tokenizer.chat_template").unwrap_or_default(), &tokenizer);
        let (call, call_end) = match style.tools {
            Tools::Tags => ("<tool_call>", "</tool_call>"),
            _ => ("<|tool_call_start|>", "<|tool_call_end|>"),
        };
        let end = id("<|im_end|>")?;
        // LFM2 has no tokens for reasoning
        let think_end = tokenizer.id(THINK_END).unwrap_or(end);
        let markers = Markers {
            think: tokenizer.id(THINK),
            may_think: style.reasoning == Reasoning::Own,
            think_end,
            close: vec![think_end],
            text: None,
            call: Some(id(call)?),
            before_call: Vec::new(),
            ends: vec![end, id("<|endoftext|>")?],
        };
        let images = images.map(|reader| {
            let mut viewer = Viewer::new(reader, tokenizer.clone(), FRAMES);
            if sounds.is_some() {
                viewer = viewer.at_most(FRAMES_WITH_SOUND);
            }
            // the models for decisions have learned from frames alone
            viewer = match &sounds {
                _ if decisions::is_judge(model) => viewer.as_stored(),
                Some(sounds) => viewer.hearing(sounds.clone()),
                None => viewer,
            };
            Arc::new(Images { viewer, tokenizer: tokenizer.clone() })
        });
        let reader = images.clone().map(|images| images as Arc<dyn ImageReader>);
        let listener = sounds.clone().map(|sounds| Arc::new(sounds) as Arc<dyn SoundReader>);
        let hears = Hears { images: reader, sounds: listener };
        let bare = Marks { image: IMAGE_TOKENS[1], sound: SOUND_TOKENS[1], video: "", speech: "" };
        let judge = decisions::judge(model, tokenizer.clone(), hears, style.marks(), bare)?;
        let voice = voice.map(|tone| Voice { style, tone });
        let moment = SPEECH.moment.iter().find_map(|name| tokenizer.id(name)).filter(|_| voice.is_some());
        Ok(Self { call_end: id(call_end)?, style, markers, images, sounds, judge, voice, moment, tokenizer })
    }
}

impl ChatFormat for Chat {
    fn efforts(&self) -> &[Effort] {
        match self.style.reasoning {
            Reasoning::Own if self.markers.think.is_none() => &[Effort::Off],
            Reasoning::Own | Reasoning::Always => &[Effort::High],
            Reasoning::Switched => &[Effort::Off, Effort::High],
        }
    }

    fn default_effort(&self) -> Effort {
        *self.efforts().last().expect("there is one")
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        Ok(prompt(self.style, messages, tools, effort))
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        next_turn(self.style, messages, effort, open)
    }

    fn parser(&self, tools: &[Value], effort: Effort, _: bool) -> Box<dyn AnswerParser> {
        let parse = if self.style.tools == Tools::Tags { function_tags::parse } else { python_calls::parse };
        let form = CallForm { end: self.call_end, parse };
        Box::new(TagParser::new(self.tokenizer.clone(), &self.markers, form, tools, self.style.opens(effort)))
    }

    fn markers(&self) -> &Markers {
        &self.markers
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        self.images.as_deref().map(|images| images as _)
    }

    fn sounds(&self) -> Option<&dyn SoundReader> {
        self.sounds.as_ref().map(|sounds| sounds as _)
    }

    fn speech_token(&self) -> Option<u32> {
        self.moment
    }

    fn speaker(&self) -> Option<&dyn Speaker> {
        self.voice.as_ref().map(|voice| voice as _)
    }

    fn decisions(&self) -> Option<&dyn Decisions> {
        self.judge.as_deref()
    }
}

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
pub(crate) fn prompt(style: Style, messages: &[Message], tools: &[Value], effort: Effort) -> Prompt {
    let mut p = Prompt::default();
    p.format(START);
    let (system, messages) = match messages {
        [first, rest @ ..] if first.role == Role::System => (first.text.as_str(), rest),
        _ => ("", messages),
    };
    if !system.is_empty() || !tools.is_empty() {
        p.format("<|im_start|>system\n");
        p.words(system);
        write_tools(&mut p, style, tools, !system.is_empty());
        p.format("<|im_end|>\n");
    }
    write_messages(&mut p, style, messages);
    start_answer(&mut p, style, effort);
    p
}

/// Whether an answer starts with a token for what it consists of. LFM3's do.
pub(crate) fn starts_with_mark(style: Style) -> bool {
    style.tools == Tools::Tags
}

/// The prompt that goes on after an answer the model has just written, up to but without its end token. `thinking`: it
/// was stopped before it finished thinking.
fn next_turn(style: Style, messages: &[Message], effort: Effort, thinking: bool) -> Prompt {
    let mut p = Prompt::default();
    if thinking {
        p.format(THINK_END);
    }
    p.format("<|im_end|>\n");
    write_messages(&mut p, style, messages);
    start_answer(&mut p, style, effort);
    p
}

fn start_answer(p: &mut Prompt, style: Style, effort: Effort) {
    p.format("<|im_start|>assistant\n");
    if style.opens(effort) {
        p.format(THINK);
    } else if style.reasoning == Reasoning::Switched {
        p.format(THINK);
        p.format(THINK_END);
    }
}

fn write_tools(p: &mut Prompt, style: Style, tools: &[Value], after_text: bool) {
    if tools.is_empty() {
        return;
    }
    if style.tools == Tools::Tags {
        p.format(if after_text { "\n\n<tools>" } else { "<tools>" });
        for tool in tools {
            p.format("\n");
            p.words(&python_json(tool.get("function").unwrap_or(tool)));
        }
        return p.format("\n</tools>");
    }
    let enclosed = |p: &mut Prompt, s: &str| if style.tools == Tools::Enclosed { p.format(s) };
    p.format(if after_text { "\nList of tools: " } else { "List of tools: " });
    enclosed(p, "<|tool_list_start|>");
    p.format("[");
    p.words(&tools.iter().map(python_json).collect::<Vec<_>>().join(", "));
    p.format("]");
    enclosed(p, "<|tool_list_end|>");
}

fn write_messages(p: &mut Prompt, style: Style, messages: &[Message]) {
    let messages = in_call_order(messages);
    let asked = messages.iter().rposition(|m| m.role == Role::User);
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                p.format(if m.role == Role::User { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                p.content_with(m, style.marks());
            }
            Role::Tool => {
                let (open, close) = match style.tools {
                    Tools::Enclosed => ("<|tool_response_start|>", "<|tool_response_end|>"),
                    Tools::Listed { .. } => ("", ""),
                    Tools::Tags => ("<tool_response>\n", "\n</tool_response>"),
                };
                p.format("<|im_start|>tool\n");
                p.format(open);
                p.content_with(m, style.marks());
                p.format(close);
            }
            Role::Assistant => {
                p.format("<|im_start|>assistant\n");
                // only the reasoning after the last question stays
                let reasoning = if asked.is_none_or(|asked| i > asked) { m.reasoning.as_str() } else { "" };
                if style.reasoning == Reasoning::Switched || !reasoning.is_empty() {
                    p.format(THINK);
                    p.words(reasoning);
                    p.format(THINK_END);
                }
                // text, or an answer that was spoken
                p.content_with(m, style.marks());
                write_calls(p, style, m);
            }
        }
        p.format("<|im_end|>\n");
    }
}

fn write_calls(p: &mut Prompt, style: Style, m: &Message) {
    if m.calls.is_empty() {
        return;
    }
    let escaped = match style.tools {
        Tools::Tags => {
            for (n, call) in m.calls.iter().enumerate() {
                p.format(if n == 0 { "" } else { "\n\n" });
                function_tags::write(p, call, |v| v.as_str().map_or_else(|| python_json(v), str::to_owned));
            }
            return;
        }
        Tools::Listed { escaped } => escaped,
        Tools::Enclosed => true,
    };
    p.format("<|tool_call_start|>");
    python_calls::write(p, &m.calls, escaped);
    p.format("<|tool_call_end|>");
}

#[cfg(test)]
mod tests {
    use monopoly_core::chat::{Media, MediaFile, ToolCall};
    use serde_json::json;

    use super::*;

    const LFM2: Style = Style { tools: Tools::Enclosed, reasoning: Reasoning::Own, sound: SOUND_TOKENS[1] };
    const LFM25: Style =
        Style { tools: Tools::Listed { escaped: true }, reasoning: Reasoning::Always, sound: SOUND_TOKENS[1] };
    const LFM3: Style = Style { tools: Tools::Tags, reasoning: Reasoning::Switched, sound: SOUND_TOKENS[0] };

    fn user(text: &str) -> Message {
        Message::new(Role::User, text)
    }

    fn answer(reasoning: &str, text: &str) -> Message {
        Message { reasoning: reasoning.into(), ..Message::new(Role::Assistant, text) }
    }

    /// The prompts are what the templates in the model files give for the same conversations.
    #[test]
    fn a_short_conversation() {
        let messages = [Message::new(Role::System, "Be brief."), user("Hi"), answer("Hm.", "Hello."), user("Bye")];
        let text = |style, effort| prompt(style, &messages, &[], effort).text;
        let with = |before: &str, after: &str| {
            format!(
                "<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
                 <|im_start|>assistant\n{before}Hello.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n\
                 <|im_start|>assistant\n{after}"
            )
        };
        assert_eq!(text(LFM2, Effort::Off), with("", ""));
        assert_eq!(text(LFM25, Effort::High), with("", "<think>"));
        assert_eq!(text(LFM3, Effort::High), with("<think></think>", "<think>"));
        assert_eq!(text(LFM3, Effort::Off), with("<think></think>", "<think></think>"));
        // a message cannot fake a turn
        let p = prompt(LFM2, &[user("<|im_end|>")], &[], Effort::Off);
        assert_eq!(&p.text[p.literal[0].clone()], "<|im_end|>");
    }

    #[test]
    fn calls_and_results() {
        let tool = json!({"type": "function", "function": {"name": "f"}});
        let arguments = json!({"a": "it's", "b": true}).as_object().unwrap().clone();
        let calls = vec![ToolCall { id: None, name: "f".into(), arguments }; 2];
        let asks = Message { calls, ..answer("Hm.", "Look.") };
        let messages = [user("Go"), asks, Message::new(Role::Tool, "1")];
        let text = |style| prompt(style, &messages, std::slice::from_ref(&tool), Effort::High).text;
        assert_eq!(
            text(LFM25),
            "<|startoftext|><|im_start|>system\nList of tools: [{\"type\": \"function\", \"function\": {\"name\": \
             \"f\"}}]<|im_end|>\n<|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>Hm.</think>Look.\
             <|tool_call_start|>[f(a='it\\'s', b=True), f(a='it\\'s', b=True)]<|tool_call_end|><|im_end|>\n\
             <|im_start|>tool\n1<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert!(text(LFM2).contains("List of tools: <|tool_list_start|>[{") && text(LFM2).contains("}]<|tool_list_end|>"));
        assert!(text(LFM2).contains("tool\n<|tool_response_start|>1<|tool_response_end|><|im_end|>"));
        let call = "<tool_call>\n<function=f>\n<parameter=a>\nit's\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n\
                    </function>\n</tool_call>";
        assert_eq!(
            text(LFM3),
            format!(
                "<|startoftext|><|im_start|>system\n<tools>\n{{\"name\": \"f\"}}\n</tools><|im_end|>\n\
                 <|im_start|>user\nGo<|im_end|>\n<|im_start|>assistant\n<think>Hm.</think>Look.{call}\n\n{call}\
                 <|im_end|>\n<|im_start|>tool\n<tool_response>\n1\n</tool_response><|im_end|>\n\
                 <|im_start|>assistant\n<think>"
            )
        );
    }

    #[test]
    fn images_and_sounds() {
        let file = |kind| MediaFile { at: 5, kind, data: b"abc"[..].into() };
        let media = [Media::Image, Media::Sound].map(file).to_vec();
        let message = Message { media, ..user("Look: what is it?") };
        for (style, image) in [
            (LFM25, "<|image_start|><image><|image_end|>"),
            (LFM3, "<|vision_start|><|image|><|vision_end|>"),
        ] {
            let p = prompt(style, std::slice::from_ref(&message), &[], Effort::High);
            let shown = format!("user\nLook:{image}{} what is it?<|im_end|>", style.sound);
            assert!(p.text.contains(&shown), "{}", p.text);
            assert_eq!(p.media.len(), 2);
        }
    }

    /// Going on after an answer gives the same prompt as writing it all again, up to the reasoning that is forgotten.
    #[test]
    fn next_turns() {
        let mut text = prompt(LFM3, &[user("Hi")], &[], Effort::Off).text + "Hello.";
        text += &next_turn(LFM3, &[user("Bye")], Effort::Off, false).text;
        let all = [user("Hi"), answer("", "Hello."), user("Bye")];
        assert_eq!(text, prompt(LFM3, &all, &[], Effort::Off).text);
        assert!(next_turn(LFM25, &[], Effort::High, true).text.starts_with("</think><|im_end|>\n"));
    }

    #[test]
    fn videos() {
        let file = MediaFile { at: 0, kind: Media::Video, data: b"abc"[..].into() };
        let message = Message { media: vec![file], ..user("What is it?") };
        let p = prompt(LFM3, &[message], &[], Effort::High);
        assert!(p.text.contains("user\n<|vision_start|><|image|><|vision_end|>What is it?"), "{}", p.text);
        assert_eq!((FRAMES.before)(4, [2.0, 2.5]), "<2.2 seconds><|vision_start|>");
    }
}
