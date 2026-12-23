//! Spoken answers: what a request says about them, what is remembered of them, and `/v1/audio/speech`.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail, ensure};
use axum::body::Body;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::stream;
use monopoly_core::chat::{Media, MediaFile, Message, Prompt, Role, Utf8Stream};
use monopoly_core::Sampling;
use monopoly_runtime::{Aloud, Answer as Record, Input, SPEECH_RATE, Speaker, encode_speech, pcm16, wav_header};
use serde_json::Value;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use crate::answer::{Answer, Out, Reader};
use crate::request::{count, field, flag, number};
use crate::worker::Writing;
use crate::{Service, error};

/// The voices of the OpenAI API, which clients name when nobody has chosen one. They all stand for the model's first.
const OTHERS: [&str; 15] = [
    "default", "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer",
    "verse", "auto",
];
/// Spoken answers that are remembered.
const KEPT: usize = 1000;
/// How long a client can expect that to last, in seconds.
pub const LASTS: u64 = 3600;

/// How the sound goes to the client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Wav,
    /// Numbers of 16 bits.
    Pcm,
    /// What FFmpeg makes of it: its name in the API.
    Other(&'static str),
}

impl Format {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "wav" => Self::Wav,
            "pcm" | "pcm16" => Self::Pcm,
            _ => {
                let known = ["mp3", "opus", "aac", "flac"].into_iter().find(|known| *known == name);
                Self::Other(known.with_context(|| {
                    format!("speech as `{name}`; there are wav, pcm16, mp3, opus, aac and flac")
                })?)
            }
        })
    }

    fn mime(self) -> String {
        match self {
            Self::Wav => "audio/wav".into(),
            Self::Pcm => format!("audio/pcm;rate={SPEECH_RATE}"),
            Self::Other("mp3") => "audio/mpeg".into(),
            Self::Other("opus") => "audio/ogg".into(),
            Self::Other(name) => format!("audio/{name}"),
        }
    }

    /// All of it.
    pub fn whole(self, samples: &[f32]) -> Result<Vec<u8>> {
        match self {
            Self::Wav => Ok([wav_header(Some(samples.len())), pcm16(samples)].concat()),
            Self::Pcm => Ok(pcm16(samples)),
            Self::Other(name) => encode_speech(samples, name),
        }
    }

    /// Whether it can be sent piece by piece.
    pub fn flows(self) -> bool {
        !matches!(self, Self::Other(_))
    }

    /// A piece of it.
    pub fn piece(self, samples: &[f32], first: bool) -> Vec<u8> {
        let start = if first && self == Self::Wav { wav_header(None) } else { Vec::new() };
        [start, pcm16(samples)].concat()
    }
}

/// What a request for a spoken answer in a conversation says about it.
pub struct Wish {
    pub format: Format,
    voice: Option<String>,
    language: Option<String>,
    temperature: Option<f32>,
}

fn voice(audio: &Value) -> Result<Option<String>> {
    let Some(voice) = field(audio, "voice") else { return Ok(None) };
    let name = voice.as_str().or(voice["id"].as_str()).context("a voice that is not a name")?;
    Ok((!OTHERS.contains(&name.to_ascii_lowercase().as_str())).then(|| name.to_owned()))
}

fn text(body: &Value, key: &str) -> Result<Option<String>> {
    let value = |v: &Value| v.as_str().map(str::to_owned).with_context(|| format!("{key} is not text"));
    field(body, key).map(value).transpose()
}

/// Whether the answer in a conversation is to be spoken, and how.
pub fn wish(body: &Value) -> Result<Option<Wish>> {
    let kinds = match field(body, "modalities") {
        None => return Ok(None),
        Some(Value::Array(kinds)) => kinds.iter().map(Value::as_str).collect::<Option<Vec<_>>>(),
        Some(_) => None,
    };
    let kinds = kinds.context("modalities is not a list of names")?;
    if let Some(other) = kinds.iter().find(|kind| !["text", "audio"].contains(kind)) {
        bail!("modality `{other}`; there are text and audio");
    }
    if !kinds.contains(&"audio") {
        return Ok(None);
    }
    let audio = &body["audio"];
    Ok(Some(Wish {
        format: text(audio, "format")?.map_or(Ok(Format::Wav), |name| Format::parse(&name))?,
        voice: voice(audio)?,
        language: text(audio, "language")?,
        temperature: number(audio, "temperature")?,
    }))
}

fn speaker(service: &Service) -> Result<&dyn Speaker> {
    service.format.speaker().context("this model cannot speak, or it was loaded without its voice (--images)")
}

impl Wish {
    /// Tell the model in its system message how it is to speak.
    pub fn tell(&self, service: &Service, messages: &mut Vec<Message>) -> Result<()> {
        let speaker = speaker(service)?;
        let own = messages.first().filter(|m| m.role == Role::System).map_or("", |m| m.text.as_str());
        let text = speaker.system(self.voice.as_deref(), self.language.as_deref(), own)?;
        match messages.first_mut().filter(|m| m.role == Role::System) {
            Some(first) => {
                ensure!(first.media.is_empty() || first.text == text, "a system message with images or sounds");
                first.text = text;
            }
            None if text.is_empty() => {}
            None => messages.insert(0, Message::new(Role::System, text)),
        }
        Ok(())
    }

    /// Open the answer in the prompt. Returns how it is to sound, and the answer so far.
    pub fn open(&self, service: &Service, prompt: &mut Prompt, seed: u64) -> Result<(Aloud, Record)> {
        let speaker = speaker(service)?;
        let mut opening = Prompt::default();
        speaker.open(&mut opening);
        prompt.format(&opening.text);
        let mut record = Record::default();
        opening.tokens(&service.tokenizer)?.into_iter().for_each(|token| record.write(token));
        let mut tone = speaker.tones()[1];
        (tone.temperature, tone.seed) = (self.temperature.unwrap_or(tone.temperature), seed);
        Ok((Aloud::WithText(tone), record))
    }
}

/// The spoken answers that clients can refer to, by their names.
#[derive(Default)]
pub struct Memory(Mutex<VecDeque<(String, Arc<[u8]>)>>);

impl Memory {
    pub fn keep(&self, id: String, answer: Vec<u8>) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if all.len() == KEPT {
            all.pop_front();
        }
        all.push_back((id, answer.into()));
    }

    fn get(&self, id: &str) -> Option<Arc<[u8]>> {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.iter().rev().find(|(own, _)| own == id).map(|(_, answer)| answer.clone())
    }

    /// Put the answer that a message refers to in its place. One that is not known any more is only its text, if the
    /// client has sent that along.
    pub fn recall(&self, json: &Value, message: &mut Message, can_speak: bool) -> Result<()> {
        let Some(audio) = field(json, "audio").filter(|_| message.role == Role::Assistant) else { return Ok(()) };
        let id = audio["id"].as_str().context("the audio of an answer without its id")?;
        if let Some(data) = self.get(id).filter(|_| can_speak) {
            message.text.clear();
            message.media = vec![MediaFile { at: 0, kind: Media::Speech, data }];
        } else if message.text.is_empty() {
            let transcript = audio["transcript"].as_str();
            let why = || format!("the spoken answer {id} is not known any more, and there is no transcript of it");
            message.text = transcript.with_context(why)?.to_owned();
        }
        Ok(())
    }
}

/// How `/v1/audio/speech` answers.
#[derive(Clone, Copy, Debug)]
pub struct Form {
    format: Format,
    flows: bool,
}

/// A request to read a text aloud.
pub fn read(
    service: &Service,
    body: &Value,
    out: UnboundedSender<Out>,
    place: OwnedSemaphorePermit,
) -> Result<(Writing, Form)> {
    let speaker = speaker(service)?;
    let input = text(body, "input")?.context("no input")?;
    ensure!(!input.trim().is_empty(), "an empty input");
    ensure!(number(body, "speed")?.is_none_or(|v| v == 1.0), "the model speaks at a speed of its own, 1");
    let format = text(body, "response_format")?.map_or(Ok(Format::Wav), |name| Format::parse(&name))?;
    ensure!(text(body, "stream_format")?.is_none_or(|v| v == "audio"), "stream_format: there is only audio");
    let language = text(body, "language")?.or(text(body, "lang")?);
    let prompt = speaker.say(input.trim(), voice(body)?.as_deref(), language.as_deref())?;
    let prompt = Input::read(&prompt, &service.tokenizer, service.format.readers())?;
    let context = service.context;
    ensure!(prompt.len() < context, "the text has {} tokens and the context {context}", prompt.len());
    let mut tone = speaker.tones()[0];
    tone.temperature = number(body, "temperature")?.unwrap_or(tone.temperature);
    tone.seed = count(body, "seed")?.map(|v| v as u64).or(service.options.seed).unwrap_or_else(crate::unique);
    let most = context + 1 - prompt.len();
    let reader = Reader::Text { ends: service.format.markers().ends.clone(), text: Utf8Stream::default() };
    let answer = Answer { record: Some(Record::default()), ..Answer::new(out, reader, most) };
    // PCM can always be played while it comes
    let flows = format == Format::Pcm || (format.flows() && flag(body, "stream")?.unwrap_or(false));
    let writing =
        Writing { prompt, sampling: Sampling::GREEDY, aloud: Some(Aloud::Only(tone)), answer, _place: place };
    Ok((writing, Form { format, flows }))
}

/// The answer to it.
pub async fn send(form: Form, mut from: UnboundedReceiver<Out>) -> Response {
    let failed = |why: &str| error(StatusCode::INTERNAL_SERVER_ERROR, why);
    let kind = [(header::CONTENT_TYPE, form.format.mime())];
    let mut samples = Vec::new();
    while let Some(out) = from.recv().await {
        match out {
            Out::Failed(why) => return failed(&why),
            Out::Said(piece) if form.flows => {
                // from here on an error can only cut it off
                let first = form.format.piece(&piece, true);
                let rest = stream::unfold(from, move |mut from| async move {
                    loop {
                        match from.recv().await {
                            Some(Out::Said(piece)) => return Some((form.format.piece(&piece, false), from)),
                            Some(Out::Done(_) | Out::Failed(_)) | None => return None,
                            Some(_) => {}
                        }
                    }
                });
                let all = futures_util::StreamExt::chain(stream::iter([first]), rest);
                let all = futures_util::StreamExt::map(all, Ok::<_, Infallible>);
                return (kind, Body::from_stream(all)).into_response();
            }
            Out::Said(piece) => samples.extend(piece),
            Out::Done(_) => {
                let encode = move || form.format.whole(&samples);
                return match tokio::task::spawn_blocking(encode).await {
                    Ok(Ok(file)) => (kind, file).into_response(),
                    Ok(Err(e)) => failed(&format!("{e:#}")),
                    Err(_) => failed("the speech could not be written"),
                };
            }
            _ => {}
        }
    }
    failed("the speech ended without a reason")
}
