//! Answers as the OpenAI API writes them, whole or as a stream of events.

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use futures_util::{StreamExt, stream};
use monopoly_core::chat::{Event, ToolCall};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::answer::{Done, Out};
use crate::error;
use crate::request::Form;
use crate::speech::{Format, LASTS, Memory};

const LOST: &str = "the answer ended without a reason";

/// What all parts of an answer have in common.
pub struct Reply {
    pub form: Form,
    pub id: String,
    pub created: u64,
    pub model: String,
    pub memory: Arc<Memory>,
}

fn call_json(call: &ToolCall) -> Value {
    let id = format!("call_{:016x}", crate::unique());
    // as text, which is how the API wants it
    let arguments = Value::from(call.arguments.clone()).to_string();
    json!({"id": id, "type": "function", "function": {"name": call.name, "arguments": arguments}})
}

fn usage(prompt: usize, cached: usize, done: Done) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": done.tokens,
        "total_tokens": prompt + done.tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": done.thought, "audio_tokens": done.said},
    })
}

impl Reply {
    fn object(&self, choices: Value) -> Value {
        let kind = match (self.form.chat, self.form.stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        json!({"id": self.id, "object": kind, "created": self.created, "model": self.model, "choices": choices})
    }

    /// The name of the spoken answer, and until when it is kept.
    fn audio(&self) -> Value {
        json!({"id": format!("audio_{}", self.id), "expires_at": self.created + LASTS})
    }

    fn keep(&self, record: Vec<u8>) {
        self.memory.keep(format!("audio_{}", self.id), record);
    }

    pub async fn send(self, from: UnboundedReceiver<Out>) -> Response {
        if self.form.stream { self.events(from) } else { self.whole(from).await }
    }

    async fn whole(self, mut from: UnboundedReceiver<Out>) -> Response {
        let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
        let (mut prompt, mut cached) = (0, 0);
        let mut samples = Vec::new();
        while let Some(out) = from.recv().await {
            match out {
                Out::Begun { prompt: p, cached: c } => (prompt, cached) = (p, c),
                Out::Event(Event::Text(s) | Event::BadCall(s)) => text += &s,
                Out::Event(Event::Reasoning(s)) => reasoning += &s,
                Out::Event(Event::Call(call)) => calls.push(call_json(&call)),
                Out::Event(Event::End) => {}
                Out::Said(piece) => samples.extend(piece),
                Out::Record(record) => self.keep(record),
                Out::Failed(why) => return error(StatusCode::INTERNAL_SERVER_ERROR, why),
                Out::Done(done) => {
                    let mut choice = json!({"index": 0});
                    if self.form.chat {
                        let text = text.trim_end();
                        let empty = text.is_empty() && !calls.is_empty();
                        let content = if empty { Value::Null } else { text.into() };
                        choice["message"] = json!({"role": "assistant", "content": content});
                        if let Some(format) = self.form.speech {
                            let text = text.to_owned();
                            let encode = move || format.whole(&samples);
                            let failed = |why: String| error(StatusCode::INTERNAL_SERVER_ERROR, why);
                            let file = match tokio::task::spawn_blocking(encode).await {
                                Ok(Ok(file)) => file,
                                Ok(Err(e)) => return failed(format!("{e:#}")),
                                Err(_) => return failed("the speech could not be written".to_owned()),
                            };
                            let mut audio = self.audio();
                            audio["data"] = BASE64_STANDARD.encode(file).into();
                            audio["transcript"] = text.into();
                            choice["message"]["content"] = Value::Null;
                            choice["message"]["audio"] = audio;
                        }
                        if !reasoning.is_empty() {
                            choice["message"]["reasoning_content"] = reasoning.trim_end().into();
                        }
                        if !calls.is_empty() {
                            choice["message"]["tool_calls"] = calls.into();
                        }
                    } else {
                        choice["text"] = text.into();
                    }
                    choice["logprobs"] = Value::Null;
                    choice["finish_reason"] = done.finish.into();
                    let mut answer = self.object(json!([choice]));
                    answer["usage"] = usage(prompt, cached, done);
                    return Json(answer).into_response();
                }
            }
        }
        error(StatusCode::INTERNAL_SERVER_ERROR, LOST)
    }

    fn events(self, from: UnboundedReceiver<Out>) -> Response {
        let first = self.form.chat.then(|| self.part(json!({"role": "assistant", "content": ""}), None));
        let state = Stream { reply: self, from, prompt: 0, cached: 0, calls: 0, said: 0, ended: false };
        let rest = stream::unfold(state, |mut state| async move {
            if state.ended {
                return None;
            }
            let out = state.from.recv().await.unwrap_or(Out::Failed(LOST.into()));
            Some((stream::iter(state.parts(out)), state))
        });
        let events = stream::iter(first).chain(rest.flatten());
        Sse::new(events.map(|data| Ok::<_, Infallible>(SseEvent::default().data(data))))
            .keep_alive(KeepAlive::default())
            .into_response()
    }

    /// A piece of a stream: what is new, and why it ended if it did.
    fn part(&self, new: Value, finish: Option<&str>) -> String {
        let mut choice = json!({"index": 0});
        choice[if self.form.chat { "delta" } else { "text" }] = new;
        choice["logprobs"] = Value::Null;
        choice["finish_reason"] = finish.into();
        self.object(json!([choice])).to_string()
    }
}

struct Stream {
    reply: Reply,
    from: UnboundedReceiver<Out>,
    prompt: usize,
    cached: usize,
    calls: usize,
    /// Pieces of speech.
    said: usize,
    ended: bool,
}

impl Stream {
    fn parts(&mut self, out: Out) -> Vec<String> {
        let chat = self.reply.form.chat;
        let part = |new| vec![self.reply.part(new, None)];
        match out {
            Out::Begun { prompt, cached } => {
                (self.prompt, self.cached) = (prompt, cached);
                Vec::new()
            }
            Out::Event(Event::Text(s) | Event::BadCall(s)) if self.reply.form.speech.is_some() => {
                let mut audio = self.reply.audio();
                audio["transcript"] = s.into();
                part(json!({"audio": audio}))
            }
            Out::Said(samples) => {
                let format = self.reply.form.speech.unwrap_or(Format::Pcm);
                let mut audio = self.reply.audio();
                audio["data"] = BASE64_STANDARD.encode(format.piece(&samples, self.said == 0)).into();
                self.said += 1;
                part(json!({"audio": audio}))
            }
            Out::Record(record) => {
                self.reply.keep(record);
                Vec::new()
            }
            Out::Event(Event::Text(s) | Event::BadCall(s)) => part(if chat { json!({"content": s}) } else { s.into() }),
            Out::Event(Event::Reasoning(s)) => part(json!({"reasoning_content": s})),
            Out::Event(Event::Call(call)) => {
                let mut call = call_json(&call);
                call["index"] = self.calls.into();
                self.calls += 1;
                part(json!({"tool_calls": [call]}))
            }
            Out::Event(Event::End) => Vec::new(),
            Out::Failed(why) => {
                self.ended = true;
                vec![crate::error_json(StatusCode::INTERNAL_SERVER_ERROR, &why).to_string()]
            }
            Out::Done(done) => {
                self.ended = true;
                let mut parts = vec![self.reply.part(if chat { json!({}) } else { "".into() }, Some(done.finish))];
                if self.reply.form.usage {
                    let mut last = self.reply.object(json!([]));
                    last["usage"] = usage(self.prompt, self.cached, done);
                    parts.push(last.to_string());
                }
                parts.push("[DONE]".into());
                parts
            }
        }
    }
}
