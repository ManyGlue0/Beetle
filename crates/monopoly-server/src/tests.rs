//! The server with a model that writes what the last message tells it to, in Qwen4's chat format.

use std::collections::VecDeque;

use axum::http::Method;
use monopoly_core::chat::{Effort, Message, Prompt};
use monopoly_core::{Header, Value as Meta};
use monopoly_runtime::{
    AnswerParser, Asked, Begun, Decisions, Drafted, ImageReader, Input, Markers, Reading, Row, Scores, Spoken,
};
use tower::ServiceExt;

use super::*;

mod speech;

const SPECIALS: [&str; 8] =
    ["<|moment|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];

const CONTEXT: usize = 2000;

/// The bytes and the special tokens.
fn tokenizer() -> Tokenizer {
    let mut next = 255;
    let byte = |b: u8| match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b),
        _ => {
            next += 1;
            char::from_u32(next).unwrap()
        }
    };
    let bytes = (0..=255).map(byte).map(String::from);
    let tokens = bytes.chain(SPECIALS.map(String::from)).map(Meta::Str).collect();
    let types = (0..256 + SPECIALS.len()).map(|i| Meta::I32(if i < 256 { 1 } else { 3 })).collect();
    let kv = [
        ("model", Meta::Str("gpt2".into())),
        ("pre", Meta::Str("qwen4".into())),
        ("tokens", Meta::Arr(tokens)),
        ("merges", Meta::Arr(Vec::new())),
        ("token_type", Meta::Arr(types)),
    ];
    let kv = kv.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
    Tokenizer::from_gguf(&Header::from_metadata(kv)).unwrap()
}

/// Writes the last message of a prompt, or the whole of one without messages, and then ends the turn. "3 times" in
/// front of a message repeats the reasoning in it. An answer that is spoken has a moment of speech for each token,
/// after it or in its place.
struct Echo {
    tokenizer: Arc<Tokenizer>,
    streams: Vec<(Vec<u32>, VecDeque<u32>)>,
    /// The speech of each stream that has not been asked for, and is still to come.
    voices: Vec<(Spoken, VecDeque<Spoken>)>,
    /// The streams of every pass.
    passes: mpsc::UnboundedSender<Vec<usize>>,
}

impl Echo {
    fn choose(&mut self, row: &Row) -> u32 {
        let script = &mut self.streams[row.stream].1;
        let allowed = |t: u32| {
            let bit = |mask: &[u32]| mask[t as usize / 32] >> (t % 32) & 1 == 1;
            row.sampling.ban != Some(t) && row.allowed.is_none_or(bit)
        };
        while let Some(token) = script.pop_front() {
            if Some(token) == self.tokenizer.id(speech::MOMENT) {
                let (new, rest) = &mut self.voices[row.stream];
                *new = rest.pop_front().unwrap();
                return token;
            }
            if allowed(token) {
                return token;
            }
        }
        (0..self.tokenizer.n_vocab() as u32).rev().find(|&t| allowed(t)).unwrap()
    }
}

impl Model for Echo {
    fn streams(&self) -> usize {
        self.streams.len()
    }

    fn context(&self) -> usize {
        CONTEXT
    }

    fn tokens(&self, stream: usize) -> &[u32] {
        &self.streams[stream].0
    }

    fn reusable(&self, stream: usize, prompt: &Input) -> usize {
        let known = &self.streams[stream].0;
        if prompt.tokens.starts_with(known) { known.len() } else { 0 }
    }

    fn begin(
        &mut self,
        row: Row,
        prompt: &Input,
        keep: bool,
        _: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Begun>> {
        let reused = self.reusable(row.stream, prompt);
        let prompt = &prompt.tokens[..];
        // what goes on inside of an answer keeps its script, from where the reasoning ends
        if keep {
            let text = self.tokenizer.decode(prompt);
            let last = text.rsplit_once("<|im_start|>user\n").map_or(&text[..], |(_, rest)| rest);
            let last = last.split("<|im_end|>\n<|im_start|>assistant").next().unwrap();
            let (times, last) = last.split_once(" times ").unwrap_or(("1", last));
            let (thought, rest) = last.split_once("</think>").unwrap_or(("", last));
            let end = if thought.is_empty() { "" } else { "</think>" };
            let script = thought.repeat(times.parse()?) + end + rest;
            self.streams[row.stream].1 = self.tokenizer.encode_prompt(&script, &[])?.into();
            let end = self.tokenizer.id("<|im_end|>").unwrap();
            self.streams[row.stream].1.push_back(end);
            if let Some(aloud) = &row.aloud {
                let (script, voice) = &mut (&mut self.streams[row.stream].1, &mut self.voices[row.stream].1);
                (**script, **voice) = speech::speak(aloud, script, &self.tokenizer);
            }
        } else {
            let script = &mut self.streams[row.stream].1;
            while script.pop_front() != prompt.last().copied() {}
        }
        self.streams[row.stream].0 = prompt.to_vec();
        Ok(Some(Begun { reused, token: self.choose(&row) }))
    }

    fn decode(&mut self, rows: &[Row], each: &mut dyn FnMut(usize, u32) -> bool) -> Result<()> {
        let _ = self.passes.send(rows.iter().map(|row| row.stream).collect());
        for (i, row) in rows.iter().enumerate() {
            let token = self.choose(row);
            each(i, token);
        }
        Ok(())
    }

    fn spoken(&mut self, stream: usize) -> Spoken {
        std::mem::take(&mut self.voices[stream].0)
    }

    /// Finds the first answer as likely as the prompt is long.
    fn decide(&mut self, readings: &[Reading]) -> Result<Scores> {
        Ok(readings.iter().map(|r| vec![vec![r.prompt.len() as f32]]).collect())
    }

    fn drafted(&mut self, _: usize) -> Drafted {
        Drafted::default()
    }
}

/// Turns a chat format into that of a model that answers questions, about which it only tells how long they are.
struct Oracle(Arc<dyn ChatFormat>);

impl ChatFormat for Oracle {
    fn efforts(&self) -> &[Effort] {
        self.0.efforts()
    }

    fn default_effort(&self) -> Effort {
        self.0.default_effort()
    }

    fn prompt(&self, messages: &[Message], tools: &[Value], effort: Effort) -> Result<Prompt> {
        self.0.prompt(messages, tools, effort)
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        self.0.next_turn(messages, effort, open)
    }

    fn parser(&self, tools: &[Value], effort: Effort, opened: bool) -> Box<dyn AnswerParser> {
        self.0.parser(tools, effort, opened)
    }

    fn markers(&self) -> &Markers {
        self.0.markers()
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        None
    }

    fn decisions(&self) -> Option<&dyn Decisions> {
        Some(self)
    }
}

impl Decisions for Oracle {
    fn ask(&self, request: &Value, _: usize) -> Result<Asked> {
        let n = request["state"].as_str().context("no state")?.len();
        let reading = Reading { prompt: vec![1; n].into(), shared: 1, ends: vec![n], slots: Vec::new() };
        Ok(Asked { readings: vec![reading], answers: Box::new(|scores| json!({"q": scores[0][0][0]})) })
    }
}

#[tokio::test]
async fn questions() {
    let json = [("content-type", "application/json")];
    let (app, _) = start(1, options());
    let request = json!({"state": "abcd", "questions": {}});
    let ask_it = async |app: &Router, path: &str, body: &Value| {
        let (status, text) = send(app, Method::POST, path, &json, body.to_string()).await;
        (status, serde_json::from_str::<Value>(&text).unwrap())
    };
    assert_eq!(ask_it(&app, "/v1/systemone", &request).await.0, 501);

    let (app, _) = start_as(1, options(), |format| Arc::new(Oracle(format)));
    let (status, answer) = ask_it(&app, "/v1/systemone", &request).await;
    assert_eq!((status, &answer["answers"], &answer["usage"]["input_tokens"]), (200, &json!({"q": 4.0}), &json!(4)));
    assert_eq!(ask_it(&app, "/v1/systemone", &json!({})).await.0, 400);
    assert_eq!(ask_it(&app, "/v1/chat/completions", &chat("Hi", json!({}))).await.0, 501);
    let (_, models) = send(&app, Method::GET, "/v1/models", &[], String::new()).await;
    assert!(models.contains(r#""output_modalities":["decisions"]"#), "{models}");
}

fn options() -> Options {
    Options {
        host: "127.0.0.1".into(),
        port: 0,
        api_key: None,
        open: true,
        cors: false,
        name: "echo".into(),
        sampling: Sampling::GREEDY,
        seed: None,
        reasoning_budget: None,
        loop_guard: true,
        log: false,
    }
}

/// The server, and the streams of every pass of its model.
fn start(streams: usize, options: Options) -> (Router, mpsc::UnboundedReceiver<Vec<usize>>) {
    start_as(streams, options, |format| format)
}

/// The same with another format, made of the usual one.
fn start_as(
    streams: usize,
    options: Options,
    with: impl FnOnce(Arc<dyn ChatFormat>) -> Arc<dyn ChatFormat>,
) -> (Router, mpsc::UnboundedReceiver<Vec<usize>>) {
    let tokenizer = Arc::new(tokenizer());
    let format = with(Arc::new(monopoly_qwen4::chat::Chat::new(tokenizer.clone(), None).unwrap()));
    let (service, queue) = Service::new(options, CONTEXT, format.clone(), tokenizer.clone());
    let (passes, seen) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        let (voices, streams) = (vec![Default::default(); streams], vec![Default::default(); streams]);
        let mut model = Echo { tokenizer: tokenizer.clone(), streams, voices, passes };
        let ending = AtomicBool::new(false);
        let (model, markers) = (&mut model, format.markers());
        Worker { model, tokenizer: &tokenizer, markers, log: false, ending: &ending }.run(&queue);
    });
    (router(service), seen)
}

async fn send(app: &Router, method: Method, path: &str, headers: &[(&str, &str)], body: String) -> (u16, String) {
    let mut request = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = app.clone().oneshot(request.body(Body::from(body)).unwrap()).await.unwrap();
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

async fn ask(app: &Router, body: Value) -> (u16, Value) {
    let path = if body.get("prompt").is_some() { "/v1/completions" } else { "/v1/chat/completions" };
    let json = [("content-type", "application/json")];
    let (status, text) = send(app, Method::POST, path, &json, body.to_string()).await;
    (status, serde_json::from_str(&text).unwrap())
}

/// A chat request with one message, and more fields.
fn chat(text: &str, more: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": text}]});
    body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn answers() {
    let (app, _) = start(1, options());
    let (status, answer) = ask(&app, chat("Hm. </think>Yes!", json!({}))).await;
    assert_eq!((status, &answer["object"]), (200, &json!("chat.completion")));
    let choice = &answer["choices"][0];
    let message = json!({"role": "assistant", "content": "Yes!", "reasoning_content": "Hm."});
    assert_eq!((&choice["message"], &choice["finish_reason"]), (&message, &json!("stop")));
    let usage = &answer["usage"];
    assert_eq!((&usage["completion_tokens"], &usage["completion_tokens_details"]["reasoning_tokens"]),
        (&json!(10), &json!(4)));

    // without reasoning, cut off
    let (_, answer) = ask(&app, chat("Yes!", json!({"reasoning_effort": "none", "max_tokens": 3}))).await;
    let choice = &answer["choices"][0];
    assert_eq!((&choice["message"]["content"], &choice["finish_reason"]), (&json!("Yes"), &json!("length")));

    let (_, answer) = ask(&app, json!({"prompt": "abc", "stop": "c"})).await;
    let choice = &answer["choices"][0];
    assert_eq!((&choice["text"], &choice["finish_reason"]), (&json!("ab"), &json!("stop")));
    // up to the end of the context
    let (_, answer) = ask(&app, json!({"prompt": "a".repeat(CONTEXT - 2), "max_tokens": 100})).await;
    assert_eq!((&answer["choices"][0]["text"], &answer["usage"]["total_tokens"]), (&json!("aaa"), &json!(CONTEXT + 1)));
}

#[tokio::test]
async fn streams_of_events() {
    let (app, _) = start(1, options());
    let json = [("content-type", "application/json")];
    let body = chat("Hm</think>Já<tool_call><function=f>\n<parameter=n>\n1\n</parameter>\n</function></tool_call>",
        json!({"stream": true, "stream_options": {"include_usage": true}, "tools": [{"name": "f"}]}));
    let (status, text) = send(&app, Method::POST, "/v1/chat/completions", &json, body.to_string()).await;
    assert_eq!(status, 200);
    let data: Vec<&str> = text.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
    let (last, parts) = data.split_last().unwrap();
    assert_eq!(*last, "[DONE]");
    let mut parts: Vec<Value> = parts.iter().map(|part| serde_json::from_str(part).unwrap()).collect();
    assert_eq!(parts.pop().unwrap()["usage"]["completion_tokens_details"]["reasoning_tokens"], 2);
    let end = parts.pop().unwrap();
    assert_eq!((&end["choices"][0]["delta"], &end["choices"][0]["finish_reason"]), (&json!({}), &json!("tool_calls")));
    let call = parts.pop().unwrap()["choices"][0]["delta"]["tool_calls"][0].clone();
    assert_eq!((&call["index"], &call["function"]), (&json!(0), &json!({"name": "f", "arguments": "{\"n\":1}"})));
    let deltas: Vec<&Value> = parts.iter().map(|part| &part["choices"][0]["delta"]).collect();
    let want = [
        json!({"role": "assistant", "content": ""}),
        json!({"reasoning_content": "H"}),
        json!({"reasoning_content": "m"}),
        json!({"content": "J"}),
        json!({"content": "á"}),
    ];
    assert_eq!(deltas, want.iter().collect::<Vec<_>>());
}

#[tokio::test]
async fn requests_write_together() {
    let (app, mut passes) = start(3, options());
    let one = |c: &str| ask(&app, json!({"prompt": c.repeat(200), "max_tokens": 200}));
    let (a, b, c) = (one("a"), one("b"), one("c"));
    let answers = futures_util::future::join3(a, b, c).await;
    for ((_, answer), c) in [answers.0, answers.1, answers.2].iter().zip(["a", "b", "c"]) {
        assert_eq!(answer["choices"][0]["text"], c.repeat(200));
    }
    let mut most = 0;
    while let Ok(streams) = passes.try_recv() {
        most = most.max(streams.len());
    }
    assert_eq!(most, 3);
}

#[tokio::test]
async fn reasoning_has_limits() {
    let (app, _) = start(1, options());
    let get = async |text: &str, more: Value| {
        let (_, answer) = ask(&app, chat(text, more)).await;
        let message = &answer["choices"][0]["message"];
        let text = |key: &str| message[key].as_str().unwrap_or_default().to_owned();
        (text("reasoning_content"), text("content"))
    };
    let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
    // it tries to go on thinking
    let text = "12345678</think><think>9</think>Yes";
    assert_eq!(get(text, json!({"thinking_token_budget": 5})).await, pair("12345", "9Yes"));
    assert_eq!(get(text, json!({"thinking_token_budget": 5, "max_tokens": 6})).await, pair("12345", ""));
    let sentence = (0..50).map(|i| format!("{i} ")).collect::<String>();
    let (thought, answer) = get(&format!("9 times {sentence}</think>Yes"), json!({})).await;
    // the last 200 bytes were there three times
    assert_eq!((thought.len(), answer.as_str()), (200 + 2 * sentence.len(), "Yes"));
    // but the model may quote again and again what it was given to read
    let quotes = sentence.repeat(6);
    let (thought, answer) = get(&format!("{quotes}</think>Yes"), json!({})).await;
    assert_eq!((thought.as_str(), answer.as_str()), (quotes.trim(), "Yes"));
}

#[tokio::test]
async fn answers_with_a_form() {
    let (app, _) = start(1, options());
    let tools = json!([{"name": "f"}, {"name": "g"}]);
    let text = "Hm</think>No<tool_call><function=f></function></tool_call>";
    let (_, answer) = ask(&app, chat(text, json!({"tools": tools, "tool_choice": "required"}))).await;
    let message = &answer["choices"][0]["message"];
    assert_eq!((&message["content"], &message["tool_calls"][0]["function"]["name"]), (&Value::Null, &json!("f")));

    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"],
        "additionalProperties": false});
    let format = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": schema}});
    // what does not fit is left out by the model, and it can end only after the whole object
    let text = "Hm<|im_end|></think>Sure: {\"n\": 12}!";
    let (_, answer) = ask(&app, chat(text, json!({"response_format": format}))).await;
    assert_eq!(answer["choices"][0]["message"]["content"], "{\"n\": 12}");
    let format = json!({"type": "json_schema", "json_schema": {"schema": {"type": "nonsense"}}});
    assert_eq!(ask(&app, chat("x", json!({"response_format": format}))).await.0, 400);
}

#[tokio::test]
async fn bad_requests() {
    let (app, _) = start(1, options());
    for body in [
        json!({}),
        json!([]),
        json!({"messages": []}),
        json!({"prompt": ""}),
        json!({"prompt": [100000]}),
        json!({"prompt": "a".repeat(CONTEXT + 1)}),
        json!({"prompt": "a", "max_tokens": 0}),
        json!({"prompt": "a", "n": 2}),
        json!({"prompt": "a", "logprobs": 1}),
        chat("x", json!({"reasoning_effort": "x"})),
    ] {
        let (status, answer) = ask(&app, body.clone()).await;
        assert_eq!(status, 400, "{body}");
        assert!(answer["error"]["message"].is_string());
    }
    let (status, _) = send(&app, Method::POST, "/v1/completions", &[("content-type", "text/plain")], "{}".into()).await;
    assert_eq!(status, 415);
}

#[tokio::test]
async fn who_may_ask() {
    let get = async |app: &Router, headers: &[(&str, &str)]| {
        send(app, Method::GET, "/v1/models", headers, String::new()).await.0
    };
    let (app, _) = start(1, Options { open: false, ..options() });
    for (host, status) in [("localhost:80", 200), ("127.0.0.1", 200), ("[::1]:80", 200), ("a.example:80", 403)] {
        assert_eq!(get(&app, &[("host", host)]).await, status, "{host}");
    }
    assert_eq!(get(&app, &[]).await, 403);
    let (app, _) = start(1, Options { open: false, api_key: Some("key".into()), ..options() });
    for (key, status) in [("Bearer key", 200), ("Bearer ke", 401), ("Bearer keys", 401), ("key", 401)] {
        assert_eq!(get(&app, &[("authorization", key), ("host", "a.example")]).await, status, "{key}");
    }
    assert_eq!(send(&app, Method::GET, "/health", &[], String::new()).await.0, 200);

    let bind = |host: &str, key: Option<&str>| {
        Server::bind(Options { host: host.into(), open: false, api_key: key.map(Into::into), ..options() }).is_ok()
    };
    assert!(bind("127.0.0.1", None) && !bind("0.0.0.0", None) && !bind("127.0.0.1", Some("")));
}
