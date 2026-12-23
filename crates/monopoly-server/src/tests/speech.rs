//! Spoken answers.

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use monopoly_core::chat::{Marks, Role};
use monopoly_runtime::{Aloud, Speaker, Tone, pcm16};

use super::*;

/// What stands for a moment of speech.
pub const MOMENT: &str = "<|moment|>";
const HEADERS: [(&str, &str); 1] = [("content-type", "application/json")];

/// The tokens of a spoken answer and its speech: a frame of two codes for each token, of which the first is the token,
/// and as many samples.
pub fn speak(aloud: &Aloud, script: &VecDeque<u32>, tokenizer: &Tokenizer) -> (VecDeque<u32>, VecDeque<Spoken>) {
    let (moment, end) = (tokenizer.id(MOMENT).unwrap(), tokenizer.id("<|im_end|>").unwrap());
    let only = matches!(aloud, Aloud::Only(_));
    let said = |&t: &u32| {
        let samples = if t == end { vec![] } else { vec![t as f32 / 1000.0, aloud.tone().temperature / 10.0] };
        Spoken { samples, codes: vec![t as u16, 7], ended: t == end }
    };
    let spoken: VecDeque<&u32> = script.iter().filter(|&&t| only || t != end).collect();
    let tokens = script.iter().flat_map(|&t| match (only, t == end) {
        (true, _) => vec![moment],
        (_, true) => vec![t],
        _ => vec![t, moment],
    });
    (tokens.collect(), spoken.into_iter().map(said).collect())
}

/// What `speak` says for a text.
fn sound(text: &str, temperature: f32) -> Vec<u8> {
    pcm16(&text.bytes().flat_map(|b| [f32::from(b) / 1000.0, temperature / 10.0]).collect::<Vec<_>>())
}

/// A chat format with a voice.
struct Voiced {
    text: Arc<dyn ChatFormat>,
    moment: u32,
}

impl ChatFormat for Voiced {
    fn efforts(&self) -> &[Effort] {
        self.text.efforts()
    }

    fn default_effort(&self) -> Effort {
        Effort::Off
    }

    fn prompt(&self, messages: &[Message], _: &[Value], _: Effort) -> Result<Prompt> {
        let mut p = Prompt::default();
        for m in messages {
            p.format(match m.role {
                Role::System => "<|im_start|>system\n",
                Role::Assistant => "<|im_start|>assistant\n",
                _ => "<|im_start|>user\n",
            });
            p.content_with(m, Marks { image: "", sound: "", video: "", speech: MOMENT });
            p.format("<|im_end|>\n");
        }
        p.format("<|im_start|>assistant\n");
        Ok(p)
    }

    fn next_turn(&self, messages: &[Message], effort: Effort, open: bool) -> Prompt {
        self.text.next_turn(messages, effort, open)
    }

    fn parser(&self, tools: &[Value], effort: Effort, opened: bool) -> Box<dyn AnswerParser> {
        self.text.parser(tools, effort, opened)
    }

    fn markers(&self) -> &Markers {
        self.text.markers()
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        None
    }

    fn speech_token(&self) -> Option<u32> {
        Some(self.moment)
    }

    fn speaker(&self) -> Option<&dyn Speaker> {
        Some(self)
    }
}

impl Speaker for Voiced {
    fn voices(&self) -> &[&str] {
        &["anna"]
    }

    fn languages(&self) -> &[&str] {
        &[]
    }

    fn say(&self, text: &str, voice: Option<&str>, _: Option<&str>) -> Result<Prompt> {
        self.system(voice, None, "")?;
        self.prompt(&[Message::new(Role::User, text)], &[], Effort::Off)
    }

    fn system(&self, voice: Option<&str>, _: Option<&str>, text: &str) -> Result<String> {
        anyhow::ensure!(voice.is_none_or(|name| name == "anna"), "no such voice");
        Ok(format!("Speak.{text}"))
    }

    fn open(&self, prompt: &mut Prompt) {
        prompt.format("<|endoftext|>");
    }

    fn tones(&self) -> [Tone; 2] {
        [1.0, 2.0].map(|temperature| Tone { temperature, top_k: 0, penalty: 1.0, window: 0, seed: 0 })
    }
}

fn voiced() -> Router {
    let moment = tokenizer().id(MOMENT).unwrap();
    start_as(1, options(), |text| Arc::new(Voiced { text, moment })).0
}

async fn post(app: &Router, path: &str, body: Value) -> (u16, String, Vec<u8>) {
    let mut request = Request::builder().method(Method::POST).uri(path);
    for (name, value) in HEADERS {
        request = request.header(name, value);
    }
    let response = app.clone().oneshot(request.body(Body::from(body.to_string())).unwrap()).await.unwrap();
    let kind = response.headers()["content-type"].to_str().unwrap().to_owned();
    let status = response.status().as_u16();
    (status, kind, axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec())
}

#[tokio::test]
async fn reading_aloud() {
    let app = voiced();
    let say = async |more: Value| {
        let mut body = json!({"model": "echo", "input": "Hi there", "voice": "alloy"});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        post(&app, "/v1/audio/speech", body).await
    };
    let want = sound("Hi there", 1.0);
    assert_eq!(say(json!({"response_format": "pcm"})).await, (200, "audio/pcm;rate=24000".into(), want.clone()));
    let (status, kind, wav) = say(json!({})).await;
    assert_eq!((status, kind.as_str(), &wav[44..]), (200, "audio/wav", &want[..]));
    assert_eq!(wav[40..44], (want.len() as u32).to_le_bytes());
    // as it comes the length is not known
    let (_, _, wav) = say(json!({"stream": true, "voice": "anna"})).await;
    assert_eq!(&wav[44..], want);
    assert_eq!(wav[40..44], (u32::MAX - 36).to_le_bytes());
    let (_, _, warm) = say(json!({"response_format": "pcm", "temperature": 1.5})).await;
    assert_eq!(warm, sound("Hi there", 1.5));
    for wrong in [
        json!({"voice": "bob"}),
        json!({"input": " "}),
        json!({"response_format": "midi"}),
        json!({"speed": 2}),
        json!({"input": "a".repeat(CONTEXT)}),
    ] {
        assert_eq!(say(wrong.clone()).await.0, 400, "{wrong}");
    }
    let (mute, _) = start(1, options());
    assert_eq!(post(&mute, "/v1/audio/speech", json!({"input": "Hi"})).await.0, 501);
    let (_, models) = send(&app, Method::GET, "/v1/models", &[], String::new()).await;
    assert!(models.contains(r#""output_modalities":["text","audio"]"#), "{models}");
}

#[tokio::test]
async fn conversations() {
    let app = voiced();
    let aloud = json!({"modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "pcm16"}});
    let (status, answer) = ask(&app, chat("Yes!", aloud.clone())).await;
    assert_eq!(status, 200, "{answer}");
    let message = &answer["choices"][0]["message"];
    let audio = &message["audio"];
    assert_eq!((&message["content"], &audio["transcript"]), (&Value::Null, &json!("Yes!")));
    assert_eq!(BASE64_STANDARD.decode(audio["data"].as_str().unwrap()).unwrap(), sound("Yes!", 2.0));
    let usage = &answer["usage"];
    let details = &usage["completion_tokens_details"];
    assert_eq!((&usage["completion_tokens"], &details["audio_tokens"]), (&json!(9), &json!(4)));

    // the answer is known by its name, with its speech and the token that opened it
    let after = async |audio: Value| {
        let messages = json!([
            {"role": "user", "content": "Yes!"},
            {"role": "assistant", "audio": audio},
            {"role": "user", "content": "No!"},
        ]);
        let mut body = aloud.clone();
        body["messages"] = messages;
        ask(&app, body).await
    };
    let (status, next) = after(json!({"id": audio["id"]})).await;
    assert_eq!((status, &next["choices"][0]["message"]["audio"]["transcript"]), (200, &json!("No!")));
    let before = usage["prompt_tokens"].as_u64().unwrap();
    assert_eq!(next["usage"]["prompt_tokens_details"]["cached_tokens"], before);
    let turn = |text: &str| format!("<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n");
    let more = tokenizer().encode_prompt(&turn("No!"), &[]).unwrap().len() as u64 + 1;
    assert_eq!(next["usage"]["prompt_tokens"], before + 8 + more);
    // one that is not known is what the client has kept of it
    let (status, next) = after(json!({"id": "audio_x", "transcript": "Yes!"})).await;
    assert_eq!((status, &next["usage"]["prompt_tokens"]), (200, &json!(before - 1 + 4 + more)));
    assert_eq!(after(json!({"id": "audio_x"})).await.0, 400);

    let form = json!({"response_format": {"type": "json_object"}});
    let mut formed = chat("Yes!", aloud.clone());
    formed.as_object_mut().unwrap().extend(form.as_object().unwrap().clone());
    assert_eq!(ask(&app, formed).await.0, 400);
    assert_eq!(ask(&app, chat("Yes!", json!({"modalities": ["smell"]}))).await.0, 400);
    let (mute, _) = start(1, options());
    assert_eq!(ask(&mute, chat("Yes!", aloud)).await.0, 400);
}

#[tokio::test]
async fn events() {
    let app = voiced();
    let body = chat("Yes!", json!({"modalities": ["text", "audio"], "audio": {"format": "pcm16"}, "stream": true}));
    let (_, _, text) = post(&app, "/v1/chat/completions", body).await;
    let text = String::from_utf8(text).unwrap();
    let data = text.lines().filter_map(|line| line.strip_prefix("data: ")).filter(|data| *data != "[DONE]");
    let (mut written, mut said) = (String::new(), Vec::new());
    for part in data {
        let part: Value = serde_json::from_str(part).unwrap();
        let audio = &part["choices"][0]["delta"]["audio"];
        written += audio["transcript"].as_str().unwrap_or("");
        said.extend(BASE64_STANDARD.decode(audio["data"].as_str().unwrap_or("")).unwrap());
    }
    assert_eq!((written.as_str(), said), ("Yes!", sound("Yes!", 2.0)));
}
