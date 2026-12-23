//! d1-omni-600M: an encoder that reads a question with all of its answers, and tells for each answer how well it fits,
//! at a mask token in front of it. The prompt has pieces, some of which are cut to a number of tokens, as the model has
//! seen them.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::chat::{Marks, Media, Prompt};
use monopoly_core::python::python_json;
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{Asked, Decisions, Input, Reading, Slot};
use serde_json::{Map, Value};

use super::answer::Calibration;
use super::question::{self, Answer, Kind, Question, Takes, with_texts};
use super::Hears;

/// Most tokens of a prompt, and of the text with images and with a sound.
const TOKENS: usize = 16384;
const WITH_IMAGES: usize = 896;
const WITH_SOUND: usize = 15360;
/// Fewest that have to be left for the text.
const TEXT: usize = 64;
/// Most images.
const IMAGES: usize = 8;

const TAKES: Takes = Takes { typed: false, yes_and_no: true, spoken: false };

pub struct Masked {
    calibration: Arc<Calibration>,
    tokenizer: Arc<Tokenizer>,
    media: Hears,
    marks: Marks,
    mask: u32,
}

impl Masked {
    /// `marks`: the tokens that stand for an image and for a sound.
    pub fn new(model: &Header, tokenizer: Arc<Tokenizer>, media: Hears, marks: Marks) -> Result<Self> {
        let mask = tokenizer.id("<|mask|>").context("the tokenizer has no <|mask|>")?;
        let template = model.str("tokenizer.chat_template.systemone")?;
        ensure!(template.contains("<|reserved_9|><|mask|>"), "a template for questions that Monopoly does not know");
        let calibration = Arc::new(Calibration::read(model, false)?.cold_with_media());
        Ok(Self { calibration, tokenizer, media, marks, mask })
    }

    /// The tokens of a piece of the prompt: `format`, then `words` of a client.
    fn piece(&self, format: &str, words: &str) -> Result<Vec<u32>> {
        let mut p = Prompt::default();
        p.format(format);
        p.words(words);
        p.tokens(&self.tokenizer)
    }

    /// A question about `media` and `state`, in up to `most` tokens besides those of the media.
    fn read(&self, media: &Input, state: &str, q: &Question, sound: bool, most: usize) -> Result<Reading> {
        let options = options(q, !media.is_empty(), sound);
        let n = options.len();
        let budget = (24 * n + 32).min(most / 2).max(96);
        let (each, asked) = (budget.saturating_sub(3 * n) / n, budget);

        let mut text = self.piece("<|startoftext|><|reserved_7|>", "")?;
        let mut rest = self.piece("<|reserved_8|>", &said(&q.instructions))?;
        rest.truncate(asked);
        for option in &options {
            rest.extend(self.piece("<|reserved_9|><|mask|>", "")?);
            let mut option = self.piece("", &format!(" {option}"))?;
            option.truncate(each.max(2));
            rest.extend(option);
            rest.extend(self.piece("<|reserved_10|>", "")?);
        }
        rest.extend(self.piece("<|reserved_11|>", "")?);
        // the state gets the room that is left
        let mut state = self.piece("", state)?;
        state.truncate(most.saturating_sub(text.len() + rest.len()));
        text.extend(state);
        text.extend(rest);
        text.truncate(most);

        // the model gives a place a score for each of these
        let kind = match q.kind {
            Kind::Choice { .. } => 0,
            Kind::Score(_) => 1,
            _ => 2,
        };
        let labels: Arc<[Vec<u32>]> = [vec![kind]].into();
        let shared = media.len();
        let masks = text.iter().enumerate().filter(|(_, token)| **token == self.mask);
        let slots: Vec<Slot> = masks.map(|(i, _)| Slot { at: shared + i, labels: labels.clone() }).collect();
        ensure!(slots.len() == n, "{n} answers have no room in a prompt of {most} tokens");
        let mut prompt = media.clone();
        prompt.tokens.extend(text);
        Ok(Reading { shared, ends: vec![prompt.len()], prompt, slots })
    }
}

impl Decisions for Masked {
    fn ask(&self, request: &Value, context: usize) -> Result<Asked> {
        ensure!(request.is_object(), "the request is not a JSON object");
        let questions = question::questions(request, TAKES)?;
        let wishes = question::wishes(request, false)?;
        let (state, files) = question::state(request, IMAGES)?;
        let has = |kind| files.iter().any(|file| file.kind == kind);
        let sound = has(Media::Sound);
        ensure!(!has(Media::Video), "this model takes images and sounds, but no videos");
        ensure!(!sound || files.len() == 1, "this model takes images or one sound, not both");
        let mut p = Prompt::default();
        files.iter().for_each(|file| p.format(self.marks.of(file)));
        p.media = files;
        let media = Input::read(&p, &self.tokenizer, self.media.readers())?;
        let most = match (media.is_empty(), sound) {
            (true, _) => TOKENS,
            (_, true) => WITH_SOUND,
            (_, false) => WITH_IMAGES,
        };
        let most = most.min(TOKENS.saturating_sub(media.len()));
        ensure!(most >= TEXT, "the images take {} of the {TOKENS} tokens that a prompt can have", media.len());
        let state = match &state {
            Value::Null if sound => "{}".to_owned(),
            Value::Null => String::new(),
            state => said(state),
        };
        let readings = questions.iter().map(|q| {
            let reading = self.read(&media, &state, q, sound, most).with_context(|| format!("question `{}`", q.id))?;
            let n = reading.prompt.len();
            ensure!(n <= context, "question `{}` has {n} tokens and the context {context}", q.id);
            Ok(reading)
        });
        let (readings, calibration, media) =
            (readings.collect::<Result<Vec<_>>>()?, self.calibration.clone(), !media.is_empty());
        let answers = move |scores: Vec<Vec<Vec<f32>>>| -> Value {
            let answer = |(q, scores): (&Question, Vec<Vec<f32>>)| {
                let mut scores = scores.concat();
                if matches!(q.kind, Kind::Truth(_)) {
                    // `false` comes first in the prompt
                    scores.reverse();
                }
                (q.id.clone(), calibration.answer(q, &[scores], None, &wishes, media))
            };
            questions.iter().zip(scores).map(answer).collect::<Map<_, _>>().into()
        };
        Ok(Asked { readings, answers: Box::new(answers) })
    }
}

/// The answers to a question as the prompt has them.
fn options(q: &Question, media: bool, sound: bool) -> Vec<String> {
    let described = |v: &Value| (!v.is_null() && *v != "").then(|| said(v));
    match &q.kind {
        Kind::Choice { options, .. } => {
            let option = |(i, Answer { key, description }): (usize, &Answer)| {
                let (key, description) = (plain(key), described(description));
                match description {
                    description if sound => format!("option_{i:03}: {}", description.unwrap_or(key)),
                    Some(description) => format!("{key}: {description}"),
                    None => key,
                }
            };
            options.iter().enumerate().map(option).collect()
        }
        Kind::Score(levels) => levels.iter().map(|l| format!("level {}: {}", l.key, said(&l.description))).collect(),
        Kind::Truth(means) => {
            let short = media && means.iter().all(Value::is_null);
            let words = match short || sound {
                true => ["yes", "no"],
                false => ["yes, the statement holds", "no, the statement does not hold"],
            };
            let option = |i: usize| {
                let means = described(&means[i]).filter(|_| !sound);
                format!("{}: {}", ["true", "false"][i], means.unwrap_or(words[i].to_owned()))
            };
            vec![option(1), option(0)]
        }
        kind => unreachable!("{kind:?} is not for this model"),
    }
}

/// Something a client says.
fn said(v: &Value) -> String {
    match v {
        Value::String(s) => plain(s),
        _ => python_json(&with_texts(v, &plain)),
    }
}

/// Text of a client, in which what looks like a control token has other bars.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("<|") {
        let name = &rest[at + 2..];
        let end = name.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(name.len());
        if end > 0 && name[end..].starts_with("|>") {
            out.push_str(&rest[..at]);
            out.push_str(&format!("<\u{a6}{}\u{a6}>", &name[..end]));
            rest = &name[end + 2..];
        } else {
            out.push_str(&rest[..at + 1]);
            rest = &rest[at + 1..];
        }
    }
    out + rest
}
