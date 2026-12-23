//! Requests as the System One API writes them.

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::chat::{Media, MediaFile, data_url, sound, video};
use serde_json::{Map, Value};

/// The models that take all types of questions.
const TYPED: &str = "d1-2B and d1-Omni-2B";
/// Most answers to choose from.
const OPTIONS: usize = 255;
/// Most levels of a score, and of a scale that is read like one.
pub const LEVELS: usize = 10;
/// Most values of a number.
const VALUES: usize = 128;
/// Most things that are looked for at once.
pub const INSTANCES: usize = 16;

/// What a model takes besides questions of the types choice, score and noul in writing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Takes {
    /// The other types, and wishes for how the answers are made.
    pub typed: bool,
    /// What an answer means under the names `yes` and `no` too.
    pub yes_and_no: bool,
    /// Spoken questions.
    pub spoken: bool,
}

/// A question with its name in the request.
#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub id: String,
    pub instructions: Value,
    /// Instead of the instructions, if they are spoken.
    pub spoken: Option<MediaFile>,
    pub kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// One of several, or each of them that applies.
    Choice { options: Vec<Answer>, multiple: bool },
    /// One of several levels, the lowest first.
    Score(Vec<Answer>),
    /// Yes or no, with what each means if that is said.
    Truth([Value; 2]),
    Number { scale: Scale, unit: Option<String> },
    /// Where something is in the image, or where up to so many are.
    Box,
    Boxes(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub key: String,
    /// `null` if there is none.
    pub description: Value,
}

/// So many values from `low` to `high`, all as far apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    pub low: f64,
    pub high: f64,
    pub values: usize,
}

impl Scale {
    pub fn step(self) -> f64 {
        (self.high - self.low) / (self.values - 1) as f64
    }

    pub fn all(self) -> Vec<f64> {
        let value = |i: usize| if i + 1 == self.values { self.high } else { self.low + i as f64 * self.step() };
        (0..self.values).map(value).collect()
    }
}

impl Question {
    /// How many places of the prompt it is answered at.
    pub fn slots(&self) -> usize {
        match &self.kind {
            Kind::Choice { options, multiple: true } => options.len(),
            Kind::Box => 5,
            Kind::Boxes(most) => 5 * most,
            _ => 1,
        }
    }

    pub fn needs_image(&self) -> bool {
        matches!(self.kind, Kind::Box | Kind::Boxes(_))
    }
}

/// How the answers are wanted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wishes {
    pub score: Readout,
    /// Of the probability of the answers to choose from, the share that one has to have. With less, the one that says
    /// "I don't know" is chosen, if there is one.
    pub sure: Option<f64>,
    /// Questions that are read at once.
    pub together: Option<usize>,
}

/// Which level a score is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Readout {
    /// The first one with half of the probability up to it.
    Median,
    /// The mean of all, which can be between two.
    Mean,
    Likeliest,
}

pub fn questions(request: &Value, takes: Takes) -> Result<Vec<Question>> {
    let all = request["questions"].as_object().filter(|m| !m.is_empty());
    let all = all.context("`questions` is not an object with a question for each name")?;
    let read = |(id, q): (&String, &Value)| question(id, q, takes).with_context(|| format!("question `{id}`"));
    all.iter().map(read).collect()
}

fn question(id: &str, q: &Value, Takes { typed, yes_and_no, spoken }: Takes) -> Result<Question> {
    ensure!(q.is_object(), "it is not an object");
    let instructions = q.get("instructions").filter(|v| !v.is_null()).context("it has no `instructions`")?.clone();
    let is_spoken = instructions["type"] == "input_audio";
    ensure!(!is_spoken || spoken, "a spoken question, which only d1-Omni-2B takes");
    let spoken = is_spoken.then(|| heard(&instructions)).transpose()?;
    let kind = q["type"].as_str().unwrap_or_default();
    let only = |field: &str, of: &str| {
        let ok = q.get(field).is_none() || kind == of && typed;
        ensure!(ok, "`{field}` is for questions of the type {of} to {TYPED}");
        anyhow::Ok(())
    };
    [("multiple", "choice"), ("range", "number"), ("step", "number"), ("unit", "number"), ("max", "boxes")]
        .iter()
        .try_for_each(|(field, of)| only(field, of))?;
    let kind = match kind {
        "choice" => choice(q)?,
        "score" => {
            let levels = q["criteria"].as_array().filter(|c| (2..=LEVELS).contains(&c.len()));
            let levels = levels.with_context(|| format!("`criteria` is not a list of 2 to {LEVELS} levels"))?;
            let answer = |(i, v): (usize, &Value)| Answer { key: i.to_string(), description: v.clone() };
            Kind::Score(levels.iter().enumerate().map(answer).collect())
        }
        "noul" => {
            let criteria = &q["criteria"];
            ensure!(criteria.is_null() || criteria.is_object(), "`criteria` is not an object");
            let other = |name: &str| criteria.get(name).filter(|_| yes_and_no);
            let means = |(key, name)| criteria.get(key).or_else(|| other(name)).cloned().unwrap_or_default();
            Kind::Truth([("true", "yes"), ("false", "no")].map(means))
        }
        "number" if typed => number(q)?,
        "box" if typed => Kind::Box,
        "boxes" if typed => {
            let most = q.get("max").map_or(Some(INSTANCES as u64), Value::as_u64);
            let most = most.filter(|n| (1..=INSTANCES as u64).contains(n));
            Kind::Boxes(most.with_context(|| format!("`max` is not a whole number from 1 to {INSTANCES}"))? as usize)
        }
        _ if typed => bail!("its `type` is none of choice, score, noul, number, box and boxes"),
        _ => bail!("its `type` is none of choice, score and noul"),
    };
    Ok(Question { id: id.to_owned(), instructions, spoken, kind })
}

fn choice(q: &Value) -> Result<Kind> {
    let options = q["criteria"].as_object().filter(|m| !m.is_empty());
    let options = options.context("`criteria` is not an object with a description or null for each option")?;
    ensure!(options.len() <= OPTIONS, "{} options, and {OPTIONS} are the most", options.len());
    let multiple = q.get("multiple").map_or(Some(false), Value::as_bool).context("`multiple` is not true or false")?;
    let answer = |(key, v): (&String, &Value)| Answer { key: key.clone(), description: v.clone() };
    Ok(Kind::Choice { options: options.iter().map(answer).collect(), multiple })
}

fn number(q: &Value) -> Result<Kind> {
    let ends = q["range"].as_array().filter(|r| r.len() == 2);
    let ends = ends.and_then(|r| Some((r[0].as_f64()?, r[1].as_f64()?)));
    let (low, high) = ends.context("`range` is not [lowest, highest]")?;
    ensure!((high - low).is_finite() && low < high, "`range` does not go from low to high");
    let mut values = VALUES;
    if let Some(step) = q.get("step") {
        let steps = step.as_f64().filter(|&s| s > 0.0).map(|s| (high - low) / s).unwrap_or(0.0);
        let whole = steps.round();
        let divides = steps.is_finite() && whole >= 1.0 && (steps - whole).abs() <= 1e-9 * steps.max(whole);
        ensure!(divides, "`step` does not divide the range");
        // finer steps than that are not read
        values = (whole + 1.0).min(VALUES as f64) as usize;
    }
    let unit = match &q["unit"] {
        Value::Null => None,
        Value::String(unit) => Some(unit.clone()),
        _ => bail!("`unit` is not text"),
    };
    Ok(Kind::Number { scale: Scale { low, high, values }, unit })
}

pub fn wishes(request: &Value, typed: bool) -> Result<Wishes> {
    let field = |key: &str| request.get(key).filter(|v| !v.is_null());
    let given = ["score_readout", "abstain_below", "set_size"].into_iter().find(|key| field(key).is_some());
    ensure!(typed || given.is_none(), "`{}` is for {TYPED}", given.unwrap_or_default());
    let score = match field("score_readout").map(|v| v.as_str().unwrap_or_default()) {
        None if !typed => Readout::Mean,
        None | Some("median") => Readout::Median,
        Some("mean") => Readout::Mean,
        Some("argmax") => Readout::Likeliest,
        Some(_) => bail!("`score_readout` is none of median, mean and argmax"),
    };
    let share = |v: &Value| v.as_f64().filter(|&v| v > 0.0 && v <= 1.0).context("`abstain_below` is not above 0 to 1");
    let count = |v: &Value| v.as_u64().filter(|&n| n > 0).context("`set_size` is not a whole number from 1 on");
    Ok(Wishes {
        score,
        sure: field("abstain_below").map(share).transpose()?,
        together: field("set_size").map(count).transpose()?.map(|n| n.min(1 << 16) as usize),
    })
}

/// The state without its images, sounds and videos, and the files of all of them in the order in which the model gets
/// them: those of the request itself come first. In a state made of chat messages they are parts of a message's
/// content.
pub fn state(request: &Value, most: usize) -> Result<(Value, Vec<MediaFile>)> {
    let state = request.get("state").context("there is no `state`; it can be null")?;
    let mut files = Vec::new();
    for key in ["files", "images", "audio", "videos"] {
        let list = match &request[key] {
            Value::Null => continue,
            list => list.as_array().with_context(|| format!("`{key}` is not a list"))?,
        };
        for file in list {
            let url = file.as_str().with_context(|| format!("something in `{key}` is not a data: URL"))?;
            let kind = match key {
                "audio" => Media::Sound,
                "videos" => Media::Video,
                _ => Media::Image,
            };
            files.push(media(url, kind)?);
        }
    }
    let mut state = state.clone();
    let messages = match &mut state {
        Value::Object(m) if m.contains_key("messages") => m.get_mut("messages"),
        other => Some(other),
    };
    for message in messages.and_then(Value::as_array_mut).into_iter().flatten() {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else { continue };
        for part in std::mem::take(parts) {
            match part["type"].as_str() {
                Some("image_url") if !part["image_url"].is_null() => {
                    let url = part["image_url"]["url"].as_str().or(part["image_url"].as_str());
                    files.push(media(url.context("an image_url without a url")?, Media::Image)?);
                }
                Some("input_audio") if !part["input_audio"].is_null() => files.push(heard(&part)?),
                Some("video_url") if !part["video_url"].is_null() => {
                    files.push(MediaFile { at: 0, kind: Media::Video, data: video(&part)?.into() });
                }
                _ => parts.push(part),
            }
        }
    }
    ensure!(files.len() <= most, "{} images, sounds and videos, and {most} are the most", files.len());
    Ok((state, files))
}

/// The file in a `data:` URL, which can say that it is something else than an image.
fn media(url: &str, kind: Media) -> Result<MediaFile> {
    let kind = match kind {
        Media::Image if url.starts_with("data:audio/") => Media::Sound,
        Media::Image if url.starts_with("data:video/") => Media::Video,
        kind => kind,
    };
    Ok(MediaFile { at: 0, kind, data: data_url(url)?.into() })
}

/// The file in a part of the type input_audio.
fn heard(part: &Value) -> Result<MediaFile> {
    Ok(MediaFile { at: 0, kind: Media::Sound, data: sound(part)?.into() })
}

/// A value with `change` applied to all text in it.
pub fn with_texts(v: &Value, change: &dyn Fn(&str) -> String) -> Value {
    match v {
        Value::String(s) => change(s).into(),
        Value::Array(a) => a.iter().map(|v| with_texts(v, change)).collect(),
        Value::Object(m) => m.iter().map(|(k, v)| (change(k), with_texts(v, change))).collect::<Map<_, _>>().into(),
        _ => v.clone(),
    }
}
