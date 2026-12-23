//! `decide`: questions to a model that answers instead of writing.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use clap::Args;
use monopoly_runtime::Engine;
use serde_json::{Map, Value, json};

use crate::generate::long_text;

#[derive(Args)]
pub struct Questions {
    /// What the questions are about
    #[arg(required_unless_present_any = ["request", "image", "audio", "video"])]
    state: Option<String>,
    /// A question to answer with yes or no, or with one of several answers: "Who should reply? billing | shipping"
    #[arg(long, value_name = "QUESTION", required_unless_present = "request")]
    ask: Vec<String>,
    /// An image that the questions are about
    #[arg(long, value_name = "FILE")]
    pub image: Vec<PathBuf>,
    /// A sound that they are about, such as something said
    #[arg(long, value_name = "FILE")]
    pub audio: Vec<PathBuf>,
    /// A video that they are about
    #[arg(long, value_name = "FILE")]
    pub video: Vec<PathBuf>,
    /// Instead a JSON file with `state` and `questions`, as /v1/systemone takes them
    #[arg(long, value_name = "FILE", conflicts_with_all = ["state", "ask", "image", "audio", "video"])]
    request: Option<PathBuf>,
}

impl Questions {
    fn request(&self) -> Result<Value> {
        if let Some(path) = &self.request {
            let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            return serde_json::from_slice(&file).with_context(|| format!("{} is not JSON", path.display()));
        }
        let questions = self.ask.iter().map(|q| (q.clone(), question(q))).collect::<Map<_, _>>();
        let urls = |kind: &str, paths: &[PathBuf]| -> Result<Vec<String>> {
            let url = |path: &PathBuf| -> Result<String> {
                let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
                Ok(format!("data:{kind}/*;base64,{}", base64::engine::general_purpose::STANDARD.encode(file)))
            };
            paths.iter().map(url).collect()
        };
        let (images, sounds, videos) =
            (urls("image", &self.image)?, urls("audio", &self.audio)?, urls("video", &self.video)?);
        let state = &self.state;
        Ok(json!({"state": state, "questions": questions, "images": images, "audio": sounds, "videos": videos}))
    }

    /// Whether they are about more than text.
    pub fn has_media(&self) -> bool {
        [&self.image, &self.audio, &self.video].into_iter().any(|files| !files.is_empty())
    }
}

/// A question of the command line as the API writes it.
fn question(text: &str) -> Value {
    let end = text.rfind(['?', ':']).map_or(0, |i| i + 1);
    let options: Vec<&str> = text[end..].split('|').map(str::trim).filter(|s| !s.is_empty()).collect();
    if end == 0 || options.len() < 2 {
        return json!({"type": "noul", "instructions": text});
    }
    let options: Map<String, Value> = options.iter().map(|o| (o.to_string(), Value::Null)).collect();
    json!({"type": "choice", "instructions": text[..end].trim_end_matches(':'), "criteria": options})
}

pub fn decide(engine: &mut dyn Engine, questions: &Questions) -> Result<()> {
    let format = engine.chat()?;
    let decisions = format.decisions().context("this model writes, it does not answer questions by itself")?;
    let asked = decisions.ask(&questions.request()?, engine.context())?;
    let (start, tokens) = (Instant::now(), asked.tokens());
    let scores = engine.decide(&asked.readings)?;
    let time = start.elapsed().as_secs_f64();
    println!("{}", serde_json::to_string_pretty(&(asked.answers)(scores))?);
    eprintln!("read {tokens} tokens in {:.1} ms", time * 1e3);
    Ok(())
}

/// Measure a question about texts of the given lengths, each `runs` times.
pub fn bench(engine: &mut dyn Engine, lengths: &[usize], runs: usize) -> Result<()> {
    let format = engine.chat()?;
    let decisions = format.decisions().context("this model does not answer questions")?;
    println!("{:>8} {:>12} {:>14}", "tokens", "ms", "tok/s");
    for &length in lengths {
        let text = long_text(engine.tokenizer(), length)?;
        let mut best = f64::MAX;
        let mut tokens = 0;
        for run in 0..=runs {
            // not the text of the run before, so that all of it is read
            let request = json!({
                "state": format!("{run}. {text}"),
                "questions": {"q": {"type": "noul", "instructions": "Does a ship arrive?"}},
            });
            let asked = decisions.ask(&request, engine.context())?;
            ensure!(asked.readings.len() == 1, "one question is one prompt");
            tokens = asked.tokens();
            let start = Instant::now();
            engine.decide(&asked.readings)?;
            // the first run allocates the scratch and wakes the GPU up
            if run > 0 {
                best = best.min(start.elapsed().as_secs_f64());
            }
        }
        println!("{tokens:>8} {:>12.2} {:>14.0}", best * 1e3, tokens as f64 / best);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_in_a_line() {
        let plain = |q: &str| json!({"type": "noul", "instructions": q});
        assert_eq!(question("Is it late?"), plain("Is it late?"));
        assert_eq!(question("a | b"), plain("a | b"));
        let choice = json!({"type": "choice", "instructions": "Who? ".trim(), "criteria": {"me": null, "you two": null}});
        assert_eq!(question("Who? me | you two"), choice);
        assert_eq!(question("Pick one: x|y")["instructions"], "Pick one");
    }
}
