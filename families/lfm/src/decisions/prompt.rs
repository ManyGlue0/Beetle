//! How a question is put to a model, and which tokens stand for its answers. The texts are those of the `systemone`
//! template in the models' files and, for the kinds of questions that has not, of the code that comes with d1-2B.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::Tokenizer;
use monopoly_core::chat::{MediaFile, Prompt};
use monopoly_core::python::{python_json, python_json_lines, python_str};
use serde_json::Value;

use super::question::{Answer, INSTANCES, Kind, LEVELS, Question, Scale, with_texts};

const HEADER: &str = "QUESTION:\n";
const TURN: &str = "<|im_end|>\n<|im_start|>assistant\n";
const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];

/// The tokens that stand for each answer.
pub type Labels = Arc<[Vec<u32>]>;

pub struct Writer {
    tokenizer: Arc<Tokenizer>,
    /// Whether it is d1-2B or d1-Omni-2B.
    typed: bool,
    /// What stands for an image and for a sound.
    marks: [&'static str; 2],
    /// What the answer starts with.
    lead: String,
    /// The strings of control tokens, longest first.
    controls: Vec<String>,
    /// How the edges of a box are read, if the model can.
    pub edges: Option<Edges>,
}

/// The places an edge can have, as shares of the image's side.
pub struct Edges {
    pub scale: Scale,
    pub labels: Labels,
    /// The first and the last code, if the places are not numbers.
    codes: Option<[String; 2]>,
}

/// The tokens of a question, and where in them its answers are.
pub struct Put {
    pub tokens: Vec<u32>,
    /// The question itself if it is spoken: its placeholder is among the tokens.
    pub spoken: Option<MediaFile>,
    pub slots: Vec<(usize, Labels)>,
}

impl Writer {
    /// `template`: the model's for questions; `marks`: what stands for an image and for a sound.
    pub fn new(tokenizer: Arc<Tokenizer>, template: &str, typed: bool, marks: [&'static str; 2]) -> Result<Self> {
        // the models have the same template, but for this
        let end = r"{{ '<|im_end|>\n<|im_start|>assistant\n' }}";
        let lead = template.rsplit_once(end).context("a template for questions that Monopoly does not know")?.1;
        let mut controls: Vec<String> = tokenizer.controls().filter(|s| s.len() > 1).map(str::to_owned).collect();
        controls.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let mut writer = Self { typed, marks, lead: lead.to_owned(), controls, edges: None, tokenizer };
        if typed {
            let thousandths = Scale { low: 0.0, high: 0.999, values: 1000 };
            let codes = Scale { high: 1.0, values: 128, ..thousandths };
            writer.edges = match writer.numbers(thousandths, 1000.0) {
                Some(labels) => Some(Edges { scale: thousandths, labels, codes: None }),
                None => writer.codes(codes).ok().map(|(texts, labels)| {
                    let ends = [&texts[0], &texts[texts.len() - 1]].map(String::clone);
                    Edges { scale: codes, labels, codes: Some(ends) }
                }),
            };
        }
        Ok(writer)
    }

    /// Text of a client, in which the strings of control tokens are broken up, as the model's own code does it.
    fn plain(&self, text: &str) -> String {
        let mut text = text.to_owned();
        while self.typed {
            let (mut out, mut at) = (String::with_capacity(text.len()), 0);
            while let Some(c) = text[at..].chars().next() {
                let found = self.controls.iter().find(|s| s.starts_with(c) && text[at..].starts_with(s.as_str()));
                let end = at + found.map_or(c.len_utf8(), |s| s.len());
                out.push(c);
                if found.is_some() {
                    out.push('\u{200b}');
                    out.push_str(&text[at + c.len_utf8()..end]);
                }
                at = end;
            }
            if out.len() == text.len() {
                break;
            }
            // again for one that overlapped another
            text = out;
        }
        text
    }

    /// Something a client says about a question.
    fn said(&self, v: &Value) -> String {
        match v {
            Value::String(s) => self.plain(s),
            _ if self.typed => self.plain(&python_str(v)),
            _ => python_json(v),
        }
    }

    /// What all questions are about, up to the first of them.
    pub fn about(&self, state: &Value, media: Vec<MediaFile>) -> Prompt {
        let mut p = Prompt::default();
        p.format("<|startoftext|><|im_start|>user\n");
        for file in &media {
            p.format(self.marks[usize::from(file.sound)]);
        }
        p.media = media;
        match state {
            Value::Null => return p,
            Value::String(s) => p.words(&self.plain(s)),
            _ => p.words(&python_json_lines(&with_texts(state, &|s| self.plain(s)), 2)),
        }
        p.format("\n\n\n");
        p.format(HEADER);
        p
    }

    /// A question. `next`: another one is right before it, so that it needs the header itself.
    pub fn put(&self, q: &Question, next: bool) -> Result<Put> {
        let mut p = Prompt::default();
        if next {
            p.format(HEADER);
        }
        match q.spoken {
            Some(_) => p.format(self.marks[1]),
            None => p.words(&self.said(&q.instructions)),
        }
        let spoken = q.spoken.clone();
        let labels = match &q.kind {
            Kind::Choice { options, multiple: true } => return Ok(Put { spoken, ..self.each_of(p, options)? }),
            Kind::Choice { options, .. } => {
                p.format("\n\nOptions:\n");
                let keys: Vec<&str> = options.iter().map(|o| o.key.as_str()).collect();
                let (texts, labels) = self.options(&keys)?;
                for (i, (option, label)) in options.iter().zip(&texts).enumerate() {
                    p.format(if i > 0 { "\n" } else { "" });
                    p.format(&format!("{label} "));
                    p.words(&match is_empty(&option.description) {
                        true => self.plain(&option.key).replace('_', " "),
                        false => self.said(&option.description),
                    });
                }
                p.format("\n\nReply with the option code only.");
                labels
            }
            Kind::Truth(means) => {
                if means.iter().any(|v| !v.is_null()) {
                    for (v, word) in means.iter().zip(["\nYes: ", "\nNo: "]) {
                        p.format(word);
                        p.words(&if v.is_null() { "None".to_owned() } else { self.said(v) });
                    }
                }
                p.format("\n\nReply with yes or no only.");
                self.yes_or_no()?
            }
            Kind::Score(levels) => {
                p.format("\n\n");
                for Answer { key, description } in levels {
                    p.format(&format!("{key} "));
                    p.words(&if description.is_null() { "null".to_owned() } else { self.said(description) });
                    p.format("\n");
                }
                p.format(&format!("\nReply with a single digit 0-{} only.", levels.len() - 1));
                self.digits(levels.len())?
            }
            Kind::Number { scale, unit } => {
                let [low, high, step] = [scale.low, scale.high, scale.step()].map(general);
                p.format(&format!("\n\nEstimate from {low} to {high}"));
                if let Some(unit) = unit {
                    p.format(" ");
                    p.words(&self.plain(unit));
                }
                if let Some(labels) = self.numbers(*scale, 1.0) {
                    p.format(&format!(", in steps of {step}. Reply with the number only."));
                    labels
                } else {
                    let (texts, labels) = self.codes(*scale)?;
                    let (n, first, last) = (texts.len(), &texts[0], &texts[texts.len() - 1]);
                    p.format(&format!(
                        " on {n} equally spaced values, step {step}: {first} is {low}, {last} is {high}. Reply with the \
                         code only."
                    ));
                    labels
                }
            }
            Kind::Box | Kind::Boxes(_) => return Ok(Put { spoken, ..self.boxes(p, &q.kind)? }),
        };
        p.format(TURN);
        p.format(&self.lead);
        let tokens = p.tokens(&self.tokenizer)?;
        Ok(Put { slots: vec![(tokens.len() - 1, labels)], tokens, spoken })
    }

    fn each_of(&self, mut p: Prompt, options: &[Answer]) -> Result<Put> {
        p.format("\n\nOptions:\n");
        let mut names = Vec::new();
        for (i, Answer { key, description }) in options.iter().enumerate() {
            let name = self.plain(&Value::from(key.as_str()).to_string());
            p.format(if i > 0 { "\n" } else { "" });
            p.words(&name);
            p.format(": ");
            p.words(&if is_empty(description) { self.plain(key) } else { self.said(description) });
            names.push(name);
        }
        p.format("\n\nReply with yes or no for each option.");
        let labels = self.yes_or_no()?;
        self.with_slots(p, &names, false, &|_| labels.clone())
    }

    fn boxes(&self, mut p: Prompt, kind: &Kind) -> Result<Put> {
        let edges = self.edges.as_ref().context("this model does not know where things are in an image")?;
        let (legend, answer) = match &edges.codes {
            None => (
                "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, \
                 left and right from its left edge."
                    .to_owned(),
                "number",
            ),
            Some([first, last]) => (
                format!(
                    "Each edge is a code on a {}-value scale: {first} is 0 (top or left), {last} is 1 (bottom or right). \
                     Values are equally spaced.",
                    edges.labels.len()
                ),
                "code",
            ),
        };
        let presence = self.yes_or_no()?;
        let labels = |i: usize| if i % 5 == 0 { presence.clone() } else { edges.labels.clone() };
        let Kind::Boxes(most) = *kind else {
            p.format(&format!(
                "\n\nPresence is yes or no. {legend} Reply with yes or no at present, then one {answer} at top, bottom, \
                 left and right."
            ));
            let names = ["present"].into_iter().chain(EDGES).map(str::to_owned).collect::<Vec<_>>();
            return self.with_slots(p, &names, false, &labels);
        };
        p.format(&format!(
            "\n\nEvery one of them, {INSTANCES} at most, in reading order (left edge, then top). Present k is yes when there \
             are at least k. {legend} Reply with yes or no at each present, then its top, bottom, left and right."
        ));
        let of = |k: usize| ["present"].into_iter().chain(EDGES).map(move |name| format!("{name} {k}"));
        self.with_slots(p, &(1..=most).flat_map(of).collect::<Vec<_>>(), most < INSTANCES, &labels)
    }

    /// Let the answer have a line for each of `names`, which the model fills in after the colon. `cut`: it has learned
    /// to see more lines after these.
    fn with_slots(&self, p: Prompt, names: &[String], cut: bool, labels: &dyn Fn(usize) -> Labels) -> Result<Put> {
        let mut tokens = p.tokens(&self.tokenizer)?;
        let mut answer = Prompt::default();
        answer.format(TURN);
        answer.format(&self.lead);
        let mut colons = Vec::new();
        for (i, name) in names.iter().enumerate() {
            answer.format(if i > 0 { "\n" } else { "" });
            answer.words(name);
            colons.push(answer.text.len());
            answer.format(":");
        }
        let colon_first = |token: u32| {
            let text = self.tokenizer.token_bytes(token);
            let colon = text.iter().rposition(|&b| b == b':');
            colon.is_some_and(|i| text[i + 1..].iter().all(u8::is_ascii_whitespace))
        };
        if cut {
            // the colon can be one token with the end of its line
            let mut longer = answer.clone();
            longer.format("\n");
            let last = longer.tokens(&self.tokenizer)?.last().copied();
            if last.is_some_and(colon_first) {
                answer = longer;
            }
        }
        let first = tokens.len();
        tokens.extend(answer.tokens(&self.tokenizer)?);
        let (mut slots, mut end) = (Vec::with_capacity(names.len()), 0);
        for (i, &token) in tokens.iter().enumerate().skip(first) {
            end += self.tokenizer.token_bytes(token).len();
            if colons.get(slots.len()).is_some_and(|&colon| colon < end) {
                ensure!(colon_first(token), "a name of an option that the model cannot answer");
                slots.push((i, labels(slots.len())));
            }
        }
        ensure!(end == answer.text.len() && slots.len() == names.len(), "names of options that cannot be answered");
        Ok(Put { tokens, slots, spoken: None })
    }

    /// The tokens among `forms` that are one.
    fn singles(&self, forms: &[&str]) -> Result<Vec<u32>> {
        let mut tokens: Vec<u32> = forms.iter().filter_map(|form| self.tokenizer.single(form)).collect();
        tokens.dedup();
        ensure!(!tokens.is_empty(), "the model has no token for {}", forms[0]);
        Ok(tokens)
    }

    fn yes_or_no(&self) -> Result<Labels> {
        Ok([self.singles(&["yes", "Yes", "YES"])?, self.singles(&["no", "No", "NO"])?].into())
    }

    fn digits(&self, n: usize) -> Result<Labels> {
        (0..n).map(|i| self.singles(&[&i.to_string()])).collect()
    }

    /// The tokens of the numbers on a scale times `factor`, if they are whole ones that have some.
    fn numbers(&self, scale: Scale, factor: f64) -> Option<Labels> {
        let token = |v: f64| {
            let (v, n) = (v * factor, (v * factor).round_ties_even());
            if (v - n).abs() > (1e-9 * v.abs().max(n.abs())).max(1e-6) || n.abs() > 1e15 {
                return None;
            }
            let text = (n as i64).to_string();
            let alone = self.tokenizer.single(&text)?;
            let after = self.tokenizer.single(&format!(" {text}")).filter(|&t| t != alone);
            Some([alone].into_iter().chain(after).collect())
        };
        scale.all().into_iter().map(token).collect()
    }

    /// Texts and tokens for the values of a scale that are no such numbers.
    fn codes(&self, scale: Scale) -> Result<(Vec<String>, Labels)> {
        let keys: Vec<String> = (0..scale.values).map(|i| i.to_string()).collect();
        if keys.len() <= LEVELS {
            return Ok((keys, self.digits(scale.values)?));
        }
        self.options(&keys.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// A text of one token for each option, and the tokens it can be: letters if there are enough of them, or the names
    /// of the options if those are letters.
    fn options(&self, keys: &[&str]) -> Result<(Vec<String>, Labels)> {
        let letter = |i: usize| char::from(b'A' + i as u8);
        let pairs = || (0..26 * 26).map(|i| format!("{}{}", letter(i / 26), letter(i % 26)));
        let single = |k: &&str| k.len() == 1 && k.as_bytes()[0].is_ascii_alphabetic();
        let wanted: Vec<String> = match keys.len() {
            _ if keys.iter().all(single) => keys.iter().map(|k| k.to_string()).collect(),
            n if self.typed || n <= 26 => (0..26).map(|i| letter(i).to_string()).chain(pairs()).take(n).collect(),
            n => (0..n).map(|i| format!("{i:02}")).collect(),
        };
        // what takes the place of a text that is not one token
        let spare: Vec<String> = (0..26)
            .map(|i| letter(i).to_string())
            .chain((0..100).map(|i| format!("{i:02}")))
            .chain(('a'..='z').map(String::from))
            .chain((0..200).map(|i| format!("#{i}")))
            .chain(pairs())
            .collect();
        let mut used = HashSet::new();
        let (mut texts, mut labels) = (Vec::new(), Vec::new());
        for code in wanted {
            let mut free = |text: &String| self.tokenizer.single(text).filter(|&token| used.insert(token));
            let found = [&code].into_iter().chain(&spare).find_map(|text| free(text).map(|token| (text.clone(), token)));
            let (text, token) = found.with_context(|| format!("{} options are too many for the model", keys.len()))?;
            let after = self.tokenizer.single(&format!(" {text}")).filter(|&t| t != token);
            labels.push([token].into_iter().chain(after).collect());
            texts.push(text);
        }
        Ok((texts, labels.into()))
    }
}

/// What Python takes for false.
pub fn is_empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
    }
}

/// A number as C's `%g` writes it: with six digits at most.
fn general(v: f64) -> String {
    let short = format!("{v:.5e}");
    let (digits, exponent) = short.split_once('e').expect("an exponent was asked for");
    let exponent: i32 = exponent.parse().expect("it is a number");
    let trimmed = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s.to_owned() };
    if (-4..6).contains(&exponent) {
        return trimmed(&format!("{v:.*}", (5 - exponent) as usize));
    }
    format!("{}e{}{:02}", trimmed(digits), if exponent < 0 { '-' } else { '+' }, exponent.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_c() {
        for (v, want) in [
            (0.0, "0"),
            (100.0, "100"),
            (0.7874015748031497, "0.787402"),
            (-2.5, "-2.5"),
            (1e6, "1e+06"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.00001, "1e-05"),
            (0.00012, "0.00012"),
        ] {
            assert_eq!(general(v), want);
        }
    }
}
