//! What an answer must be: JSON of a schema, or a tool call. The reasoning before it stays free.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use monopoly_core::Tokenizer;
use monopoly_runtime::Markers;
use serde_json::Value;

/// The vocabulary as llguidance needs it.
pub struct Grammars(ParserFactory);

impl Grammars {
    pub fn new(tokenizer: &Tokenizer, markers: &Markers) -> Result<Self> {
        let word = |t: u32| {
            let marker = if tokenizer.is_special(t) { &[TokTrie::SPECIAL_TOKEN_MARKER][..] } else { &[] };
            [marker, &tokenizer.token_bytes(t)].concat()
        };
        let n = tokenizer.n_vocab() as u32;
        let words: Vec<Vec<u8>> = (0..n).map(word).collect();
        let trie = TokTrie::from(&TokRxInfo::new(n, text_end(markers)), &words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        Ok(Self(factory))
    }

    fn matcher(&self, schema: &Value) -> Result<Matcher> {
        let grammar = TopLevelGrammar::from_json_schema(schema.clone());
        let matcher = Matcher::new(Ok(self.0.create_parser(grammar).context("the JSON schema cannot be used")?));
        let error = matcher.get_error();
        ensure!(error.is_none(), "the JSON schema cannot be used: {}", error.unwrap_or_default());
        Ok(matcher)
    }
}

/// The token after the text of an answer.
fn text_end(markers: &Markers) -> u32 {
    markers.text.map_or(markers.ends[0], |text| text.close)
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// The reasoning, or between two parts.
    Free,
    Answer,
    /// Nothing may follow.
    Over,
}

enum Answer {
    Json(Box<Matcher>),
    /// The tokens that open a call after the reasoning, and how many of them are there.
    Call { opening: Vec<u32>, done: usize },
}

pub struct Constraint {
    answer: Answer,
    part: Part,
    markers: Markers,
    /// Words of a mask, 32 tokens each.
    words: usize,
}

impl Constraint {
    /// `thinking`: reasoning comes first.
    pub fn json(
        grammars: &Grammars,
        schema: &Value,
        thinking: bool,
        markers: &Markers,
        n_vocab: usize,
    ) -> Result<Self> {
        Ok(Self::new(Answer::Json(Box::new(grammars.matcher(schema)?)), thinking, markers, n_vocab))
    }

    pub fn call(thinking: bool, markers: &Markers, n_vocab: usize) -> Self {
        let opening = [&markers.close[1..], &markers.before_call, &[markers.call]].concat();
        Self::new(Answer::Call { opening, done: 0 }, thinking, markers, n_vocab)
    }

    fn new(answer: Answer, thinking: bool, markers: &Markers, n_vocab: usize) -> Self {
        let part = if thinking || markers.text.is_some() { Part::Free } else { Part::Answer };
        Self { answer, part, markers: markers.clone(), words: n_vocab.div_ceil(32) }
    }

    /// The tokens allowed next, a bit each, or nothing if they all are.
    pub fn mask(&mut self) -> Result<Option<Vec<u32>>> {
        let bit = |t: u32| (t as usize / 32, 1 << (t % 32));
        let only = |t: u32| {
            let mut mask = vec![0; self.words];
            mask[bit(t).0] = bit(t).1;
            mask
        };
        Ok(match (&mut self.answer, self.part) {
            (Answer::Call { opening, done }, _) if *done == opening.len() => None,
            (answer, Part::Free) => {
                // the other kind of answer
                let other = match answer {
                    Answer::Json(_) => Some(self.markers.call),
                    Answer::Call { .. } => self.markers.text.map(|text| text.open),
                };
                let mut mask = vec![u32::MAX; self.words];
                self.markers.ends.iter().chain(&other).for_each(|&t| mask[bit(t).0] &= !bit(t).1);
                Some(mask)
            }
            (Answer::Call { opening, done }, _) => Some(only(opening[*done])),
            (Answer::Json(_), Part::Over) => Some(only(self.markers.ends[0])),
            (Answer::Json(matcher), _) if matcher.is_stopped() => Some(only(text_end(&self.markers))),
            (Answer::Json(matcher), _) => {
                let mask = matcher.compute_mask_or_eos().map_err(|e| anyhow!("structured output: {e}"))?;
                let mut mask = mask.as_slice().to_vec();
                mask.resize(self.words, 0);
                Some(mask)
            }
        })
    }

    pub fn push(&mut self, token: u32) -> Result<()> {
        let opens = match (&mut self.answer, self.markers.text) {
            (Answer::Json(_), Some(text)) => text.open,
            _ => self.markers.think_end,
        };
        if let Answer::Call { opening, done } = &mut self.answer {
            if token == self.markers.call {
                *done = opening.len();
            } else if self.part == Part::Answer && opening.get(*done) == Some(&token) {
                *done += 1;
            }
        }
        match (self.part, &mut self.answer) {
            (Part::Free, _) if token == opens => self.part = Part::Answer,
            (Part::Answer, Answer::Json(_)) if token == text_end(&self.markers) => self.part = Part::Over,
            (Part::Answer, Answer::Json(matcher)) if !self.markers.ends.contains(&token) => {
                matcher.consume_token(token).map_err(|e| anyhow!("structured output: {e}"))?;
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use monopoly_runtime::Block;

    use super::*;

    const THINK: u32 = 1;
    const CLOSE: u32 = 2;
    const TEXT: u32 = 3;
    const CALL: u32 = 4;
    const END: u32 = 5;
    const OPEN: u32 = 6;

    fn allowed(c: &mut Constraint) -> Vec<u32> {
        let mask = c.mask().unwrap().unwrap_or(vec![u32::MAX]);
        (THINK..=OPEN).filter(|t| mask[0] >> t & 1 == 1).collect()
    }

    #[test]
    fn a_call_must_come() {
        let ends = vec![END];
        let (close, before_call) = (vec![CLOSE], Vec::new());
        let mut markers = Markers { think: THINK, think_end: CLOSE, close, text: None, call: CALL, before_call, ends };
        let mut c = Constraint::call(true, &markers, 32);
        assert_eq!(allowed(&mut c), [THINK, CLOSE, TEXT, CALL, OPEN]);
        c.push(CLOSE).unwrap();
        assert_eq!(allowed(&mut c), [CALL]);
        c.push(CALL).unwrap();
        assert_eq!(allowed(&mut c).len(), 6);

        // where the call's token does not come first
        markers.before_call = vec![TEXT, OPEN];
        let mut c = Constraint::call(false, &markers, 32);
        for token in [TEXT, OPEN, CALL] {
            assert_eq!(allowed(&mut c), [token]);
            c.push(token).unwrap();
        }
        assert_eq!(allowed(&mut c).len(), 6);
        markers.before_call.clear();

        // where the model opens each part itself
        markers.text = Some(Block { open: TEXT, close: CLOSE });
        markers.close.push(OPEN);
        let mut c = Constraint::call(false, &markers, 32);
        for token in [OPEN, THINK, CLOSE] {
            assert_eq!(allowed(&mut c), [THINK, CLOSE, CALL, OPEN]);
            c.push(token).unwrap();
        }
        for token in [OPEN, CALL] {
            assert_eq!(allowed(&mut c), [token]);
            c.push(token).unwrap();
        }
        assert_eq!(allowed(&mut c).len(), 6);
    }
}
