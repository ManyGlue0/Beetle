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
    markers.text.as_ref().map_or(markers.ends[0], |text| text.close)
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// Nothing is written, and the model may open its reasoning or leave it out.
    Start,
    /// The reasoning, or between two parts.
    Free,
    Answer,
    /// Nothing may follow.
    Over,
}

enum Answer {
    Json(Box<Matcher>),
    /// How a call can start, right after the reasoning and anywhere, and whether one has.
    Call { ways: Vec<Vec<u32>>, openings: Vec<Vec<u32>>, begun: bool },
}

pub struct Constraint {
    answer: Answer,
    part: Part,
    markers: Markers,
    /// The tokens so far, from where the present part starts.
    written: Vec<u32>,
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

    /// `openings`: how a call can start (`ChatFormat::calls`).
    pub fn call(openings: Vec<Vec<u32>>, thinking: bool, markers: &Markers, n_vocab: usize) -> Self {
        let ways = openings.iter().map(|call| [&markers.close[1..], call].concat()).collect();
        Self::new(Answer::Call { ways, openings, begun: false }, thinking, markers, n_vocab)
    }

    fn new(answer: Answer, thinking: bool, markers: &Markers, n_vocab: usize) -> Self {
        let part = match thinking || markers.text.is_some() {
            true if markers.may_think => Part::Start,
            true => Part::Free,
            false => Part::Answer,
        };
        Self { answer, part, markers: markers.clone(), written: Vec::new(), words: n_vocab.div_ceil(32) }
    }

    /// The tokens allowed next, a bit each, or nothing if they all are.
    pub fn mask(&mut self) -> Result<Option<Vec<u32>>> {
        let mut mask = self.allowed()?;
        if let (Part::Start, Some(mask), Some(think)) = (self.part, &mut mask, self.markers.think) {
            mask[think as usize / 32] |= 1 << (think % 32);
        }
        Ok(mask)
    }

    /// The same without the token that opens the reasoning where the model may leave it out.
    fn allowed(&mut self) -> Result<Option<Vec<u32>>> {
        let bit = |t: u32| (t as usize / 32, 1 << (t % 32));
        let only = |tokens: &[u32]| {
            let mut mask = vec![0; self.words];
            tokens.iter().for_each(|&t| mask[bit(t).0] |= bit(t).1);
            mask
        };
        Ok(match (&mut self.answer, self.part) {
            (Answer::Call { begun: true, .. }, _) => None,
            (answer, Part::Free) => {
                // the other kind of answer
                let other = match answer {
                    Answer::Json(_) => self.markers.call,
                    Answer::Call { .. } => {
                        let text = self.markers.text.as_ref();
                        let next = text.filter(|text| self.written.ends_with(&text.open[..text.tells]));
                        next.map(|text| text.open[text.tells])
                    }
                };
                let mut mask = vec![u32::MAX; self.words];
                self.markers.ends.iter().chain(&other).for_each(|&t| mask[bit(t).0] &= !bit(t).1);
                Some(mask)
            }
            (Answer::Call { ways, .. }, _) => {
                let next = |way: &Vec<u32>| way.strip_prefix(&self.written[..]).and_then(|rest| rest.first().copied());
                Some(only(&ways.iter().filter_map(next).collect::<Vec<_>>()))
            }
            (Answer::Json(_), Part::Over) => Some(only(&self.markers.ends[..1])),
            (Answer::Json(matcher), _) if matcher.is_stopped() => Some(only(&[text_end(&self.markers)])),
            (Answer::Json(matcher), _) => {
                let mask = matcher.compute_mask_or_eos().map_err(|e| anyhow!("structured output: {e}"))?;
                let mut mask = mask.as_slice().to_vec();
                mask.resize(self.words, 0);
                Some(mask)
            }
        })
    }

    pub fn push(&mut self, token: u32) -> Result<()> {
        if self.part == Part::Start {
            self.part = if Some(token) == self.markers.think { Part::Free } else { Part::Answer };
        }
        self.written.push(token);
        let opens = match (&mut self.answer, &self.markers.text) {
            (Answer::Json(_), Some(text)) => self.written.ends_with(&text.open),
            _ => token == self.markers.think_end,
        };
        if let Answer::Call { ways, openings, begun } = &mut self.answer {
            // a call can also start on its own, before or after the reasoning
            let own = openings.iter().any(|call| self.written.ends_with(call));
            *begun |= own || Some(token) == self.markers.call || self.part == Part::Answer && ways.contains(&self.written);
        }
        match (self.part, &mut self.answer) {
            (Part::Free, _) if opens => {
                self.part = Part::Answer;
                self.written.clear();
            }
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
        let (think, call) = (Some(THINK), Some(CALL));
        let mut markers = Markers {
            think,
            may_think: false,
            think_end: CLOSE,
            close,
            text: None,
            call,
            before_call,
            ends,
        };
        let mut c = Constraint::call(vec![vec![CALL]], true, &markers, 32);
        assert_eq!(allowed(&mut c), [THINK, CLOSE, TEXT, CALL, OPEN]);
        c.push(CLOSE).unwrap();
        assert_eq!(allowed(&mut c), [CALL]);
        c.push(CALL).unwrap();
        assert_eq!(allowed(&mut c).len(), 6);

        // where the model may leave out the reasoning
        markers.may_think = true;
        let mut c = Constraint::call(vec![vec![CALL]], true, &markers, 32);
        assert_eq!(allowed(&mut c), [THINK, CALL]);
        c.push(THINK).unwrap();
        assert_eq!(allowed(&mut c), [THINK, CLOSE, TEXT, CALL, OPEN]);
        c.push(CLOSE).unwrap();
        assert_eq!(allowed(&mut c), [CALL]);
        let mut c = Constraint::call(vec![vec![TEXT, CALL]], true, &markers, 32);
        assert_eq!(allowed(&mut c), [THINK, TEXT]);
        c.push(TEXT).unwrap();
        assert_eq!(allowed(&mut c), [CALL]);
        markers.may_think = false;

        // where the call's token does not come first
        let mut c = Constraint::call(vec![vec![TEXT, OPEN, CALL]], false, &markers, 32);
        for token in [TEXT, OPEN, CALL] {
            assert_eq!(allowed(&mut c), [token]);
            c.push(token).unwrap();
        }
        assert_eq!(allowed(&mut c).len(), 6);

        // where the model opens each part itself
        markers.text = Some(Block { open: vec![TEXT], tells: 0, close: CLOSE });
        markers.close.push(OPEN);
        let mut c = Constraint::call(vec![vec![CALL]], false, &markers, 32);
        for token in [OPEN, THINK, CLOSE] {
            assert_eq!(allowed(&mut c), [THINK, CLOSE, CALL, OPEN]);
            c.push(token).unwrap();
        }
        for token in [OPEN, CALL] {
            assert_eq!(allowed(&mut c), [token]);
            c.push(token).unwrap();
        }
        assert_eq!(allowed(&mut c).len(), 6);

        // where every part starts the same, and a call by its tool: OPEN CALL or OPEN CLOSE, but text is OPEN TEXT
        markers.text = Some(Block { open: vec![OPEN, TEXT, THINK], tells: 1, close: END });
        markers.call = None;
        markers.close.truncate(1);
        let ways = || vec![vec![OPEN, CALL], vec![OPEN, CLOSE]];
        let mut c = Constraint::call(ways(), true, &markers, 32);
        assert_eq!(allowed(&mut c), [THINK, CLOSE, TEXT, CALL, OPEN]);
        c.push(OPEN).unwrap();
        assert_eq!(allowed(&mut c), [THINK, CLOSE, CALL, OPEN]);
        c.push(CALL).unwrap();
        assert_eq!(allowed(&mut c).len(), 6);
        let mut c = Constraint::call(ways(), true, &markers, 32);
        [OPEN, THINK, CLOSE].into_iter().for_each(|token| c.push(token).unwrap());
        assert_eq!(allowed(&mut c), [OPEN]);
        c.push(OPEN).unwrap();
        assert_eq!(allowed(&mut c), [CLOSE, CALL]);
        c.push(CLOSE).unwrap();
        assert_eq!(allowed(&mut c).len(), 6);
    }
}
