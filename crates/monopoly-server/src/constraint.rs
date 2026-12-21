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
        let trie = TokTrie::from(&TokRxInfo::new(n, markers.ends[0]), &words);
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

enum Answer {
    Json(Box<Matcher>),
    Call { called: bool },
}

pub struct Constraint {
    answer: Answer,
    thinking: bool,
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
        let answer = Answer::Json(Box::new(grammars.matcher(schema)?));
        Ok(Self { answer, thinking, markers: markers.clone(), words: n_vocab.div_ceil(32) })
    }

    pub fn call(thinking: bool, markers: &Markers, n_vocab: usize) -> Self {
        let answer = Answer::Call { called: false };
        Self { answer, thinking, markers: markers.clone(), words: n_vocab.div_ceil(32) }
    }

    /// The tokens allowed next, a bit each, or nothing if they all are.
    pub fn mask(&mut self) -> Result<Option<Vec<u32>>> {
        let bit = |t: u32| (t as usize / 32, 1 << (t % 32));
        let only = |t: u32| {
            let mut mask = vec![0; self.words];
            mask[bit(t).0] = bit(t).1;
            mask
        };
        Ok(match &mut self.answer {
            Answer::Call { called: true } => None,
            _ if self.thinking => {
                let mut mask = vec![u32::MAX; self.words];
                let call = matches!(self.answer, Answer::Json(_)).then_some(&self.markers.call);
                self.markers.ends.iter().chain(call).for_each(|&t| mask[bit(t).0] &= !bit(t).1);
                Some(mask)
            }
            Answer::Call { .. } => Some(only(self.markers.call)),
            Answer::Json(matcher) if matcher.is_stopped() => Some(only(self.markers.ends[0])),
            Answer::Json(matcher) => {
                let mask = matcher.compute_mask_or_eos().map_err(|e| anyhow!("structured output: {e}"))?;
                let mut mask = mask.as_slice().to_vec();
                mask.resize(self.words, 0);
                Some(mask)
            }
        })
    }

    pub fn push(&mut self, token: u32) -> Result<()> {
        if let Answer::Call { called } = &mut self.answer {
            *called |= token == self.markers.call;
        }
        if self.thinking {
            self.thinking = token != self.markers.think_end;
        } else if let Answer::Json(matcher) = &mut self.answer
            && !self.markers.ends.contains(&token)
        {
            matcher.consume_token(token).map_err(|e| anyhow!("structured output: {e}"))?;
        }
        Ok(())
    }
}
