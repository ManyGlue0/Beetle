//! Makes tokens of conversations and texts, and marks which of them are learned.

use std::ops::Range;

use anyhow::Result;
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Effort, Prompt};
use monopoly_runtime::ChatFormat;

use crate::convert::{Item, Skip};

/// The last piece of a long text is left out if it has fewer tokens.
const SHORT: usize = 64;
const THREADS: usize = 16;

#[derive(Clone, Debug)]
pub struct Example {
    /// Where it is in the dataset.
    pub row: usize,
    pub tokens: Vec<u32>,
    /// The tokens the model learns to write.
    pub learned: Vec<Range<usize>>,
    /// It is only a part of its row.
    pub part: bool,
    pub prompt: Prompt,
}

impl Example {
    /// How many tokens have a loss: the first of a sequence follows nothing.
    pub fn targets(&self) -> usize {
        self.learned.iter().map(|learned| learned.end - learned.start.max(1).min(learned.end)).sum()
    }
}

/// How examples are made.
pub struct Examples<'a> {
    pub tokenizer: &'a Tokenizer,
    pub chat: &'a dyn ChatFormat,
    pub effort: Effort,
    /// How many tokens one has at most.
    pub longest: usize,
}

impl Examples<'_> {
    pub fn of(&self, row: usize, item: &Item) -> Result<Vec<Example>, Skip> {
        match item {
            Item::Chat { messages, tools } => {
                let written = self.chat.prompt(messages, tools, self.effort);
                let found = |mut prompt| self.conversation(&mut prompt).map(|found| (prompt, found));
                let written = written.and_then(found);
                let (prompt, (tokens, learned, part)) = written.map_err(|e| format!("it cannot be written: {e:#}"))?;
                if learned.is_empty() {
                    return Err(format!("its first answer ends after {} tokens", self.longest));
                }
                Ok(vec![Example { row, tokens, learned, part, prompt }])
            }
            Item::Text(text) => {
                let mut tokens = self.tokenizer.encode_text(text).map_err(|e| e.to_string())?;
                tokens.extend(self.tokenizer.eos);
                let part = tokens.len() > self.longest;
                let pieces = tokens.chunks(self.longest).enumerate();
                let pieces = pieces.filter(|(i, piece)| *i == 0 || piece.len() >= SHORT).map(|(_, piece)| {
                    let mut prompt = Prompt::default();
                    prompt.words(&self.tokenizer.decode(piece));
                    prompt.answers = prompt.literal.clone();
                    let learned = std::iter::once(0..piece.len()).collect();
                    Example { row, tokens: piece.into(), learned, part, prompt }
                });
                Ok(pieces.collect())
            }
        }
    }

    /// The tokens of a conversation, which of them are answers, and whether it was too long. `prompt` is cut like the
    /// tokens: after the last answer that fits.
    fn conversation(&self, prompt: &mut Prompt) -> Result<(Vec<u32>, Vec<Range<usize>>, bool)> {
        let (mut tokens, mut learned) = (Vec::new(), Vec::new());
        // answers begin and end with control tokens, so the pieces have the tokens the whole text would have
        let mut done = 0;
        for answer in prompt.answers.clone() {
            let before = self.piece(prompt, done..answer.start)?;
            let written = self.piece(prompt, answer.clone())?;
            if tokens.len() + before.len() + written.len() > self.longest {
                break;
            }
            tokens.extend(before);
            learned.push(tokens.len()..tokens.len() + written.len());
            tokens.extend(written);
            done = answer.end;
        }
        let cut = learned.len() < prompt.answers.len();
        prompt.answers.truncate(learned.len());
        prompt.literal.retain(|words| words.end <= done);
        prompt.text.truncate(done);
        Ok((tokens, learned, cut))
    }

    fn piece(&self, prompt: &Prompt, piece: Range<usize>) -> Result<Vec<u32>> {
        let words = prompt.literal.iter().filter(|words| piece.start <= words.start && words.end <= piece.end);
        let words: Vec<_> = words.map(|words| words.start - piece.start..words.end - piece.start).collect();
        self.tokenizer.encode_prompt(&prompt.text[piece], &words)
    }

    /// The examples of all items, on several threads, and the rows that give none.
    pub fn all(&self, items: &[(usize, Item)]) -> (Vec<Example>, Vec<(usize, Skip)>) {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(THREADS));
        let made: Vec<_> = std::thread::scope(|scope| {
            let parts = items.chunks(items.len().div_ceil(threads).max(1));
            let parts = parts.map(|part| {
                scope.spawn(move || part.iter().map(|(row, item)| (*row, self.of(*row, item))).collect::<Vec<_>>())
            });
            let parts: Vec<_> = parts.collect();
            parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
        });
        let (mut examples, mut skipped) = (Vec::new(), Vec::new());
        for (row, made) in made {
            match made {
                Ok(made) => examples.extend(made),
                Err(why) => skipped.push((row, why)),
            }
        }
        (examples, skipped)
    }
}
