//! Which tokens a drafting head chooses among. It uses the output matrix of the model, and with every row of it that
//! takes a good part of the time of a pass.

/// The first tokens of a vocabulary are the common ones in English and in code, as merges are numbered in the order
/// they were found.
const COMMON: usize = 100_000;
/// Drafts are chosen among those, but not in a text where more than this share of the last tokens are others: each of
/// them is a draft lost.
const RARE: f32 = 0.03;
/// Tokens that share looks back at, roughly.
const MEMORY: f32 = 64.0;

/// How common the tokens of a text are.
#[derive(Clone, Copy)]
pub struct Rarity(f32);

impl Rarity {
    /// Of the end of a prompt. Special tokens say nothing about its text.
    pub fn of(tokens: &[u32], n_vocab: usize) -> Self {
        let mut rarity = Self(RARE);
        let text = |t: &&u32| (**t as usize) < n_vocab.saturating_sub(1024);
        tokens[tokens.len().saturating_sub(256)..].iter().filter(text).for_each(|&t| rarity.add(t));
        rarity
    }

    pub fn add(&mut self, token: u32) {
        let rare = if token as usize >= COMMON { 1.0 } else { 0.0 };
        self.0 += (rare - self.0) / MEMORY;
    }

    /// How many of the first tokens of a vocabulary of `n_vocab` to choose drafts among.
    pub fn vocabulary(self, n_vocab: usize) -> usize {
        if self.0 < RARE { COMMON.min(n_vocab) } else { n_vocab }
    }
}

impl Default for Rarity {
    fn default() -> Self {
        Self(RARE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_with_rare_tokens_needs_the_whole_vocabulary() {
        let n = 248_320;
        let mut text = Rarity::of(&[5, 600, 248_000], n);
        assert_eq!((text.vocabulary(n), text.vocabulary(50_000)), (COMMON, 50_000));
        (0..3).for_each(|_| text.add(150_000));
        assert_eq!(text.vocabulary(n), n);
        (0..200).for_each(|_| text.add(100));
        assert_eq!(text.vocabulary(n), COMMON);
    }
}
