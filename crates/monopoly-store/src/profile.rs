//! How often each expert was used, kept in a file between runs, so that the next one starts with the right experts.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

use anyhow::{Context, Result};

use crate::Key;

#[derive(Default, Clone, PartialEq, Debug)]
pub struct Profile {
    pub tokens: u64,
    pub uses: BTreeMap<Key, u64>,
}

impl Profile {
    /// `tokens N`, then `layer expert uses` lines. Lines that say something else are skipped.
    pub fn parse(text: &str) -> Self {
        let mut profile = Self::default();
        for line in text.lines() {
            let words: Vec<_> = line.split_whitespace().collect();
            match words[..] {
                ["tokens", n] => profile.tokens = n.parse().unwrap_or(0),
                [layer, expert, uses] => {
                    if let (Ok(layer), Ok(expert), Ok(uses)) = (layer.parse(), expert.parse(), uses.parse()) {
                        profile.uses.insert((layer, expert), uses);
                    }
                }
                _ => {}
            }
        }
        profile
    }

    /// An empty one if there is no such file.
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self::parse(&text))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut text = format!("tokens {}\n", self.tokens);
        for ((layer, expert), uses) in &self.uses {
            writeln!(text, "{layer} {expert} {uses}")?;
        }
        let unfinished = path.with_extension("part");
        std::fs::write(&unfinished, text).with_context(|| format!("writing {}", unfinished.display()))?;
        std::fs::rename(&unfinished, path).with_context(|| format!("naming {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_not_a_count_is_skipped() {
        let profile = Profile::parse("tokens 100\n3 5 7\n70000 1 1\nbad line\n4 2 x\n1 2 3 4\n\n3 6 1\n");
        assert_eq!(profile.tokens, 100);
        assert_eq!(profile.uses, BTreeMap::from([((3, 5), 7), ((3, 6), 1)]));
        let path = std::env::temp_dir().join(format!("monopoly-profile-{}.txt", std::process::id()));
        profile.save(&path).unwrap();
        assert_eq!(Profile::load(&path).unwrap(), profile);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(Profile::load(&path).unwrap(), Profile::default());
    }
}
