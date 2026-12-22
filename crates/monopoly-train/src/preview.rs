//! Shows what training will see.

use std::collections::HashSet;
use std::fmt::{self, Write};

use crate::data::{Data, name};
use crate::examples::Example;
use crate::format::Format;

/// How many characters of somebody's words are shown.
const LEARNED: usize = 700;
const GIVEN: usize = 400;
/// How many reasons to skip rows are listed.
const REASONS: usize = 8;
/// Fewer examples hardly teach a style.
const FEW: usize = 100;

/// The facts about the data, a line for each.
impl fmt::Display for Data {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "format    {}", self.format)?;
        for (i, (file, what)) in self.others.iter().enumerate() {
            writeln!(f, "{:10}{} ({what})", if i == 0 { "left out" } else { "" }, name(file))?;
        }
        let rows = |examples: &mut dyn Iterator<Item = &Example>| examples.map(|e| e.row).collect::<HashSet<_>>().len();
        let kept = rows(&mut self.examples.iter());
        write!(f, "rows      {} read, {} kept", thousands(self.rows), thousands(kept))?;
        if self.twice > 0 {
            write!(f, ", {} examples left out that were there twice", thousands(self.twice))?;
        }
        if self.examples.len() != kept {
            write!(f, ", {} examples", thousands(self.examples.len()))?;
        }
        writeln!(f)?;

        let mut reasons: Vec<(&str, usize, usize)> = Vec::new();
        for (row, why) in &self.skipped {
            match reasons.iter_mut().find(|reason| reason.0 == why) {
                Some(reason) => reason.1 += 1,
                None => reasons.push((why, 1, *row)),
            }
        }
        reasons.sort_by_key(|reason| std::cmp::Reverse(reason.1));
        for (i, (why, n, row)) in reasons.iter().take(REASONS).enumerate() {
            let label = if i == 0 { "skipped" } else { "" };
            writeln!(f, "{label:10}{}: {why} (row {row}, for example)", thousands(*n))?;
        }
        if self.examples.is_empty() {
            return Ok(());
        }

        let mut lengths: Vec<_> = self.examples.iter().map(|example| example.tokens.len()).collect();
        lengths.sort();
        let at = |part: f64| thousands(lengths[((lengths.len() - 1) as f64 * part).round() as usize]);
        let tokens: usize = lengths.iter().sum();
        let learned: usize = self.examples.iter().flat_map(|example| &example.learned).map(|r| r.len()).sum();
        let percent = 100.0 * learned as f64 / tokens as f64;
        write!(f, "tokens    {}, {percent:.0}% of them learned; ", thousands(tokens))?;
        writeln!(f, "half of the examples have at most {}, 95% {}, the longest {}", at(0.5), at(0.95), at(1.0))?;
        let parts = rows(&mut self.examples.iter().filter(|example| example.part));
        let text = matches!(self.format, Format::Text { .. });
        if parts > 0 {
            let what = if text { "texts split" } else { "conversations cut after an answer" };
            writeln!(f, "{:10}{} {what}, because they are longer than --max-len", "", thousands(parts))?;
        }
        if !text {
            let conversations = self.rows - self.skipped.len();
            let which = match self.reasoning {
                0 => "none of the answers have reasoning".into(),
                n if n >= conversations => "all answers have reasoning".into(),
                n => format!("{} of {} conversations have reasoning", thousands(n), thousands(conversations)),
            };
            writeln!(f, "reasoning {which}")?;
        }
        if self.examples.len() < FEW {
            writeln!(f, "warning   an adapter needs a few hundred examples to learn a style reliably")?;
        }
        if self.skipped.len() * 5 > self.rows {
            writeln!(f, "warning   many rows were skipped")?;
        }
        Ok(())
    }
}

impl Data {
    /// `n` examples from all over the data.
    pub fn some(&self, n: usize) -> impl Iterator<Item = &Example> {
        let n = n.min(self.examples.len());
        (0..n).map(move |i| &self.examples[i * (self.examples.len() - 1) / (n - 1).max(1)])
    }
}

impl Example {
    /// The example as text, long words shortened, with what is learned in green, or between ⟦ and ⟧ without `color`.
    pub fn show(&self, color: bool) -> String {
        let prompt = &self.prompt;
        let within = |ranges: &[std::ops::Range<usize>], at| ranges.iter().any(|range| range.contains(&at));
        let ranges = prompt.literal.iter().chain(&prompt.answers);
        let mut cuts: Vec<_> = ranges.flat_map(|range| [range.start, range.end]).collect();
        cuts.extend([0, prompt.text.len()]);
        cuts.sort();
        cuts.dedup();
        let mut out = format!(
            "row {}, {} tokens, {} learned\n",
            self.row,
            thousands(self.tokens.len()),
            thousands(self.learned.iter().map(|r| r.len()).sum())
        );
        let (green, gray, end) = if color { ("\x1b[32m", "\x1b[90m", "\x1b[0m") } else { ("⟦", "", "⟧") };
        let mut before = false;
        for cut in cuts.windows(2) {
            let (piece, learned) = (&prompt.text[cut[0]..cut[1]], within(&prompt.answers, cut[0]));
            if learned != before {
                out += if learned { green } else { end };
            }
            if !learned {
                out += gray;
            }
            before = learned;
            if within(&prompt.literal, cut[0]) {
                // a line for each message is easier to read
                let _ = writeln!(out, "{}", shorten(piece, if learned { LEARNED } else { GIVEN }));
            } else {
                out += piece;
            }
        }
        out + if before || color { end } else { "" }
    }
}

/// Without its middle, if it is long.
fn shorten(s: &str, most: usize) -> String {
    let n = s.chars().count();
    if n <= most {
        return s.into();
    }
    let (first, last) = (most * 2 / 3, most / 4);
    let start: String = s.chars().take(first).collect();
    let end: String = s.chars().skip(n - last).collect();
    format!("{start} [... {} characters ...] {end}", thousands(n - first - last))
}

pub fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.char_indices() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_words() {
        assert_eq!([0, 999, 1000, 1234567].map(thousands), ["0", "999", "1,000", "1,234,567"]);
        assert_eq!(shorten(&"ä".repeat(1000), 12), format!("{} [... 989 characters ...] äää", "ä".repeat(8)));
    }
}
