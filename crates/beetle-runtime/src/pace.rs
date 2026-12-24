//! How many tokens to draft per pass. Every draft makes the pass a little longer, and is worth it as long as it is
//! right often enough: more of them pay in code than in prose.

/// Passes the estimates look back at, roughly.
const MEMORY: f32 = 24.0;
/// The chance of a draft to be right that a stream starts with.
const START: f32 = 0.75;

/// Most drafts of a pass.
const MOST: usize = 16;

/// What a stream's last drafts tell about the next ones.
#[derive(Clone, Copy)]
pub struct Pace {
    /// For each draft of a pass, how often it is right if those before it are.
    right: [f32; MOST],
}

impl Default for Pace {
    fn default() -> Self {
        Self { right: [START; MOST] }
    }
}

impl Pace {
    /// A pass had so many drafts, the first `accepted` of which were right.
    pub fn learn(&mut self, drafts: usize, accepted: usize) {
        for i in 0..MOST {
            // a draft that was not tried is thought of more and more like the one before it
            let (seen, memory) = match i {
                _ if i < accepted => (1.0, MEMORY),
                _ if i == accepted && i < drafts => (0.0, MEMORY),
                0 => return,
                _ => (self.right[i - 1], 4.0 * MEMORY),
            };
            self.right[i] += (seen - self.right[i]) / memory;
        }
    }

    /// Which of `counts`, rising numbers of drafts, gives the most tokens for the time, and how many tokens a pass with
    /// them is likely to give. `pass`: how long a pass takes without drafts, in units of what each draft adds.
    pub fn drafts(&self, counts: &[usize], pass: f32) -> (usize, f32) {
        let (mut best, mut choice) = (0.0, (1, 1.0));
        let (mut tokens, mut chance) = (1.0, 1.0);
        for (i, right) in self.right.iter().take(counts.last().copied().unwrap_or(0)).enumerate() {
            chance *= right;
            tokens += chance;
            let speed = tokens / (pass + (i + 1) as f32);
            if speed > best && counts.contains(&(i + 1)) {
                (best, choice) = (speed, (i + 1, tokens));
            }
        }
        choice
    }
}

/// How many of a pass's drafts to check, at least `least`, given the drafter's own `chances` for each if those before
/// it are right. `pass`: as in `Pace::drafts`.
pub fn worth_checking(chances: &[f32], pass: f32, least: usize) -> usize {
    let (mut best, mut choice) = (if least == 0 { 1.0 / pass } else { 0.0 }, least);
    let (mut tokens, mut chance) = (1.0, 1.0);
    for (i, right) in chances.iter().enumerate() {
        chance *= right;
        tokens += chance;
        let speed = tokens / (pass + (i + 1) as f32);
        if speed > best && i + 1 >= least {
            (best, choice) = (speed, i + 1);
        }
    }
    choice
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_that_are_likely_wrong_are_not_checked() {
        assert_eq!(worth_checking(&[0.9, 0.9, 0.9], 5.0, 1), 3);
        assert_eq!(worth_checking(&[0.9, 0.2, 0.9], 5.0, 1), 1);
        assert_eq!(worth_checking(&[0.0, 0.0], 5.0, 1), 1);
        assert_eq!(worth_checking(&[0.1, 0.9], 5.0, 0), 0);
        assert_eq!(worth_checking(&[0.9, 0.1], 5.0, 0), 1);
    }

    #[test]
    fn as_many_drafts_as_pay() {
        let mut pace = Pace::default();
        // what `passes` of a text lead to, in which so many tokens in a row can be guessed
        let mut read = |passes: usize, easy: usize| {
            for _ in 0..passes {
                let drafts = pace.drafts(&[1, 2, 3, 4, 5, 6, 7], 7.5).0;
                assert!((1..=7).contains(&drafts));
                pace.learn(drafts, drafts.min(easy));
            }
            pace.drafts(&[1, 2, 3, 4, 5, 6, 7], 7.5).0
        };
        assert_eq!(read(100, 7), 7);
        assert_eq!(read(200, 0), 1);
        assert_eq!(read(200, 2), 2);
        assert_eq!(read(400, 7), 7);
        assert_eq!(Pace::default().drafts(&[2, 5], 0.0).0, 2);
        assert_eq!(pace.drafts(&[2, 5], 7.5).0, 5);
    }
}
