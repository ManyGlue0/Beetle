//! How the next token is chosen from the logits. The GPU sampler (monopoly-cuda) follows the same rules; this one is
//! its reference, and it samples under a mask (structured output).

use std::collections::BTreeMap;

/// Penalties look at most this many tokens back.
pub const MAX_WINDOW: usize = 4096;

/// A request's sampling parameters. They apply in llama.cpp's order: penalties, top-k, top-p, min-p, temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0: the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    /// 0: off.
    pub top_k: u32,
    pub seed: u64,
    /// Divides (or, when negative, multiplies) the logits of the tokens in the window; 1 is off.
    pub repeat_penalty: f32,
    /// Subtracted once from the logits of the tokens in the window.
    pub presence_penalty: f32,
    /// Subtracted for every time they occur.
    pub frequency_penalty: f32,
    /// How many of the last tokens are penalized.
    pub window: usize,
    /// A token never sampled.
    pub ban: Option<u32>,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        seed: 0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        window: 0,
        ban: None,
    };

    /// The plain argmax of the logits.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.penalizes() && self.ban.is_none()
    }

    fn penalizes(&self) -> bool {
        self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    /// The tokens to penalize after `history`, each with its number of occurrences.
    pub fn penalized(&self, history: &[u32]) -> BTreeMap<u32, u32> {
        let mut counts = BTreeMap::new();
        if self.penalizes() {
            for &t in &history[history.len().saturating_sub(self.window.min(MAX_WINDOW))..] {
                *counts.entry(t).or_default() += 1;
            }
        }
        counts
    }
}

/// xoshiro256**, seeded through splitmix64.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut state = seed;
        Self(std::array::from_fn(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let x = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }))
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        let s = &mut self.0;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        (out >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Draw a token. `history`: the tokens so far. `mask`: the allowed tokens, a bit each. Changes `logits`.
pub fn sample(logits: &mut [f32], s: &Sampling, history: &[u32], mask: Option<&[u32]>, rng: &mut Rng) -> u32 {
    let tokens = distribution(logits, s, history, mask);
    let mut left = rng.uniform();
    for &(token, p) in &tokens {
        left -= p;
        if left < 0.0 {
            return token;
        }
    }
    tokens[tokens.len() - 1].0
}

/// Draw one of the `allowed` tokens, a bit each. As with the GPU sampler, the outcome depends on the seed and the
/// length of `history`. Changes `logits`.
pub fn sample_allowed(logits: &mut [f32], s: &Sampling, history: &[u32], allowed: &[u32]) -> u32 {
    let mut rng = Rng::new(s.seed ^ (history.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    sample(logits, s, history, Some(allowed), &mut rng)
}

/// The tokens `sample` chooses from and their probabilities, most likely first.
pub fn distribution(logits: &mut [f32], s: &Sampling, history: &[u32], mask: Option<&[u32]>) -> Vec<(u32, f64)> {
    if let Some(mask) = mask {
        for (i, l) in logits.iter_mut().enumerate() {
            if mask.get(i / 32).is_none_or(|word| word >> (i % 32) & 1 == 0) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    for (token, count) in s.penalized(history) {
        if let Some(l) = logits.get_mut(token as usize).filter(|l| **l != f32::NEG_INFINITY) {
            *l = if *l > 0.0 { *l / s.repeat_penalty } else { *l * s.repeat_penalty };
            *l -= s.presence_penalty + s.frequency_penalty * count as f32;
        }
    }
    if let Some(l) = s.ban.and_then(|t| logits.get_mut(t as usize)) {
        *l = f32::NEG_INFINITY;
    }

    let mut best = (0, f32::NEG_INFINITY);
    for (i, &l) in logits.iter().enumerate() {
        if l > best.1 {
            best = (i as u32, l);
        }
    }
    let (token, max) = best;
    if s.temperature <= 0.0 || s.top_k == 1 || max == f32::NEG_INFINITY {
        return vec![(token, 1.0)];
    }

    // what lies further below the best token has no probability that counts
    let cut = max - 30.0 * s.temperature.max(1.0);
    let mut tokens: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).filter(|&(_, l)| l >= cut).collect();
    let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if s.top_k > 0 && tokens.len() > s.top_k as usize {
        tokens.select_nth_unstable_by(s.top_k as usize - 1, order);
        tokens.truncate(s.top_k as usize);
    }
    tokens.sort_unstable_by(order);

    // top-p and min-p look at the probabilities before the temperature
    let weights: Vec<f64> = tokens.iter().map(|&(_, l)| ((l - max) as f64).exp()).collect();
    let mut keep = tokens.len();
    if s.top_p < 1.0 {
        let target = s.top_p as f64 * weights.iter().sum::<f64>();
        let mut sum = 0.0;
        let enough = weights.iter().position(|w| {
            sum += w;
            sum >= target
        });
        keep = enough.map_or(keep, |i| i + 1);
    }
    if s.min_p > 0.0 {
        let floor = max + s.min_p.ln();
        keep = keep.min(tokens.iter().take_while(|t| t.1 >= floor).count());
    }
    tokens.truncate(keep.max(1));

    let weights: Vec<f64> = tokens.iter().map(|&(_, l)| (((l - max) / s.temperature) as f64).exp()).collect();
    let total: f64 = weights.iter().sum();
    tokens.iter().zip(weights).map(|(&(token, _), w)| (token, w / total)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(logits: &[f32], s: Sampling, history: &[u32], mask: Option<&[u32]>, rng: &mut Rng) -> u32 {
        sample(&mut logits.to_vec(), &s, history, mask, rng)
    }

    #[test]
    fn each_rule_narrows_the_choice() {
        let mut rng = Rng::new(1);
        let logits = [0.0, 3.0, 1.0, 2.9];
        let greedy = Sampling::GREEDY;
        assert_eq!(draw(&logits, greedy, &[], None, &mut rng), 1);
        assert_eq!(draw(&logits, greedy, &[], Some(&[0b100]), &mut rng), 2);
        assert_eq!(draw(&logits, Sampling { ban: Some(1), ..greedy }, &[], None, &mut rng), 3);
        let penalized = Sampling { repeat_penalty: 1.5, window: 8, ..greedy };
        assert_eq!(draw(&logits, penalized, &[1], None, &mut rng), 3);
        for _ in 0..200 {
            assert_eq!(draw(&logits, Sampling { temperature: 1.5, top_k: 1, ..greedy }, &[], None, &mut rng), 1);
            let t = draw(&logits, Sampling { temperature: 1.0, min_p: 0.5, ..greedy }, &[], None, &mut rng);
            assert!(t == 1 || t == 3);
        }
    }

    #[test]
    fn equal_logits_are_drawn_equally_often() {
        let mut rng = Rng::new(7);
        let mut seen = [0; 4];
        for _ in 0..3000 {
            let s = Sampling { temperature: 1.0, ..Sampling::GREEDY };
            seen[draw(&[1.0, 1.0, 1.0, -50.0], s, &[], None, &mut rng) as usize] += 1;
        }
        assert!(seen[..3].iter().all(|&n| n > 800) && seen[3] == 0, "{seen:?}");
    }
}
