//! From scores to answers, as the code that comes with the models does it.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use monopoly_core::python::python_str;
use monopoly_core::{Header, Value as Meta};
use serde_json::{Map, Value, json};

use super::prompt::is_empty;
use super::question::{Answer, Kind, Question, Readout, Scale, Wishes};

/// Points of the boxes that say how sure a box is.
const DRAWS: usize = 512;

/// Pairs of (as computed, as it turned out), both growing.
type Table = Vec<(f64, f64)>;

/// What makes probabilities of scores.
#[derive(Clone, Debug, Default)]
pub struct Calibration {
    /// Whether it is that of d1-2B or d1-Omni-2B, whose confidence is the probability of the answer. That of others is
    /// 0 if all answers are as likely.
    typed: bool,
    /// By the type of question.
    temperatures: HashMap<String, f64>,
    /// By what they are for.
    tables: HashMap<String, Table>,
}

/// Top, bottom, left and right, as shares of the image's sides.
type Edges = [f64; 4];

impl Calibration {
    pub fn read(model: &Header, typed: bool) -> Result<Self> {
        let arch = model.arch()?;
        let (heat, table) = (format!("{arch}.decision.temperature."), format!("{arch}.decision.calibration."));
        let mut found = Self { typed, ..Self::default() };
        for (key, v) in &model.kv {
            if let Some(name) = key.strip_prefix(&heat) {
                let v = v.as_f64().filter(|&v| v > 0.0 && v.is_finite());
                ensure!(v.is_some(), "{key} is not above 0");
                found.temperatures.extend(v.map(|v| (name.to_owned(), v)));
            } else if let Some(name) = key.strip_prefix(&table) {
                let values: Vec<f64> = v.as_arr().unwrap_or_default().iter().filter_map(Meta::as_f64).collect();
                let pairs: Table = values.chunks_exact(2).map(|p| (p[0], p[1])).collect();
                ensure!(values.len() % 2 == 0 && pairs.is_sorted_by(|a, b| a.0 < b.0), "{key} does not grow");
                found.tables.insert(name.to_owned(), pairs);
            }
        }
        Ok(found)
    }

    /// The same, but scores are taken as they are where there are images or sounds.
    pub fn cold_with_media(mut self) -> Self {
        self.temperatures.insert("image".into(), 1.0);
        self
    }

    fn temperature(&self, kind: &str, options: usize) -> f64 {
        let bucket = match options {
            0..=2 => "2",
            3..=5 => "3_5",
            6..=10 => "6_10",
            _ => "11",
        };
        let known = |name: &str| self.temperatures.get(name).copied();
        known(&format!("{kind}.{bucket}")).or_else(|| known(kind)).unwrap_or(1.0)
    }

    fn through(&self, table: &str, v: f64) -> f64 {
        self.tables.get(table).map_or(v, |table| through(table, v))
    }

    /// The answer to a question. `scores`: those of its answers, for each place where it is answered. `scale`: that of
    /// the edges of boxes. `media`: whether there are images or sounds.
    pub fn answer(
        &self,
        q: &Question,
        scores: &[Vec<f32>],
        scale: Option<Scale>,
        wishes: &Wishes,
        media: bool,
    ) -> Value {
        let heated = |kind: &str, scores: &[f32]| {
            let image = self.temperatures.get("image").copied().filter(|_| media);
            softmax(scores, image.unwrap_or_else(|| self.temperature(kind, scores.len())))
        };
        match &q.kind {
            Kind::Choice { options, multiple: true } => self.each(options, scores),
            Kind::Choice { options, .. } => {
                let p = heated("choice", &scores[0]);
                let mut answer = choice(options, &p, wishes);
                if !self.typed {
                    answer["confidence"] = above_even(&p).into();
                }
                answer
            }
            Kind::Score(levels) => {
                let p = heated("score", &scores[0]);
                let mut answer = score(levels, &p, wishes.score);
                if !self.typed {
                    answer["confidence"] = near_mode(&p).into();
                }
                answer
            }
            Kind::Truth(_) => json!({"type": "noul", "noul": heated("noul", &scores[0])[0]}),
            Kind::Number { scale, unit } => self.number(*scale, unit.as_deref(), &scores[0]),
            Kind::Box | Kind::Boxes(_) => {
                let scale = scale.expect("a question about a box is only put to models that have it");
                if q.kind == Kind::Box { self.one_box(scale, scores) } else { self.boxes(scale, scores) }
            }
        }
    }

    fn each(&self, options: &[Answer], scores: &[Vec<f32>]) -> Value {
        let p: Vec<f64> = scores.iter().map(|s| self.through("multiple", softmax(s, 1.0)[0])).collect();
        let chosen: Vec<&str> = options.iter().zip(&p).filter(|(_, p)| **p >= 0.5).map(|(o, _)| &o.key[..]).collect();
        json!({"type": "choice", "choices": chosen, "probabilities": by_key(options, &p)})
    }

    fn number(&self, scale: Scale, unit: Option<&str>, scores: &[f32]) -> Value {
        let (p, values) = (softmax(scores, 1.0), scale.all());
        // the table says how often the truth was below a level; here the levels are wanted for how often it shall be
        let turned: Option<Table> = self.tables.get("estimate").map(|t| t.iter().map(|&(a, b)| (b, a)).collect());
        let at = |share: f64| values[quantile(&p, turned.as_ref().map_or(share, |t| through(t, share)))];
        json!({"type": "number", "number": at(0.5), "interval": [at(0.1), at(0.9)], "unit": unit})
    }

    fn one_box(&self, scale: Scale, scores: &[Vec<f32>]) -> Value {
        let found = self.through("found:box", softmax(&scores[0], 1.0)[0]);
        if found < 0.5 {
            return json!({"type": "box", "box": null, "found": found, "confidence": 0.0});
        }
        let (edges, sure) = place(scale, &scores[1..]);
        json!({"type": "box", "box": sides(edges), "found": found, "confidence": self.through("box", sure)})
    }

    fn boxes(&self, scale: Scale, scores: &[Vec<f32>]) -> Value {
        // there are at least k only if there are at least k - 1
        let mut least = 1f64;
        let present = scores.chunks_exact(5).map(|s| {
            least = least.min(self.through("found:boxes", softmax(&s[0], 1.0)[0]));
            least
        });
        let presence: Vec<f64> = present.collect();
        let found = presence.iter().take_while(|&&p| p >= 0.5);
        let mut boxes: Vec<(Edges, Value)> = found
            .zip(scores.chunks_exact(5))
            .map(|(p, s)| {
                let (edges, sure) = place(scale, &s[1..]);
                let sure = self.through("boxes", sure);
                (edges, json!({"box": sides(edges), "found": p, "confidence": sure}))
            })
            .collect();
        // as one reads
        boxes.sort_by(|(a, _), (b, _)| a[2].total_cmp(&b[2]).then(a[0].total_cmp(&b[0])));
        let (count, all) = (boxes.len(), presence.len());
        let boxes: Vec<Value> = boxes.into_iter().map(|(_, v)| v).collect();
        json!({"type": "boxes", "boxes": boxes, "count": count, "at_least": count == all, "presence": presence})
    }
}

/// Straight between the pairs of a table, and flat beyond its ends.
fn through(table: &Table, v: f64) -> f64 {
    let i = table.partition_point(|&(a, _)| a < v);
    match (i.checked_sub(1).map(|i| table[i]), table.get(i)) {
        (Some((a, pa)), Some(&(b, pb))) => pa + (v - a) * (pb - pa) / (b - a),
        (Some((_, p)), None) | (None, Some(&(_, p))) => p,
        (None, None) => v,
    }
}

fn softmax(scores: &[f32], temperature: f64) -> Vec<f64> {
    let best = f64::from(scores.iter().copied().fold(f32::MIN, f32::max));
    let p: Vec<f64> = scores.iter().map(|&s| ((f64::from(s) - best) / temperature).exp()).collect();
    let sum: f64 = p.iter().sum();
    p.into_iter().map(|p| p / sum).collect()
}

/// The first place up to which there is so much of the probability.
fn quantile(p: &[f64], share: f64) -> usize {
    let mut sum = 0.0;
    let reached = p.iter().position(|p| {
        sum += p;
        sum >= share
    });
    reached.unwrap_or(p.len() - 1)
}

fn likeliest(p: &[f64]) -> usize {
    // the first of the best
    (0..p.len()).rev().max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0)
}

/// How far the likeliest of several answers is above an even chance.
fn above_even(p: &[f64]) -> f64 {
    let even = 1.0 / p.len() as f64;
    if p.len() < 2 { 1.0 } else { ((p[likeliest(p)] - even) / (1.0 - even)).max(0.0) }
}

/// How near the levels are to the likeliest one, compared with an even spread around the middle.
fn near_mode(p: &[f64]) -> f64 {
    let (n, mode) = (p.len() as f64, likeliest(p) as f64);
    let apart: f64 = p.iter().enumerate().map(|(i, p)| p * (i as f64 - mode).abs()).sum();
    let even: f64 = (0..p.len()).map(|i| (i as f64 - (n - 1.0) / 2.0).abs() / n).sum();
    if p.len() < 2 { 1.0 } else { (1.0 - apart / even).max(0.0) }
}

fn by_key(options: &[Answer], p: &[f64]) -> Value {
    options.iter().zip(p).map(|(o, &p)| (o.key.clone(), p.into())).collect::<Map<_, _>>().into()
}

fn choice(options: &[Answer], p: &[f64], wishes: &Wishes) -> Value {
    let mut best = likeliest(p);
    if let Some((sure, unknown)) = wishes.sure.zip(options.iter().position(says_unknown)) {
        let others = || p.iter().enumerate().filter(|(i, _)| *i != unknown).map(|(_, p)| *p);
        let (sum, most) = (others().sum::<f64>(), others().fold(0.0, f64::max));
        if sum <= 0.0 || most < sure * sum {
            best = unknown;
        }
    }
    json!({"type": "choice", "choice": options[best].key, "probabilities": by_key(options, p), "confidence": p[best]})
}

/// Whether an answer is "I don't know".
fn says_unknown(a: &Answer) -> bool {
    let text = if is_empty(&a.description) { a.key.clone() } else { python_str(&a.description) };
    let text = text.trim().to_ascii_lowercase().replace('\u{2019}', "'");
    let text = text.trim_end_matches(['.', '!']);
    let known = text.strip_suffix(" the answer").unwrap_or(text);
    ["i don't know", "i do not know"].contains(&known)
}

fn score(levels: &[Answer], p: &[f64], readout: Readout) -> Value {
    let level = match readout {
        Readout::Median => quantile(p, 0.5) as f64,
        Readout::Mean => p.iter().enumerate().map(|(i, p)| i as f64 * p).sum(),
        Readout::Likeliest => likeliest(p) as f64,
    };
    let legend: Map<String, Value> = levels.iter().map(|l| (l.key.clone(), l.description.clone())).collect();
    let sure = p[likeliest(p)];
    json!({"type": "score", "score": level, "legend": legend, "probabilities": by_key(levels, p), "confidence": sure})
}

fn sides([top, bottom, left, right]: Edges) -> Value {
    json!({"top": top, "bottom": bottom, "left": left, "right": right})
}

/// Edges in order, with a place of the scale between them at least.
fn ordered(edges: Edges, step: f64) -> Edges {
    let pair = |a: f64, b: f64| {
        let middle = ((a + b) / 2.0).clamp(step / 2.0, 1.0 - step / 2.0);
        if a < b { [a, b] } else { [middle - step / 2.0, middle + step / 2.0] }
    };
    let ([top, bottom], [left, right]) = (pair(edges[0], edges[1]), pair(edges[2], edges[3]));
    [top, bottom, left, right]
}

/// The share of two boxes together that is in both.
fn overlap(a: Edges, b: Edges) -> f64 {
    let side = |i: usize| (a[i + 1].min(b[i + 1]) - a[i].max(b[i])).max(0.0);
    let area = |e: Edges| (e[1] - e[0]) * (e[3] - e[2]);
    let both = side(0) * side(2);
    both / (area(a) + area(b) - both)
}

/// The likeliest box from the scores of its four edges, and how many of the boxes that could be instead are nearly the
/// same.
fn place(scale: Scale, scores: &[Vec<f32>]) -> (Edges, f64) {
    let (values, step) = (scale.all(), scale.step());
    let p: Vec<Vec<f64>> = scores.iter().map(|s| softmax(s, 1.0)).collect();
    let edges = ordered(std::array::from_fn(|k| values[quantile(&p[k], 0.5)]), step);
    let sum = |p: &Vec<f64>| {
        let mut sum = 0.0;
        p.iter().map(|p| (sum += p, sum).1).collect()
    };
    let sums: Vec<Vec<f64>> = p.iter().map(sum).collect();
    // spread evenly over all combinations, and the same every time: the Halton sequence
    let spread = |mut i: usize, base: usize| {
        let (mut v, mut unit) = (0.0, 1.0);
        while i > 0 {
            unit /= base as f64;
            v += (i % base) as f64 * unit;
            i /= base;
        }
        v
    };
    let near = (1..=DRAWS).filter(|&i| {
        let edge = |k: usize| {
            let share = spread(i, [2, 3, 5, 7][k]);
            values[sums[k].partition_point(|&s| s < share).min(values.len() - 1)]
        };
        overlap(ordered(std::array::from_fn(edge), step), edges) >= 0.5
    });
    (edges, near.count() as f64 / DRAWS as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} and {b}");
    }

    #[test]
    fn tables() {
        let table = vec![(0.1, 0.0), (0.5, 0.4), (0.9, 1.0)];
        for (v, want) in [(0.0, 0.0), (0.1, 0.0), (0.3, 0.2), (0.7, 0.7), (0.95, 1.0)] {
            close(through(&table, v), want);
        }
        close(through(&Vec::new(), 0.3), 0.3);
        let p = softmax(&[0.0, 2f32.ln()], 0.5);
        close((p[1] * 5.0 * 1e6).round() / 1e6, 4.0);
        assert_eq!([0.1, 0.5, 0.9, 2.0].map(|share| quantile(&[0.2, 0.3, 0.5], share)), [0, 1, 2, 2]);
        assert_eq!(likeliest(&[0.2, 0.4, 0.4]), 1);
        close(above_even(&[0.25, 0.25, 0.5]), 0.25);
        close(near_mode(&[0.0, 1.0, 0.0]), 1.0);
        close(near_mode(&[0.5, 0.5]), 0.0);
    }

    #[test]
    fn unknown_answers() {
        let answer = |key: &str, description: Value| Answer { key: key.into(), description };
        assert!(says_unknown(&answer("x", "I don\u{2019}t know the answer.".into())));
        assert!(says_unknown(&answer(" I do not know! ", Value::Null)));
        assert!(!says_unknown(&answer("I don't know", "maybe".into())));
        let options = [answer("a", Value::Null), answer("b", Value::Null), answer("?", "I don't know".into())];
        let wishes = |sure| Wishes { score: Readout::Mean, sure, together: None };
        let chosen = |sure| choice(&options, &[0.5, 0.3, 0.2], &wishes(sure))["choice"].clone();
        assert_eq!([None, Some(0.6), Some(0.7)].map(chosen), ["a", "a", "?"]);
    }

    #[test]
    fn a_box() {
        let scale = Scale { low: 0.0, high: 1.0, values: 11 };
        let at = |i: usize| (0..11).map(|j| if i == j { 20.0 } else { 0.0 }).collect::<Vec<f32>>();
        let (edges, sure) = place(scale, &[at(2), at(5), at(1), at(9)]);
        edges.iter().zip([0.2, 0.5, 0.1, 0.9]).for_each(|(a, b)| close(*a, b));
        assert_eq!(sure, 1.0);
        // edges that cross are brought around their middle
        let (edges, _) = place(scale, &[at(6), at(4), at(10), at(10)]);
        edges.iter().zip([0.45, 0.55, 0.9, 1.0]).for_each(|(a, b)| close(*a, b));
    }
}
