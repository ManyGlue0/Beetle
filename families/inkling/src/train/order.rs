//! What each visit of a layer reads and writes, and how long the gradients of those rows are needed.

use crate::Config;

/// One run of a layer. The numbers name rows that are kept for the way back: 0 are the embeddings, and each visit
/// writes the next.
#[derive(Clone, Debug, PartialEq)]
pub struct Visit {
    pub slot: usize,
    pub layer: usize,
    pub input: usize,
    pub output: usize,
    /// The inputs of the blocks so far.
    pub blocks: Vec<usize>,
    /// Whether a block starts here, from the input.
    pub starts: bool,
    /// After the first pass: what the pass before left.
    pub earlier: Option<Vec<usize>>,
}

pub struct Order {
    pub visits: Vec<Visit>,
    /// What the output is mixed from.
    pub last: Vec<usize>,
    /// The place of each row's gradient. Rows whose gradients are needed at different times share one.
    pub places: Vec<usize>,
    pub n_places: usize,
    /// The gradients that start from zero before the way back begins, and before each visit's part of it.
    pub fresh: Vec<usize>,
    pub fresh_at: Vec<Vec<usize>>,
}

impl Order {
    pub fn new(cfg: &Config) -> Self {
        let (visits, last) = visits(cfg);
        let mut places = Places { of: vec![None; visits.len() + 1], free: Vec::new(), count: 0 };
        let fresh = places.take(&last);
        let mut fresh_at = vec![Vec::new(); visits.len()];
        for (at, v) in visits.iter().enumerate().rev() {
            let mut rows = vec![v.output, v.input];
            rows.extend(v.blocks.iter().chain(v.earlier.iter().flatten()));
            fresh_at[at] = places.take(&rows);
            places.free.extend(places.of[v.output]);
        }
        let n_places = places.count;
        let places = places.of.into_iter().map(|p| p.expect("every row is read by a visit or by the output")).collect();
        Self { visits, last, places, n_places, fresh, fresh_at }
    }
}

struct Places {
    of: Vec<Option<usize>>,
    free: Vec<usize>,
    count: usize,
}

impl Places {
    /// Give a place to those of the rows that have none, and return them.
    fn take(&mut self, rows: &[usize]) -> Vec<usize> {
        let mut new = Vec::new();
        for &row in rows {
            if self.of[row].is_none() {
                self.of[row] = Some(self.free.pop().unwrap_or_else(|| {
                    self.count += 1;
                    self.count - 1
                }));
                new.push(row);
            }
        }
        new
    }
}

fn visits(cfg: &Config) -> (Vec<Visit>, Vec<usize>) {
    let mut all: Vec<Visit> = Vec::new();
    let (mut x, mut blocks) = (0, Vec::new());
    // where every pass starts from
    let (mut start, mut before) = (0, Vec::new());
    let mut earlier = None;
    for v in cfg.visits() {
        if v.layer == cfg.looped.start {
            if v.pass == 0 {
                (start, before) = (x, blocks.clone());
            } else {
                let mut left = blocks[before.len() + 1..].to_vec();
                left.push(x);
                earlier = Some(left);
                (x, blocks) = (start, before.clone());
            }
        } else if v.layer == cfg.looped.end {
            earlier = None;
        }
        let starts = v.layer.is_multiple_of(cfg.block);
        let output = all.len() + 1;
        let (blocks_now, earlier) = (blocks.clone(), earlier.clone());
        all.push(Visit { slot: v.slot, layer: v.layer, input: x, output, blocks: blocks_now, starts, earlier });
        if starts {
            blocks.push(x);
        }
        x = output;
    }
    blocks.push(x);
    (all, blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape of Inkling 2 Mini.
    fn mini() -> Config {
        Config {
            n_vocab: 201024,
            n_tokens: 200058,
            n_layer: 24,
            n_expert: 128,
            expert_scale: 1.0,
            act_gate: 1.0,
            act_linear: 1.0,
            rms_eps: 1e-6,
            window: 1024,
            sliding: (0..24).map(|l| l % 6 != 5).collect(),
            block: 6,
            distances: 1024,
            clip_qk: 1.0,
            clip_relative: 1.0,
            log_scale_floor: 1.0,
            log_scale_alpha: 0.0,
            soft_cap: 30.0,
            looped: 6..18,
            passes: 3,
            gate_rank: 64,
            context_length: 1 << 20,
        }
    }

    #[test]
    fn rows_of_every_visit() {
        let order = Order::new(&mini());
        assert_eq!(order.visits.len(), 48);
        assert_eq!(order.places.len(), 49);
        assert!(order.places.iter().all(|&p| p < order.n_places));
        // the second pass starts from the same row as the first, and looks back at what that left
        let starts: Vec<&Visit> = order.visits.iter().filter(|v| v.layer == 6).collect();
        assert_eq!(starts.len(), 3);
        assert!(starts.iter().all(|v| v.input == 6 && v.starts));
        assert_eq!(starts[0].earlier, None);
        assert_eq!(starts[1].earlier.as_deref(), Some(&[12, 18][..]));
        assert!(order.visits.iter().all(|v| v.earlier.is_none() || (6..18).contains(&v.layer)));
    }

    #[test]
    fn gradients_do_not_share_a_place_while_they_are_needed() {
        let order = Order::new(&mini());
        let mut now = vec![None; order.n_places];
        for &row in &order.fresh {
            now[order.places[row]] = Some(row);
        }
        for (v, fresh) in order.visits.iter().zip(&order.fresh_at).rev() {
            for &row in fresh {
                now[order.places[row]] = Some(row);
            }
            let read = v.blocks.iter().chain(v.earlier.iter().flatten()).chain([&v.input, &v.output]);
            for &row in read {
                assert_eq!(now[order.places[row]], Some(row), "layer {} of slot {}", v.layer, v.slot);
            }
        }
        assert!(order.n_places < 16, "{} places", order.n_places);
    }
}
