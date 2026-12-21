//! What goes where when a model is loaded.

use anyhow::{Result, ensure};

const GIB: f64 = (1u64 << 30) as f64;
/// Context to make room for if the model cannot have all it wants.
const CONTEXT: usize = 32768;
const CHUNK: usize = 1024;
const SMALL_CHUNK: usize = 512;
/// RAM to leave to the system and to other programs.
const SPARE_RAM: usize = 2 << 30;

/// What the user asks for; the rest is chosen.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wishes {
    pub context: Option<usize>,
    pub chunk: Option<usize>,
    /// Whether to draft.
    pub head: Option<bool>,
    pub cpu_layers: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub chunk: usize,
    /// The drafting head is loaded.
    pub head: bool,
    /// The layers whose experts stay in RAM.
    pub in_ram: Vec<bool>,
}

/// What a model takes, in bytes.
pub struct Sizes<'a> {
    /// The routed experts of every layer.
    pub experts: &'a [usize],
    /// VRAM for everything but those, with a context, a chunk and with or without the drafting head.
    pub rest: &'a dyn Fn(usize, usize, bool) -> usize,
}

impl Sizes<'_> {
    /// VRAM that a plan takes. The experts in RAM share a buffer that holds one layer's.
    fn vram(&self, plan: &Plan, context: usize) -> usize {
        let layers = || self.experts.iter().zip(&plan.in_ram);
        let there: usize = layers().filter(|(_, in_ram)| !**in_ram).map(|(bytes, _)| bytes).sum();
        let buffer = layers().filter(|(_, in_ram)| **in_ram).map(|(bytes, _)| *bytes).max().unwrap_or(0);
        (self.rest)(context, plan.chunk, plan.head) + there + buffer
    }
}

/// `n` of `layers` layers, evenly over the depth: the GPU then has work between them during which the experts of the
/// next one can be copied.
fn spread(layers: usize, n: usize) -> Vec<bool> {
    let mut chosen = vec![false; layers];
    (0..n).for_each(|i| chosen[(2 * i + 1) * layers / (2 * n)] = true);
    chosen
}

/// Decide what gives way for a model that does not fit. Experts on the CPU cost the most speed, so before them come
/// smaller chunks of the prompt and the drafting head.
pub fn plan(sizes: &Sizes, wishes: &Wishes, longest: usize, vram: usize) -> Result<Plan> {
    let layers = sizes.experts.len();
    let context = wishes.context.unwrap_or(CONTEXT.min(longest));
    let chunk = wishes.chunk.unwrap_or(CHUNK);
    let small = wishes.chunk.unwrap_or(SMALL_CHUNK);
    let head = wishes.head.unwrap_or(true);
    let last_head = wishes.head.unwrap_or(false);
    if let Some(n) = wishes.cpu_layers {
        ensure!(n <= layers, "{n} layers on the CPU: the model has {layers}");
    }
    let whole = wishes.cpu_layers.is_none_or(|n| n == 0);
    let all_there = [(chunk, head), (small, head), (chunk, last_head), (small, last_head)];
    let plans = all_there
        .into_iter()
        .filter(|_| whole)
        .map(|(chunk, head)| Plan { chunk, head, in_ram: vec![false; layers] })
        .chain((1..=layers).filter(|&n| wishes.cpu_layers.is_none_or(|wanted| n == wanted)).map(|n| Plan {
            chunk,
            head: last_head,
            in_ram: spread(layers, n),
        }));
    let plans: Vec<Plan> = plans.collect();
    let found = plans.iter().find(|plan| sizes.vram(plan, context) <= vram);
    let smallest = plans.iter().map(|plan| sizes.vram(plan, context)).min().unwrap_or(0);
    let gib = |bytes: usize| bytes as f64 / GIB;
    ensure!(
        found.is_some(),
        "the model does not fit in VRAM: with a context of {context} tokens it takes {:.1} GiB, and {:.1} GiB are free",
        gib(smallest),
        gib(vram)
    );
    Ok(found.expect("checked above").clone())
}

impl Plan {
    pub fn cpu_layers(&self) -> usize {
        self.in_ram.iter().filter(|&&in_ram| in_ram).count()
    }

    /// Whether the RAM has room for the experts of `experts` that stay there.
    pub fn check_ram(&self, experts: &[usize], free: Option<usize>) -> Result<()> {
        let in_ram = experts.iter().zip(&self.in_ram).filter(|(_, in_ram)| **in_ram);
        let bytes: usize = in_ram.map(|(bytes, _)| bytes).sum();
        let gib = |bytes: usize| bytes as f64 / GIB;
        ensure!(
            bytes == 0 || free.is_none_or(|free| bytes + SPARE_RAM <= free),
            "{} layers have to stay in RAM and take {:.1} GiB, and only {:.1} GiB are free, some of which the system \
             needs. A shorter context or smaller KV formats leave more of the model in VRAM.",
            self.cpu_layers(),
            gib(bytes),
            gib(free.unwrap_or(0))
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_are_spread() {
        for n in 0..=40 {
            assert_eq!(spread(40, n).iter().filter(|&&l| l).count(), n);
        }
        let chosen: Vec<usize> = (0..40).filter(|&l| spread(40, 4)[l]).collect();
        assert_eq!(chosen, [5, 15, 25, 35]);
    }

    #[test]
    fn what_gives_way_first() {
        // 10 for the weights that stay, 5 for the head, 1 for 256 tokens of a chunk or 1024 of context
        let rest = |context, chunk, head| 10 + context / 1024 + chunk / 256 + if head { 5 } else { 0 };
        let sizes = Sizes { experts: &[20; 4], rest: &rest };
        let get = |wishes: Wishes, vram| {
            plan(&sizes, &wishes, 1 << 18, vram).map(|p| (p.chunk, p.head, p.cpu_layers())).ok()
        };
        let any = Wishes::default();
        let all = 10 + 32 + 4 + 5 + 80;
        assert_eq!(get(any, all), Some((1024, true, 0)));
        assert_eq!(get(any, all - 1), Some((512, true, 0)));
        assert_eq!(get(any, all - 3), Some((1024, false, 0)));
        assert_eq!(get(any, all - 6), Some((512, false, 0)));
        // the first layer in RAM only fills the buffer for it
        assert_eq!(get(any, all - 8), Some((1024, false, 2)));
        assert_eq!(get(any, all - 5 - 60), Some((1024, false, 4)));
        assert_eq!(get(any, all - 5 - 61), None);
        // what was asked for stays
        assert_eq!(get(Wishes { head: Some(true), ..any }, all - 3), Some((1024, true, 2)));
        assert_eq!(get(Wishes { chunk: Some(1024), ..any }, all - 1), Some((1024, false, 0)));
        assert_eq!(get(Wishes { context: Some(1024), ..any }, all - 31), Some((1024, true, 0)));
        assert_eq!(get(Wishes { cpu_layers: Some(3), ..any }, all), Some((1024, false, 3)));
        assert_eq!(get(Wishes { cpu_layers: Some(0), ..any }, all - 8), None);
        assert_eq!(get(Wishes { cpu_layers: Some(5), ..any }, all), None);
    }
}
