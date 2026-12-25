//! Feed-forward blocks made of experts, of which a router picks a few for each token (`experts.cu`).

use anyhow::{Result, bail, ensure};
use beetle_core::Header;
use beetle_cpu::{Gating, Projection};
use beetle_cuda::kept::Slots;
use beetle_cuda::ops::{self, GroupRoom, Matrix, Routed, Rows};
use beetle_cuda::{DevBuf, args};
use beetle_runtime::Place;

use crate::load::{Loader, check};
use crate::network::Network;
use crate::offload::{self, Block, Input, Later, Route};
use crate::pass::Pass;

/// Most experts, and most that a token goes to.
const COUNT: usize = 512;
const USED: usize = 32;

/// Sizes of a block of experts, and how they are picked.
#[derive(Clone, Copy, Debug)]
pub struct Mixture {
    pub count: usize,
    /// Experts a token goes to.
    pub used: usize,
    /// Values between the products of an expert.
    pub inner: usize,
    pub score: Score,
    /// Times what the weights of a token's experts add up to.
    pub scale: f32,
    pub gating: Gating,
}

/// The function on the router's output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Softmax = 0,
    Sigmoid = 1,
    /// The same, but the bias is added to the router's output before it, to pick by that.
    SigmoidOfBiased = 2,
}

pub struct Experts {
    /// The layer, if the experts stay in RAM or on the disk.
    home: Option<usize>,
    of: Mixture,
    /// Its product is the first part of the scratch.
    pub router: Matrix,
    /// What is added to the scores to pick by, but not to the weights.
    bias: Option<DevBuf>,
    /// What each expert's output is multiplied by.
    shares: Option<DevBuf>,
    /// For each expert the gate's rows and then those of up, or two matrices if they have different formats. Only up
    /// without a gate.
    gate_up: Vec<Matrix>,
    down: Matrix,
}

impl Mixture {
    /// From the metadata, if the model has experts.
    pub fn from_gguf(model: &Header) -> Result<Option<Self>> {
        let arch = model.arch()?;
        let int = |s: &str| model.u64(&format!("{arch}.{s}")).map(|v| v as usize);
        let count = int("expert_count").unwrap_or(0);
        if count == 0 {
            return Ok(None);
        }
        let score = match int("expert_gating_func").unwrap_or(1) {
            1 => Score::Softmax,
            2 => Score::Sigmoid,
            other => bail!("experts are picked with function {other}, which is not supported"),
        };
        let scale = model.f64(&format!("{arch}.expert_weights_scale")).unwrap_or(1.0) as f32;
        let (used, inner) = (int("expert_used_count")?, int("expert_feed_forward_length")?);
        // 0 is for none
        let scale = if scale == 0.0 { 1.0 } else { scale };
        let mixture = Self { count, used, inner, score, scale, gating: Gating::Silu };
        mixture.check()?;
        Ok(Some(mixture))
    }

    /// Whether the kernels are there for it.
    pub fn check(&self) -> Result<()> {
        let Self { count, used, inner, scale, .. } = *self;
        ensure!(count <= COUNT && (1..=USED.min(count)).contains(&used), "{used} of {count} experts for each token");
        ensure!(inner > 0 && inner % 64 == 0 && inner <= 1 << 16, "experts of size {inner} (a multiple of 64)");
        ensure!(scale.is_finite(), "weights times {scale}");
        Ok(())
    }

    /// Values per token of each part of the scratch: the router's output, the experts and their weights, gate and up,
    /// what is between the products, the experts' outputs, and the groups.
    pub fn scratch(&self, width: usize) -> [usize; 7] {
        let (used, inner) = (self.used, self.used * self.inner);
        [self.count, used, used, self.sides() * inner, inner, used * width, GroupRoom::values(used)]
    }

    /// Products that an expert starts with.
    fn sides(&self) -> usize {
        if self.gating.is_gated() { 2 } else { 1 }
    }

    /// Values per token of the widest input of a product.
    pub fn widest(&self) -> usize {
        self.used * self.inner
    }
}

impl Loader<'_> {
    /// The experts of layer `l`, whose tensors have their usual names; a bias and shares only if they are there.
    pub fn experts(&self, l: usize, width: usize, of: Mixture) -> Result<Experts> {
        let router = self.matrix(&format!("blk.{l}.ffn_gate_inp.weight"), of.count, width)?;
        self.experts_after(router, l, width, of)
    }

    /// The same with this router.
    pub fn experts_after(&self, router: Matrix, l: usize, width: usize, of: Mixture) -> Result<Experts> {
        let vector = |name: String| self.model.tensor(&name).map(|_| self.vector(&name, of.count)).transpose();
        let bias = vector(format!("blk.{l}.exp_probs_b.bias"))?;
        let shares = vector(format!("blk.{l}.ffn_down_exps.scale"))?;
        if let Some(homes) = self.homes.as_ref().filter(|homes| homes.places.get(l) == Some(&Place::Disk)) {
            let (gate_up, down) = homes.views(self.model, l, of.count)?;
            let (rows, name) = (of.count * of.inner, format!("blk.{l}.ffn_down_exps.weight"));
            check(&down, of.count * width, of.inner, &name)?;
            let sides = gate_up.iter().map(|m| m.n).sum::<usize>();
            ensure!(sides == of.sides() * rows, "layer {l}: {sides} rows of experts");
            for side in &gate_up {
                check(side, side.n, width, &name)?;
            }
            return Ok(Experts { home: Some(l), of, router, bias, shares, gate_up, down });
        }
        let [gate, up, gate_up, down] =
            ["gate_exps", "up_exps", "gate_up_exps", "down_exps"].map(|s| format!("blk.{l}.ffn_{s}.weight"));
        let rows = of.count * of.inner;
        let mut home = self.home(l)?;
        let both = if !of.gating.is_gated() {
            None
        } else if self.model.tensor(&gate_up).is_some() {
            Some(self.quantized_parts(home.as_mut(), &gate_up, 2 * rows, width)?)
        } else {
            self.interleaved_at(home.as_mut(), [&gate, &up], of.count)?
        };
        let gate_up = match both {
            Some(both) => {
                check(&both, 2 * rows, width, &gate)?;
                vec![both]
            }
            None => {
                let mut one = |name| self.quantized_parts(home.as_mut(), name, rows, width);
                if of.gating.is_gated() { vec![one(&gate)?, one(&up)?] } else { vec![one(&up)?] }
            }
        };
        let experts = Experts {
            home: home.is_some().then_some(l),
            of,
            router,
            bias,
            shares,
            gate_up,
            down: self.quantized_parts(home.as_mut(), &down, of.count * width, of.inner)?,
        };
        // every token goes to other experts, and there are no kernels that change their products
        let changed = experts.gate_up.iter().chain([&experts.down]).any(|w| !w.changes.is_empty());
        ensure!(!changed, "the adapter changes the routed experts of layer {l}, which is not supported");
        if let (Some(homes), Some(home)) = (&self.homes, home) {
            let whole = |m: &Matrix, step| Projection { rows: offload::rows(&home, m, 0, m.n), first: 0, step };
            let (gate, up) = match &experts.gate_up[..] {
                [up] if !of.gating.is_gated() => (None, whole(up, of.inner)),
                [both] => {
                    let gate = whole(both, 2 * of.inner);
                    (Some(gate), Projection { first: of.inner, ..gate })
                }
                [gate, up] => (Some(whole(gate, of.inner)), whole(up, of.inner)),
                _ => unreachable!("gate and up are one or two matrices"),
            };
            let factors = [Vec::new(), Vec::new()];
            let layer = beetle_cpu::Layer { gate, up, down: whole(&experts.down, width), factors };
            let sizes = beetle_cpu::Experts {
                pool: homes.pool.clone(),
                d: width,
                hidden: of.inner,
                n_expert: of.count,
                used: of.used,
                gating: of.gating,
                add_up: true,
            };
            homes.left.borrow_mut().insert(l, (home, Block::Experts(sizes, layer)));
        }
        Ok(experts)
    }
}

impl<N: Network> Pass<'_, N> {
    /// Experts over `b.x`, with their output in `b.y`. `scratch`: room for `Mixture::scratch`.
    pub fn experts(&self, w: &Experts, scratch: &[u64]) -> Result<()> {
        self.start_experts(w, scratch)?.wait(self.gpu)
    }

    /// The same, but the output is only there after a wait for it. Until then only `b.y` is taken.
    pub fn start_experts(&self, w: &Experts, scratch: &[u64]) -> Result<Later> {
        self.step().products(self.b.x.ptr, &[(&w.router, scratch[0])])?;
        self.pick(w, scratch)?;
        self.picked(w, scratch, self.b.x.ptr, self.b.y.ptr)
    }

    /// Pick the experts of each token by the output of `Experts::router`, which is in the first part of the scratch.
    pub fn pick(&self, w: &Experts, scratch: &[u64]) -> Result<()> {
        let Mixture { count, used, score, scale, .. } = w.of;
        let &[router, ids, weights, ..] = scratch else {
            unreachable!("a block of experts has seven buffers")
        };
        let [bias, shares] = [&w.bias, &w.shares].map(|v| v.as_ref().map_or(0, |v| v.ptr));
        self.gpu.launch("bt_route", self.t, 32, args![
            router, bias, shares, score as i32, scale, count as i32, used as i32, ids, weights,
        ])
    }

    /// What the experts that `pick` chose make of the rows at `x`, whose quantized form is in `b.q8`, with the sum for
    /// each token at `y`, after a wait for it. Their input and the scratch can be used for something else before that.
    pub fn picked(&self, w: &Experts, scratch: &[u64], x: u64, y: u64) -> Result<Later> {
        if let (Some(l), Some(offload)) = (w.home, self.offload) {
            let route = Some(Route { ids: scratch[1], weights: scratch[2] });
            let x = Input { floats: x, q8: self.b.q8.q8(), route };
            return offload.run(self.gpu, (l, self.t), (x, y), |held, freed| self.routed(w, held, freed, scratch, y));
        }
        if let (Some(l), Some(disk)) = (w.home, self.disk) {
            disk.fetch(self.gpu, l, self.t, &self.gpu.read(scratch[1], self.t * w.of.used)?)?;
        }
        self.routed(w, None, &|| Ok(()), scratch, y)?;
        Ok(Later::THERE)
    }

    /// The same with the weights in VRAM. `held`: only the experts with slots there, and the picks are slots. `freed`
    /// is called when all but the last product is queued.
    fn routed(
        &self,
        w: &Experts,
        held: Option<&Slots>,
        freed: &dyn Fn() -> Result<()>,
        scratch: &[u64],
        y: u64,
    ) -> Result<()> {
        let (b, gpu, t, step) = (self.b, self.gpu, self.t, self.step());
        let (Mixture { used, inner, gating, .. }, sides) = (w.of, w.of.sides());
        let all = (&w.gate_up, &w.down, w.of.count);
        let (gate_up_of, down, count) = held.map_or(all, |held| (&held.gate_up, &held.down, held.count));
        let d = down.n / count;
        let &[_, ids, weights, gate_up, between, outputs, groups] = scratch else {
            unreachable!("a block of experts has seven buffers")
        };
        let (q, slots) = (b.q8.q8(), t * used);
        let groups = if step.single {
            None
        } else {
            // about as many as an average expert has, so that most take one tile without tiles of mostly padding
            let width = match slots / count {
                0..=6 => 8,
                7..=12 => 16,
                13..=28 => 32,
                _ => 64,
            };
            Some(GroupRoom::new(groups, b.cap * used).group(gpu, ids, t, used, count, width)?)
        };
        // `own`: every expert of a token has an input of its own, one after the other
        let product = |w: &Matrix, own: bool, y: Rows| {
            let n = w.n / count;
            match &groups {
                None => ops::experts(gpu, w, Routed { n, ids, slots: used, stride: if own { w.k } else { 0 } }, q, y),
                Some(groups) => ops::matmul_experts(gpu, w, n, q, y, groups, if own { 1 } else { used }),
            }
        };
        let stride = sides * inner;
        let up = gate_up + ((stride - inner) * 4) as u64;
        for (w, ptr) in gate_up_of.iter().zip([gate_up, up]) {
            product(w, false, Rows { ptr, stride })?;
        }
        freed()?;
        let rows = |ptr| Rows { ptr, stride };
        self.gated(gating, rows(gate_up), rows(up), between, inner, slots)?;
        product(down, true, Rows { ptr: outputs, stride: d })?;
        gpu.launch("bt_experts_sum", (d.div_ceil(256), t), 256, args![
            outputs, weights, used as i32, y, d as i32,
        ])
    }
}
