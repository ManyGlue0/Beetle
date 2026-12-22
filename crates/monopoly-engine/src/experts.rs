//! Feed-forward blocks made of experts, of which a router picks a few for each token (`experts.cu`).

use anyhow::{Result, bail, ensure};
use monopoly_core::Header;
use monopoly_cuda::ops::{self, GroupRoom, Matrix, Routed, Rows};
use monopoly_cuda::{DevBuf, args};

use crate::load::{Loader, check};
use crate::network::Network;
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
}

/// The function on the router's output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Softmax = 0,
    Sigmoid = 1,
}

pub struct Experts {
    of: Mixture,
    router: Matrix,
    /// What is added to the scores to pick by, but not to the weights.
    bias: Option<DevBuf>,
    /// For each expert the gate's rows and then those of up, or two matrices if they have different formats.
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
        ensure!(count <= COUNT && (1..=USED.min(count)).contains(&used), "{used} of {count} experts for each token");
        ensure!(inner > 0 && inner % 128 == 0 && inner <= 1 << 16, "experts of size {inner} (a multiple of 128)");
        ensure!(scale.is_finite(), "weights times {scale}");
        // 0 is for none
        Ok(Some(Self { count, used, inner, score, scale: if scale == 0.0 { 1.0 } else { scale } }))
    }

    /// Values per token of each part of the scratch: the router's output, the experts and their weights, gate and up,
    /// what is between the products, the experts' outputs, and the groups.
    pub fn scratch(&self, width: usize) -> [usize; 7] {
        let (used, inner) = (self.used, self.used * self.inner);
        [self.count, used, used, 2 * inner, inner, used * width, GroupRoom::values(used)]
    }

    /// Values per token of the widest input of a product.
    pub fn widest(&self) -> usize {
        self.used * self.inner
    }
}

impl Loader<'_> {
    /// The experts of layer `l`, whose tensors have their usual names; a bias only if it is there.
    pub fn experts(&self, l: usize, width: usize, of: Mixture) -> Result<Experts> {
        let [router, gate, up, down] =
            ["gate_inp", "gate_exps", "up_exps", "down_exps"].map(|s| format!("blk.{l}.ffn_{s}.weight"));
        let bias = format!("blk.{l}.exp_probs_b.bias");
        let rows = of.count * of.inner;
        let gate_up = match self.interleaved([&gate, &up], of.count)? {
            Some(both) => {
                check(&both, 2 * rows, width, &gate)?;
                vec![both]
            }
            None => vec![self.quantized(&gate, rows, width)?, self.quantized(&up, rows, width)?],
        };
        Ok(Experts {
            of,
            router: self.matrix(&router, of.count, width)?,
            bias: self.model.tensor(&bias).map(|_| self.vector(&bias, of.count)).transpose()?,
            gate_up,
            down: self.quantized(&down, of.count * width, of.inner)?,
        })
    }
}

impl<N: Network> Pass<'_, N> {
    /// Experts over `b.x`, with their output in `b.y`. `scratch`: room for `Mixture::scratch`.
    pub fn experts(&self, w: &Experts, scratch: &[u64]) -> Result<()> {
        let (b, gpu, t, step) = (self.b, self.gpu, self.t, self.step());
        let (Mixture { count, used, inner, score, scale }, d) = (w.of, self.net.trunk().output.k);
        let &[router, ids, weights, gate_up, between, outputs, groups] = scratch else {
            unreachable!("a block of experts has seven buffers")
        };
        step.products(b.x.ptr, &[(&w.router, router)])?;
        gpu.launch("mp_route", t, 32, args![
            router, w.bias.as_ref().map_or(0, |b| b.ptr), score as i32, scale, count as i32, used as i32, ids, weights,
        ])?;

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
        let up = gate_up + (inner * 4) as u64;
        for (w, ptr) in w.gate_up.iter().zip([gate_up, up]) {
            product(w, false, Rows { ptr, stride: 2 * inner })?;
        }
        gpu.launch("mp_swiglu", (inner.div_ceil(256), slots), 256, args![
            gate_up, up, (2 * inner) as i32, between, q.values, q.scales, inner as i32,
        ])?;
        product(&w.down, true, Rows { ptr: outputs, stride: d })?;
        gpu.launch("mp_experts_sum", (d.div_ceil(256), t), 256, args![
            outputs, weights, used as i32, b.y.ptr, d as i32,
        ])
    }
}
