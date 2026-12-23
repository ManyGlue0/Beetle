//! The routed experts of a layer: from the activations of some tokens and the experts chosen for each to the output of
//! every one of them.

use std::sync::Arc;

use crate::dot::{Activations, Rows};
use crate::pool::Pool;

/// A projection of all experts: expert `e` has the `per` rows from `first + e * step` on.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub rows: Rows,
    pub first: usize,
    pub step: usize,
}

/// The experts of a layer.
#[derive(Clone, Debug)]
pub struct Layer {
    /// Without it the hidden values are a function of up's alone.
    pub gate: Option<Projection>,
    pub up: Projection,
    pub down: Projection,
    /// What the outputs of each expert's gate and up, and of its down, are multiplied by. Empty: nothing.
    pub factors: [Vec<f32>; 2],
}

/// What an expert does with g = gate(x) and u = up(x), before the result is quantized to q8 for down.
#[derive(Clone, Copy, Debug)]
pub enum Gating {
    /// silu(g) * u, with a scale for every 32 values.
    Silu,
    /// The same with gelu(g), as tanh approximates it.
    Gelu,
    /// sigmoid(g) * soft(g, `gate`) * soft(u, `up`) with soft(v, m) = m * tanh(v / m), with a scale for every 16
    /// values.
    Soft { gate: f32, up: f32 },
    /// max(soft(u, `limit`), 0)^2, without a gate, with a scale for every 32 values.
    Square { limit: f32 },
}

impl Gating {
    /// Whether it reads a gate.
    pub fn is_gated(self) -> bool {
        !matches!(self, Self::Square { .. })
    }

    pub(crate) fn group(self) -> usize {
        match self {
            Self::Silu | Self::Gelu | Self::Square { .. } => 32,
            Self::Soft { .. } => 16,
        }
    }

    #[inline]
    pub(crate) fn hidden(self, g: f32, u: f32) -> f32 {
        match self {
            Self::Silu => g / (1.0 + (-g).exp()) * u,
            Self::Gelu => 0.5 * g * (1.0 + (0.797_884_6 * g * (1.0 + 0.044715 * g * g)).tanh()) * u,
            Self::Soft { gate, up } => gate * (g / gate).tanh() / (1.0 + (-g).exp()) * (up * (u / up).tanh()),
            Self::Square { limit } => (limit * (u / limit).tanh()).max(0.0).powi(2),
        }
    }

    /// The scale of a group of hidden values. The values are rounded like the GPU does it.
    pub(crate) fn quantize(self, values: &[f32], mut out: impl FnMut(usize, i8)) -> f32 {
        let most = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = most / 127.0;
        for (i, v) in values.iter().enumerate() {
            let q = match self {
                _ if scale == 0.0 => 0.0,
                Self::Silu | Self::Gelu | Self::Square { .. } => (v / scale).round(),
                Self::Soft { .. } => (v * (127.0 / most)).round_ties_even(),
            };
            out(i, q as i8);
        }
        scale
    }
}

impl Projection {
    fn dot(&self, expert: usize, row: usize, x: &Activations) -> f32 {
        self.rows.dot(self.first + expert * self.step + row, x)
    }
}

/// Where the values of up to `most` tokens are in a block of memory that the GPU also uses.
#[derive(Clone, Copy, Debug)]
pub struct Exchange {
    pub most: usize,
    /// The activations: int8 values, `d` of each token, and an f32 scale for every 32.
    pub values: usize,
    pub scales: usize,
    /// The experts chosen, i32.
    pub ids: usize,
    /// The share of each of them in the output of its token, f32, if the CPU adds them up.
    pub shares: Option<usize>,
    /// The outputs, f32: `d` values for each token, or for each expert of each token if the CPU does not add them up.
    pub out: usize,
    pub bytes: usize,
}

/// The sizes the layers of a model have in common, and the threads.
pub struct Experts {
    pub pool: Arc<Pool>,
    /// Values of a token.
    pub d: usize,
    /// Values in between.
    pub hidden: usize,
    pub n_expert: usize,
    /// Experts of a token.
    pub used: usize,
    pub gating: Gating,
    /// Add up the outputs of a token's experts.
    pub add_up: bool,
}

/// Groups of hidden values, and rows of all experts of a token, that a thread takes at once.
const GROUPS: usize = 4;
const ROWS: usize = 64;

/// The parts of the block start at multiples of this.
const ALIGN: usize = 32;

/// For threads that write to different places.
#[derive(Clone, Copy)]
pub(crate) struct Out<T>(pub *mut T);

// SAFETY: `write` leaves it to its caller that no two threads write to the same place
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
    pub unsafe fn write(&self, i: usize, v: T) {
        unsafe { self.0.add(i).write(v) }
    }
}

impl Experts {
    pub fn exchange(&self, most: usize) -> Exchange {
        let mut bytes = 0;
        let mut part = |n: usize| {
            let at = bytes;
            bytes = (at + n).next_multiple_of(ALIGN);
            at
        };
        let chosen = most * self.used;
        let (values, scales, ids) = (part(most * self.d), part(most * self.d / 32 * 4), part(chosen * 4));
        let shares = self.add_up.then(|| part(chosen * 4));
        let out = part(if self.add_up { most } else { chosen } * self.d * 4);
        Exchange { most, values, scales, ids, shares, out, bytes }
    }

    /// Compute the outputs for the first `t` tokens in `block`.
    ///
    /// # Safety
    /// `block` must have the `bytes` of `at`, and nobody else may use it meanwhile.
    pub unsafe fn run(&self, layer: &Layer, block: *mut u8, at: &Exchange, t: usize) {
        let (d, hidden, used) = (self.d, self.hidden, self.used);
        assert!(t <= at.most);
        // SAFETY: the parts of the block do not overlap, and all of it belongs to this call
        let (values, scales, ids, shares, out) = unsafe {
            (
                std::slice::from_raw_parts(block.add(at.values).cast::<i8>(), t * d),
                std::slice::from_raw_parts(block.add(at.scales).cast::<f32>(), t * d / 32),
                std::slice::from_raw_parts(block.add(at.ids).cast::<i32>(), t * used),
                at.shares.map(|at| std::slice::from_raw_parts(block.add(at).cast::<f32>(), t * used)),
                Out(block.add(at.out).cast::<f32>()),
            )
        };
        let ids: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        assert!(ids.iter().all(|&e| e < self.n_expert), "there is no such expert");
        assert!(layer.gate.is_none_or(|gate| gate.rows.same_activations(&layer.up.rows)));
        assert_eq!(layer.gate.is_some(), self.gating.is_gated());
        let activations = |rows: &Rows, values: &[i8], scales: &[f32], k: usize| -> Vec<Activations> {
            let tokens = scales.len() * k / values.len();
            values.chunks_exact(k).zip(scales.chunks_exact(tokens)).map(|(v, s)| rows.activations(v, s)).collect()
        };
        let factor = |i: usize, e: usize| layer.factors[i].get(e).copied().unwrap_or(1.0);
        let x = activations(&layer.up.rows, values, scales, d);

        // first the hidden values, a group of one expert at a time
        let size = self.gating.group();
        let (mut h, mut h_scales) = (vec![0i8; t * used * hidden], vec![0f32; t * used * hidden / size]);
        let (h_out, h_scales_out) = (Out(h.as_mut_ptr()), Out(h_scales.as_mut_ptr()));
        let groups = h_scales.len();
        self.pool.share(groups, GROUPS, &|groups| {
            let mut values = [0f32; 32];
            for g in groups {
                let (slot, first) = (g * size / hidden, g * size % hidden);
                let (e, x) = (ids[slot], &x[slot / used]);
                let factor = factor(0, e);
                for (i, value) in values[..size].iter_mut().enumerate() {
                    let gate = layer.gate.map_or(0.0, |gate| gate.dot(e, first + i, x) * factor);
                    *value = self.gating.hidden(gate, layer.up.dot(e, first + i, x) * factor);
                }
                // SAFETY: each group belongs to one piece
                unsafe {
                    let scale = self.gating.quantize(&values[..size], |i, q| h_out.write(size * g + i, q));
                    h_scales_out.write(g, scale);
                }
            }
        });

        // then the outputs, each piece a range of the rows of every expert
        let x = activations(&layer.down.rows, &h, &h_scales, hidden);
        self.pool.share(d, ROWS, &|rows| {
            let mut sums = vec![0f32; rows.len()];
            for (slot, x) in x.iter().enumerate() {
                let e = ids[slot];
                let factor = factor(1, e) * shares.map_or(1.0, |shares| shares[slot]);
                let last = !self.add_up || slot % used == used - 1;
                let token = if self.add_up { slot / used } else { slot };
                for (sum, i) in sums.iter_mut().zip(rows.clone()) {
                    *sum += factor * layer.down.dot(e, i, x);
                    if last {
                        // SAFETY: each row belongs to one piece
                        unsafe { out.write(token * d + i, *sum) };
                        *sum = 0.0;
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monopoly_core::codecs::{Q4_K, Q8_0, dequant_row, quant_q8_1, random_rows, row_bytes};

    #[test]
    fn outputs_of_the_chosen_experts() {
        outputs(Gating::Silu, 32, |g, u| g / (1.0 + (-g).exp()) * u);
        let gelu = |g: f32| 0.5 * g * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (g + 0.044715 * g.powi(3))).tanh());
        outputs(Gating::Gelu, 32, |g, u| gelu(g) * u);
        let soft = |v: f32, most: f32| most * (v / most).tanh();
        outputs(Gating::Square { limit: 4.0 }, 32, |_, u| soft(u, 4.0).max(0.0).powi(2));
        outputs(Gating::Soft { gate: 3.0, up: 2.0 }, 16, |g, u| soft(g, 3.0) * soft(u, 2.0) / (1.0 + (-g).exp()));
    }

    /// `formula`: from gate and up to a hidden value, of which every `group` have a scale.
    fn outputs(gating: Gating, group: usize, formula: impl Fn(f32, f32) -> f32) {
        let (d, hidden, n_expert, used, t) = (256, 512, 5, 2, 3);
        // each expert's gate rows, then its up rows
        let gate_up = random_rows(Q4_K, d, n_expert * 2 * hidden, 1);
        let down = random_rows(Q8_0, hidden, n_expert * d, 2);
        let rows = |data: &[u8], fmt, k| unsafe { Rows::new(data.as_ptr(), fmt, k, data.len() / row_bytes(fmt, k)) };
        let gate = Projection { rows: rows(&gate_up, Q4_K, d), first: 0, step: 2 * hidden };
        let layer = Layer {
            gate: gating.is_gated().then_some(gate),
            up: Projection { first: hidden, ..gate },
            down: Projection { rows: rows(&down, Q8_0, hidden), first: 0, step: d },
            factors: [Vec::new(), Vec::new()],
        };
        let mut added = layer.clone();
        added.factors[1] = (0..n_expert).map(|e| 0.5 + e as f32).collect();
        let shares = [0.7, 0.3, 0.1, 0.9, 0.5, 0.25];
        let x: Vec<f32> = (0..t * d).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let (values, scales) = quant_q8_1(&x);
        let ids = [4, 0, 2, 3, 1, 4];

        let product = |data: &[u8], fmt, row: usize, x: &[f32]| -> f32 {
            let size = row_bytes(fmt, x.len());
            dequant_row(fmt, &data[row * size..], x.len()).iter().zip(x).map(|(w, x)| w * x).sum()
        };
        let q8 = |x: &[f32], group: usize| -> Vec<f32> {
            let rounded = |x: &[f32]| {
                let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                x.iter().map(|v| (v / scale).round() * scale).collect::<Vec<_>>()
            };
            x.chunks(group).flat_map(rounded).collect()
        };
        let mut want = Vec::new();
        for (slot, e) in ids.into_iter().enumerate() {
            let x = q8(&x[slot / used * d..][..d], 32);
            let h: Vec<f32> = (0..hidden)
                .map(|i| {
                    let row = e * 2 * hidden + i;
                    formula(product(&gate_up, Q4_K, row, &x), product(&gate_up, Q4_K, row + hidden, &x))
                })
                .collect();
            let h = q8(&h, group);
            want.extend((0..d).map(|i| product(&down, Q8_0, e * d + i, &h)));
        }

        for threads in [1, 3] {
            let pool = Arc::new(Pool::new(threads));
            let mut experts = Experts { pool, d, hidden, n_expert, used, gating, add_up: false };
            let at = experts.exchange(4);
            let mut block = vec![0f32; at.bytes / 4];
            let p = block.as_mut_ptr().cast::<u8>();
            unsafe {
                p.add(at.values).cast::<i8>().copy_from(values.as_ptr(), t * d);
                p.add(at.scales).cast::<f32>().copy_from(scales.as_ptr(), t * d / 32);
                p.add(at.ids).cast::<i32>().copy_from(ids.map(|e| e as i32).as_ptr(), t * used);
                experts.run(&layer, p, &at, t);
            }
            let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (got, want) in block[at.out / 4..].iter().zip(&want) {
                assert!((got - want).abs() < 2e-3 * size, "{got}, not {want}");
            }

            // added up, with a factor for every expert
            experts.add_up = true;
            let at = experts.exchange(4);
            let mut sums = vec![0f32; at.bytes / 4];
            let q = sums.as_mut_ptr().cast::<u8>();
            unsafe {
                q.copy_from(p, at.ids);
                q.add(at.ids).cast::<i32>().copy_from(ids.map(|e| e as i32).as_ptr(), t * used);
                q.add(at.shares.unwrap()).cast::<f32>().copy_from(shares.as_ptr(), t * used);
                experts.run(&added, q, &at, t);
            }
            for i in 0..t * d {
                let one = |slot: usize| want[slot * d + i % d] * shares[slot] * added.factors[1][ids[slot]];
                let (got, want) = (sums[at.out / 4 + i], one(i / d * used) + one(i / d * used + 1));
                assert!((got - want).abs() < 1e-2 * size, "{got}, not {want}");
            }
        }
    }
}
