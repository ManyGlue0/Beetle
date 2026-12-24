//! The routed experts of a layer: from the activations of some tokens and the experts chosen for each to the output of
//! every one of them.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::dot::{Activations, Rows};
use crate::gating::Gating;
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

impl Projection {
    /// The products of the rows from `row` on of an expert.
    fn dots(&self, expert: usize, row: usize, x: &Activations, out: &mut [f32]) {
        self.rows.dot_rows(self.first + expert * self.step + row, x, out);
    }
}

/// Where the values of up to `most` tokens are in a block of memory that the GPU also uses.
#[derive(Clone, Copy, Debug)]
pub struct Exchange {
    pub most: usize,
    /// The activations: int8 values, `d` of each token, and an f32 scale for every 32.
    pub values: usize,
    pub scales: usize,
    /// The experts chosen, i32. The ones below 0 are for somebody else: nothing is added for them.
    pub ids: usize,
    /// The share of each of them in the output of its token, f32, if the CPU adds them up.
    pub shares: Option<usize>,
    /// The outputs, f32: `d` values for each token, or for each expert of each token if the CPU does not add them up;
    /// it then writes none for the ones below 0.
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

/// Groups of hidden values that a thread takes at once.
const GROUPS: usize = 4;

/// Of `n` rows, those of all experts of a token that a thread takes at once. In long pieces the RAM is faster, but
/// there have to be some for every thread.
fn piece(n: usize, threads: usize) -> usize {
    (n / (3 * threads)).next_multiple_of(16).clamp(16, 64)
}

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

    /// `n` places, which nobody else may use while this is.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, first: usize, n: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(first), n) }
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
        // where they were chosen, and the experts
        let picks: Vec<(usize, usize)> =
            ids.iter().enumerate().filter(|(_, e)| **e >= 0).map(|(slot, &e)| (slot, e as usize)).collect();
        assert!(picks.iter().all(|&(_, e)| e < self.n_expert), "there is no such expert");
        if picks.is_empty() {
            if self.add_up {
                // SAFETY: nobody else has it
                unsafe { out.part(0, t * d) }.fill(0.0);
            }
            return;
        }
        assert!(layer.gate.is_none_or(|gate| gate.rows.same_activations(&layer.up.rows)));
        assert_eq!(layer.gate.is_some(), self.gating.is_gated());
        let factor = |i: usize, e: usize| layer.factors[i].get(e).copied().unwrap_or(1.0);
        let tokens = values.chunks_exact(d).zip(scales.chunks_exact(d / 32));
        let x: Vec<Activations> = tokens.map(|(v, s)| layer.up.rows.activations(v, s)).collect();

        // first the hidden values, a group of one expert at a time
        let size = self.gating.group();
        let (mut h, mut h_scales) = (vec![0i8; picks.len() * hidden], vec![0f32; picks.len() * hidden / size]);
        let (h_out, h_scales_out) = (Out(h.as_mut_ptr()), Out(h_scales.as_mut_ptr()));
        let groups = h_scales.len();
        self.pool.share(groups, GROUPS, &|groups| {
            let (mut gates, mut values) = ([0f32; 32], [0f32; 32]);
            let (gates, values) = (&mut gates[..size], &mut values[..size]);
            for g in groups {
                let (pick, first) = (g * size / hidden, g * size % hidden);
                let (slot, e) = picks[pick];
                let x = &x[slot / used];
                let factor = factor(0, e);
                if let Some(gate) = layer.gate {
                    gate.dots(e, first, x, gates);
                    gates.iter_mut().for_each(|v| *v *= factor);
                }
                layer.up.dots(e, first, x, values);
                values.iter_mut().for_each(|v| *v *= factor);
                self.gating.hidden(gates, values);
                // SAFETY: each group belongs to one piece
                unsafe { h_scales_out.write(g, self.gating.quantize(values, h_out.part(size * g, size))) };
            }
        });

        // then the outputs, each piece a range of the rows of every expert
        let x: Vec<OnceLock<Activations>> = picks.iter().map(|_| OnceLock::new()).collect();
        self.pool.share(x.len(), 1, &|picks| {
            for pick in picks {
                let per = hidden / size;
                let (values, scales) = (&h[pick * hidden..][..hidden], &h_scales[pick * per..][..per]);
                x[pick].get_or_init(|| layer.down.rows.activations(values, scales));
            }
        });
        // the picks that go to one row of the output, and which row that is
        let rows_of = |t: usize| picks.partition_point(|(slot, _)| *slot < t * used);
        let sums: Vec<(usize, Range<usize>)> = if self.add_up {
            (0..t).map(|t| (t, rows_of(t)..rows_of(t + 1))).collect()
        } else {
            picks.iter().enumerate().map(|(pick, (slot, _))| (*slot, pick..pick + 1)).collect()
        };
        self.pool.share(d, piece(d, self.pool.threads()), &|rows| {
            let (mut sum, mut products) = (vec![0f32; rows.len()], vec![0f32; rows.len()]);
            for (row, of_row) in &sums {
                sum.fill(0.0);
                for pick in of_row.clone() {
                    let (slot, e) = picks[pick];
                    let factor = factor(1, e) * shares.map_or(1.0, |shares| shares[slot]);
                    layer.down.dots(e, rows.start, x[pick].get().expect("each has just been made"), &mut products);
                    sum.iter_mut().zip(&products).for_each(|(sum, product)| *sum += factor * product);
                }
                // SAFETY: each row belongs to one piece
                unsafe { out.part(row * d + rows.start, rows.len()) }.copy_from_slice(&sum);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beetle_core::codecs::{Q4_K, Q8_0, dequant_row, quant_q8_1, random_rows, row_bytes};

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

            // without some of them
            let without = [[4, -1, -3, -4, 1, 4], [-1; 6]];
            for ids in without {
                unsafe {
                    q.add(at.ids).cast::<i32>().copy_from(ids.as_ptr(), t * used);
                    experts.run(&added, q, &at, t);
                }
                for i in 0..t * d {
                    let one = |slot: usize| match ids[slot] {
                        ..0 => 0.0,
                        e => want[slot * d + i % d] * shares[slot] * added.factors[1][e as usize],
                    };
                    let (got, want) = (sums[at.out / 4 + i], one(i / d * used) + one(i / d * used + 1));
                    assert!((got - want).abs() < 1e-2 * size, "{got}, not {want}");
                }
            }
        }
    }
}
