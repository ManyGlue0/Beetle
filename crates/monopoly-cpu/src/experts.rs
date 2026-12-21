//! The routed experts of a layer: from the activations of some tokens and the experts chosen for each to the output of
//! every one of them.

use crate::dot::{Activations, Rows};
use crate::pool::Pool;

/// A projection of all experts: expert `e` has the `per` rows from `first + e * step` on.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub rows: Rows,
    pub first: usize,
    pub step: usize,
}

/// The experts of a layer: down(silu(gate(x)) * up(x)), and the hidden values are quantized to q8 like activations.
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    pub gate: Projection,
    pub up: Projection,
    pub down: Projection,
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
    /// Their outputs, f32: `d` values for each expert of each token.
    pub out: usize,
    pub bytes: usize,
}

/// The sizes the layers of a model have in common, and the threads.
pub struct Experts {
    pub pool: Pool,
    /// Values of a token.
    pub d: usize,
    /// Values in between.
    pub hidden: usize,
    pub n_expert: usize,
    /// Experts of a token.
    pub used: usize,
}

/// For threads that write to different places.
#[derive(Clone, Copy)]
struct Out<T>(*mut T);

// SAFETY: `write` leaves it to its caller that no two threads write to the same place
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
    unsafe fn write(self, i: usize, v: T) {
        unsafe { self.0.add(i).write(v) }
    }
}

impl Experts {
    pub fn exchange(&self, most: usize) -> Exchange {
        let (scales, ids, out, bytes);
        scales = (most * self.d).next_multiple_of(256);
        ids = (scales + most * self.d / 32 * 4).next_multiple_of(256);
        out = (ids + most * self.used * 4).next_multiple_of(256);
        bytes = out + most * self.used * self.d * 4;
        Exchange { most, values: 0, scales, ids, out, bytes }
    }

    /// Compute the outputs for the first `t` tokens in `block`.
    ///
    /// # Safety
    /// `block` must have the `bytes` of `at`, and nobody else may use it meanwhile.
    pub unsafe fn run(&self, layer: &Layer, block: *mut u8, at: &Exchange, t: usize) {
        let (d, hidden, used) = (self.d, self.hidden, self.used);
        assert!(t <= at.most);
        // SAFETY: the parts of the block do not overlap, and all of it belongs to this call
        let (values, scales, ids, out) = unsafe {
            (
                std::slice::from_raw_parts(block.add(at.values).cast::<i8>(), t * d),
                std::slice::from_raw_parts(block.add(at.scales).cast::<f32>(), t * d / 32),
                std::slice::from_raw_parts(block.add(at.ids).cast::<i32>(), t * used),
                Out(block.add(at.out).cast::<f32>()),
            )
        };
        let ids: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        assert!(ids.iter().all(|&e| e < self.n_expert), "there is no such expert");
        let x: Vec<Activations> =
            values.chunks_exact(d).zip(scales.chunks_exact(d / 32)).map(|(v, s)| Activations::new(v, s)).collect();
        let n = self.pool.threads();

        // first the hidden values, 32 of one expert at a time
        let (mut h, mut h_scales) = (vec![0i8; t * used * hidden], vec![0f32; t * used * hidden / 32]);
        let (h_out, h_scales_out) = (Out(h.as_mut_ptr()), Out(h_scales.as_mut_ptr()));
        let groups = h_scales.len();
        self.pool.run(&|thread| {
            for g in thread * groups / n..(thread + 1) * groups / n {
                let (slot, group) = (g / (hidden / 32), g % (hidden / 32));
                let (e, x) = (ids[slot], &x[slot / used]);
                let values: [f32; 32] = std::array::from_fn(|i| {
                    let gate = layer.gate.dot(e, 32 * group + i, x);
                    gate / (1.0 + (-gate).exp()) * layer.up.dot(e, 32 * group + i, x)
                });
                let scale = values.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                // SAFETY: each group belongs to one thread
                unsafe {
                    for (i, v) in values.iter().enumerate() {
                        h_out.write(32 * g + i, if scale == 0.0 { 0 } else { (v / scale).round() as i8 });
                    }
                    h_scales_out.write(g, scale);
                }
            }
        });

        // then the outputs, each thread a range of the rows of every expert
        let x: Vec<Activations> = h
            .chunks_exact(hidden)
            .zip(h_scales.chunks_exact(hidden / 32))
            .map(|(v, s)| Activations::new(v, s))
            .collect();
        self.pool.run(&|thread| {
            for (slot, x) in x.iter().enumerate() {
                for i in thread * d / n..(thread + 1) * d / n {
                    // SAFETY: each row belongs to one thread
                    unsafe { out.write(slot * d + i, layer.down.dot(ids[slot], i, x)) };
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
        let (d, hidden, n_expert, used, t) = (256, 512, 5, 2, 3);
        // each expert's gate rows, then its up rows
        let gate_up = random_rows(Q4_K, d, n_expert * 2 * hidden, 1);
        let down = random_rows(Q8_0, hidden, n_expert * d, 2);
        let rows = |data: &[u8], fmt, k| unsafe { Rows::new(data.as_ptr(), fmt, k, data.len() / row_bytes(fmt, k)) };
        let gate = Projection { rows: rows(&gate_up, Q4_K, d), first: 0, step: 2 * hidden };
        let layer = Layer {
            gate,
            up: Projection { first: hidden, ..gate },
            down: Projection { rows: rows(&down, Q8_0, hidden), first: 0, step: d },
        };
        let x: Vec<f32> = (0..t * d).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let (values, scales) = quant_q8_1(&x);
        let ids = [4, 0, 2, 3, 1, 4];

        let product = |data: &[u8], fmt, row: usize, x: &[f32]| -> f32 {
            let size = row_bytes(fmt, x.len());
            dequant_row(fmt, &data[row * size..], x.len()).iter().zip(x).map(|(w, x)| w * x).sum()
        };
        let q8 = |x: &[f32]| -> Vec<f32> {
            let (values, scales) = quant_q8_1(x);
            values.iter().enumerate().map(|(i, &v)| f32::from(v) * scales[i / 32]).collect()
        };
        let mut want = Vec::new();
        for (slot, e) in ids.into_iter().enumerate() {
            let x = q8(&x[slot / used * d..][..d]);
            let h: Vec<f32> = (0..hidden)
                .map(|i| {
                    let gate = product(&gate_up, Q4_K, e * 2 * hidden + i, &x);
                    gate / (1.0 + (-gate).exp()) * product(&gate_up, Q4_K, e * 2 * hidden + hidden + i, &x)
                })
                .collect();
            let h = q8(&h);
            want.extend((0..d).map(|i| product(&down, Q8_0, e * d + i, &h)));
        }

        for threads in [1, 3] {
            let experts = Experts { pool: Pool::new(threads), d, hidden, n_expert, used };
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
        }
    }
}
