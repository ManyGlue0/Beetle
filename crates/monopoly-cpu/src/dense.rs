//! Feed-forward blocks without experts: from the activations of some tokens to the output for each. Every row of the
//! weights is read from RAM once for all tokens, so a few of them take little longer than one.

use std::ops::Range;

use crate::dot::{Activations, Rows};
use crate::experts::Out;
use crate::gating::Gating;
use crate::pool::Pool;

/// `down(act(gate x) * up x)`, or `down(act(up x))` without a gate.
#[derive(Clone, Debug)]
pub struct Dense {
    pub gate: Option<Rows>,
    pub up: Rows,
    pub down: Rows,
    pub gating: Gating,
    /// What an adapter adds to the products of gate, up and down.
    pub changes: [Vec<Change>; 3],
}

/// scale * B (A x).
#[derive(Clone, Debug)]
pub struct Change {
    pub rank: usize,
    pub scale: f32,
    /// `rank` rows, and as many rows of `rank` values as the matrix has.
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// Where the values of up to `most` tokens are in a block of memory that the GPU also uses.
#[derive(Clone, Copy, Debug)]
pub struct DenseExchange {
    pub most: usize,
    /// The activations: int8 values, `d` of each token, and an f32 scale for every 32.
    pub values: usize,
    pub scales: usize,
    /// The activations before they were rounded, f32, if gate or up are floats.
    pub floats: Option<usize>,
    /// The outputs, f32: `d` values for each token.
    pub out: usize,
    pub bytes: usize,
}

impl DenseExchange {
    /// For `d` values of each token.
    fn new(most: usize, d: usize, floats: bool) -> Self {
        let scales = (most * d).next_multiple_of(32);
        let end = (scales + most * d / 32 * 4).next_multiple_of(32);
        let out = if floats { end + most * d * 4 } else { end };
        Self { most, values: 0, scales, floats: floats.then_some(end), out, bytes: out + most * d * 4 }
    }
}

/// Hidden values with a scale of their own.
const GROUP: usize = 32;
/// Rows that a thread takes at once.
const ROWS: usize = 128;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    x.zip(y).for_each(|(a, b)| (0..8).for_each(|i| sums[i] += a[i] * b[i]));
    sums.iter().sum::<f32>() + rest
}

/// The rows of a matrix with what is added to its products, for some tokens.
struct Product<'a> {
    rows: &'a Rows,
    x: &'a [Activations],
    changes: &'a [Change],
    /// A x for each change and token.
    inner: Vec<Vec<f32>>,
}

impl<'a> Product<'a> {
    /// `values`, `scales`: the same activations as in `x`.
    fn new(pool: &Pool, rows: &'a Rows, x: &'a [Activations], changes: &'a [Change], q8: (&[i8], &[f32])) -> Self {
        let mut inner = vec![Vec::new(); changes.len() * x.len()];
        if !changes.is_empty() {
            let k = rows.k();
            let out = Out(inner.as_mut_ptr());
            pool.share(changes.len() * x.len(), 1, &|range| {
                for i in range {
                    let (change, token) = (&changes[i / x.len()], i % x.len());
                    let (values, scales) = (&q8.0[token * k..][..k], &q8.1[token * k / 32..][..k / 32]);
                    let x: Vec<f32> = values.iter().enumerate().map(|(i, &v)| f32::from(v) * scales[i / 32]).collect();
                    let y = change.a.chunks_exact(k).map(|a| change.scale * dot(a, &x)).collect();
                    // SAFETY: each place belongs to one piece, and holds an empty vector
                    unsafe { out.write(i, y) };
                }
            });
        }
        Self { rows, x, changes, inner }
    }

    /// The products of a row, one for each token.
    fn row(&self, row: usize, y: &mut [f32]) {
        self.rows.dots(row, self.x, y);
        for (c, change) in self.changes.iter().enumerate() {
            let b = &change.b[row * change.rank..][..change.rank];
            y.iter_mut().zip(&self.inner[c * self.x.len()..]).for_each(|(y, inner)| *y += dot(b, inner));
        }
    }
}

impl Dense {
    /// Room for up to `most` tokens.
    pub fn exchange(&self, most: usize) -> DenseExchange {
        DenseExchange::new(most, self.up.k(), self.gate.iter().chain([&self.up]).any(Rows::is_float))
    }

    /// Compute the outputs for the first `t` tokens in `block`.
    ///
    /// # Safety
    /// `block` must have the `bytes` of `at`, and nobody else may use it meanwhile.
    pub unsafe fn run(&self, pool: &Pool, block: *mut u8, at: &DenseExchange, t: usize) {
        let (d, hidden) = (self.up.k(), self.down.k());
        assert!((1..=at.most).contains(&t) && self.down.n() == d);
        assert!(self.up.n() == hidden && self.gate.is_some() == self.gating.is_gated());
        assert!(self.gate.iter().all(|gate| gate.n() == hidden && gate.same_activations(&self.up)));
        assert_eq!(self.gating.group(), GROUP);
        // SAFETY: the parts of the block do not overlap, and all of it belongs to this call
        let (values, scales, floats, out) = unsafe {
            (
                std::slice::from_raw_parts(block.add(at.values).cast::<i8>(), t * d),
                std::slice::from_raw_parts(block.add(at.scales).cast::<f32>(), t * d / 32),
                at.floats.map(|at| std::slice::from_raw_parts(block.add(at).cast::<f32>(), t * d)),
                Out(block.add(at.out).cast::<f32>()),
            )
        };
        let activations = |rows: &Rows, values: &[i8], scales: &[f32], floats: Option<&[f32]>| -> Vec<Activations> {
            let k = rows.k();
            let one = |token: usize| {
                let x = rows.activations(&values[token * k..][..k], &scales[token * k / 32..][..k / 32]);
                match floats {
                    Some(floats) => x.with(&floats[token * k..][..k]),
                    None => x,
                }
            };
            (0..t).map(one).collect()
        };
        let x = activations(&self.up, values, scales, floats);
        let product = |rows, i: usize| Product::new(pool, rows, &x, &self.changes[i], (values, scales));
        let (gate, up) = (self.gate.as_ref().map(|gate| product(gate, 0)), product(&self.up, 1));

        let (mut h, mut h_scales) = (vec![0i8; t * hidden], vec![0f32; t * hidden / GROUP]);
        let mut h_floats = vec![0f32; if self.down.is_float() { t * hidden } else { 0 }];
        let (h_out, h_scales_out) = (Out(h.as_mut_ptr()), Out(h_scales.as_mut_ptr()));
        let h_floats_out = (!h_floats.is_empty()).then_some(Out(h_floats.as_mut_ptr()));
        pool.share(hidden / GROUP, ROWS / GROUP, &|groups: Range<usize>| {
            let (mut gates, mut values) = (vec![[0f32; GROUP]; t], vec![[0f32; GROUP]; t]);
            let mut row = vec![0f32; t];
            for g in groups {
                for i in 0..GROUP {
                    if let Some(gate) = &gate {
                        gate.row(g * GROUP + i, &mut row);
                        gates.iter_mut().zip(&row).for_each(|(gates, &v)| gates[i] = v);
                    }
                    up.row(g * GROUP + i, &mut row);
                    values.iter_mut().zip(&row).for_each(|(values, &v)| values[i] = v);
                }
                for (token, (gates, values)) in gates.iter().zip(&mut values).enumerate() {
                    self.gating.hidden(gates, values);
                    let first = token * hidden + g * GROUP;
                    // SAFETY: each group belongs to one piece
                    unsafe {
                        h_scales_out.write(first / GROUP, self.gating.quantize(values, h_out.part(first, GROUP)));
                        if let Some(out) = &h_floats_out {
                            out.part(first, GROUP).copy_from_slice(values);
                        }
                    }
                }
            }
        });

        let x = activations(&self.down, &h, &h_scales, (!h_floats.is_empty()).then_some(&h_floats[..]));
        let down = Product::new(pool, &self.down, &x, &self.changes[2], (&h, &h_scales));
        pool.share(d, ROWS, &|rows: Range<usize>| {
            let mut y = vec![0f32; t];
            for row in rows {
                down.row(row, &mut y);
                // SAFETY: each row belongs to one piece
                y.iter().enumerate().for_each(|(token, &y)| unsafe { out.write(token * d + row, y) });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monopoly_core::codecs::{Q4_K, Q8_0, dequant_row, quant_q8_1, random_rows, row_bytes};

    /// `cargo test --release -p monopoly-cpu speed -- --ignored --nocapture`; THREADS and TOKENS are lists,
    /// and FORMAT is the number of one.
    #[test]
    #[ignore = "measures the speed of large blocks"]
    fn speed_of_blocks() {
        let list = |name: &str, default: &str| -> Vec<usize> {
            let text = std::env::var(name).unwrap_or(default.into());
            text.split(',').map(|n| n.parse().unwrap()).collect()
        };
        let (d, hidden, blocks, fmt) = (5376, 14336, 6, list("FORMAT", "12")[0] as u32);
        // some rows again and again, in memory of their own
        let rows = |k: usize, n: usize| -> Vec<u8> { random_rows(fmt, k, 64, 1).repeat(n / 64) };
        let weights: Vec<_> = (0..blocks).map(|_| [rows(d, hidden), rows(d, hidden), rows(hidden, d)]).collect();
        let bytes: usize = weights[0].iter().map(Vec::len).sum();
        let of = |data: &[u8], k| unsafe { Rows::new(data.as_ptr(), fmt, k, data.len() / row_bytes(fmt, k)) };
        let blocks = weights.iter().map(|[gate, up, down]| Dense {
            gate: Some(of(gate, d)),
            up: of(up, d),
            down: of(down, hidden),
            gating: Gating::Silu,
            changes: Default::default(),
        });
        let blocks: Vec<Dense> = blocks.collect();
        let (mut values, threads) = (Vec::<u64>::new(), crate::threads().to_string());
        for threads in list("THREADS", &threads) {
            let pool = Pool::new(threads);
            for t in list("TOKENS", "1,2,4,8,16,24,32") {
                let at = blocks[0].exchange(t);
                values.resize(at.bytes / 8 + 1, 0);
                let (_, scales) = quant_q8_1(&vec![0.5; t * d]);
                let start = std::time::Instant::now();
                for block in blocks.iter().cycle().take(24) {
                    unsafe {
                        let p = values.as_mut_ptr().cast::<u8>();
                        p.write_bytes(3, t * d);
                        p.add(at.scales).cast::<f32>().copy_from(scales.as_ptr(), scales.len());
                        block.run(&pool, p, &at, t);
                    }
                }
                let ms = start.elapsed().as_secs_f64() * 1e3 / 24.0;
                println!("{threads:2} threads {t:2} tokens {ms:7.2} ms {:6.1} GB/s", bytes as f64 / ms / 1e6);
            }
        }
    }

    #[test]
    fn blocks_with_an_adapter_and_without() {
        let (d, hidden, t) = (256, 512, 3);
        let [gate, up] = [1, 2].map(|seed| random_rows(Q4_K, d, hidden, seed));
        let down = random_rows(Q8_0, hidden, d, 3);
        let rows = |data: &[u8], fmt, k| unsafe { Rows::new(data.as_ptr(), fmt, k, data.len() / row_bytes(fmt, k)) };
        let numbers = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| ((i * 37 + i * i * seed) % 101) as f32 / 50.0 - 1.0).collect()
        };
        let change = |k: usize, n: usize, rank: usize, seed: usize| Change {
            rank,
            scale: 0.05,
            a: numbers(rank * k, seed),
            b: numbers(n * rank, seed + 1),
        };
        let (values, scales) = quant_q8_1(&numbers(t * d, 5));
        let rounded: Vec<f32> = values.iter().enumerate().map(|(i, &v)| f32::from(v) * scales[i / 32]).collect();

        let product = |data: &[u8], fmt, changes: &[Change], row: usize, x: &[f32]| -> f32 {
            let weights = dequant_row(fmt, &data[row * row_bytes(fmt, x.len())..], x.len());
            let sum = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let change = |c: &Change| -> f32 {
                let column = |r: usize| c.b[row * c.rank + r] * sum(&c.a[r * x.len()..][..x.len()], x);
                (0..c.rank).map(column).sum::<f32>() * c.scale
            };
            sum(&weights, x) + changes.iter().map(change).sum::<f32>()
        };
        let changed = [vec![change(d, hidden, 5, 3)], vec![], vec![change(hidden, d, 16, 7), change(hidden, d, 1, 9)]];
        for changes in [[vec![], vec![], vec![]], changed] {
            let mut want = Vec::new();
            for x in rounded.chunks_exact(d) {
                let h: Vec<f32> = (0..hidden)
                    .map(|i| {
                        let g = product(&gate, Q4_K, &changes[0], i, x);
                        g / (1.0 + (-g).exp()) * product(&up, Q4_K, &changes[1], i, x)
                    })
                    .collect();
                let (q, s) = quant_q8_1(&h);
                let h: Vec<f32> = q.iter().enumerate().map(|(i, &v)| f32::from(v) * s[i / 32]).collect();
                want.extend((0..d).map(|i| product(&down, Q8_0, &changes[2], i, &h)));
            }
            let (gate, up, down) = (rows(&gate, Q4_K, d), rows(&up, Q4_K, d), rows(&down, Q8_0, hidden));
            let block = Dense { gate: Some(gate), up, down, gating: Gating::Silu, changes };
            let at = block.exchange(4);
            for threads in [1, 3] {
                let mut memory = vec![0f32; at.bytes / 4];
                let p = memory.as_mut_ptr().cast::<u8>();
                unsafe {
                    p.add(at.values).cast::<i8>().copy_from(values.as_ptr(), t * d);
                    p.add(at.scales).cast::<f32>().copy_from(scales.as_ptr(), t * d / 32);
                    block.run(&Pool::new(threads), p, &at, t);
                }
                let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (got, want) in memory[at.out / 4..].iter().zip(&want) {
                    assert!((got - want).abs() < 5e-3 * size, "{got}, not {want}");
                }
            }
        }
    }
}
