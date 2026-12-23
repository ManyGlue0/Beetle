//! The family's kernels against plain arithmetic.

use monopoly_core::sampling::Rng;
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{Gpu, Limits, args};

const KEYS: usize = 128;
const VALUES: usize = 64;
const EPS: f32 = 1e-6;

fn noise(n: usize, seed: u64, size: f64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| ((rng.uniform() * 2.0 - 1.0) * size) as f32).collect()
}

fn gpu() -> Gpu {
    monopoly_mistral::gpu(Limits::default()).unwrap()
}

fn close(what: &str, got: &[f32], want: &[f32], most: f32) {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (got, want)) in got.iter().zip(want).enumerate() {
        assert!((got - want).abs() <= most * size, "{what} {i}: {got}, not {want}");
    }
}

/// What q8 rows stand for.
fn floats(gpu: &Gpu, q: &Q8Buf, first: usize, n: usize) -> Vec<f32> {
    let values: Vec<i8> = gpu.read(q.q8().at(first).values, n).unwrap();
    let scales: Vec<f32> = gpu.read(q.q8().at(first).scales, n / 32).unwrap();
    values.iter().enumerate().map(|(i, &v)| f32::from(v) * scales[i / 32]).collect()
}

/// A DeltaNet over some tokens: what it is made of, and its state.
struct Net {
    h: usize,
    conv: usize,
    conv_w: Vec<f32>,
    decay: [Vec<f32>; 2],
    least: f32,
    norm: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
}

impl Net {
    fn channels(&self) -> usize {
        self.h * (4 * KEYS + 3 * VALUES)
    }

    /// The output for a token.
    fn next(&mut self, row: &[f32]) -> Vec<f32> {
        let (h, c, k) = (self.h, self.channels(), self.conv);
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        self.history.extend_from_slice(&row[..c]);
        let of = |i: usize| silu((0..k).map(|j| self.conv_w[i * k + j] * self.history[j * c + i]).sum());
        let conv: Vec<f32> = (0..c).map(of).collect();
        self.history.drain(..c);
        let (gate, rates) = row[c..].split_at(h * VALUES);
        let mut out = Vec::new();
        for head in 0..h {
            let unit = |i: usize| -> Vec<f32> {
                let v = &conv[(i * h + head) * KEYS..][..KEYS];
                let length = (v.iter().map(|v| v * v).sum::<f32>() + EPS).sqrt();
                v.iter().map(|v| v / length).collect()
            };
            let state = &mut self.state[head * KEYS * VALUES..][..KEYS * VALUES];
            let rate = (1.0 + (rates[3 * h + head] + self.decay[1][head]).exp()).ln() * self.decay[0][head];
            let decay = rate.max(self.least).min(0.0).exp();
            state.iter_mut().for_each(|s| *s *= decay);
            let read = |state: &[f32], key: &[f32], j: usize| -> f32 {
                key.iter().enumerate().map(|(i, k)| k * state[i * VALUES + j]).sum()
            };
            for u in 0..3 {
                let (key, share) = (unit(1 + u), sigmoid(rates[u * h + head]));
                let values = &conv[4 * h * KEYS + (u * h + head) * VALUES..][..VALUES];
                for j in 0..VALUES {
                    let d = share * (values[j] - read(state, &key, j));
                    (0..KEYS).for_each(|i| state[i * VALUES + j] += key[i] * d);
                }
            }
            let query = unit(0);
            let gated = |j: usize| read(state, &query, j) / (KEYS as f32).sqrt() * silu(gate[head * VALUES + j]);
            let o: Vec<f32> = (0..VALUES).map(gated).collect();
            let rms = (o.iter().map(|v| v * v).sum::<f32>() / VALUES as f32 + EPS).sqrt();
            out.extend(o.iter().zip(&self.norm[head * VALUES..]).map(|(o, w)| o / rms * w));
        }
        out
    }
}

#[test]
fn delta_net_of_one_token_and_of_several() {
    let gpu = gpu();
    let (h, conv, t) = (6, 4, 5);
    for least in [-0.3, -5.0] {
        let mut net = Net {
            h,
            conv,
            conv_w: Vec::new(),
            decay: [noise(h, 3, 0.5).iter().map(|v| -v.abs()).collect(), noise(h, 4, 1.0)],
            least,
            norm: noise(h * VALUES, 5, 2.0),
            history: Vec::new(),
            state: noise(h * KEYS * VALUES, 7, 0.3),
        };
        let c = net.channels();
        (net.conv_w, net.history) = (noise(c * conv, 1, 1.0), noise(c * (conv - 1), 2, 1.0));
        let stride = c + h * (VALUES + 4);
        let rows = noise(t * stride, 8, 2.0);
        let on = |v: &[f32]| gpu.upload(v).unwrap();
        let (conv_w, rates, bias, norm) = (on(&net.conv_w), on(&net.decay[0]), on(&net.decay[1]), on(&net.norm));
        let (raw, q) = (on(&rows), Q8Buf::new(&gpu, t * h * VALUES).unwrap());
        let start = [on(&net.history), on(&net.state)];
        let all = [on(&net.history), on(&net.state)];

        let (one, many) = (q.q8(), Q8Buf::new(&gpu, t * h * VALUES).unwrap());
        for i in 0..t {
            let to = one.at(i * h * VALUES);
            gpu.launch("ms_delta_one", h, 256, args![
                raw.ptr + (i * stride * 4) as u64, c as i32, start[0].ptr, conv_w.ptr, conv as i32, bias.ptr, rates.ptr,
                least, start[1].ptr, norm.ptr, to.values, to.scales, EPS, EPS,
            ])
            .unwrap();
        }

        let floats_of = |n: usize| gpu.alloc(n * 4).unwrap();
        let (mixed, grams, out) = (floats_of(t * c), floats_of(t * h * 6), floats_of(t * h * VALUES));
        let slots = floats_of(t * h * KEYS * VALUES);
        gpu.launch("qw_conv", (c.div_ceil(256), t), 256, args![
            raw.ptr, stride as i32, all[0].ptr, conv_w.ptr, mixed.ptr, c as i32, c as i32, conv as i32, 1,
        ])
        .unwrap();
        gpu.launch("ms_delta_norm", (h, t), KEYS, args![mixed.ptr, c as i32, grams.ptr, EPS]).unwrap();
        gpu.launch("ms_delta", (h, 2, 1), KEYS, args![
            mixed.ptr, c as i32, grams.ptr, raw.ptr + ((c + h * VALUES) * 4) as u64, stride as i32, bias.ptr, rates.ptr,
            least, all[1].ptr, 0i64, 0u64, out.ptr, t as i32, slots.ptr, t as i32 - 1,
        ])
        .unwrap();
        gpu.launch("ms_delta_out", (h, t), VALUES, args![
            out.ptr, raw.ptr + (c * 4) as u64, stride as i32, norm.ptr, many.q8().values, many.q8().scales, EPS,
        ])
        .unwrap();

        for (i, row) in rows.chunks(stride).enumerate() {
            let want = net.next(row);
            // half a step of q8 is 0.4% of the largest of 32 values
            for (what, q) in [("one token", &q), ("several", &many)] {
                let got = floats(&gpu, q, i * h * VALUES, h * VALUES);
                close(&format!("{what}: token {i}, value"), &got, &want, 6e-3);
            }
            if i + 1 < t {
                let size = h * KEYS * VALUES;
                let kept: Vec<f32> = gpu.read(slots.ptr + (i * size * 4) as u64, size).unwrap();
                close("a kept state", &kept, &net.state, 1e-5);
            }
        }
        for [_, state] in [&start, &all] {
            close("the state", &gpu.read::<f32>(state.ptr, net.state.len()).unwrap(), &net.state, 1e-5);
        }
        assert_eq!(gpu.read::<f32>(start[0].ptr, net.history.len()).unwrap(), net.history);
    }
}

#[test]
fn streams_between_blocks() {
    let gpu = gpu();
    let t = 3;
    // fewer and more values than a block has threads
    for d in [384, 1024, 3072] {
        let [h, y, more] = [1, 2, 3].map(|seed| noise(t * d, seed, 2.0));
        let (streams, table) = (noise(t * 3 * d, 4, 2.0), noise(18, 5, 1.0));
        let norms = [6, 7].map(|seed| noise(d, seed, 1.0));
        let on = |v: &[f32]| gpu.upload(v).unwrap();
        for (output, with_more, readers) in [(false, false, 2), (true, false, 1), (true, true, 2), (true, true, 0)] {
            let (hb, yb, mb, sb, tb) = (on(&h), on(&y), on(&more), on(&streams), on(&table));
            let to = [0, 1].map(|i| (gpu.alloc(t * d * 4).unwrap(), Q8Buf::new(&gpu, t * d).unwrap(), on(&norms[i])));
            let reader = |i: usize| -> monopoly_mistral::Reader {
                let (x, q, w) = &to[i];
                if i < readers { monopoly_mistral::Reader::new(w, x.ptr, q.q8()) } else { Default::default() }
            };
            let [y_ptr, more_ptr] = [(output, yb.ptr), (with_more, mb.ptr)].map(|(on, ptr)| if on { ptr } else { 0 });
            gpu.launch("ms_turn", t, 1024, args![
                hb.ptr, y_ptr, more_ptr, sb.ptr, tb.ptr, reader(0), reader(1), d as i32, EPS,
            ])
            .unwrap();

            let mut want = Vec::new();
            for i in 0..t * d {
                let old = |j: usize| streams[(i / d * 3 + j) * d + i % d];
                let added = y[i] + if with_more { more[i] } else { 0.0 };
                want.push([0, 1, 2].map(|k| match output {
                    true => (0..3).map(|j| table[3 * k + j] * old(j)).sum::<f32>() + table[9 + k] * added,
                    false => h[i],
                }));
            }
            let got: Vec<f32> = gpu.read(sb.ptr, 3 * t * d).unwrap();
            let all: Vec<f32> = (0..3 * t * d).map(|i| want[i / d / 3 * d + i % d][i / d % 3]).collect();
            close("streams", &got, &all, 1e-6);
            let read = |i: usize| -> Vec<f32> {
                want.iter().map(|s| (0..3).map(|k| table[12 + 3 * i + k] * s[k]).sum()).collect()
            };
            if readers == 0 {
                close("the mix", &gpu.read::<f32>(hb.ptr, t * d).unwrap(), &read(0), 1e-6);
            }
            for i in 0..readers {
                let normed = |row: &[f32]| -> Vec<f32> {
                    let rms = (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + EPS).sqrt();
                    row.iter().zip(&norms[i]).map(|(v, w)| v / rms * w).collect()
                };
                let want: Vec<f32> = read(i).chunks(d).flat_map(normed).collect();
                close("a reader's values", &gpu.read::<f32>(to[i].0.ptr, t * d).unwrap(), &want, 1e-5);
                close("a reader's rounded values", &floats(&gpu, &to[i].1, 0, t * d), &want, 5e-3);
            }
        }
    }
}

/// The positions with the highest scores, the earlier ones among equals, in order.
#[test]
fn positions_with_the_highest_scores() {
    let gpu = gpu();
    let (cells, top, tokens) = (6000, 700, 3);
    let mut scores = noise(tokens * cells, 9, 3.0);
    // many equal ones, as the scores of positions that no head likes are 0
    scores.iter_mut().enumerate().filter(|(i, _)| i % 3 != 0).for_each(|(_, v)| *v = 0.0);
    scores[..cells].iter_mut().for_each(|v| *v = v.max(0.0));
    scores[cells + 5] = 1e9;
    let on = gpu.upload(&scores).unwrap();
    let [list, count] = [tokens * top, tokens].map(|n| gpu.alloc(n * 4).unwrap());
    for position in [400i32, 698, 699, 5000] {
        let at = gpu.upload(&[position]).unwrap();
        gpu.launch("ms_index_pick", tokens, 1024, args![
            on.ptr, cells as i32, at.ptr, 0u64, cells as i32, 0, top as i32, list.ptr, count.ptr,
        ])
        .unwrap();
        let counts: Vec<i32> = gpu.read(count.ptr, tokens).unwrap();
        for t in 0..tokens {
            let n = position as usize + t + 1;
            let row = &scores[t * cells..][..n];
            let mut want: Vec<i32> = (0..n as i32).collect();
            want.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            want.truncate(top);
            want.sort();
            assert_eq!(counts[t] as usize, want.len());
            let got: Vec<i32> = gpu.read(list.ptr + (t * top * 4) as u64, want.len()).unwrap();
            assert!(got == want, "position {position}, token {t}");
        }
    }
}
