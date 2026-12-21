//! The kernels against plain CPU code, and the engine against itself on a tiny model. These need an NVIDIA GPU.

mod kernels;
mod tiny;

use monopoly_core::Sampling;
use monopoly_core::codecs::{dequant_row, quant_q8_1, row_bytes};

use crate::engine::{Engine, Options};
use crate::pass::Pending;
use crate::state::Scratch;
use tiny::{D, FUSED, Formats, HC, PLAIN, RANK, TinyFile, VOCAB};

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15);
    let mut uniform = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform()).collect()
}

/// Largest difference relative to the largest value.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let differences = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, |m: f32, d| if d.is_nan() || m.is_nan() { f32::NAN } else { m.max(d) }) / size
}

#[track_caller]
fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let e = error(got, want);
    assert!(e <= tolerance, "{what}: error {e:.1e}, more than {tolerance:.0e}");
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn engine(file: &TinyFile, chunk: usize, record: bool) -> Engine {
    let options = Options { context: Some(256), chunk, record, ..Options::default() };
    Engine::load(file.open(), &options, &mut |_, _| ()).unwrap()
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * i * 7 + 13 * i + 5) % VOCAB as u32).collect()
}

#[test]
fn steps_and_chunks_agree() {
    for formats in [FUSED, PLAIN] {
        let file = TinyFile::new(formats);
        // across the position where attention starts to choose its cells, which is 20
        let tokens = prompt(75);
        let mut e = engine(&file, 64, true);
        let mut steps = Vec::new();
        for &t in &tokens {
            e.step(t).unwrap();
            steps.extend(e.logits().unwrap());
        }
        for chunk in [2, 7, 64] {
            let mut e = engine(&file, chunk, true);
            let batch = e.prefill_logits(&tokens).unwrap();
            for (t, (got, want)) in batch.chunks(VOCAB).zip(steps.chunks(VOCAB)).enumerate() {
                close(&format!("chunks of {chunk}, token {t}"), got, want, 0.05);
            }
            e.reset().unwrap();
            e.prefill(&tokens).unwrap();
            close(&format!("chunks of {chunk}"), &e.logits().unwrap(), &steps[74 * VOCAB..], 0.05);
        }
    }
}

#[test]
fn recorded_steps_are_the_same_steps() {
    let file = TinyFile::new(FUSED);
    let (mut recorded, mut launched) = (engine(&file, 64, true), engine(&file, 64, false));
    let mut token = 3;
    for _ in 0..40 {
        recorded.step(token).unwrap();
        launched.step(token).unwrap();
        assert!(recorded.logits().unwrap() == launched.logits().unwrap());
        token = recorded.best().unwrap();
        assert_eq!(token, launched.best().unwrap());
    }
}

#[test]
fn a_reset_forgets_everything() {
    let file = TinyFile::new(FUSED);
    let mut e = engine(&file, 64, true);
    let run = |e: &mut Engine| {
        e.prefill(&prompt(30)).unwrap();
        let mut token = e.best().unwrap();
        for _ in 0..5 {
            e.step(token).unwrap();
            token = e.best().unwrap();
        }
        e.logits().unwrap()
    };
    let first = run(&mut e);
    e.reset().unwrap();
    assert!(e.tokens().is_empty());
    assert!(first == run(&mut e));
}

#[test]
fn a_chosen_token_is_the_next_input() {
    let file = TinyFile::new(FUSED);
    let (mut e, mut fed) = (engine(&file, 64, true), engine(&file, 64, true));
    let sampling = Sampling { temperature: 1.5, seed: 7, ..Sampling::GREEDY };
    let mut token = 3;
    for draw in 0..12 {
        e.step(token).unwrap();
        // the token the draw left on the GPU, against the same token written there
        fed.staged = None;
        fed.step(token).unwrap();
        assert!(e.logits().unwrap() == fed.logits().unwrap(), "step {draw}");
        token = e.choose(&sampling, &[], draw).unwrap();
    }
    // a token other than the chosen one
    e.step(token ^ 1).unwrap();
    fed.staged = None;
    fed.step(token ^ 1).unwrap();
    assert!(e.logits().unwrap() == fed.logits().unwrap());
}

#[test]
fn the_context_is_a_limit() {
    let file = TinyFile::new(FUSED);
    let mut e = engine(&file, 64, true);
    assert_eq!(e.context(), 256);
    assert!(e.prefill(&prompt(257)).is_err() && e.prefill(&[]).is_err() && e.step(VOCAB as u32).is_err());
    e.prefill(&prompt(255)).unwrap();
    e.step(1).unwrap();
    assert!(e.step(1).is_err());
}

/// W x for the rows of a tensor, with `x` quantized as the GPU does it.
fn product(e: &Engine, name: &str, x: &[f32]) -> Vec<f32> {
    let model = e.model();
    let t = model.require(name).unwrap();
    let (q, scales) = quant_q8_1(x);
    let x: Vec<f32> = q.iter().enumerate().map(|(i, &q)| q as f32 * scales[i / 32]).collect();
    model
        .data(t)
        .chunks(row_bytes(t.ty.id(), x.len()))
        .map(|row| dequant_row(t.ty.id(), row, x.len()).iter().zip(&x).map(|(a, b)| a * b).sum())
        .collect()
}

/// The mix for few tokens (fused or not) and for many, with each kind of pending output.
#[test]
fn mixes() {
    let few_and_many = [1usize, 3, 200];
    let formats = |mix| Formats { mix, ..FUSED };
    for fmt in [8u32, 12, 13, 14, 23, 2] {
        let file = TinyFile::new(formats(fmt));
        let e = engine(&file, 64, true);
        let c = e.config();
        let norm = e.model().require("blk.0.hc_attn_norm.weight").unwrap();
        let norm = dequant_row(0, e.model().data(norm), HC * D);
        for t in few_and_many {
            let b = Scratch::new(e.gpu(), c, 256, t.max(2)).unwrap();
            let pass = e.pass(&b, t, None);
            let used = c.n_expert_used;
            let (h, y, inject) = (noise(t * HC * D, 1), noise(t * D, 2), noise(t * HC, 3));
            let (experts, shares) = (noise(t * (used + 1) * D, 4), noise(t * used, 5));
            let router = noise(t * (c.n_expert + 1), 6);
            for pending in [Pending::None, Pending::Output, Pending::Experts] {
                let what = format!("format {fmt}, {t} tokens, {pending:?}");
                let gpu = e.gpu();
                for (buf, values) in [
                    (&b.h, &h),
                    (&b.y, &y),
                    (&b.inject, &inject),
                    (&b.experts, &experts),
                    (&b.shares, &shares),
                    (&b.router, &router),
                ] {
                    gpu.write(buf.ptr, values).unwrap();
                }
                pass.mix(&e.weights.layers[0].mix_mixer, 0, t, pending, true).unwrap();
                let got_x: Vec<f32> = gpu.read(b.x.ptr, t * D).unwrap();
                let got_h: Vec<f32> = gpu.read(b.h.ptr, t * HC * D).unwrap();
                let got_inject: Vec<f32> = gpu.read(b.inject.ptr, t * HC).unwrap();
                let got_q: Vec<i8> = gpu.read(b.q8.values.ptr, t * D).unwrap();
                // the first, a middle and the last token
                for i in [0, t / 2, t - 1] {
                    let output: Vec<f32> = match pending {
                        Pending::None => vec![0.0; D],
                        Pending::Output => y[i * D..(i + 1) * D].to_vec(),
                        Pending::Experts => (0..D)
                            .map(|j| {
                                let slot = |s: usize| shares[i * used + s] * experts[(i * used + s) * D + j];
                                let gate = sigmoid(router[i * (c.n_expert + 1) + c.n_expert]);
                                (0..used).map(slot).sum::<f32>() + gate * experts[(t * used + i) * D + j]
                            })
                            .collect(),
                    };
                    let mut streams = h[i * HC * D..(i + 1) * HC * D].to_vec();
                    let mut normed = Vec::new();
                    for (s, stream) in streams.chunks_mut(D).enumerate() {
                        let weight = 2.0 * sigmoid(inject[i * HC + s]);
                        stream.iter_mut().zip(&output).for_each(|(h, y)| *h += y * weight);
                        let rms = (stream.iter().map(|v| v * v).sum::<f32>() / D as f32 + c.rms_eps).sqrt();
                        normed.extend(stream.iter().zip(&norm[s * D..]).map(|(v, w)| v / rms * w));
                    }
                    let down = product(&e, "blk.0.hc_attn_down_inject.weight", &normed);
                    let low: Vec<f32> = down[..RANK].iter().map(|v| silu(v / HC as f32)).collect();
                    let next_inject: Vec<f32> = down[RANK..].iter().map(|v| v / HC as f32).collect();
                    let gate = product(&e, "blk.0.hc_attn_up.weight", &low);
                    let x: Vec<f32> = (0..D)
                        .map(|j| (0..HC).map(|s| normed[s * D + j] * sigmoid(gate[s * D + j])).sum::<f32>() / HC as f32)
                        .collect();
                    close(&format!("{what}: streams"), &got_h[i * HC * D..(i + 1) * HC * D], &streams, 1e-6);
                    // an activation next to a rounding boundary can fall on the other side
                    close(&format!("{what}: inject"), &got_inject[i * HC..(i + 1) * HC], &next_inject, 0.02);
                    close(&format!("{what}: x"), &got_x[i * D..(i + 1) * D], &x, 0.02);
                    let (q, _) = quant_q8_1(&got_x[i * D..(i + 1) * D]);
                    let off = q.iter().zip(&got_q[i * D..]).map(|(a, b)| (a - b).abs()).max().unwrap();
                    assert!(off <= 1, "{what}: quantized x");
                }
            }
        }
    }
}
