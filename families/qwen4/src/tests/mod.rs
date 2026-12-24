//! The kernels against plain CPU code, and the engine against itself on a tiny model. These need an NVIDIA GPU.

mod kernels;
mod tiny;
mod vision;

use beetle_core::Sampling;
use beetle_core::codecs::{dequant_row, quant_q8_1, row_bytes};
use beetle_runtime::{Model, Row};

use crate::engine::{Engine, Options};
use crate::pass::Pending;
use crate::state::Scratch;
use crate::weights::{EXPERTS, expert_bytes};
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

fn options(chunk: usize) -> Options {
    Options { context: Some(256), chunk: Some(chunk), drafts: Some(0), ..Options::default() }
}

fn load(file: &TinyFile, options: Options) -> Engine {
    Engine::load(file.open(), &options, &mut |_, _| ()).unwrap()
}

fn engine(file: &TinyFile, chunk: usize) -> Engine {
    load(file, options(chunk))
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * i * 7 + 13 * i + 5) % VOCAB as u32).collect()
}

fn read(e: &mut Engine, tokens: &[u32]) {
    assert!(e.prefill(0, tokens, &mut |_| true).unwrap());
}

const GREEDY: Row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, aloud: None, most: usize::MAX };

/// `n` tokens after `prompt`, and how many of its tokens did not have to be read.
fn write(e: &mut Engine, row: Row, prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
    let begun = e.begin(row, &prompt.into(), true, &mut |_| true).unwrap().unwrap();
    let mut tokens = vec![begun.token];
    while tokens.len() < n {
        e.decode(&[Row { most: n - tokens.len(), ..row }], &mut |_, token| {
            tokens.push(token);
            true
        })
        .unwrap();
    }
    assert_eq!(tokens.len(), n);
    (tokens, begun.reused)
}

#[test]
fn steps_and_chunks_agree() {
    for formats in [FUSED, PLAIN] {
        let file = TinyFile::new(formats);
        // across the position where attention starts to choose its cells, which is 20
        let tokens = prompt(75);
        let mut e = engine(&file, 64);
        let mut steps = Vec::new();
        for &t in &tokens {
            e.step(0, t).unwrap();
            steps.extend(e.logits().unwrap());
        }
        for chunk in [2, 7, 64] {
            let mut e = engine(&file, chunk);
            let batch = e.prefill_logits(&tokens).unwrap();
            for (t, (got, want)) in batch.chunks(VOCAB).zip(steps.chunks(VOCAB)).enumerate() {
                close(&format!("chunks of {chunk}, token {t}"), got, want, 0.05);
            }
            e.reset(0).unwrap();
            read(&mut e, &tokens);
            close(&format!("chunks of {chunk}"), &e.logits().unwrap(), &steps[74 * VOCAB..], 0.05);
        }
    }
}

#[test]
fn recorded_steps_are_the_same_steps() {
    let file = TinyFile::new(FUSED);
    let mut recorded = engine(&file, 64);
    let mut launched = load(&file, Options { record: false, ..options(64) });
    let mut token = 3;
    for _ in 0..40 {
        recorded.step(0, token).unwrap();
        launched.step(0, token).unwrap();
        assert!(recorded.logits().unwrap() == launched.logits().unwrap());
        token = recorded.best().unwrap();
        assert_eq!(token, launched.best().unwrap());
    }
}

/// With experts on the CPU the results are the same, but for rounding, whichever way a pass gets them.
#[test]
fn experts_on_the_cpu() {
    for formats in [FUSED, PLAIN] {
        let file = TinyFile::new(formats);
        let tokens = prompt(200);
        let layers = engine(&file, 64).config().n_layer;
        let steps = |mut e: Engine| {
            let mut all = Vec::new();
            for &t in &tokens {
                e.step(0, t).unwrap();
                all.extend(e.logits().unwrap());
            }
            all
        };
        let want = steps(engine(&file, 64));
        let experts: usize = (0..layers).map(|l| expert_bytes(engine(&file, 64).model(), l)).sum();
        // room for most of the experts of each layer, or for all
        let room = |quarters| Some(quarters * experts / 4 + (layers << 13));
        for (cpu_layers, recent) in [(1, None), (2, None), (layers, None), (layers, room(3)), (layers, room(4))] {
            let with = |options| Options { cpu_layers: Some(cpu_layers), recent, ..options };
            // rounding can choose another expert for a token whose scores are almost the same
            let got = steps(load(&file, with(options(64))));
            let mut errors: Vec<f32> = got.chunks(VOCAB).zip(want.chunks(VOCAB)).map(|(a, b)| error(a, b)).collect();
            errors.sort_by(f32::total_cmp);
            let (most, worst) = (errors[errors.len() - 3], errors[errors.len() - 1]);
            assert!(most <= 0.03 && worst <= 0.3, "steps, {cpu_layers} layers: errors up to {most}, and {worst}");
            // chunks for the CPU, for the GPU, and a prompt whose last chunk is another kind than the ones before
            for chunk in [7, 50, 64, 150] {
                let what = format!("chunks of {chunk}, {cpu_layers} layers");
                let mut e = load(&file, with(options(chunk)));
                assert_eq!((e.cpu_layers(), e.recent_experts() > 0), (cpu_layers, recent.is_some()));
                read(&mut e, &tokens[..190]);
                close(&what, &e.logits().unwrap(), &want[189 * VOCAB..][..VOCAB], 0.05);
                e.step(0, tokens[190]).unwrap();
                close(&what, &e.logits().unwrap(), &want[190 * VOCAB..][..VOCAB], 0.05);
                // stopped while the experts for the next chunk are on their way
                e.reset(0).unwrap();
                assert!(!e.prefill(0, &tokens, &mut |_| false).unwrap());
                let read = e.tokens(0).len();
                e.step(0, tokens[read]).unwrap();
                close(&what, &e.logits().unwrap(), &want[read * VOCAB..][..VOCAB], 0.05);
                e.check_experts().unwrap();
            }
            let mut e = load(&file, Options { drafts: Some(2), ..with(options(64)) });
            let (text, _) = write(&mut e, GREEDY, &tokens[..40], 30);
            plausible(&format!("drafts, {cpu_layers} layers"), &file, &tokens[..40], &text, 1, None);
        }
    }
}

/// Experts from the disk, with room in VRAM and RAM for fewer than there are.
fn streamed(file: &TinyFile, options: Options) -> Options {
    let e = engine(file, 64);
    let layers = beetle_store::layers(e.model(), &EXPERTS).unwrap();
    let bytes = 24 * layers[0].shape.slot();
    // the store's buffer is rounded up and has a page at its end
    let rounding = e.gpu().vram().charge(1).unwrap() + 4096;
    Options { stream: Some(rounding + bytes), ram: Some(bytes), ..options }
}

/// Where the experts come from does not change a bit.
#[test]
fn experts_from_the_disk() {
    // which has other kernels when it is in VRAM from the start
    const EIGHT: Formats = Formats { gate: 8, up: 8, down: 8, ..FUSED };
    for (formats, tolerance) in [(FUSED, 0.0), (PLAIN, 0.0), (EIGHT, 0.03)] {
        let file = TinyFile::new(formats);
        let tokens = prompt(200);
        for chunk in [7, 64] {
            let mut here = engine(&file, chunk);
            let mut there = load(&file, streamed(&file, options(chunk)));
            let all = 8 * here.config().n_layer;
            assert_eq!(there.disk.as_ref().unwrap().store().capacity().map(|(slots, _)| slots < all), [true; 2]);
            let what = format!("chunks of {chunk}");
            close(&what, &there.prefill_logits(&tokens).unwrap(), &here.prefill_logits(&tokens).unwrap(), tolerance);
            here.reset(0).unwrap();
            there.reset(0).unwrap();
            for &t in &tokens[..60] {
                here.step(0, t).unwrap();
                there.step(0, t).unwrap();
                close(&what, &there.logits().unwrap(), &here.logits().unwrap(), tolerance);
            }
        }
        for drafts in [0, 2] {
            let with = Options { drafts: Some(drafts), ..options(64) };
            let (text, _) = write(&mut load(&file, streamed(&file, with)), GREEDY, &tokens[..40], 30);
            plausible(&format!("{drafts} drafts"), &file, &tokens[..40], &text, 1, None);
        }
    }
}

#[test]
fn a_reset_forgets_everything() {
    let file = TinyFile::new(FUSED);
    let mut e = load(&file, Options { drafts: Some(2), ..options(64) });
    let first = write(&mut e, GREEDY, &prompt(30), 20);
    e.reset(0).unwrap();
    assert!(e.tokens(0).is_empty());
    assert_eq!(first, write(&mut e, GREEDY, &prompt(30), 20));
}

#[test]
fn a_chosen_token_is_the_next_input() {
    let file = TinyFile::new(FUSED);
    let (mut e, mut fed) = (engine(&file, 64), engine(&file, 64));
    let sampling = Sampling { temperature: 1.5, seed: 7, ..Sampling::GREEDY };
    let mut token = 3;
    for step in 0..12 {
        e.step(0, token).unwrap();
        // the token the draw left on the GPU, against the same token written there
        fed.staged = None;
        fed.step(0, token).unwrap();
        assert!(e.logits().unwrap() == fed.logits().unwrap(), "step {step}");
        token = e.choose(0, &sampling, None).unwrap();
    }
    // a token other than the chosen one
    e.step(0, token ^ 1).unwrap();
    fed.staged = None;
    fed.step(0, token ^ 1).unwrap();
    assert!(e.logits().unwrap() == fed.logits().unwrap());
}

#[test]
fn the_context_is_a_limit() {
    let file = TinyFile::new(FUSED);
    let mut e = load(&file, Options { drafts: Some(2), ..options(64) });
    assert_eq!(e.context(), 256);
    let mut fails = |tokens: &[u32]| e.prefill(0, tokens, &mut |_| true).is_err();
    assert!(fails(&prompt(257)) && fails(&[]) && fails(&[VOCAB as u32]));
    // the last token written needs no room
    let (tokens, _) = write(&mut e, GREEDY, &prompt(240), 17);
    assert_eq!((tokens.len(), e.tokens(0).len()), (17, 256));
    assert!(e.decode(&[GREEDY], &mut |_, _| true).is_err());
}

/// A pass over a token and drafts, of which any number can be right, leaves the state of reading the right ones.
#[test]
fn wrong_drafts_leave_no_trace() {
    let n = 3;
    for formats in [FUSED, PLAIN] {
        let file = TinyFile::new(formats);
        let mut e = load(&file, Options { drafts: Some(n), ..options(64) });
        let mut plain = engine(&file, 64);
        // before, across and after the position where attention starts to choose
        for length in [5, 17, 40] {
            let start = prompt(length);
            let (right, _) = write(&mut plain, GREEDY, &start, n + 2);
            for accepted in 0..=n {
                let begun = e.begin(GREEDY, &start[..].into(), false, &mut |_| true).unwrap().unwrap();
                assert_eq!(begun.token, right[0]);
                let mut drafts = right[1..=n].to_vec();
                drafts[accepted..].iter_mut().for_each(|t| *t ^= 1);
                e.start_check(0, &drafts).unwrap();
                let mut got = Vec::new();
                e.decode(&[Row { most: n + 1, ..GREEDY }], &mut |_, token| {
                    got.push(token);
                    got.len() <= accepted
                })
                .unwrap();
                let what = format!("{accepted} right drafts after {length} tokens");
                assert_eq!(got, right[1..accepted + 2], "{what}");
                assert_eq!(e.tokens(0), [&start[..], &right[..=accepted]].concat(), "{what}");
                // the next logits, against a state that never saw a draft
                let next = got[accepted];
                e.step(0, next).unwrap();
                let all = [&start[..], &right[..=accepted], &[next]].concat();
                plain.reset(0).unwrap();
                read(&mut plain, &all);
                close(&what, &e.logits().unwrap(), &plain.logits().unwrap(), 0.05);
            }
        }
    }
}

#[test]
fn drafting_does_not_change_the_text() {
    let file = TinyFile::new(FUSED);
    let want = write(&mut engine(&file, 64), GREEDY, &prompt(30), 60);
    for drafts in [1, 2, 4] {
        for record in [true, false] {
            let mut e = load(&file, Options { drafts: Some(drafts), record, ..options(64) });
            assert_eq!(write(&mut e, GREEDY, &prompt(30), 60), want, "{drafts} drafts");
            assert!(e.drafted(0).drafts >= drafts);
        }
    }
}

/// Check that each of `tokens` was one of the `k` best of the allowed ones, by the logits of single steps after the
/// prompt. Random weights often give two tokens nearly the same logit, and passes of different sizes round differently.
#[track_caller]
fn plausible(what: &str, file: &TinyFile, prompt: &[u32], tokens: &[u32], k: usize, allowed: Option<&[u32]>) {
    let mut e = engine(file, 64);
    read(&mut e, prompt);
    for (i, &token) in tokens.iter().enumerate() {
        let row = e.logits().unwrap();
        e.step(0, token).unwrap();
        let is_allowed = |t: usize| allowed.is_none_or(|a| a[t / 32] >> (t % 32) & 1 == 1);
        assert!(is_allowed(token as usize), "{what}: token {i} is not allowed");
        let mut best: Vec<f32> = (0..VOCAB).filter(|&t| is_allowed(t)).map(|t| row[t]).collect();
        best.sort_by(|a, b| b.total_cmp(a));
        let below = best[k - 1] - row[token as usize];
        assert!(below < 0.03, "{what}: token {i} is {below} below the best {k}");
    }
}

#[test]
fn streams_do_not_mix() {
    let sampling = Sampling { temperature: 0.8, top_k: 3, seed: 5, ..Sampling::GREEDY };
    let allowed = vec![0x0f0f_0f0f; VOCAB / 32];
    let rows = [
        Row { stream: 2, ..GREEDY },
        Row { stream: 0, sampling: &sampling, ..GREEDY },
        Row { stream: 1, allowed: Some(&allowed), ..GREEDY },
    ];
    let n = 24;
    let together = |file: &TinyFile, (drafts, elsewhere): (usize, Option<usize>), prompts: &[Vec<u32>; 3]| {
        let options = Options { streams: 3, drafts: Some(drafts), ..options(64) };
        let mut e = match elsewhere {
            Some(cpu_layers) => load(file, Options { cpu_layers: Some(cpu_layers), ..options }),
            None => load(file, streamed(file, options)),
        };
        let mut got = vec![Vec::new(); 3];
        // The others start while the first one writes: alone, when a pass over its next drafts is already on its way,
        // and together with another one.
        let mut begun: Vec<usize> = Vec::new();
        for (i, at) in [(0, 0), (2, 5), (1, 9)] {
            while !begun.is_empty() && got[0].len() < at {
                let rows: Vec<Row> = begun.iter().map(|&i| rows[i]).collect();
                e.decode(&rows, &mut |row, token| {
                    got[begun[row]].push(token);
                    true
                })
                .unwrap();
            }
            got[i].push(e.begin(rows[i], &prompts[i][..].into(), true, &mut |_| true).unwrap().unwrap().token);
            begun.push(i);
        }
        loop {
            let left: Vec<usize> = (0..3).filter(|&i| got[i].len() < n).collect();
            if left.is_empty() {
                return got;
            }
            let rows: Vec<Row> = left.iter().map(|&i| Row { most: n - got[i].len(), ..rows[i] }).collect();
            e.decode(&rows, &mut |i, token| {
                got[left[i]].push(token);
                true
            })
            .unwrap();
        }
    };
    for formats in [FUSED, PLAIN] {
        let file = TinyFile::new(formats);
        for drafts in [(0, Some(0)), (2, Some(0)), (0, Some(3)), (2, Some(2)), (0, None), (2, None)] {
            let prompts = [prompt(12), prompt(50), prompt(33)[3..].to_vec()];
            let got = together(&file, drafts, &prompts);
            for (i, row) in rows.iter().enumerate() {
                let what = format!("row {i} with {drafts:?} drafts and layers on the CPU, or all on the disk");
                assert_eq!(got[i].len(), n, "{what}");
                plausible(&what, &file, &prompts[i], &got[i], if i == 1 { 3 } else { 1 }, row.allowed);
                // with other neighbours the same passes give the same tokens, to the last bit
                let mut others = prompts.clone().map(|p| p.iter().map(|t| (t * 5 + 1) % VOCAB as u32).collect());
                others[i] = prompts[i].clone();
                let other = together(&file, drafts, &others);
                assert_eq!(other[i], got[i], "{what}");
                assert_ne!(other[(i + 1) % 3], got[(i + 1) % 3], "{what}");
            }
        }
    }
}

#[test]
fn prompts_go_on_from_what_is_known() {
    let file = TinyFile::new(FUSED);
    for drafts in [0, 2] {
        let mut e = load(&file, Options { drafts: Some(drafts), ..options(64) });
        let mut write = |prompt: &[u32], known: usize| {
            let what = format!("{} tokens with {drafts} drafts", prompt.len());
            assert_eq!(e.reusable(0, &prompt.into()), known, "{what}");
            let (tokens, reused) = write(&mut e, GREEDY, prompt, 10);
            assert_eq!(reused, known, "{what}");
            plausible(&what, &file, prompt, &tokens, 1, None);
            tokens
        };
        let first = prompt(40);
        let answer = write(&first, 0);
        // everything so far, and more: only the last token of the answer was not read yet
        let second = [&first[..], &answer, &prompt(7)].concat();
        write(&second, 49);
        // another end than what was written
        let third = [&second[..], &[1, 2, 3]].concat();
        let answer = write(&third, 57);
        // the same again, from the copy with its logits
        assert_eq!(write(&third, 60), answer);
        // something else
        write(&second, 0);
    }
}

#[test]
fn reading_can_be_stopped() {
    let file = TinyFile::new(FUSED);
    let mut e = engine(&file, 16);
    let tokens = prompt(60);
    let mut seen = Vec::new();
    let stopped = e.begin(GREEDY, &tokens[..].into(), true, &mut |n| {
        seen.push(n);
        n < 32
    });
    assert_eq!((stopped.unwrap(), seen), (None, vec![16, 32]));
    assert!(e.decode(&[GREEDY], &mut |_, _| true).is_err());
    let want = write(&mut engine(&file, 16), GREEDY, &tokens, 5).0;
    assert_eq!(write(&mut e, GREEDY, &tokens, 5), (want, 32));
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
        let e = engine(&file, 64);
        let c = e.config();
        let norm = e.model().require("blk.0.hc_attn_norm.weight").unwrap();
        let norm = dequant_row(0, e.model().data(norm), HC * D);
        for t in few_and_many {
            let b = Scratch::new(e.gpu(), c, 256, t.max(2), false).unwrap();
            let pass = e.next_tokens(&b, 0, t, None);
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
