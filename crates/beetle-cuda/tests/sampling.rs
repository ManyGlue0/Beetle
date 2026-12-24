//! The GPU sampler against the CPU one. These need an NVIDIA GPU.

use std::collections::BTreeMap;

use beetle_core::sampling::{Sampling, distribution};
use beetle_cuda::ops::Rows;
use beetle_cuda::sampler::Sampler;
use beetle_cuda::{Gpu, Limits, args, selector};

const N: usize = 20_000;

fn gpu() -> Gpu {
    Gpu::new(0, &[], Limits::default()).unwrap()
}

/// Logits, and their tokens from the most to the least likely.
fn logits() -> (Vec<f32>, Vec<u32>) {
    let mut seed = 5u64;
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    let logits: Vec<f32> = (0..N).map(|_| uniform() * 12.0).collect();
    let mut order: Vec<u32> = (0..N as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    (logits, order)
}

/// Largest gap between how often a token was drawn and its probability.
fn gap(drawn: &[i32], want: &[(u32, f64)]) -> f64 {
    let mut p: BTreeMap<i32, f64> = want.iter().map(|&(t, p)| (t as i32, p)).collect();
    for t in drawn {
        *p.entry(*t).or_default() -= 1.0 / drawn.len() as f64;
    }
    p.values().fold(0.0, |m, d| m.max(d.abs()))
}

const PLAIN: Sampling = Sampling::GREEDY;

#[test]
fn draws_follow_the_cpu_distribution() {
    let gpu = gpu();
    let sampler = Sampler::new(&gpu).unwrap();
    let (logits, order) = logits();
    // the window holds the best tokens, so that the penalties change the outcome
    let history = [order[0], order[0], order[1], order[3], 7, 7, 7];
    let penalties =
        Sampling { repeat_penalty: 1.3, presence_penalty: 0.5, frequency_penalty: 0.4, window: 64, ..PLAIN };
    let cases = [
        penalties,
        Sampling { temperature: 0.8, top_k: 40, ban: Some(order[2]), ..penalties },
        Sampling { temperature: 1.2, top_p: 0.9, min_p: 0.05, ..PLAIN },
        Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, seed: 99, ..PLAIN },
    ];
    let (original, x, out) = (gpu.upload(&logits).unwrap(), gpu.alloc(N * 4).unwrap(), gpu.alloc(3000 * 4).unwrap());
    for s in cases {
        let want = distribution(&mut logits.clone(), &s, &history, None);
        let draws = if want.len() == 1 { 20 } else { 3000 };
        for d in 0..draws {
            gpu.copy(x.ptr, original.ptr, N * 4).unwrap();
            let s = Sampling { seed: d as u64, ..s };
            sampler.draw(&gpu, x.ptr, N, &s, &history, out.at(d * 4), 0).unwrap();
        }
        let gap = gap(&gpu.read(out.ptr, draws).unwrap(), &want);
        assert!(gap < 0.035, "{s:?}: {gap}");
    }
}

/// A draft is taken with its probability, else another token is drawn: together they must follow the distribution.
#[test]
fn drafts_do_not_change_the_distribution() {
    const ROWS: usize = 20_000;
    let gpu = gpu();
    let (logits, order) = logits();
    let x = gpu.upload(&logits).unwrap();
    let zeros = gpu.alloc(ROWS * 4).unwrap();
    let (out, taken) = (gpu.alloc(ROWS * 4).unwrap(), gpu.alloc(ROWS * 4).unwrap());
    for s in [
        Sampling { temperature: 1.2, top_p: 0.9, min_p: 0.05, ..PLAIN },
        Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..PLAIN },
    ] {
        let want = distribution(&mut logits.clone(), &s, &[], None);
        for draft in [want[0].0, want[want.len() / 2].0, order[N / 2]] {
            let drafts = gpu.upload(&[draft as i32; ROWS]).unwrap();
            let args = args![
                x.ptr, N as i32, 0i64, s.temperature, s.top_p, s.min_p, s.top_k as i32, 7i64, 1000i64, zeros.ptr, 0i32,
                zeros.ptr, 1f32, 0f32, 0f32, -1i32, drafts.ptr, out.ptr, taken.ptr,
            ];
            gpu.launch("bt_sample_rows", ROWS, 1024, args).unwrap();
            let (tokens, taken): (Vec<i32>, Vec<i32>) =
                (gpu.read(out.ptr, ROWS).unwrap(), gpu.read(taken.ptr, ROWS).unwrap());
            assert!(tokens.iter().zip(&taken).all(|(&t, &taken)| (taken == 1) == (t == draft as i32)));
            let gap = gap(&tokens, &want);
            assert!(gap < 0.02, "draft {draft}, {s:?}: {gap}");
        }
    }
}

/// The tokens after checked drafts, each row with the penalties of its own history.
#[test]
fn checked_drafts_follow_the_cpu_distribution() {
    let gpu = gpu();
    let mut sampler = Sampler::new(&gpu).unwrap();
    let (logits, order) = logits();
    let s = Sampling { temperature: 1.0, top_k: 4, repeat_penalty: 1.3, presence_penalty: 0.5, window: 64, ..PLAIN };
    // the last token read, and a likely draft that is itself penalized in the row after it
    let history = [7, order[1], 9, order[0]];
    let original = gpu.upload(&[&logits[..], &logits].concat()).unwrap();
    let x = gpu.alloc(2 * N * 4).unwrap();
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for seed in 0..6000 {
        gpu.copy(x.ptr, original.ptr, 2 * N * 4).unwrap();
        let (taken, token) = sampler.check(&gpu, x.ptr, (N, N), &Sampling { seed, ..s }, &history, 2).unwrap();
        if taken == 1 {
            first.push(order[0] as i32);
            second.push(token as i32);
        } else {
            assert_ne!(token, order[0], "a refused draft was drawn");
            first.push(token as i32);
        }
    }
    for (drawn, read) in [(first, 3), (second, 4)] {
        let gap = gap(&drawn, &distribution(&mut logits.clone(), &s, &history[..read], None));
        assert!(drawn.len() > 500 && gap < 0.04, "after {read} tokens, {} draws: {gap}", drawn.len());
    }
}

#[test]
fn greedy_takes_the_first_of_equal_logits_and_can_be_recorded() {
    let gpu = gpu();
    let sampler = Sampler::new(&gpu).unwrap();
    let n = 248_320;
    let mut logits: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 / 1000.0).collect();
    logits[200_001] = 9.0;
    logits[150_007] = 9.0;
    let x = gpu.upload(&logits).unwrap();
    // the token, the next step's token, its position
    let out = gpu.upload(&[0i32, 0, 41]).unwrap();
    let step = || sampler.greedy(&gpu, x.ptr, n, out.ptr, Some((out.at(4), out.at(8))));
    step().unwrap();
    assert_eq!(gpu.read::<i32>(out.ptr, 3).unwrap(), [150_007, 150_007, 42]);

    // with its probability, also when only some of the logits count
    let chance = gpu.alloc(4).unwrap();
    for n in [n, 1000, 7] {
        let sum: f64 = logits[..n].iter().map(|&v| (v as f64).exp()).sum();
        let best = logits[..n].iter().copied().fold(f32::MIN, f32::max) as f64;
        sampler.greedy_sure(&gpu, x.ptr, n, out.ptr, None, chance.ptr).unwrap();
        let got = gpu.read::<f32>(chance.ptr, 1).unwrap()[0] as f64;
        assert!((got / (best.exp() / sum) - 1.0).abs() < 1e-4, "{got} among {n}");
    }
    step().unwrap();
    gpu.write(out.at(8), &[42i32]).unwrap();

    // several rows at once, of which the second has its best values at its ends
    let mut rows = [logits.clone(), logits.clone()].concat();
    rows[n] = 9.5;
    rows[2 * n - 1] = 9.5;
    let (rows, best) = (gpu.upload(&rows).unwrap(), gpu.alloc(3 * 4).unwrap());
    for (n, want) in [(n, [150_007, 0]), (150_007, [999, 0])] {
        sampler.greedy_rows(&gpu, Rows { ptr: rows.ptr, stride: logits.len() }, n, 2, best.ptr).unwrap();
        assert_eq!(gpu.read::<i32>(best.ptr, 2).unwrap(), want);
    }

    let graph = gpu.record(step).unwrap();
    assert_eq!(gpu.read::<i32>(out.at(8), 1).unwrap(), [42], "recording runs nothing");
    gpu.write(x.at(4), &[10f32]).unwrap();
    for _ in 0..3 {
        gpu.replay(&graph).unwrap();
    }
    assert_eq!(gpu.read::<i32>(out.ptr, 3).unwrap(), [1, 1, 45]);

    assert!(gpu.record(|| gpu.write(x.ptr, &[1f32])).is_err(), "a write cannot be recorded");
    step().unwrap();
    assert_eq!(gpu.read::<i32>(out.at(8), 1).unwrap(), [46], "recording is over after an error");
}

#[test]
fn the_best_tokens_of_each_row() {
    let gpu = gpu();
    let (n, stride, rows) = (100_003, 100_100, 3);
    let mut next = 1u32;
    // few enough different values that some are equal
    let logits: Vec<f32> = (0..rows * stride)
        .map(|_| {
            next = next.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (next >> 14) as f32 / 1000.0 - 100.0
        })
        .collect();
    let (x, ids, values) = (gpu.upload(&logits).unwrap(), gpu.alloc(rows * 64).unwrap(), gpu.alloc(rows * 64).unwrap());
    let from = Rows { ptr: x.ptr, stride };
    selector::best(&gpu, from, n, rows, (1.0, 0.0), (ids.ptr, values.ptr)).unwrap();
    let ids: Vec<u32> = gpu.read(ids.ptr, rows * selector::BEST).unwrap();
    let values: Vec<f32> = gpu.read(values.ptr, rows * selector::BEST).unwrap();
    for (r, row) in logits.chunks(stride).enumerate() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        for (i, &best) in order[..selector::BEST].iter().enumerate() {
            let at = r * selector::BEST + i;
            assert_eq!((ids[at] as usize, values[at]), (best, row[best]), "row {r}, place {i}");
        }
    }
}
