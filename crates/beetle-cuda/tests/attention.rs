//! Attention against plain arithmetic: heads of every size and grouping, gates, windows and cache formats.

use std::ops::Range;

use beetle_core::codecs::F32;
use beetle_cuda::attention::{
    Attention, Cache, Cells, Gate, Heads, Places, Prefix, SPAN, Scratch, Sets, chunks, rope_table,
};
use beetle_cuda::gated::{Step, Tokens};
use beetle_cuda::kv::{KvFormat, KvFormats};
use beetle_cuda::ops::{Matrix, Q8Buf};
use beetle_cuda::{Gpu, Limits, PerStream};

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

fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let e = error(got, want);
    assert!(e <= tolerance, "{what}: error {e:.1e}, more than {tolerance:.0e}");
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn half(bytes: &[u8], i: usize) -> f32 {
    let h = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if h >> 15 == 1 { -v } else { v }
}

/// A row of the KV cache as the layout in `kv.cuh` says.
fn kv_row(fmt: KvFormat, size: usize, row: &[u8]) -> Vec<f32> {
    let low = |c: usize| (row[c / 2] >> (4 * (c % 2)) & 15) as i32;
    let value = |c: usize| match fmt {
        KvFormat::F16 => half(row, c),
        KvFormat::Q8 => row[c] as i8 as f32 * half(&row[size..], c / 32),
        KvFormat::Q6 => {
            let high = (row[size / 2 + c / 4] >> (2 * (c % 4)) & 3) as i32;
            (low(c) + 16 * high - 32) as f32 * half(&row[size * 3 / 4..], c / 32)
        }
        KvFormat::Q5 => {
            let high = (row[size / 2 + c / 8] >> (c % 8) & 1) as i32;
            (low(c) + 16 * high - 16) as f32 * half(&row[size * 5 / 8..], c / 32)
        }
        KvFormat::Q4 => (low(c) - 8) as f32 * half(&row[size / 2..], c / 32),
    };
    (0..size).map(value).collect()
}

/// How the queries and the gate are stored.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Plain,
    PerHead,
    Behind,
    Own,
    /// One value for each head: here the first of those the others have.
    Heads,
}

struct Case {
    size: usize,
    queries: usize,
    kv: usize,
    n_rot: usize,
    neighbours: bool,
    kind: Kind,
    window: usize,
    formats: &'static str,
    /// The values are the keys before their norm, and divided by their root mean square.
    keys_only: bool,
    /// Tokens of the last chunk that all see each other.
    together: Range<usize>,
}

/// Tokens, and how many of them the last chunk has.
const T: usize = 150;
const LAST: usize = 40;

/// Reads the tokens in two chunks, or the last ones one by one or together for two streams, and compares the output at
/// all of the last chunk.
fn attention_of(case: Case) {
    let Case { size, queries, kv, n_rot, neighbours, kind, window, formats, keys_only, together } = case;
    let what = format!("{queries} heads of {size} over {kv}, {kind:?}, window {window}, {formats}, {together:?}");
    let last_seen = |token: usize| if together.contains(&token) { together.end - 1 } else { token };
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let h = Heads::new(queries, kv, size, n_rot, 1e-6);
    h.check().unwrap();
    let formats: KvFormats = formats.parse().unwrap();
    let (q, gate, k, v) = (
        noise(T * queries * size, 1),
        noise(T * queries * size, 6),
        noise(T * kv * size, 2),
        noise(T * kv * size, 3),
    );
    let (q_norm, k_norm) = (noise(size, 4), noise(size, 5));
    let unit = |x: &[f32]| -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / size as f32 + h.eps).sqrt();
        x.iter().map(|x| x / rms).collect()
    };
    let kept_values: Vec<f32> = if keys_only { k.chunks(size).flat_map(unit).collect() } else { v.clone() };
    let table = rope_table(1e6, n_rot, [0; 4], neighbours, &[]).unwrap();
    let prepared = |x: &[f32], w: &[f32], position: usize| -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / size as f32 + h.eps).sqrt();
        let x: Vec<f32> = x.iter().zip(w).map(|(x, w)| x / rms * w).collect();
        let half = n_rot / 2;
        let turned = |i: usize| {
            let (pair, second) = if neighbours { (i / 2, i % 2 == 1) } else { (i % half, i >= half) };
            let (sin, cos) = (position as f64 * table[pair] as f64).sin_cos();
            let (a, b) = if neighbours { (x[2 * pair], x[2 * pair + 1]) } else { (x[pair], x[pair + half]) };
            let (a, b) = (a as f64, b as f64);
            (if second { a * sin + b * cos } else { a * cos - b * sin }) as f32
        };
        (0..size).map(|i| if i < n_rot { turned(i) } else { x[i] }).collect()
    };
    let turned: Vec<Vec<f32>> =
        q.chunks(size).enumerate().map(|(i, x)| prepared(x, &q_norm, i / queries)).collect();
    let keys: Vec<f32> = k.chunks(size).enumerate().flat_map(|(i, x)| prepared(x, &k_norm, i / kv)).collect();
    let first = T - LAST;
    let before = |token: usize| -> Vec<usize> {
        (if window == 0 { 0 } else { (token + 1).saturating_sub(window) }..last_seen(token) + 1).collect()
    };
    let attend = |token: usize, head: usize, cells: &[usize], keys: &[Vec<f32>], values: &[Vec<f32>]| -> Vec<f32> {
        let row = |c: usize| c * kv + head / (queries / kv);
        let q = &turned[token * queries + head];
        let score = |c: usize| q.iter().zip(&keys[row(c)]).map(|(a, b)| a * b).sum::<f32>() * h.scale;
        let scores: Vec<f32> = cells.iter().map(|&c| score(c)).collect();
        let best = scores.iter().fold(f32::MIN, |m, &s| m.max(s));
        let weights: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let value = |i: usize| {
            let v: f32 = cells.iter().zip(&weights).map(|(&c, w)| w * values[row(c)][i]).sum();
            let i = if kind == Kind::Heads { 0 } else { i };
            let gate = gate[(token * queries + head) * size + i];
            v / sum * if kind == Kind::Plain { 1.0 } else { sigmoid(gate) }
        };
        (0..size).map(value).collect()
    };

    // the output matrix passes the first head's values on, and the products are written by hand
    let d = 128;
    let pass_on: Vec<f32> = (0..d * h.values()).map(|i| (i / h.values() == i % h.values()) as u8 as f32).collect();
    let bytes: Vec<u8> = pass_on.iter().flat_map(|v| v.to_le_bytes()).collect();
    let matrix = || Matrix::upload(&gpu, F32, h.values(), &bytes).unwrap();
    let w = Attention {
        q: matrix(),
        gate: match kind {
            Kind::Plain => Gate::None,
            Kind::PerHead => Gate::PerHead,
            Kind::Behind => Gate::Behind,
            Kind::Own => Gate::Own(matrix()),
            Kind::Heads => Gate::Heads(matrix()),
        },
        k: Some(matrix()),
        v: (!keys_only).then(matrix),
        unit_values: keys_only,
        q_norm: Some(gpu.upload(&q_norm).unwrap()),
        k_norm: Some(gpu.upload(&k_norm).unwrap()),
        out: matrix(),
    };
    // a ring that is just large enough for the first chunk
    let (cells, ring) = if window > 0 { (window + first, window + first < T) } else { (T, false) };
    assert!(window == 0 || ring);
    let room = |f: KvFormat| PerStream::new(&gpu, 2, cells * kv * f.row_bytes(size)).unwrap();
    let rope = PerStream::new(&gpu, 2, table.len() * 4).unwrap();
    (0..2).for_each(|s| gpu.write(rope.of(s), &table).unwrap());
    let q8 = Q8Buf::new(&gpu, T * h.values()).unwrap();
    let parts = gpu.alloc(T * d * 8).unwrap();
    let position = gpu.alloc(4).unwrap();
    let y = gpu.alloc(T * d * 4).unwrap();

    // 40 tokens that all read, and two sets
    let (shared, ends) = (40, [57, T]);
    let own = Sets::table(shared, &ends, false);
    // tokens `from..from + t` in one pass
    let run = |cache: Cache, single: bool, stream: usize, from: usize, t: usize, table: Option<&[i32]>| {
        let n = chunks(&gpu, kv, if single { 1 } else { 2 });
        let sizes = h.scratch(n);
        let bufs: Vec<_> = sizes.iter().map(|s| gpu.alloc(t * s * 4).unwrap()).collect();
        let ptrs: Vec<u64> = bufs.iter().map(|b| b.ptr).collect();
        let m = Scratch::new(&ptrs, n);
        let rows = |x: &[f32], width: usize| x[from * width..(from + t) * width].to_vec();
        let (qs, gates) = (rows(&q, h.values()), rows(&gate, h.values()));
        let mixed = |unit: usize| -> Vec<f32> {
            qs.chunks(unit).zip(gates.chunks(unit)).flat_map(|(q, g)| [q, g].concat()).collect()
        };
        let both = match kind {
            Kind::Plain => qs,
            Kind::PerHead => mixed(size),
            Kind::Behind => mixed(h.values()),
            Kind::Own => [qs, gates].concat(),
            Kind::Heads => [qs, gates.iter().step_by(size).copied().collect()].concat(),
        };
        gpu.write(m.q_gate, &both).unwrap();
        gpu.write(m.k, &rows(&k, kv * size)).unwrap();
        gpu.write(m.v, &rows(&v, kv * size)).unwrap();
        let table = table.map(|t| gpu.upload(t).unwrap());
        let tokens = table.as_ref().map_or(Tokens::Next { stream }, |t| Tokens::OfStreams(t.ptr));
        let step = Step { gpu: &gpu, q8: q8.q8(), parts: &parts, t, single, tokens };
        gpu.write(position.ptr, &[from as i32]).unwrap();
        step.remember(&w, h, cache, Places { position: position.ptr, rope: &rope }, &m).unwrap();
        let mut outs = Vec::new();
        if t == T {
            let (list, counts) = Sets::cells(shared, &own);
            let [list, counts] = [list, counts].map(|v| gpu.upload(&v).unwrap());
            let cells = Cells::Listed { list: list.ptr, count: counts.ptr, stride: T };
            step.attend(&w, h, cache, cells, &m, y.ptr).unwrap();
            outs.push(gpu.read::<f32>(m.out, t * h.values()).unwrap());
            if step.has_prefix() {
                let own = gpu.upload(own.as_flattened()).unwrap();
                let sets = Sets { position: position.ptr, own: own.ptr, shared };
                step.attend_sets(&w, h, cache, sets, &m, y.ptr).unwrap();
                outs.push(gpu.read::<f32>(m.out, t * h.values()).unwrap());
            }
            return outs;
        }
        let ends: Vec<i32> = (from..from + t).map(|token| last_seen(token) as i32).collect();
        let ends = gpu.upload(&ends).unwrap();
        let ends = if together.is_empty() || single || t < LAST { 0 } else { ends.ptr };
        if step.has_prefix() {
            for end in [Some(from + t), None] {
                gpu.write(m.out, &vec![f32::NAN; t * h.values()]).unwrap();
                let p = Prefix { position: position.ptr, end, window, ends };
                step.attend_prefix(&w, h, cache, p, &m, y.ptr).unwrap();
                outs.push(gpu.read::<f32>(m.out, t * h.values()).unwrap());
            }
            let known = outs.pop().unwrap();
            assert!(outs.last() == Some(&known), "{what}: another result where the kernel finds the end itself");
        }
        let spans = gpu.alloc(t * SPAN).unwrap();
        step.spans_until(position.ptr, window, (cells, ring), ends, spans.ptr).unwrap();
        step.attend(&w, h, cache, Cells::Spans(spans.ptr), &m, y.ptr).unwrap();
        outs.push(gpu.read::<f32>(m.out, t * h.values()).unwrap());
        let out = outs.last().unwrap();
        let passed: Vec<f32> = gpu.read(y.ptr, t * d).unwrap();
        for (row, out) in passed.chunks(d).zip(out.chunks(h.values())) {
            close(&format!("{what}: product"), row, &out[..d], 1e-5);
        }
        outs
    };

    let (kc, vc) = (room(formats.keys), room(formats.values));
    let cache = Cache { k: &kc, v: &vc, formats, cells, ring };
    run(cache, false, 1, 0, first, None);
    let outs = run(cache, false, 1, first, LAST, None);
    // the rows of the cache, at their positions, as the layout says
    let rows = |buf: &PerStream, fmt: KvFormat, want: &[f32]| -> Vec<Vec<f32>> {
        let bytes: Vec<u8> = gpu.read(buf.of(1), buf.part).unwrap();
        let mut rows = vec![Vec::new(); T * kv];
        for i in (T - cells) * kv..T * kv {
            let (at, n) = (i / kv % cells * kv + i % kv, fmt.row_bytes(size));
            rows[i] = kv_row(fmt, size, &bytes[at * n..][..n]);
        }
        let step = match fmt {
            KvFormat::F16 => 1e-3,
            KvFormat::Q8 => 0.51 / 127.0,
            KvFormat::Q6 => 0.51 / 31.0,
            KvFormat::Q5 => 0.51 / 15.0,
            KvFormat::Q4 => 0.13,
        };
        close(&format!("{what}: cache"), &rows.concat(), &want[(T - cells) * kv * size..], step);
        rows
    };
    let (keys, values) = (rows(&kc, formats.keys, &keys), rows(&vc, formats.values, &kept_values));
    let wanted = |from: usize, cells: &dyn Fn(usize) -> Vec<usize>| -> Vec<f32> {
        (from..T)
            .flat_map(|token| {
                let cells = cells(token);
                (0..queries).flat_map(|head| attend(token, head, &cells, &keys, &values)).collect::<Vec<_>>()
            })
            .collect()
    };
    let want = wanted(first, &before);
    // the tensor cores calculate in f16
    for (out, tolerance) in outs.iter().rev().zip([1e-4, 5e-3]) {
        close(&what, out, &want, tolerance);
    }

    // the whole prompt at once, both ways
    if window == 0 && Sets::check(h).is_ok() {
        let want = wanted(0, &|token| match token {
            0..40 => (0..T).collect(),
            40..57 => (0..57).collect(),
            _ => (0..40).chain(57..T).collect(),
        });
        let outs = run(cache, false, 0, 0, T, None);
        for (out, tolerance) in outs.iter().zip([1e-4, 5e-3]) {
            close(&format!("{what}: sets"), out, &want, tolerance);
        }
    }

    // one by one, and for two streams at once
    let (kc, vc) = (room(formats.keys), room(formats.values));
    let cache = Cache { k: &kc, v: &vc, formats, cells, ring };
    (0..2).for_each(|s| drop(run(cache, false, s, 0, first, None)));
    let row = h.values();
    let out = run(cache, true, 0, first, 1, None);
    close(&format!("{what}: one"), &out[0], &want[..row], 1e-4);
    let out = run(cache, false, 0, first, 2, Some(&[1, first as i32, 0, first as i32 + 1]));
    close(&format!("{what}: two streams"), &out[0], &want[..2 * row], 1e-4);
}

const CASE: Case = Case {
    size: 256,
    queries: 8,
    kv: 2,
    n_rot: 64,
    neighbours: false,
    kind: Kind::PerHead,
    window: 0,
    formats: "q6",
    keys_only: false,
    together: 0..0,
};

#[test]
fn every_cache_format() {
    for formats in ["f16", "q8", "q6", "q5", "q4", "q8:q4", "q6:q5"] {
        attention_of(Case { formats, ..CASE });
        attention_of(Case { formats, size: 128, n_rot: 128, ..CASE });
        attention_of(Case { formats, size: 64, ..CASE });
        attention_of(Case { formats, size: 512, n_rot: 512, ..CASE });
    }
}

/// Also numbers of query heads that do not divide the rows of a block.
#[test]
fn every_grouping() {
    let wide = (512, vec![1, 2, 4, 8, 16]);
    for (size, groups) in [wide, (256, vec![1, 2, 6, 8]), (128, vec![1, 2, 4, 8, 16]), (64, vec![1, 2, 4, 8])] {
        for group in groups {
            attention_of(Case { size, queries: 2 * group, ..CASE });
        }
    }
}

#[test]
fn every_kind_of_gate_and_rope() {
    for kind in [Kind::Plain, Kind::PerHead, Kind::Behind, Kind::Own, Kind::Heads] {
        attention_of(Case { kind, neighbours: true, size: 128, queries: 32, n_rot: 128, ..CASE });
    }
}

#[test]
fn windows() {
    for window in [1, 20, 32] {
        attention_of(Case { window, formats: "f16", ..CASE });
        attention_of(Case { window, size: 128, queries: 32, n_rot: 128, kind: Kind::Behind, ..CASE });
    }
}

#[test]
fn values_from_the_keys() {
    for size in [256, 512] {
        attention_of(Case { size, kind: Kind::Plain, keys_only: true, ..CASE });
    }
}

#[test]
fn tokens_that_see_each_other() {
    for (window, size) in [(0, 256), (20, 256), (20, 512), (32, 128)] {
        attention_of(Case { window, size, together: 115..137, ..CASE });
    }
}
