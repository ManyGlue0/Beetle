//! What every family of the shared engine is checked for, on a small model with random weights: however a sequence is read,
//! what follows is the same.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use monopoly_core::{Gguf, Header, codecs};
use monopoly_engine::{Engine, Network, Options};
use monopoly_runtime::{Model, Row};

use crate::{GREEDY, ROUNDING, adapter, apart, ask, begin, go_on, input, text};

/// A prompt gives the same logits in chunks of any size and token by token, and its last token counts. `load` gives an
/// engine for chunks of so many tokens.
pub fn chunks_and_steps<N: Network>(load: impl Fn(usize) -> Engine<N>, vocabulary: usize) {
    let mut engines = [3, 8, 50, 512].map(load);
    for n in [1, 2, 9, 70, 400] {
        let tokens = text(n, 1, vocabulary);
        let e = &mut engines[0];
        e.reset(0).unwrap();
        tokens.iter().for_each(|&token| e.step(0, token).unwrap());
        let steps = e.logits().unwrap();
        let read = |e: &mut Engine<N>, tokens: &[u32]| {
            e.reset(0).unwrap();
            assert!(e.prefill(0, tokens, &mut |_| true).unwrap());
            e.logits().unwrap()
        };
        for e in &mut engines {
            let apart = apart(&steps, &read(e, &tokens));
            assert!(apart < ROUNDING, "{n} tokens in chunks: {apart}");
        }
        let mut other = tokens;
        other[n - 1] = (other[n - 1] + 1) % vocabulary as u32;
        let changed = apart(&steps, &read(&mut engines[3], &other));
        assert!(changed > 0.3, "another token at the end of {n} changes the logits by {changed}");
    }
}

/// All logits are those after each prefix.
pub fn every_logit<N: Network>(e: &mut Engine<N>, vocabulary: usize) {
    let tokens = text(100, 3, vocabulary);
    let all = e.prefill_logits(&tokens).unwrap();
    for n in [1, 64, 65, 100] {
        e.reset(0).unwrap();
        e.prefill(0, &tokens[..n], &mut |_| true).unwrap();
        let apart = apart(&e.logits().unwrap(), &all[(n - 1) * vocabulary..n * vocabulary]);
        assert!(apart < ROUNDING, "after {n}: {apart}");
    }
}

/// Recorded steps are the same steps, also when another stream comes between them. `load` gives an engine with two streams
/// that records or not.
pub fn recorded<N: Network>(load: impl Fn(bool) -> Engine<N>, vocabulary: usize) {
    let texts = [true, false].map(|record| {
        let mut e = load(record);
        begin(&mut e, 0, &text(60, 4, vocabulary));
        begin(&mut e, 1, &text(5, 5, vocabulary));
        let mut out = go_on(&mut e, 0, 10);
        out.extend(go_on(&mut e, 1, 50));
        out.extend(go_on(&mut e, 0, 10));
        (out, e.logits().unwrap())
    });
    assert_eq!(texts[0], texts[1]);
}

/// Three streams write the same together as alone, after prompts of these lengths.
pub fn streams<N: Network>(e: &mut Engine<N>, prompts: [usize; 3], vocabulary: usize) {
    let prompts = [0, 1, 2].map(|i| text(prompts[i], 5 + i as u64, vocabulary));
    let alone = [0, 1, 2].map(|s| {
        let first = begin(e, 0, &prompts[s]).1;
        let all = [vec![first], go_on(e, 0, 30)].concat();
        e.reset(0).unwrap();
        all
    });
    let rows = [2, 0, 1].map(|stream| Row { stream, ..GREEDY });
    let mut together = rows.map(|row| vec![begin(e, row.stream, &prompts[row.stream]).1]);
    for _ in 0..30 {
        e.decode(&rows, &mut |i, token| {
            together[i].push(token);
            true
        })
        .unwrap();
    }
    for (row, tokens) in rows.iter().zip(&together) {
        assert_eq!(tokens, &alone[row.stream], "stream {}", row.stream);
    }
}

/// A stream goes on from wherever a prompt leaves what it has, if the memory still holds what is before that, and
/// otherwise from the copy after its last prompt. For each case: how much is written after a prompt of 200 tokens, where
/// the next prompt leaves it, and how much of it is known.
pub fn going_back<N: Network>(e: &mut Engine<N>, vocabulary: usize, cases: &[(usize, usize, usize)]) {
    let first = text(200, 8, vocabulary);
    for &(written, at, known) in cases {
        let next = [&first[..at], &text(20, 9, vocabulary)].concat();
        e.reset(0).unwrap();
        assert_eq!(begin(e, 0, &next).0, 0);
        let (want, after) = (e.logits().unwrap(), go_on(e, 0, 5));
        begin(e, 0, &[1]);
        assert_eq!(begin(e, 0, &first).0, 0);
        go_on(e, 0, written);
        let what = format!("{written} tokens after the prompt, and back to {at}");
        assert_eq!(e.reusable(0, &input(&next)), known, "{what}");
        assert_eq!(begin(e, 0, &next).0, known, "{what}");
        let apart = apart(&want, &e.logits().unwrap());
        assert!(apart < ROUNDING, "{what}: {apart}");
        // rounding decides between tokens that are about as likely
        if lead(&want) > ROUNDING {
            assert_eq!(go_on(e, 0, 5), after, "{what}");
        }
    }
}

/// How far the best token is ahead of the next one, as a part of the largest logit.
pub fn lead(logits: &[f32]) -> f32 {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    (sorted[0] - sorted[1]) / sorted[0].abs()
}

/// An adapter for all of a model's matrices with layers of their own, of several ranks, against the model with the same
/// changes in its weights, which `merged` writes: in chunks, token by token, and with two streams at once.
pub fn adapters<N: Network>(model: &Path, merged: impl Fn(HashMap<String, Vec<f32>>) -> PathBuf) {
    let header = Header::read(model).unwrap();
    let matrices = header.tensors.iter().filter(|t| [codecs::F16, codecs::Q8_0].contains(&t.ty.id()));
    let targets: Vec<_> = matrices
        .filter(|t| t.name != "token_embd.weight")
        .zip([5, 16, 40, 100].iter().cycle())
        .map(|(t, &rank)| (t.name.clone(), t.row_len(), t.n_rows(), rank))
        .collect();
    let path = model.with_extension("lora.gguf");
    let merged = merged(adapter(&path, header.arch().unwrap(), &targets));
    let load = |file: &Path, lora: Option<&PathBuf>, chunk| {
        let (context, chunk, drafts, lora) = (Some(512), Some(chunk), Some(0), lora.cloned());
        let options = Options { context, chunk, drafts, lora, streams: 2, ..Options::default() };
        Engine::<N>::load(Gguf::open(file).unwrap(), &options, &mut |_, _| {}).unwrap()
    };
    let tokens = text(150, 21, 256);
    let ask = |e: &mut Engine<N>| ask(e, 0, &input(&tokens)).2;
    let want = ask(&mut load(model, Some(&path), 512));
    // changed weights are rounded again, which made a difference of up to 0.08
    let off = apart(&want, &ask(&mut load(&merged, None, 512)));
    assert!(off < 3.0 * ROUNDING, "in the weights: {off}");
    let unchanged = apart(&want, &ask(&mut load(model, None, 512)));
    assert!(unchanged > 6.0 * ROUNDING, "without: {unchanged}");
    for chunk in [6, 40] {
        let mut e = load(model, Some(&path), chunk);
        assert_eq!(e.adapted_by(), Some(path.file_stem().unwrap().to_str().unwrap()));
        let off = apart(&want, &ask(&mut e));
        assert!(off < ROUNDING, "chunks of {chunk}: {off}");
    }
    let mut e = load(model, Some(&path), 32);
    tokens.iter().for_each(|&token| e.step(0, token).unwrap());
    let steps = apart(&want, &e.logits().unwrap());
    assert!(steps < ROUNDING, "steps: {steps}");
    // both streams at once, against each on its own
    let short = [&tokens[..40], &tokens[60..90]];
    let alone = short.map(|tokens| {
        let first = begin(&mut e, 0, tokens).1;
        [vec![first], go_on(&mut e, 0, 8)].concat()
    });
    let mut together = [0, 1].map(|s| vec![begin(&mut e, s, short[s]).1]);
    for _ in 0..8 {
        let rows = [0, 1].map(|stream| Row { stream, ..GREEDY });
        e.decode(&rows, &mut |i, token| {
            together[i].push(token);
            true
        })
        .unwrap();
    }
    assert_eq!(together, alone);
}
