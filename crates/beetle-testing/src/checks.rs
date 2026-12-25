//! What every family of the shared engine is checked for, on a small model with random weights: however a sequence is
//! read, what follows is the same.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use beetle_core::sampling::Rng;
use beetle_core::{Gguf, Header, Sampling, TensorInfo, Writer, codecs};
use beetle_engine::{Engine, Network, Options};
use beetle_runtime::{Aloud, Answer, Input, Model, Placed, Row, Sound, Tone};
use half::{bf16, f16};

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

/// Recorded steps are the same steps, also when another stream comes between them. `load` gives an engine with two
/// streams that records or not.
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
        let want = &alone[row.stream];
        if let Some(i) = (0..want.len()).find(|&i| tokens[i] != want[i]) {
            leads_to(e, &[&prompts[row.stream][..], &want[..i]].concat(), tokens[i]);
        }
    }
}

/// The best token after a prompt is `next`, unless rounding decides.
pub fn leads_to<N: Network>(e: &mut Engine<N>, prompt: &[u32], next: u32) {
    let best = begin(e, 0, prompt).1;
    let logits = e.logits().unwrap();
    let ahead = (logits[best as usize] - logits[next as usize]) / logits[best as usize].abs();
    println!("{best} after {} tokens is {ahead} ahead of {next}", prompt.len());
    assert!(ahead < ROUNDING, "{best} after {} tokens, {ahead} ahead of {next}", prompt.len());
}

/// A stream goes on from wherever a prompt leaves what it has, if the memory still holds what is before that, and
/// otherwise from the copy after its last prompt. For each case: how much is written after a prompt of 200 tokens,
/// where the next prompt leaves it, and how much of it is known.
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
            let again = go_on(e, 0, 5);
            if let Some(i) = (0..after.len()).find(|&i| again[i] != after[i]) {
                // `next` and the best token after it, which is not in `after`
                let best = best(&want);
                let start = [&next[..], &[best], &after[..i]].concat();
                [again[i], after[i]].into_iter().for_each(|token| leads_to(e, &start, token));
            }
        }
    }
}

fn best(logits: &[f32]) -> u32 {
    (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32
}

/// How far the best token is ahead of the next one, as a part of the largest logit.
pub fn lead(logits: &[f32]) -> f32 {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    (sorted[0] - sorted[1]) / sorted[0].abs()
}

/// A model with `layers` of its feed-forward blocks in RAM writes what it writes with all of them in VRAM: after long
/// prompts, which copy them to the GPU, and short ones, with recorded steps and with several streams.
pub fn on_the_cpu<N: Network>(load: impl Fn(Options) -> Engine<N>, layers: usize, vocabulary: usize) {
    let mut whole = load(Options { cpu_layers: Some(0), streams: 2, ..Options::default() });
    // room for a few of the experts of each layer, or for most of them
    let of_experts = |t: &&TensorInfo| t.name.contains("_exps.");
    let bytes: usize = whole.model().tensors.iter().filter(of_experts).map(|t| t.n_bytes as usize).sum();
    let mut kinds = vec![(1, true, None), (layers, true, None), (layers, false, None)];
    if bytes > 0 && layers > 1 {
        let room = |quarters| Some(quarters * bytes / 4 + (layers << 13));
        kinds.extend([(layers, true, room(3)), (layers, false, room(3)), (layers, true, room(4))]);
    }
    for (cpu_layers, record, recent) in kinds {
        let chunk = Some(64);
        let some = Options { cpu_layers: Some(cpu_layers), chunk, streams: 3, record, recent, ..Options::default() };
        let mut e = load(some);
        assert_eq!((whole.cpu_layers(), e.cpu_layers()), (0, cpu_layers));
        assert_eq!(e.recent_experts() > 0, recent.is_some());
        // chunks of 64 and a rest for the GPU, a rest for the CPU, only that, and one token
        for n in [170, 130, 5, 1] {
            let prompt = input(&text(n, n as u64, vocabulary));
            let (_, _, want) = ask(&mut whole, 0, &prompt);
            let off = apart(&want, &ask(&mut e, 0, &prompt).2);
            assert!(off < ROUNDING, "{cpu_layers} layers, {n} tokens: {off}");
            for token in text(12, 1, vocabulary) {
                for e in [&mut whole, &mut e] {
                    e.step(0, token).unwrap();
                }
                let off = apart(&whole.logits().unwrap(), &e.logits().unwrap());
                assert!(off < ROUNDING, "{cpu_layers} layers, a step after {n} tokens: {off}");
            }
        }
        streams(&mut e, [100, 3, 90], vocabulary);
    }
}

/// A model reads a sound in chunks of any size, tells it from another and knows it again. `encoder`: a file from
/// `tiny::write_hearing`.
pub fn hearing<N: Network>(load: impl Fn(Options) -> Engine<N>, encoder: &Path, vocabulary: usize) {
    let load = |chunk| {
        let images = Some(encoder.to_owned());
        load(Options { images, chunk: Some(chunk), streams: 2, ..Options::default() })
    };
    let mut e = load(64);
    let placeholder = e.readers().sounds.unwrap().placeholder();
    let words: Vec<u32> = text(40, 13, vocabulary).into_iter().filter(|&t| t != placeholder).collect();
    // two parts, one after the other
    let prompt = |e: &Engine<N>, seed: u64| {
        let mut rng = Rng::new(seed);
        let sound = Sound { samples: (0..24000).map(|_| (0.4 * (rng.uniform() - 0.5)) as f32).collect() };
        let reader = e.readers();
        let mut input = input(&words[..30]);
        for part in reader.sounds.unwrap().parts(&sound).into_iter().cycle().take(2) {
            let first = input.len();
            input.tokens.resize(first + part.tokens(), placeholder);
            input.images.push(Placed { first, image: Arc::new(part) });
        }
        input.tokens.extend(&words[30..]);
        input.check_images(reader).unwrap();
        input
    };
    let (one, other) = (prompt(&e, 1), prompt(&e, 2));
    let (_, _, want) = ask(&mut e, 0, &one);
    let differs = apart(&want, &ask(&mut e, 1, &other).2);
    assert!(differs > 2.0 * ROUNDING, "another sound makes a difference of {differs}");
    assert_eq!(e.reusable(1, &other), other.len());
    assert!(e.reusable(1, &one) <= 30);
    for chunk in [36, 128] {
        let off = apart(&want, &ask(&mut load(chunk), 0, &one).2);
        assert!(off < ROUNDING, "in chunks of {chunk}: {off}");
    }
}

/// An answer of `n` tokens and moments of speech, and its samples.
fn say<N: Network>(e: &mut Engine<N>, row: Row, prompt: &Input, n: usize) -> (Answer, usize) {
    let (mut answer, mut samples) = (Answer::default(), 0);
    let mut token = e.begin(row, prompt, true, &mut |_| true).unwrap().unwrap().token;
    loop {
        let said = e.spoken(row.stream);
        samples += said.samples.len();
        if said.codes.is_empty() { answer.write(token) } else { answer.speak(token, &said.codes) }
        if answer.len() == n {
            return (answer, samples);
        }
        e.decode(&[row], &mut |_, next| {
            token = next;
            true
        })
        .unwrap();
    }
}

/// Spoken answers, with a voice that chooses its codes by chance: they are the same each time, whatever the stream did
/// before and others do, and are known when the conversation goes on. `turns`: tokens and moments of a turn. No token
/// below `vocabulary` stands for something else than text, and `text_end` is the one after the last text.
pub fn speaking<N: Network>(
    load: impl Fn(Options) -> Engine<N>,
    encoder: &Path,
    turns: [usize; 2],
    text_end: u32,
    vocabulary: usize,
) {
    let load = |record| load(Options { images: Some(encoder.to_owned()), record, streams: 2, ..Options::default() });
    let tone = Tone { temperature: 1.0, top_k: 0, penalty: 1.0, window: 0, seed: 1 };
    let only = Row { aloud: Some(Aloud::Only(tone)), ..GREEDY };
    let goes_on = Sampling { ban: Some(text_end), ..Sampling::GREEDY };
    let both = Row { aloud: Some(Aloud::WithText(tone)), sampling: &goes_on, ..GREEDY };
    let (one, other) = (input(&text(40, 1, vocabulary)), input(&text(70, 2, vocabulary)));
    let mut e = load(true);
    let (said, samples) = say(&mut e, only, &one, 30);
    assert!(said.is_spoken() && samples > 0);
    // something is written in between, on the same stream and then on the other
    ask(&mut e, 0, &other);
    go_on(&mut e, 0, 5);
    assert_eq!(say(&mut e, only, &one, 30), (said.clone(), samples));
    ask(&mut e, 1, &other);
    let written = go_on(&mut e, 1, 20);
    assert_eq!(say(&mut e, Row { stream: 1, ..only }, &one, 30), (said.clone(), samples));
    assert_eq!(say(&mut load(false), only, &one, 30), (said, samples));

    let (mixed, _) = say(&mut e, both, &one, turns[0] + turns[1] + 1);
    let speech: Vec<bool> = {
        let spans = mixed.input().images;
        let within = |i: usize| spans.iter().any(|p| (p.first..p.first + p.image.tokens()).contains(&i));
        (0..mixed.len()).map(within).collect()
    };
    let first = speech.iter().position(|&s| s).unwrap();
    assert!(first == turns[0] && speech[first..].iter().take_while(|&&s| s).count() <= turns[1], "{speech:?}");
    // both at once
    let mut tokens = [vec![], vec![]];
    let row = Row { stream: 1, ..GREEDY };
    ask(&mut e, 1, &other);
    e.begin(both, &one, true, &mut |_| true).unwrap();
    e.spoken(0);
    while tokens[1].len() < 20 {
        e.decode(&[both, row], &mut |i, token| {
            tokens[i].push(token);
            tokens[1].len() < 20
        })
        .unwrap();
    }
    assert_eq!(tokens[1], written);
    assert!(tokens[0].iter().zip(&mixed.input().tokens[1..]).all(|(a, b)| a == b));

    // the next prompt has all of the answer in it
    let mut e = load(true);
    let (mixed, _) = say(&mut e, both, &one, 25);
    let mut next = one.clone();
    let answer = Answer::from_bytes(&mixed.to_bytes()).unwrap().input();
    next.tokens.extend(&answer.tokens);
    next.images.extend(answer.images.into_iter().map(|p| Placed { first: p.first + one.len(), ..p }));
    next.tokens.extend(text(20, 3, vocabulary));
    next.check_images(e.readers()).unwrap();
    // what was said last has not been read yet
    let (reused, _, got) = ask(&mut e, 0, &next);
    assert_eq!(reused, one.len() + 24);
    let off = apart(&ask(&mut load(true), 0, &next).2, &got);
    assert!(off < ROUNDING, "read at once: {off}");

    let forms = vec![u32::MAX; vocabulary.div_ceil(32)];
    let formed = Row { allowed: Some(&forms), ..only };
    assert!(e.begin(formed, &one, false, &mut |_| true).is_err());
}

/// Experts from the disk, with room in VRAM and RAM for the fewest that work, do not change a bit.
pub fn on_the_disk<N: Network>(load: impl Fn(Options) -> Engine<N>, vocabulary: usize) {
    let mut whole = load(Options { cpu_layers: Some(0), chunk: Some(64), ..Options::default() });
    let names = beetle_engine::expert_names(whole.model()).unwrap();
    let layers = beetle_store::layers(whole.model(), &names).unwrap();
    // the store's buffers are rounded up and have a page at their end
    let bytes = 24 * layers.iter().map(|l| l.shape.slot()).max().unwrap();
    let vram = 2 * whole.gpu().vram().charge(1).unwrap() + (1 << 16) + bytes;
    let mut some = load(Options { stream: Some(vram), ram: Some(bytes), chunk: Some(64), ..Options::default() });
    for n in [3, 200] {
        let prompt = text(n, 7, vocabulary);
        assert_eq!(begin(&mut whole, 0, &prompt), begin(&mut some, 0, &prompt), "{n} tokens");
        for token in text(20, 8, vocabulary) {
            whole.step(0, token).unwrap();
            some.step(0, token).unwrap();
            assert!(some.logits().unwrap() == whole.logits().unwrap(), "a step after {n} tokens");
        }
    }
}

/// A model whose file has all matrices in half precision, F16 or BF16 by layer, says the same as with them in Q8_0: in
/// VRAM, and with layers in RAM for the CPU.
pub fn halves<N: Network>(model: &Path) {
    let file = Gguf::open(model).unwrap();
    let mut copy = Writer::default();
    file.kv.iter().for_each(|(key, value)| copy.kv(key, value.clone()));
    for t in &file.tensors {
        let layer = t.name.strip_prefix("blk.").and_then(|rest| rest.split('.').next()?.parse::<usize>().ok());
        let (mut fmt, mut data) = (t.ty.id(), file.data(t).to_vec());
        if fmt == codecs::Q8_0 {
            let values = data.chunks_exact(t.row_bytes()).flat_map(|row| codecs::dequant_row(fmt, row, t.row_len()));
            (fmt, data) = match layer.is_some_and(|l| l % 2 == 1) {
                true => (codecs::BF16, values.flat_map(|v| bf16::from_f32(v).to_le_bytes()).collect()),
                false => (codecs::F16, values.flat_map(|v| f16::from_f32(v).to_le_bytes()).collect()),
            };
        }
        copy.tensor(&t.name, &t.dims.iter().map(|&n| n as usize).collect::<Vec<_>>(), fmt, data);
    }
    let path = model.with_extension("halves.gguf");
    copy.write(&path).unwrap();
    let load = |file: &Path, cpu_layers| {
        let (context, cpu_layers, drafts) = (Some(512), Some(cpu_layers), Some(0));
        let options = Options { context, cpu_layers, drafts, ..Options::default() };
        Engine::<N>::load(Gguf::open(file).unwrap(), &options, &mut |_, _| {}).unwrap()
    };
    let tokens = input(&text(150, 23, 256));
    let want = ask(&mut load(model, 0), 0, &tokens).2;
    for cpu_layers in [0, 2] {
        let mut e = load(&path, cpu_layers);
        let off = apart(&want, &ask(&mut e, 0, &tokens).2);
        // the weights are rounded once more, and activations are not where the kernels take floats
        assert!(off < 3.0 * ROUNDING, "{cpu_layers} layers in RAM: {off}");
        let before = e.logits().unwrap();
        e.step(0, 5).unwrap();
        assert!(apart(&before, &e.logits().unwrap()) > ROUNDING);
    }
}

/// An adapter for all of a model's matrices with layers of their own but routed experts, of several ranks, against the
/// model with the same changes in its weights, which `merged` writes: in chunks, token by token, and with two streams
/// at once.
pub fn adapters<N: Network>(model: &Path, merged: impl Fn(HashMap<String, Vec<f32>>) -> PathBuf) {
    let header = Header::read(model).unwrap();
    let matrices = header.tensors.iter().filter(|t| [codecs::F16, codecs::Q8_0].contains(&t.ty.id()));
    let targets: Vec<_> = matrices
        .filter(|t| !t.name.ends_with("token_embd.weight") && !t.name.contains("_exps."))
        .zip([5, 16, 40, 100].iter().cycle())
        .map(|(t, &rank)| (t.name.clone(), t.row_len(), t.n_rows(), rank))
        .collect();
    let path = model.with_extension("lora.gguf");
    let merged = merged(adapter(&path, header.arch().unwrap(), &targets));
    let load_with = |file: &Path, lora: Option<&PathBuf>, chunk, cpu_layers| {
        let (context, chunk, drafts, lora) = (Some(512), Some(chunk), Some(0), lora.cloned());
        let options = Options { context, chunk, drafts, lora, streams: 2, cpu_layers, ..Options::default() };
        Engine::<N>::load(Gguf::open(file).unwrap(), &options, &mut |_, _| {}).unwrap()
    };
    let load = |file: &Path, lora, chunk| load_with(file, lora, chunk, Some(0));
    let tokens = text(150, 21, 256);
    let ask = |e: &mut Engine<N>| ask(e, 0, &input(&tokens)).2;
    let want = ask(&mut load(model, Some(&path), 512));
    // changed weights are rounded again, which made a difference of up to 0.08
    let off = apart(&want, &ask(&mut load(&merged, None, 512)));
    assert!(off < 3.0 * ROUNDING, "in the weights: {off}");
    let unchanged = apart(&want, &ask(&mut load(model, None, 512)));
    assert!(unchanged > 6.0 * ROUNDING, "without: {unchanged}");
    // chunks of 6 leave the layers in RAM to the CPU
    for (chunk, cpu_layers) in [(6, 0), (40, 0), (6, 2), (40, 2)] {
        let mut e = load_with(model, Some(&path), chunk, Some(cpu_layers));
        assert_eq!(e.adapted_by(), Some(path.file_stem().unwrap().to_str().unwrap()));
        let off = apart(&want, &ask(&mut e));
        assert!(off < ROUNDING, "chunks of {chunk}, {cpu_layers} layers in RAM: {off}");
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
    for ((prompt, together), alone) in short.iter().zip(&together).zip(&alone) {
        if let Some(i) = (0..alone.len()).find(|&i| together[i] != alone[i]) {
            leads_to(&mut e, &[prompt, &together[..i]].concat(), together[i]);
        }
    }
}
