//! The engine against itself, on a small model with random weights: however a sequence is read, what follows must be the
//! same.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use monopoly_core::{Gguf, Value};
use monopoly_muse::{Engine, Options};
use monopoly_runtime::{Model, Row};
use monopoly_testing::{Build, GREEDY, ROUNDING, adapters, alone, apart, around, ask, begin, go_on, input, picture};

const D: usize = 384;
const HEADS: usize = 4;
const FF: usize = 640;
/// The fourth attends to everything.
const LAYERS: usize = 5;
const VOCAB: usize = 288;
const WINDOW: usize = 40;
/// The token for a part of an image.
const IMAGE: usize = 280;
/// Rows of the drafter's blocks.
const BLOCK: usize = 8;

/// `mixed`: with formats that do not let tensors share a matrix.
fn model(mixed: bool) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 2] = [OnceLock::new(), OnceLock::new()];
    PATHS[usize::from(mixed)].get_or_init(|| write(mixed, HashMap::new())).clone()
}

/// `merged`: what to add to some matrices.
fn write(mixed: bool, merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-muse-{mixed}{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    b.file.kv("general.architecture", Value::Str("muse-glimmer".into()));
    let kv_heads = 2;
    for (key, v) in [
        ("block_count", LAYERS),
        ("embedding_length", D),
        ("context_length", 4096),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.sliding_window", WINDOW),
    ] {
        b.number(&format!("muse-glimmer.{key}"), v);
    }
    for (key, v) in [
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("rope.freq_base", 5e5),
        ("logit_scale", 0.7),
        ("final_logit_softcapping", 20.0),
    ] {
        b.float(&format!("muse-glimmer.{key}"), v);
    }
    b.vocabulary("inkling2", VOCAB, &[(IMAGE, "<|patch|>")]);

    b.matrix("token_embd.weight", D, VOCAB, false);
    b.matrix("output.weight", D, VOCAB, false);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    for l in 0..LAYERS {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        for norm in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            b.values(&name(norm), &[D], 1.0, 0.1);
        }
        b.matrix(&name("attn_q"), D, HEADS * 128, false);
        b.matrix(&name("attn_gate"), D, HEADS * 128, mixed);
        b.matrix(&name("attn_k"), D, kv_heads * 128, mixed);
        b.matrix(&name("attn_v"), D, kv_heads * 128, false);
        b.matrix(&name("attn_output"), HEADS * 128, D, mixed);
        b.values(&name("attn_q_norm"), &[128], 1.0, 0.1);
        b.values(&name("attn_k_norm"), &[128], 1.0, 0.1);
        b.matrix(&name("ffn_gate"), D, FF, mixed);
        b.matrix(&name("ffn_up"), D, FF, false);
        b.matrix(&name("ffn_down"), FF, D, mixed);
    }
    b.file.write(&path).unwrap();
    path
}

/// A drafter for it with a layer that sees a window and one that sees everything.
fn drafter() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(write_drafter).clone()
}

fn write_drafter() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-muse-dflash.gguf");
    let mut b = Build::new(6);
    b.file.kv("general.architecture", Value::Str("dflash".into()));
    let kv_heads = 2;
    for (key, v) in [
        ("block_count", 2),
        ("embedding_length", D),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", 128),
        ("attention.sliding_window", WINDOW),
        ("block_size", BLOCK),
        ("conv_kernel_size", 2),
        ("conv_group_size", 16),
        ("selector_rank", 256),
        ("selector_top_k", 16),
    ] {
        b.number(&format!("dflash.{key}"), v);
    }
    b.float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    b.float("dflash.rope.freq_base", 5e5);
    b.file.kv("dflash.attention.sliding_window_pattern", Value::Arr(vec![Value::Bool(true), Value::Bool(false)]));
    b.file.kv("dflash.target_layers", Value::Arr([1, 4].map(Value::I32).to_vec()));
    b.number("tokenizer.ggml.mask_token_id", 270);

    b.matrix("fc.weight", 2 * D, D, false);
    b.matrix("selector_hidden.weight", D, 256, true);
    b.matrix("selector_predecessor.weight", 256, VOCAB, true);
    b.matrix("selector_successor.weight", 256, VOCAB, true);
    b.values("enc.output_norm.weight", &[D], 1.0, 0.1);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    for l in 0..2 {
        let name = |s: &str| format!("blk.{l}.{s}");
        for part in ["attn", "ffn"] {
            b.values(&name(&format!("{part}_norm.weight")), &[D], 1.0, 0.1);
            b.values(&name(&format!("{part}_conv_base")), &[D, 2, 2], 0.5, 0.2);
            b.matrix(&name(&format!("{part}_conv_proj.weight")), D, D / 4, true);
        }
        b.matrix(&name("attn_q.weight"), D, HEADS * 128, false);
        b.matrix(&name("attn_k.weight"), D, kv_heads * 128, false);
        b.matrix(&name("attn_v.weight"), D, kv_heads * 128, false);
        b.matrix(&name("attn_output.weight"), HEADS * 128, D, false);
        b.values(&name("attn_q_norm.weight"), &[128], 1.0, 0.1);
        b.values(&name("attn_k_norm.weight"), &[128], 1.0, 0.1);
        b.matrix(&name("ffn_gate.weight"), D, FF, false);
        b.matrix(&name("ffn_up.weight"), D, FF, false);
        b.matrix(&name("ffn_down.weight"), FF, D, false);
    }
    b.file.write(&path).unwrap();
    path
}

fn load(mixed: bool, options: Options) -> Engine {
    let small = Options { context: options.context.or(Some(512)), ..options };
    Engine::load(Gguf::open(model(mixed)).unwrap(), &small, &mut |_, _| {}).unwrap()
}

fn text(n: usize, seed: u64) -> Vec<u32> {
    monopoly_testing::text(n, seed, VOCAB)
}

/// A prompt gives the same logits in chunks of any size and token by token, and every token counts.
#[test]
fn chunks_and_steps() {
    let _alone = alone();
    for mixed in [false, true] {
        let mut engines = [3, 8, 50, 512].map(|n| load(mixed, Options { chunk: Some(n), ..Options::default() }));
        for n in [1, 2, 9, 70, 400] {
            let tokens = text(n, 1);
            let e = &mut engines[0];
            e.reset(0).unwrap();
            tokens.iter().for_each(|&token| e.step(0, token).unwrap());
            let steps = e.logits().unwrap();
            let read = |e: &mut Engine, tokens: &[u32]| {
                e.reset(0).unwrap();
                assert!(e.prefill(0, tokens, &mut |_| true).unwrap());
                e.logits().unwrap()
            };
            for e in &mut engines {
                let apart = apart(&steps, &read(e, &tokens));
                assert!(apart < ROUNDING, "{n} tokens in chunks, mixed {mixed}: {apart}");
            }
            let mut other = tokens.clone();
            other[n - 1] = (other[n - 1] + 1) % VOCAB as u32;
            assert!(apart(&steps, &read(&mut engines[3], &other)) > 0.5);
        }
    }
}

/// Recorded steps are the same steps, also when another stream comes between them.
#[test]
fn recorded() {
    let _alone = alone();
    let texts = [true, false].map(|record| {
        let mut e = load(true, Options { record, streams: 2, ..Options::default() });
        begin(&mut e, 0, &text(60, 4));
        begin(&mut e, 1, &text(5, 5));
        let mut out = go_on(&mut e, 0, 10);
        out.extend(go_on(&mut e, 1, 50));
        out.extend(go_on(&mut e, 0, 10));
        (out, e.logits().unwrap())
    });
    assert_eq!(texts[0], texts[1]);
}

/// Streams write the same together as alone, while the windows of some go around.
#[test]
fn streams() {
    let _alone = alone();
    let prompts = [text(100, 5), text(3, 6), text(170, 7)];
    let mut e = load(false, Options { streams: 3, chunk: Some(16), ..Options::default() });
    let alone = [0, 1, 2].map(|s| {
        let first = begin(&mut e, 0, &prompts[s]).1;
        let all = [vec![first], go_on(&mut e, 0, 40)].concat();
        e.reset(0).unwrap();
        all
    });
    let rows = [2, 0, 1].map(|stream| Row { stream, ..GREEDY });
    let mut together = rows.map(|row| vec![begin(&mut e, row.stream, &prompts[row.stream]).1]);
    for _ in 0..40 {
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

/// A stream goes on from wherever a prompt leaves what it has, if the windows still hold what is before that, and
/// otherwise from the copy after its last prompt.
#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let mut e = load(false, Options { chunk: Some(16), ..Options::default() });
    let first = text(200, 8);
    let fork = |n: usize, seed: u64| [&first[..n], &text(20, seed)].concat();
    let fresh = |e: &mut Engine, prompt: &[u32]| {
        e.reset(0).unwrap();
        assert_eq!(begin(e, 0, prompt).0, 0);
        (e.logits().unwrap(), go_on(e, 0, 5))
    };
    // (how much is written after the first prompt, where the next one leaves it, how much of it is known)
    for (written, at, known) in [(0, 180, 180), (0, 150, 150), (0, 100, 0), (30, 190, 190), (100, 200, 200), (100, 190, 0)] {
        let next = fork(at, 9);
        let (want, after) = fresh(&mut e, &next);
        begin(&mut e, 0, &[1]);
        assert_eq!(begin(&mut e, 0, &first).0, 0);
        go_on(&mut e, 0, written);
        let what = format!("{written} tokens after the prompt, and back to {at}");
        assert_eq!(e.reusable(0, &input(&next)), known, "{what}");
        assert_eq!(begin(&mut e, 0, &next).0, known, "{what}");
        let apart = apart(&want, &e.logits().unwrap());
        assert!(apart < ROUNDING, "{what}: {apart}");
        assert_eq!(go_on(&mut e, 0, 5), after, "{what}");
    }
}

/// The drafter guesses the same whatever way it got to know the text (rounding can change some, as the candidates of a
/// random model are close to each other), and its guesses do not change what is written.
#[test]
fn drafts() {
    let _alone = alone();
    let load = |chunk, streams, drafts| {
        let drafter = Some(drafter());
        load(false, Options { chunk: Some(chunk), streams, drafts, drafter, ..Options::default() })
    };
    let prompt = text(150, 11);
    let mut plain = load(16, 1, Some(0));
    let mut written = vec![begin(&mut plain, 0, &prompt).1];
    written.extend(go_on(&mut plain, 0, 30));

    let mut e = load(16, 2, Some(BLOCK - 1));
    begin(&mut e, 0, &prompt);
    assert_eq!(go_on(&mut e, 0, 30), written[1..]);
    let guesses = e.guesses(0, written[30], BLOCK - 1).unwrap();
    let same = |other: Vec<u32>| other.iter().zip(&guesses).filter(|(a, b)| a == b).count();
    // all of it as a prompt, in chunks of other sizes
    let all = [&prompt[..], &written[..30]].concat();
    for chunk in [16, 7, 512] {
        let mut e = load(chunk, 1, None);
        assert_eq!(begin(&mut e, 0, &all).1, written[30]);
        assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "chunks of {chunk}");
    }
    // the end of it token by token, and together with another stream
    begin(&mut e, 0, &all[..160]);
    for &token in &all[160..] {
        e.step(0, token).unwrap();
    }
    assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "steps");
    begin(&mut e, 0, &prompt);
    begin(&mut e, 1, &text(90, 12));
    for _ in 0..30 {
        e.decode(&[GREEDY, Row { stream: 1, ..GREEDY }], &mut |_, _| true).unwrap();
    }
    assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "together");
    // another text leads to other guesses
    begin(&mut e, 0, &text(180, 13));
    assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) < 2);
}

#[test]
fn limits() {
    let _alone = alone();
    let mut e = load(false, Options { context: Some(20), ..Options::default() });
    assert!(e.begin(GREEDY, &input(&text(21, 1)), true, &mut |_| true).is_err());
    begin(&mut e, 0, &text(20, 1));
    assert!(e.decode(&[GREEDY], &mut |_, _| true).is_err());
    let none = |options| Engine::load(Gguf::open(model(false)).unwrap(), &options, &mut |_, _| {}).is_err();
    assert!(none(Options { drafts: Some(2), ..Options::default() }));
    assert!(none(Options { drafts: Some(BLOCK), drafter: Some(drafter()), ..Options::default() }));
    assert!(none(Options { drafter: Some(model(false)), ..Options::default() }));
    assert!(none(Options { context: Some(5000), ..Options::default() }));
}

/// Images over several chunks and in several streams, with a drafter too.
#[test]
fn images() {
    let _alone = alone();
    let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-muse-vision.gguf");
    monopoly_vision::tiny::write(&encoder, &monopoly_vision::tiny::MUSE, D).unwrap();
    let load = |chunk, streams, drafter| {
        let images = Some(encoder.clone());
        load(false, Options { images, chunk: Some(chunk), streams, drafter, ..Options::default() })
    };
    let spare = load(64, 1, None);
    let reader = spare.images().unwrap();
    let words: Vec<u32> = text(60, 13).into_iter().filter(|&t| t != IMAGE as u32).collect();
    let [one, other] =
        [1, 2].map(|seed| around(reader, &words[..30], &picture(140, 196, seed), &words[30..]));
    assert_eq!(one.len(), words.len() + 5 * 7);

    let mut e = load(64, 2, None);
    let (_, first, want) = ask(&mut e, 0, &one);
    let (_, _, differs) = ask(&mut e, 1, &other);
    assert!(apart(&want, &differs) > 2.0 * ROUNDING);
    let written = [vec![first], go_on(&mut e, 0, 5)].concat();
    assert!(apart(&want, &ask(&mut load(33, 1, None), 0, &one).2) < ROUNDING);
    // the same again is known
    assert_eq!(e.reusable(1, &other), other.len());
    let mut drafting = load(64, 1, Some(drafter()));
    assert_eq!(ask(&mut drafting, 0, &one).1, first);
    assert_eq!(go_on(&mut drafting, 0, 5), written[1..]);
}

#[test]
fn adapted() {
    let _alone = alone();
    for mixed in [false, true] {
        adapters::<monopoly_muse::model::Model>(&model(mixed), |changes| write(mixed, changes));
    }
}
