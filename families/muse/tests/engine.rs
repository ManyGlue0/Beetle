//! The engine against itself, on a small model with random weights: however a sequence is read, what follows must be
//! the same.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use monopoly_core::{Gguf, Value};
use monopoly_muse::{Engine, Options};
use monopoly_runtime::{Model, Row};
use monopoly_testing::{
    Build, GREEDY, ROUNDING, adapters, alone, apart, around, ask, begin, go_on, going_back, input, leads_to, picture,
};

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
/// `second`: a DFlash2.
fn drafter(second: bool) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 2] = [const { OnceLock::new() }; 2];
    PATHS[usize::from(second)].get_or_init(|| write_drafter(second)).clone()
}

fn write_drafter(second: bool) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-muse-dflash{}.gguf", if second { 2 } else { 1 }));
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
    ] {
        b.number(&format!("dflash.{key}"), v);
    }
    let sizes = [("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", 256), ("selector_top_k", 16)];
    for (key, v) in sizes.into_iter().filter(|_| second) {
        b.number(&format!("dflash.{key}"), v);
    }
    b.float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    b.float("dflash.rope.freq_base", 5e5);
    b.file.kv("dflash.attention.sliding_window_pattern", Value::Arr(vec![Value::Bool(true), Value::Bool(false)]));
    b.file.kv("dflash.target_layers", Value::Arr([1, 4].map(Value::I32).to_vec()));
    b.number("tokenizer.ggml.mask_token_id", 270);

    b.matrix("fc.weight", 2 * D, D, false);
    if second {
        b.matrix("selector_hidden.weight", D, 256, true);
        b.matrix("selector_predecessor.weight", 256, VOCAB, true);
        b.matrix("selector_successor.weight", 256, VOCAB, true);
    }
    b.values("enc.output_norm.weight", &[D], 1.0, 0.1);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    for l in 0..2 {
        let name = |s: &str| format!("blk.{l}.{s}");
        for part in ["attn", "ffn"] {
            b.values(&name(&format!("{part}_norm.weight")), &[D], 1.0, 0.1);
            if second {
                b.values(&name(&format!("{part}_conv_base")), &[D, 2, 2], 0.5, 0.2);
                b.matrix(&name(&format!("{part}_conv_proj.weight")), D, D / 4, true);
            }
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

#[test]
fn chunks_and_steps() {
    let _alone = alone();
    for mixed in [false, true] {
        let load = |chunk| load(mixed, Options { chunk: Some(chunk), ..Options::default() });
        monopoly_testing::chunks_and_steps(load, VOCAB);
    }
}

#[test]
fn on_the_cpu() {
    let _alone = alone();
    for mixed in [false, true] {
        monopoly_testing::on_the_cpu(|options| load(mixed, options), LAYERS, VOCAB);
    }
}

#[test]
fn recorded() {
    let _alone = alone();
    monopoly_testing::recorded(|record| load(true, Options { record, streams: 2, ..Options::default() }), VOCAB);
}

/// The windows of some go around.
#[test]
fn streams() {
    let _alone = alone();
    let mut e = load(false, Options { streams: 3, chunk: Some(16), ..Options::default() });
    monopoly_testing::streams(&mut e, [100, 3, 170], VOCAB);
}

#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let mut e = load(false, Options { chunk: Some(16), ..Options::default() });
    let cases = [(0, 180, 180), (0, 150, 150), (0, 100, 0), (30, 190, 190), (100, 200, 200), (100, 190, 0)];
    going_back(&mut e, VOCAB, &cases);
}

/// The drafter guesses the same whatever way it got to know the text (rounding can change some, as the candidates of a
/// random model are close to each other), and its guesses do not change what is written.
#[test]
fn drafts() {
    let _alone = alone();
    [true, false].into_iter().for_each(drafts_of);
}

fn drafts_of(second: bool) {
    let load = |chunk, streams, drafts| {
        let drafter = Some(drafter(second));
        load(false, Options { chunk: Some(chunk), streams, drafts, drafter, ..Options::default() })
    };
    let prompt = text(150, 11);
    let mut plain = load(16, 1, Some(0));
    let mut written = vec![begin(&mut plain, 0, &prompt).1];
    written.extend(go_on(&mut plain, 0, 30));

    // also with layers in RAM
    let drafter = Some(self::drafter(second));
    let some = Options { chunk: Some(16), drafts: Some(BLOCK - 1), drafter, cpu_layers: Some(2), ..Options::default() };
    let mut e = load(16, 2, Some(BLOCK - 1));
    let mut drafted = Vec::new();
    for e in [&mut self::load(false, some), &mut e] {
        begin(e, 0, &prompt);
        // the same text, unless rounding decides between two tokens
        drafted = go_on(e, 0, 30);
        if let Some(i) = (0..30).find(|&i| drafted[i] != written[1 + i]) {
            leads_to(&mut plain, &[&prompt[..], &written[..=i]].concat(), drafted[i]);
        }
    }
    written.truncate(1);
    written.extend(drafted);
    let guesses = e.guesses(0, written[30], BLOCK - 1).unwrap();
    let alike = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a == b).count();
    let same = |other: Vec<u32>| alike(&other, &guesses);
    // all of it as a prompt, in chunks of other sizes
    let all = [&prompt[..], &written[..30]].concat();
    for chunk in [16, 7, 512] {
        let mut e = load(chunk, 1, None);
        leads_to(&mut e, &all, written[30]);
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
    let together = e.guesses(0, written[30], BLOCK - 1).unwrap();
    // rounding can have led to another text
    let all = e.read(0).to_vec();
    begin(&mut e, 0, &all);
    assert!(alike(&together, &e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "together");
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
    assert!(none(Options { drafts: Some(BLOCK), drafter: Some(drafter(true)), ..Options::default() }));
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
    let reader = spare.readers().images.unwrap();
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
    let mut drafting = load(64, 1, Some(drafter(true)));
    assert_eq!(ask(&mut drafting, 0, &one).1, first);
    assert_eq!(go_on(&mut drafting, 0, 5), written[1..]);
}

#[test]
fn halves() {
    let _alone = alone();
    for mixed in [false, true] {
        monopoly_testing::halves::<monopoly_muse::model::Model>(&model(mixed));
    }
}

#[test]
fn adapted() {
    let _alone = alone();
    for mixed in [false, true] {
        adapters::<monopoly_muse::model::Model>(&model(mixed), |changes| write(mixed, changes));
    }
}
