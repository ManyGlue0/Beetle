//! The engine against itself, on small models with random weights.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use monopoly_core::{Gguf, Sampling, Value};
use monopoly_lfm::{Engine, Options};
use monopoly_runtime::{Input, Model, Reading, Row, Slot};
use monopoly_testing::{Build, adapters, alone, apart, begin, dflash, going_back, input, text};
use monopoly_vision::tiny;

const D: usize = 384;
const FF: usize = 640;
const VOCAB: usize = 288;
/// Experts, those a token goes to, their size, and the layers before the first that has them. About half of the scores
/// are near 0, so that it matters little which of two experts a token goes to after a near-tie.
const EXPERTS: [usize; 4] = [24, 16, 256, 2];
const WINDOW: usize = 40;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Version {
    /// Heads of 64, all attention over everything, and convolutions over 3 tokens.
    Lfm2,
    /// The same with experts after the first layers.
    Moe,
    /// Heads of 128 with gates and norms after the blocks, windows, two rope bases, and convolutions over 7 tokens.
    Lfm3,
    /// The same, but it reads both ways and only answers questions.
    D1,
    /// Like the first, but it reads both ways with its convolutions too, and has blocks of their own for the answers.
    Omni,
}

use Version::{D1, Lfm2, Lfm3, Moe, Omni};

/// KV heads of each layer, 0 for a convolution, and whether its attention has a window.
const LAYERS: [(usize, bool); 6] = [(0, false), (2, true), (0, false), (0, false), (2, false), (0, false)];

fn model(version: Version) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 5] = [const { OnceLock::new() }; 5];
    PATHS[version as usize].get_or_init(|| write(version, HashMap::new())).clone()
}

/// `merged`: what to add to some matrices.
fn write(version: Version, merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-{version:?}{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    let newer = matches!(version, Lfm3 | D1);
    let (arch, heads, size, conv) = match version {
        Lfm2 => ("lfm2", 8, 64, 3),
        Omni => ("lfm2", 4, 64, 3),
        Moe => ("lfm2moe", 8, 64, 3),
        Lfm3 | D1 => ("lfm3", 4, 128, 7),
    };
    b.file.kv("general.architecture", Value::Str(arch.into()));
    for (key, v) in [
        ("block_count", LAYERS.len() + if version == Omni { 2 } else { 0 }),
        ("embedding_length", D),
        ("context_length", 4096),
        ("attention.head_count", heads),
        ("attention.key_length", size),
        ("shortconv.l_cache", conv),
    ] {
        b.number(&format!("{arch}.{key}"), v);
    }
    if version == Omni {
        let widths = [vec![Value::I32(FF as i32); LAYERS.len()], vec![Value::I32(256); 2]].concat();
        b.file.kv("lfm2.feed_forward_length", Value::Arr(widths));
        b.file.kv("lfm2.attention.causal", Value::Bool(false));
        b.number("lfm2.decision.block_count", 2);
        b.float("lfm2.attention.layer_norm_epsilon", 1e-5);
    } else {
        b.number(&format!("{arch}.feed_forward_length"), FF);
    }
    b.float(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
    b.float(&format!("{arch}.rope.freq_base"), 1e6);
    let kv_heads = LAYERS.map(|(kv, _)| Value::I32(kv as i32)).to_vec();
    b.file.kv(format!("{arch}.attention.head_count_kv"), Value::Arr(kv_heads));
    let [experts, used, inner, dense] = EXPERTS;
    if version == Moe {
        let numbers = [
            ("count", experts),
            ("used_count", used),
            ("feed_forward_length", inner),
            ("gating_func", 2),
        ];
        numbers.into_iter().for_each(|(key, v)| b.number(&format!("{arch}.expert_{key}"), v));
        b.number("lfm2moe.leading_dense_block_count", dense);
    }
    if newer {
        b.number("lfm3.attention.sliding_window", WINDOW);
        b.float("lfm3.rope.freq_base_swa", 1e4);
        let windows = LAYERS.map(|(_, window)| Value::Bool(window)).to_vec();
        b.file.kv("lfm3.attention.sliding_window_pattern", Value::Arr(windows));
        b.values("rope_freqs.weight", &[size / 2], 4.0, 1.0);
    }
    if version == D1 {
        b.file.kv("lfm3.attention.causal", Value::Bool(false));
    }
    let speech = ["<|audio_out|>", "<|audio_start|>", "<|mixed_start|>", "<|text_end|>"];
    let specials = ["<|audio|>"].into_iter().chain(speech).enumerate();
    b.vocabulary("lfm2", VOCAB, &specials.map(|(i, name)| (280 + i, name)).collect::<Vec<_>>());

    b.matrix("token_embd.weight", D, VOCAB, false);
    b.values(if newer { "output_norm.weight" } else { "token_embd_norm.weight" }, &[D], 1.0, 0.1);
    for (l, (kv, _)) in LAYERS.into_iter().enumerate() {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        for norm in ["attn_norm", "ffn_norm"] {
            b.values(&name(norm), &[D], 1.0, 0.1);
        }
        if newer {
            for norm in ["post_attention_norm", "post_ffw_norm"] {
                b.values(&name(norm), &[D], 1.0, 0.1);
            }
        }
        if kv == 0 {
            b.matrix(&name("shortconv.in_proj"), D, 3 * D, false);
            b.values(&name("shortconv.conv"), &[conv, D], 0.0, 0.7);
            b.matrix(&name("shortconv.out_proj"), D, D, false);
        } else {
            b.matrix(&name("attn_q"), D, heads * size, false);
            b.matrix(&name("attn_k"), D, kv * size, false);
            b.matrix(&name("attn_v"), D, kv * size, false);
            b.matrix(&name("attn_output"), heads * size, D, false);
            b.values(&name("attn_q_norm"), &[size], 1.0, 0.1);
            b.values(&name("attn_k_norm"), &[size], 1.0, 0.1);
            if newer {
                b.matrix(&name("attn_gate"), D, heads, false);
            }
        }
        if version == Moe && l >= dense {
            b.values(&name("ffn_gate_inp"), &[D, experts], 0.0, 0.5);
            b.values(&format!("blk.{l}.exp_probs_b.bias"), &[experts], 0.0, 0.01);
            b.matrix(&name("ffn_gate_exps"), D, inner * experts, false);
            b.matrix(&name("ffn_up_exps"), D, inner * experts, false);
            b.matrix(&name("ffn_down_exps"), inner, D * experts, false);
            continue;
        }
        b.matrix(&name("ffn_gate"), D, FF, false);
        b.matrix(&name("ffn_up"), D, FF, false);
        b.matrix(&name("ffn_down"), FF, D, false);
    }
    if version == Omni {
        write_scorer(&mut b);
    }
    b.file.write(&path).unwrap();
    path
}

fn write_scorer(b: &mut Build) {
    let both = |b: &mut Build, name: &str, k: Option<usize>, n: usize| {
        match k {
            Some(k) => b.matrix(&format!("{name}.weight"), k, n, false),
            None => b.values(&format!("{name}.weight"), &[n], 1.0, 0.1),
        }
        b.values(&format!("{name}.bias"), &[n], 0.0, 0.1);
    };
    for l in LAYERS.len()..LAYERS.len() + 2 {
        let name = |s: &str| format!("blk.{l}.{s}");
        both(b, &name("attn_norm"), None, D);
        both(b, &name("attn_qkv"), Some(D), 3 * D);
        both(b, &name("attn_output"), Some(D), D);
        both(b, &name("ffn_norm"), None, D);
        both(b, &name("ffn_up"), Some(D), 256);
        both(b, &name("ffn_down"), Some(256), D);
    }
    both(b, "cls.norm", None, D);
    both(b, "cls", Some(D), D);
    both(b, "cls.output", Some(D), 1);
    b.values("token_types.weight", &[D, 3], 0.0, 0.5);
}

fn load(version: Version, options: Options) -> Engine {
    let small = Options { context: options.context.or(Some(512)), ..options };
    Engine::load(Gguf::open(model(version)).unwrap(), &small, &mut |_, _| {}).unwrap()
}

#[test]
fn chunks_and_steps() {
    let _alone = alone();
    for version in [Lfm2, Moe, Lfm3] {
        let load = |chunk| load(version, Options { chunk: Some(chunk), ..Options::default() });
        monopoly_testing::chunks_and_steps(load, VOCAB);
    }
}

#[test]
fn every_logit() {
    let _alone = alone();
    monopoly_testing::every_logit(&mut load(Lfm3, Options::default()), VOCAB);
}

#[test]
fn recorded() {
    let _alone = alone();
    monopoly_testing::recorded(|record| load(Lfm3, Options { record, streams: 2, ..Options::default() }), VOCAB);
}

/// The rows of the convolutions go around, and the windows.
#[test]
fn streams() {
    let _alone = alone();
    for version in [Lfm2, Moe, Lfm3] {
        let mut e = load(version, Options { streams: 3, chunk: Some(16), ..Options::default() });
        monopoly_testing::streams(&mut e, [100, 3, 170], VOCAB);
    }
}

#[test]
fn on_the_disk() {
    let _alone = alone();
    monopoly_testing::on_the_disk(|options| load(Moe, options), VOCAB);
}

#[test]
fn on_the_cpu() {
    let _alone = alone();
    for version in [Lfm2, Moe, Lfm3] {
        // the layers before the first with experts stay where they are
        let layers = LAYERS.len() - if version == Moe { EXPERTS[3] } else { 0 };
        monopoly_testing::on_the_cpu(|options| load(version, options), layers, VOCAB);
    }
    // questions that are read as a whole, copied to the GPU and not
    for n in [300, 20] {
        let prompt = text(n, 1, VOCAB);
        let ask = |cpu_layers| {
            let mut e = load(D1, Options { cpu_layers: Some(cpu_layers), ..Options::default() });
            decide(&mut e, &prompt, 5, &[n / 2, n], &[n / 2 - 1, n - 1])
        };
        let (want, got) = (ask(0), ask(3));
        assert!(want.iter().zip(&got).all(|(a, b)| apart(a, b) < 0.05), "{want:?} and {got:?}");
    }
}

/// The convolutions remember 64 tokens more than they need.
#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let cases = [(0, 180, 180), (0, 136, 136), (0, 100, 0), (30, 190, 190), (100, 200, 200), (100, 190, 0)];
    going_back(&mut load(Lfm2, Options { chunk: Some(16), ..Options::default() }), VOCAB, &cases);
    going_back(&mut load(Lfm3, Options { chunk: Some(16), ..Options::default() }), VOCAB, &cases[..2]);
    // with room for the whole context nothing is ever lost
    let small = Options { context: Some(60), ..Options::default() };
    let mut e = load(Lfm2, small);
    begin(&mut e, 0, &text(50, 1, VOCAB));
    assert_eq!(begin(&mut e, 0, &text(50, 1, VOCAB)[..10]).0, 9);
}

/// Guesses that are taken back leave nothing behind in the convolutions.
#[test]
fn drafts() {
    let _alone = alone();
    for (version, taps) in [(Lfm3, [1, 4]), (Moe, [0, 5])] {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-{version:?}-dflash.gguf"));
        dflash::write(&path, D, VOCAB, taps, true);
        dflash::drafts(|options| load(version, options), &path, VOCAB);
    }
    let drafter = Some(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-Lfm3-dflash.gguf"));
    let options = Options { drafter, ..Options::default() };
    assert!(Engine::load(Gguf::open(model(D1)).unwrap(), &options, &mut |_, _| {}).is_err());
}

/// The scores of two answers at some tokens.
fn decide(e: &mut Engine, tokens: &[u32], shared: usize, ends: &[usize], at: &[usize]) -> Vec<Vec<f32>> {
    let labels: Arc<[Vec<u32>]> = [vec![3], vec![5, 9]].into();
    let slots = at.iter().map(|&at| Slot { at, labels: labels.clone() }).collect();
    let reading = Reading { prompt: input(tokens), shared, ends: ends.to_vec(), slots };
    e.decide(&[reading]).unwrap().remove(0)
}

#[test]
fn questions_in_order() {
    let _alone = alone();
    let mut e = load(Lfm2, Options { chunk: Some(64), ..Options::default() });
    let about = text(200, 1, VOCAB);
    for seed in [2, 3, 2] {
        let prompt = [&about[..], &text(90, seed, VOCAB)].concat();
        let scores = decide(&mut e, &prompt, 200, &[290], &[289]);
        // what they are about was read before, for the first question or for this one
        let mut fresh = load(Lfm2, Options::default());
        begin(&mut fresh, 0, &prompt);
        let logits = fresh.logits().unwrap();
        let want = [logits[3], logits[5].max(logits[9])];
        assert!(apart(&scores[0], &want) < 0.05, "{:?} and {want:?}", scores[0]);
    }
}

#[test]
fn questions_both_ways() {
    let _alone = alone();
    let mut e = load(D1, Options::default());
    let prompt = text(300, 1, VOCAB);
    let (ends, at) = ([190, 300], [150, 189, 299]);
    let scores = decide(&mut e, &prompt, 100, &ends, &at);
    assert_eq!(scores.len(), 3);
    assert_eq!(decide(&mut e, &prompt, 100, &ends, &at), scores);
    // a place sees what comes after it
    let mut other = prompt.clone();
    other[180] = (other[180] + 1) % 256;
    let changed = decide(&mut e, &other, 100, &ends, &at);
    assert!((0..3).all(|i| changed[i] != scores[i]));
    // it matters what all questions read
    let alone = decide(&mut e, &prompt, 1, &ends, &at);
    assert_ne!(alone, scores);

    let row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, aloud: None, most: 1 };
    assert!(e.begin(row, &input(&prompt), false, &mut |_| true).is_err());
    let slots = vec![Slot { at: 600, labels: [vec![1]].into() }];
    let long = Reading { prompt: input(&text(601, 1, VOCAB)), shared: 1, ends: vec![601], slots };
    assert!(e.decide(&[long]).is_err());
}

/// The scores for a kind of question at some tokens.
fn judge(e: &mut Engine, prompt: Input, shared: usize, kind: u32, at: &[usize]) -> Vec<f32> {
    let slots = at.iter().map(|&at| Slot { at, labels: [vec![kind]].into() }).collect();
    let reading = Reading { ends: vec![prompt.len()], prompt, shared, slots };
    e.decide(&[reading]).unwrap().remove(0).concat()
}

#[test]
fn answers_with_scores_of_their_own() {
    let _alone = alone();
    let mut e = load(Omni, Options::default());
    let (prompt, at) = (text(200, 1, VOCAB), [90, 130, 199]);
    let scores = judge(&mut e, input(&prompt), 0, 1, &at);
    assert_eq!(judge(&mut e, input(&prompt), 0, 1, &at), scores);
    let changed = |scores: &[f32], others: &[f32]| scores.iter().zip(others).all(|(a, b)| a != b);
    assert!(changed(&scores, &judge(&mut e, input(&prompt), 0, 2, &at)));
    // every place sees what comes after it, and what all questions read, which does not see them
    let with = |i: usize| {
        let mut other = prompt.clone();
        other[i] = (other[i] + 1) % 256;
        input(&other)
    };
    assert!(changed(&scores, &judge(&mut e, with(195), 0, 1, &at)));
    let apart = judge(&mut e, input(&prompt), 80, 1, &at);
    assert!(changed(&scores, &apart) && changed(&apart, &judge(&mut e, with(3), 80, 1, &at)));

    let mut slow = load(Omni, Options { cpu_layers: Some(3), ..Options::default() });
    let got = judge(&mut slow, input(&prompt), 80, 1, &at);
    assert!(apart.iter().zip(&got).all(|(a, b)| (a - b).abs() < 0.05), "{apart:?} and {got:?}");
    // a kind that there is not, and a place that is read by all
    for (kind, at) in [(3, 90), (1, 10)] {
        let slots = vec![Slot { at, labels: [vec![kind]].into() }];
        let reading = Reading { prompt: input(&prompt), shared: 80, ends: vec![200], slots };
        assert!(e.decide(&[reading]).is_err());
    }
}

#[test]
fn halves() {
    let _alone = alone();
    for version in [Lfm2, Lfm3, Moe] {
        monopoly_testing::halves::<monopoly_lfm::model::Model>(&model(version));
    }
}

#[test]
fn adapted() {
    let _alone = alone();
    for version in [Lfm2, Lfm3] {
        adapters::<monopoly_lfm::model::Model>(&model(version), |changes| write(version, changes));
    }
}

#[test]
fn hearing() {
    let _alone = alone();
    for kind in ["lfm3a", "lfm2a"] {
        let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-{kind}.gguf"));
        tiny::write_hearing(&encoder, kind, D).unwrap();
        monopoly_testing::hearing(|options| load(Lfm3, options), &encoder, VOCAB);
    }
}

#[test]
fn speaking() {
    let _alone = alone();
    for kind in ["lfm3a", "lfm2a"] {
        let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("voice-{kind}"));
        std::fs::create_dir_all(&folder).unwrap();
        let encoder = folder.join("small.gguf");
        tiny::write_voice(&encoder, kind, D).unwrap();
        monopoly_testing::speaking(|options| load(Lfm3, options), &encoder, [6, 12], 284, 280);
    }
}
