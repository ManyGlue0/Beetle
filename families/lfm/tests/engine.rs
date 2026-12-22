//! The engine against itself, on small models with random weights.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use monopoly_core::{Gguf, Value};
use monopoly_lfm::{Engine, Options};
use monopoly_testing::{Build, adapters, alone, begin, going_back, text};

const D: usize = 384;
const FF: usize = 640;
const VOCAB: usize = 288;
/// Experts, those a token goes to, their size, and the layers before the first that has them. About half of the scores are
/// near 0, so that it matters little which of two experts a token goes to after a near-tie.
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
}

use Version::{Lfm2, Lfm3, Moe};

/// KV heads of each layer, 0 for a convolution, and whether its attention has a window.
const LAYERS: [(usize, bool); 6] = [(0, false), (2, true), (0, false), (0, false), (2, false), (0, false)];

fn model(version: Version) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 3] = [const { OnceLock::new() }; 3];
    PATHS[version as usize].get_or_init(|| write(version, HashMap::new())).clone()
}

/// `merged`: what to add to some matrices.
fn write(version: Version, merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-{version:?}{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    let newer = version == Lfm3;
    let (arch, heads, size, conv) = match version {
        Lfm2 => ("lfm2", 8, 64, 3),
        Moe => ("lfm2moe", 8, 64, 3),
        Lfm3 => ("lfm3", 4, 128, 7),
    };
    b.file.kv("general.architecture", Value::Str(arch.into()));
    for (key, v) in [
        ("block_count", LAYERS.len()),
        ("embedding_length", D),
        ("context_length", 4096),
        ("feed_forward_length", FF),
        ("attention.head_count", heads),
        ("attention.key_length", size),
        ("shortconv.l_cache", conv),
    ] {
        b.number(&format!("{arch}.{key}"), v);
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
    b.vocabulary("lfm2", VOCAB, &[]);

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
    b.file.write(&path).unwrap();
    path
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

#[test]
fn adapted() {
    let _alone = alone();
    for version in [Lfm2, Lfm3] {
        adapters::<monopoly_lfm::model::Model>(&model(version), |changes| write(version, changes));
    }
}
