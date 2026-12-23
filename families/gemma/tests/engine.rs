//! The engine against itself, on small models with random weights.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use monopoly_core::{Gguf, Value};
use monopoly_gemma::{Engine, Options};
use monopoly_runtime::{Image, Model};
use monopoly_testing::{
    Build, ROUNDING, adapters, alone, apart, around, ask, begin, go_on, going_back, leads_to, picture, text,
};
use monopoly_vision::tiny;

const D: usize = 384;
const VOCAB: usize = 288;
/// The token for a part of an image.
const IMAGE: usize = 280;
const WINDOW: usize = 40;
/// Values about a token for each layer.
const ABOUT: usize = 64;
/// Experts, those a token goes to, and their size. A token goes to most of them, so that it matters little which of two
/// it is after a near-tie.
const EXPERTS: [usize; 3] = [12, 8, 192];
/// Whether the attention of a layer has a window.
const WINDOWS: [bool; 6] = [true, true, false, true, true, false];
/// Layers of the small version that read the keys and values of others.
const SHARED: usize = 3;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Version {
    /// Like E2B: values about each token for every layer, and layers without keys and values.
    Small,
    /// Like 12B: the layers without a window have no matrix for the values.
    Dense,
    /// Like 26B: experts beside the dense blocks.
    Moe,
}

use Version::{Dense, Moe, Small};

impl Version {
    /// Query heads, and KV heads without a window and with one.
    fn heads(self) -> [usize; 3] {
        match self {
            Small => [2, 1, 1],
            Dense => [8, 1, 4],
            Moe => [4, 1, 2],
        }
    }
}

fn model(version: Version) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 3] = [const { OnceLock::new() }; 3];
    PATHS[version as usize].get_or_init(|| write(version, HashMap::new())).clone()
}

fn flags(all: &[bool]) -> Value {
    Value::Arr(all.iter().map(|&v| Value::Bool(v)).collect())
}

fn numbers(all: impl IntoIterator<Item = usize>) -> Value {
    Value::Arr(all.into_iter().map(|v| Value::I32(v as i32)).collect())
}

/// What the model and the drafter have in common.
fn attention(b: &mut Build, arch: &str, queries: usize) {
    b.file.kv("general.architecture", Value::Str(arch.into()));
    for (key, v) in [
        ("context_length", 4096),
        ("attention.head_count", queries),
        ("attention.key_length", 512),
        ("attention.value_length", 512),
        ("attention.key_length_swa", 256),
        ("attention.value_length_swa", 256),
        ("attention.sliding_window", WINDOW),
    ] {
        b.number(&format!("{arch}.{key}"), v);
    }
    b.float(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.float(&format!("{arch}.rope.freq_base"), 1e6);
    b.float(&format!("{arch}.rope.freq_base_swa"), 1e4);
}

/// `merged`: what to add to some matrices.
fn write(version: Version, merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-gemma-{version:?}{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    let ([queries, whole, windowed], count) = (version.heads(), WINDOWS.len());
    let ff = |l: usize| if version == Small && l >= count - SHARED { 768 } else { 320 };
    attention(&mut b, "gemma4", queries);
    b.number("gemma4.block_count", count);
    b.number("gemma4.embedding_length", D);
    b.float("gemma4.final_logit_softcapping", 30.0);
    b.file.kv("gemma4.attention.sliding_window_pattern", flags(&WINDOWS));
    b.file.kv("gemma4.attention.head_count_kv", numbers(WINDOWS.map(|w| if w { windowed } else { whole })));
    b.file.kv("gemma4.feed_forward_length", numbers((0..count).map(ff)));
    let shared = if version == Small { SHARED } else { 0 };
    b.number("gemma4.attention.shared_kv_layers", shared);
    b.number("gemma4.embedding_length_per_layer_input", if version == Small { ABOUT } else { 0 });
    let [experts, used, inner] = EXPERTS;
    if version == Moe {
        for (key, v) in [("count", experts), ("used_count", used), ("feed_forward_length", inner)] {
            b.number(&format!("gemma4.expert_{key}"), v);
        }
    }
    b.vocabulary("lfm2", VOCAB, &[(IMAGE, "<|image|>"), (IMAGE + 1, "<|audio|>")]);

    b.matrix("token_embd.weight", D, VOCAB, false);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    // half of the pairs do not turn
    let factors = (0..256).flat_map(|i| if i < 128 { 1.0f32 } else { 1e30 }.to_le_bytes()).collect();
    b.file.tensor("rope_freqs.weight", &[256], monopoly_core::codecs::F32, factors);
    if version == Small {
        b.matrix("per_layer_token_embd.weight", ABOUT * count, VOCAB, false);
        b.matrix("per_layer_model_proj.weight", D, ABOUT * count, true);
        b.values("per_layer_proj_norm.weight", &[ABOUT], 1.0, 0.1);
    }
    for (l, window) in WINDOWS.into_iter().enumerate() {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let (size, kv) = if window { (256, windowed) } else { (512, whole) };
        for norm in ["attn_norm", "ffn_norm"] {
            b.values(&name(norm), &[D], 1.0, 0.1);
        }
        // each block adds little to the sums: random ones blow up what rounding changes before them
        for norm in ["post_attention_norm", "post_ffw_norm"] {
            b.values(&name(norm), &[D], 0.5, 0.05);
        }
        b.values(&name("layer_output_scale"), &[1], 0.8, 0.1);
        b.matrix(&name("attn_q"), D, queries * size, false);
        b.matrix(&name("attn_output"), queries * size, D, false);
        // scores are not divided by a root, so the weights of the norms are small
        b.values(&name("attn_q_norm"), &[size], 0.2, 0.02);
        if l < count - shared {
            b.values(&name("attn_k_norm"), &[size], 0.2, 0.02);
            b.matrix(&name("attn_k"), D, kv * size, false);
            if version != Dense || window {
                b.matrix(&name("attn_v"), D, kv * size, false);
            }
        }
        b.matrix(&name("ffn_gate"), D, ff(l), false);
        b.matrix(&name("ffn_up"), D, ff(l), false);
        b.matrix(&name("ffn_down"), ff(l), D, false);
        if version == Small {
            b.matrix(&name("inp_gate"), D, ABOUT, true);
            b.matrix(&name("proj"), ABOUT, D, true);
            b.values(&name("post_norm"), &[D], 1.0, 0.1);
        }
        if version == Moe {
            // less of the experts, as rounding decides between those that are about as good
            for (norm, size) in [("post_ffw_norm_1", 1.0), ("post_ffw_norm_2", 0.5), ("pre_ffw_norm_2", 1.0)] {
                b.values(&name(norm), &[D], size, 0.1);
            }
            b.values(&name("ffn_gate_inp"), &[D, experts], 0.0, 2.0);
            b.values(&format!("blk.{l}.ffn_gate_inp.scale"), &[D], 1.0, 0.1);
            b.values(&format!("blk.{l}.ffn_down_exps.scale"), &[experts], 1.0, 0.1);
            b.matrix(&name("ffn_gate_up_exps"), D, 2 * inner * experts, false);
            b.matrix(&name("ffn_down_exps"), inner, D * experts, false);
        }
    }
    b.file.write(&path).unwrap();
    path
}

/// A drafter of a layer with a window and one without.
fn drafter(version: Version) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-gemma-{version:?}-mtp.gguf"));
    let (mut b, d, ff, [queries, ..]) = (Build::new(7), 256, 512, version.heads());
    let arch = "gemma4-assistant";
    attention(&mut b, arch, queries);
    let sizes = [("block_count", 2), ("embedding_length", d), ("embedding_length_out", D), ("feed_forward_length", ff)];
    for (key, v) in sizes {
        b.number(&format!("{arch}.{key}"), v);
    }
    b.file.kv(format!("{arch}.attention.sliding_window_pattern"), flags(&[true, false]));
    b.matrix("token_embd.weight", d, VOCAB, false);
    b.values("output_norm.weight", &[d], 1.0, 0.1);
    b.matrix("nextn.pre_projection.weight", 2 * D, d, false);
    b.matrix("nextn.post_projection.weight", d, D, false);
    for (l, size) in [256, 512].into_iter().enumerate() {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        for norm in ["attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"] {
            b.values(&name(norm), &[d], 1.0, 0.1);
        }
        b.values(&name("layer_output_scale"), &[1], 0.8, 0.1);
        b.values(&name("attn_q_norm"), &[size], 0.2, 0.02);
        b.matrix(&name("attn_q"), d, queries * size, false);
        b.matrix(&name("attn_output"), queries * size, d, false);
        b.matrix(&name("ffn_gate"), d, ff, false);
        b.matrix(&name("ffn_up"), d, ff, false);
        b.matrix(&name("ffn_down"), ff, d, false);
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
    for version in [Small, Dense, Moe] {
        let load = |chunk| load(version, Options { chunk: Some(chunk), ..Options::default() });
        monopoly_testing::chunks_and_steps(load, VOCAB);
    }
}

#[test]
fn every_logit() {
    let _alone = alone();
    for version in [Small, Dense, Moe] {
        monopoly_testing::every_logit(&mut load(version, Options::default()), VOCAB);
    }
}

#[test]
fn recorded() {
    let _alone = alone();
    for version in [Small, Moe] {
        monopoly_testing::recorded(|record| load(version, Options { record, streams: 2, ..Options::default() }), VOCAB);
    }
}

#[test]
fn streams() {
    let _alone = alone();
    for version in [Small, Dense, Moe] {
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
    for version in [Small, Dense, Moe] {
        monopoly_testing::on_the_cpu(|options| load(version, options), WINDOWS.len(), VOCAB);
    }
}

#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let cases = [(0, 180, 180), (0, 100, 0), (30, 190, 190), (100, 200, 200)];
    going_back(&mut load(Small, Options { chunk: Some(16), ..Options::default() }), VOCAB, &cases);
}

/// Drafts change nothing but the speed, whoever makes them, and the drafter guesses the same after a pass that it
/// goes on from and after one that is over.
#[test]
fn drafts() {
    let _alone = alone();
    for version in [Small, Dense, Moe] {
        let two = Options { streams: 2, ..Options::default() };
        let mut plain = load(version, two.clone());
        let mut e = load(version, Options { drafts: Some(3), drafter: Some(drafter(version)), ..two });
        assert_eq!((plain.drafts(), e.drafts()), (0, 3));
        for n in [1, 30, 200] {
            let prompt = text(n, n as u64, VOCAB);
            let first = begin(&mut plain, 0, &prompt).1;
            let want = [vec![first], go_on(&mut plain, 0, 40)].concat();
            let got = [vec![begin(&mut e, 0, &prompt).1], go_on(&mut e, 0, 40)].concat();
            if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                leads_to(&mut plain, &[&prompt[..], &want[..i]].concat(), got[i]);
            }
        }
        // the best tokens as drafts are all right
        let prompt = text(50, 3, VOCAB);
        let first = begin(&mut plain, 0, &prompt).1;
        let next = go_on(&mut plain, 0, 3);
        assert_eq!(begin(&mut e, 0, &prompt).1, first);
        let guesses = e.guesses(0, first, 3).unwrap();
        assert_eq!(e.guesses(0, first, 3).unwrap(), guesses);
        begin(&mut e, 0, &prompt);
        e.check_these(0, &next).unwrap();
        assert_eq!(go_on(&mut e, 0, 3), next);
    }
}

/// Images in several streams, and in chunks, which split them only in the small version: in the others all tokens of an
/// image see each other.
#[test]
fn hearing() {
    let _alone = alone();
    for (version, kind) in [(Small, "gemma4a"), (Dense, "gemma4ua")] {
        let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-gemma-{version:?}-hearing.gguf"));
        tiny::write_hearing(&encoder, kind, D).unwrap();
        monopoly_testing::hearing(|options| load(version, options), &encoder, VOCAB);
    }
}

#[test]
fn images() {
    let _alone = alone();
    for version in [Small, Dense, Moe] {
        let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-gemma-{version:?}-vision.gguf"));
        tiny::write(&encoder, if version == Dense { &tiny::GEMMA_12B } else { &tiny::GEMMA }, D).unwrap();
        let load = |chunk, streams, drafter| {
            let images = Some(encoder.clone());
            load(version, Options { images, chunk: Some(chunk), streams, drafter, ..Options::default() })
        };
        let mut e = load(64, 2, None);
        let words: Vec<u32> = text(36, 13, VOCAB).into_iter().filter(|&t| t != IMAGE as u32).collect();
        let noise = picture(48 * 5, 48 * 7, 1);
        let white = Image { rgb: vec![255; noise.rgb.len()], ..noise.clone() };
        let [one, other] =
            [noise, white].map(|image| around(e.readers().images.unwrap(), &words[..30], &image, &words[30..]));
        assert_eq!(one.len(), words.len() + 5 * 7);

        let (_, first, want) = ask(&mut e, 0, &one);
        let (_, _, differs) = ask(&mut e, 1, &other);
        let differs = apart(&want, &differs);
        assert!(differs > 2.0 * ROUNDING, "{version:?}: another image makes a difference of {differs}");
        let written = [vec![first], go_on(&mut e, 0, 5)].concat();
        // of the 30 tokens before the image and the 35 in it, a chunk ends among the ones or the others
        for chunk in [36, 50, 128] {
            let off = apart(&want, &ask(&mut load(chunk, 1, None), 0, &one).2);
            assert!(off < ROUNDING, "{version:?} in chunks of {chunk}: {off}");
        }
        // the same again is known
        assert_eq!(e.reusable(1, &other), other.len());
        let mut drafting = load(64, 1, Some(drafter(version)));
        assert_eq!(ask(&mut drafting, 0, &one).1, first);
        assert_eq!(go_on(&mut drafting, 0, 5), written[1..]);
    }
}

#[test]
fn halves() {
    let _alone = alone();
    for version in [Small, Dense, Moe] {
        monopoly_testing::halves::<monopoly_gemma::model::Model>(&model(version));
    }
}

#[test]
fn adapted() {
    let _alone = alone();
    for version in [Small, Dense] {
        adapters::<monopoly_gemma::model::Model>(&model(version), |changes| write(version, changes));
    }
}
