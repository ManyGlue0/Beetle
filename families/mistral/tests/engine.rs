//! The engine against itself, on a small model with random weights.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use beetle_core::{Gguf, Sampling, Value};
use beetle_mistral::{Engine, Options};
use beetle_runtime::{Image, Model, Row};
use beetle_testing::{
    Build, GREEDY, ROUNDING, adapters, alone, apart, around, ask, begin, go_on, going_back, leads_to, picture, text,
};
use beetle_vision::tiny;

const ARCH: &str = "nemochonk";
const D: usize = 384;
const FF: usize = 640;
const VOCAB: usize = 288;
const IMAGE: usize = 280;
/// Experts, those a token goes to, their size, and what they read. About half of the scores are near 0, so that it
/// matters little which of two experts a token goes to after a near-tie.
const EXPERTS: [usize; 4] = [24, 16, 256, 128];
/// Query heads of attention, and values of a head.
const HEADS: [usize; 2] = [16, 256];
/// Heads of the DeltaNets.
const DELTA: usize = 6;
/// Heads of the indexer, and positions it picks. The prompts of the tests are longer.
const INDEX: [usize; 2] = [4, 48];

#[derive(Clone, Copy, PartialEq)]
enum Inner {
    Nothing,
    Dense,
    Experts,
}

/// Whether a layer is attention, and what follows it. The last one drafts.
const LAYERS: [(bool, Inner); 7] = [
    (false, Inner::Dense),
    (true, Inner::Experts),
    (false, Inner::Experts),
    (false, Inner::Nothing),
    (true, Inner::Nothing),
    (false, Inner::Experts),
    (true, Inner::Experts),
];

fn model() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| write(HashMap::new())).clone()
}

/// `merged`: what to add to some matrices.
fn write(merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    let ([experts, used, inner, latent], [heads, size], [index, picked]) = (EXPERTS, HEADS, INDEX);
    b.file.kv("general.architecture", Value::Str(ARCH.into()));
    for (key, v) in [
        ("block_count", LAYERS.len()),
        ("nextn_predict_layers", 1),
        ("embedding_length", D),
        ("context_length", 4096),
        ("vocab_size", VOCAB),
        ("attention.head_count", heads),
        ("attention.key_length", size),
        ("attention.value_length", size),
        ("attention.indexer.head_count", index),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", picked),
        ("expert_count", experts),
        ("expert_used_count", used),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", latent),
        ("hyper_connection.count", 3),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", DELTA),
        ("ssm.time_step_rank", DELTA),
        ("ssm.state_size", 128),
        ("ssm.inner_size", 64 * DELTA),
    ] {
        b.number(&format!("{ARCH}.{key}"), v);
    }
    b.float(&format!("{ARCH}.attention.layer_norm_rms_epsilon"), 1e-5);
    b.float(&format!("{ARCH}.attention.layer_norm_epsilon"), 1e-6);
    b.float(&format!("{ARCH}.expert_weights_scale"), 1.5);
    b.file.kv(format!("{ARCH}.expert_weights_norm"), Value::Bool(true));
    b.file.kv(format!("{ARCH}.router_bias_space"), Value::Str("score".into()));
    let mut each = |key: &str, of: &dyn Fn(&(bool, Inner)) -> usize| {
        let list = LAYERS.iter().map(|layer| Value::I32(of(layer) as i32)).collect();
        b.file.kv(format!("{ARCH}.{key}"), Value::Arr(list));
    };
    each("attention.head_count_kv", &|&(attention, _)| attention as usize);
    each("feed_forward_length", &|&(_, what)| if what == Inner::Dense { FF } else { 0 });
    each("expert_feed_forward_length", &|&(_, what)| if what == Inner::Experts { inner } else { 0 });
    b.vocabulary("tekken-num3", VOCAB, &[(256, "ab"), (IMAGE, "[IMG]")]);
    b.file.kv("tokenizer.ggml.merges", Value::Arr(vec![Value::Str("a b".into())]));

    b.matrix("token_embd.weight", D, VOCAB, false);
    b.matrix("output.weight", D, VOCAB, false);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    b.values("hc_head_read.weight", &[3], 0.6, 0.2);
    for (l, (attention, what)) in LAYERS.into_iter().enumerate() {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let bias = |s: &str| format!("blk.{l}.{s}.bias");
        let drafts = l + 1 == LAYERS.len();
        // what the blocks read of the streams, and how they write to them
        let mut streams = |block: &str, writes: bool| {
            if drafts {
                return;
            }
            b.values(&name(&format!("hc_{block}_read")), &[3], 0.6, 0.2);
            if writes {
                b.values(&name(&format!("hc_{block}_write")), &[3], 1.0, 0.3);
                b.values(&name(&format!("hc_{block}_mix")), &[3, 3], 0.3, 0.1);
            }
        };
        streams("attn", true);
        if what != Inner::Nothing {
            streams("ffn", true);
        }
        if what == Inner::Experts {
            streams("moe", false);
        }
        b.values(&name("attn_norm"), &[D], 1.0, 0.1);
        if attention {
            b.matrix(&name("attn_q"), D, heads * size, false);
            b.matrix(&name("attn_k"), D, size, false);
            b.matrix(&name("attn_v"), D, size, false);
            b.matrix(&name("attn_output"), heads * size, D, false);
            b.matrix(&name("indexer.attn_k"), D, 128, false);
            b.matrix(&name("indexer.attn_q_b"), D, index * 128, false);
            b.values(&name("indexer.proj"), &[D, index], 0.0, 0.5);
            for (norm, n) in [("indexer.k_norm", 128), ("indexer.q_norm", D)] {
                b.values(&name(norm), &[n], 1.0, 0.1);
                b.values(&bias(norm), &[n], 0.0, 0.1);
            }
        } else {
            let (keys, values) = (128 * DELTA, 64 * DELTA);
            b.matrix(&name("attn_q"), D, keys, false);
            b.matrix(&name("attn_k"), D, 3 * keys, l == 2);
            b.matrix(&name("attn_v"), D, 3 * values, false);
            b.matrix(&name("attn_gate"), D, values, false);
            b.matrix(&name("attn_output"), values, D, false);
            b.values(&name("ssm_conv1d"), &[4, 4 * keys + 3 * values], 0.0, 0.7);
            b.matrix(&name("ssm_alpha"), D, DELTA, true);
            b.matrix(&name("ssm_beta"), D, 3 * DELTA, l == 0);
            b.values(&name("ssm_a"), &[DELTA], -0.3, 0.05);
            b.values(&bias("ssm_dt"), &[DELTA], 0.0, 0.5);
            b.values(&name("ssm_norm"), &[values], 1.0, 0.1);
        }
        if what != Inner::Nothing {
            b.values(&name("ffn_norm"), &[D], 1.0, 0.1);
        }
        if what == Inner::Dense {
            b.matrix(&name("ffn_up"), D, FF, false);
            b.matrix(&name("ffn_down"), FF, D, false);
        }
        if what == Inner::Experts {
            b.values(&name("ffn_pre_exp_norm"), &[D], 1.0, 0.1);
            b.values(&name("ffn_gate_inp"), &[D, experts], 0.0, 0.5);
            b.values(&bias("exp_probs_b"), &[experts], 0.0, 0.01);
            b.matrix(&name("ffn_latent_down"), D, latent, false);
            b.matrix(&name("ffn_latent_up"), latent, D, false);
            b.values(&name("ffn_routed_norm"), &[latent], 1.0, 0.1);
            b.matrix(&name("ffn_up_exps"), latent, inner * experts, false);
            b.matrix(&name("ffn_down_exps"), inner, latent * experts, false);
            b.matrix(&name("ffn_up_shexp"), D, inner, false);
            b.matrix(&name("ffn_down_shexp"), inner, D, false);
        }
        if drafts {
            b.matrix(&name("nextn.eh_proj"), 2 * D, D, false);
            for norm in ["enorm", "hnorm", "shared_head_norm"] {
                b.values(&name(&format!("nextn.{norm}")), &[D], 1.0, 0.1);
            }
        }
    }
    b.file.write(&path).unwrap();
    path
}

fn load(options: Options) -> Engine {
    let small = Options {
        context: options.context.or(Some(512)),
        drafts: options.drafts.or(Some(0)),
        ..options
    };
    Engine::load(Gguf::open(model()).unwrap(), &small, &mut |_, _| {}).unwrap()
}

#[test]
fn chunks_and_steps() {
    let _alone = alone();
    beetle_testing::chunks_and_steps(|chunk| load(Options { chunk: Some(chunk), ..Options::default() }), VOCAB);
}

#[test]
fn every_logit() {
    let _alone = alone();
    beetle_testing::every_logit(&mut load(Options::default()), VOCAB);
}

#[test]
fn recorded() {
    let _alone = alone();
    beetle_testing::recorded(|record| load(Options { record, streams: 2, ..Options::default() }), VOCAB);
}

#[test]
fn streams() {
    let _alone = alone();
    let mut e = load(Options { streams: 3, chunk: Some(16), ..Options::default() });
    beetle_testing::streams(&mut e, [100, 3, 170], VOCAB);
}

#[test]
fn on_the_disk() {
    let _alone = alone();
    beetle_testing::on_the_disk(load, VOCAB);
}

#[test]
fn on_the_cpu() {
    let _alone = alone();
    let experts = LAYERS[..LAYERS.len() - 1].iter().filter(|(_, what)| *what == Inner::Experts).count();
    beetle_testing::on_the_cpu(load, experts, VOCAB);
}

/// Images in several streams, and in chunks that split them between the rows and in them.
#[test]
fn images() {
    let _alone = alone();
    let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-mistral-vision.gguf");
    tiny::write(&encoder, &tiny::PIXTRAL, D).unwrap();
    let load = |chunk, streams| {
        load(Options { images: Some(encoder.clone()), chunk: Some(chunk), streams, ..Options::default() })
    };
    let mut e = load(64, 2);
    let words: Vec<u32> = text(36, 13, VOCAB).into_iter().filter(|&t| t != IMAGE as u32).collect();
    let noise = picture(28 * 5, 28 * 7, 1);
    let white = Image { rgb: vec![255; noise.rgb.len()], ..noise.clone() };
    let reader = e.readers().images.unwrap();
    let [one, other] = [noise, white].map(|image| around(reader, &words[..30], &image, &words[30..]));
    // with an embedding after each of six rows
    assert_eq!(one.len(), words.len() + 5 * 7 + 6);
    let (_, _, want) = ask(&mut e, 0, &one);
    let differs = apart(&want, &ask(&mut e, 1, &other).2);
    assert!(differs > 2.0 * ROUNDING, "another image makes a difference of {differs}");
    for chunk in [36, 50, 128] {
        let off = apart(&want, &ask(&mut load(chunk, 1), 0, &one).2);
        assert!(off < ROUNDING, "in chunks of {chunk}: {off}");
    }
    assert_eq!(e.reusable(1, &other), other.len());
}

/// The DeltaNets only remember what is after the last token, or after the prompt.
#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let cases = [(0, 200, 200), (30, 200, 200), (100, 190, 0)];
    going_back(&mut load(Options { chunk: Some(16), ..Options::default() }), VOCAB, &cases);
}

/// The text a prompt leads to without drafts: `n` tokens.
fn plain(prompt: &[u32], n: usize) -> Vec<u32> {
    let mut e = load(Options::default());
    let first = begin(&mut e, 0, prompt).1;
    [vec![first], go_on(&mut e, 0, n - 1)].concat()
}

/// A pass over a token and drafts, of which any number can be right, leaves the state of reading the right ones.
#[test]
fn wrong_drafts_leave_no_trace() {
    let _alone = alone();
    let n = 4;
    let mut e = load(Options { drafts: Some(n), ..Options::default() });
    let mut never = load(Options::default());
    for length in [1, 5, 40] {
        let start = text(length, 12, VOCAB);
        let right = plain(&start, n + 2);
        for accepted in 0..=n {
            assert_eq!(begin(&mut e, 0, &start).1, right[0]);
            let mut drafts = right[1..=n].to_vec();
            drafts[accepted..].iter_mut().for_each(|t| *t ^= 1);
            e.check_these(0, &drafts).unwrap();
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
            let all = [e.tokens(0), &got[accepted..]].concat();
            e.step(0, got[accepted]).unwrap();
            never.reset(0).unwrap();
            never.prefill(0, &all, &mut |_| true).unwrap();
            let apart = apart(&e.logits().unwrap(), &never.logits().unwrap());
            assert!(apart < ROUNDING, "{what}: {apart}");
        }
    }
}

/// Drafts change the speed and not the text, however many there are and however tokens are chosen.
#[test]
fn drafting_does_not_change_the_text() {
    let _alone = alone();
    let prompt = text(30, 13, VOCAB);
    // the same as the best token
    let first = Sampling { temperature: 0.7, top_k: 1, ..Sampling::GREEDY };
    let want = plain(&prompt, 60);
    let mut never = load(Options::default());
    for (drafts, record) in [(1, true), (3, false), (3, true), (7, true)] {
        let mut e = load(Options { drafts: Some(drafts), record, ..Options::default() });
        for sampling in [&Sampling::GREEDY, &first] {
            e.reset(0).unwrap();
            let mut out = vec![begin(&mut e, 0, &prompt).1];
            while out.len() < 60 {
                let row = Row { sampling, most: 60 - out.len(), ..GREEDY };
                e.decode(&[row], &mut |_, token| {
                    out.push(token);
                    true
                })
                .unwrap();
            }
            if let Some(i) = (0..want.len()).find(|&i| out[i] != want[i]) {
                println!("{drafts} drafts, recorded {record}: other after {i} tokens");
                leads_to(&mut never, &[&prompt[..], &out[..i]].concat(), out[i]);
            }
            let drafted = e.drafted(0);
            // the head is not sure of many
            let checked = drafted.passes..=drafts * drafted.passes;
            assert!(drafted.passes > 0 && checked.contains(&drafted.drafts), "{drafted:?}");
        }
    }
}

/// Streams come and go while passes with drafts are on their way.
#[test]
fn drafts_among_streams() {
    let _alone = alone();
    let prompts = [text(40, 5, VOCAB), text(3, 6, VOCAB)];
    let want = [0, 1].map(|s| plain(&prompts[s], 40));
    // as many drafts as pay
    let small = Options { context: Some(512), streams: 2, ..Options::default() };
    let mut e = Engine::load(Gguf::open(model()).unwrap(), &small, &mut |_, _| {}).unwrap();
    assert_eq!(e.drafts(), 3);
    for _ in 0..2 {
        let mut out = [vec![begin(&mut e, 0, &prompts[0]).1], Vec::new()];
        let decode = |e: &mut Engine, streams: &[usize], out: &mut [Vec<u32>; 2]| {
            let rows: Vec<Row> = streams.iter().map(|&stream| Row { stream, ..GREEDY }).collect();
            e.decode(&rows, &mut |i, token| {
                out[streams[i]].push(token);
                true
            })
            .unwrap();
        };
        (0..3).for_each(|_| decode(&mut e, &[0], &mut out));
        // the first one's next pass has been started
        out[1].push(begin(&mut e, 1, &prompts[1]).1);
        (0..5).for_each(|_| decode(&mut e, &[1, 0], &mut out));
        (0..3).for_each(|_| decode(&mut e, &[1], &mut out));
        for (stream, (out, want)) in out.iter().zip(&want).enumerate() {
            if let Some(i) = (0..out.len()).find(|&i| out[i] != want[i]) {
                println!("stream {stream}: other after {i} tokens");
                leads_to(&mut load(Options::default()), &[&prompts[stream][..], &out[..i]].concat(), out[i]);
            }
        }
        // from the start again, with a pass still on its way
        e.reset(0).unwrap();
    }
}

#[test]
fn halves() {
    let _alone = alone();
    beetle_testing::halves::<beetle_mistral::model::Model>(&model());
}

#[test]
fn adapted() {
    let _alone = alone();
    adapters::<beetle_mistral::model::Model>(&model(), write);
}
