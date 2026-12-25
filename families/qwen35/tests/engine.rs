//! The engine against itself, on small models with random weights: however a sequence is read, what follows must be the
//! same.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use beetle_core::{Gguf, Header, Sampling, Value};
use beetle_qwen35::{Engine, Options, Qwen35};
use beetle_runtime::{Family, Free, Place, Image, Model, Row};
use beetle_testing::{
    Build, GREEDY, ROUNDING, adapters, alone, apart, around, ask, begin, go_on, input, leads_to, picture,
};

const D: usize = 384;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const K_HEADS: usize = 2;
const V_HEADS: usize = 4;
const FF: usize = 640;
/// The fourth has attention. The drafting head comes after them.
const LAYERS: usize = 5;
const VOCAB: usize = 288;
/// Tokens that are not in the random texts.
const THINK: usize = 286;
const IMAGE: usize = 287;

/// `mixed`: with an output matrix of its own, and formats that do not let tensors share a matrix.
fn model(mixed: bool) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 2] = [OnceLock::new(), OnceLock::new()];
    PATHS[usize::from(mixed)].get_or_init(|| write(mixed, HashMap::new())).clone()
}

/// `merged`: what to add to some matrices.
fn write(mixed: bool, merged: HashMap<String, Vec<f32>>) -> PathBuf {
    let of = if merged.is_empty() { "" } else { "-merged" };
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-qwen35-{mixed}{of}.gguf"));
    let mut b = Build::new(5);
    b.merged = merged;
    b.file.kv("general.architecture", Value::Str("qwen35".into()));
    let ints = [
        ("block_count", LAYERS + 1),
        ("nextn_predict_layers", 1),
        ("embedding_length", D),
        ("context_length", 4096),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("full_attention_interval", 4),
        ("rope.dimension_count", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", K_HEADS),
        ("ssm.time_step_rank", V_HEADS),
        ("ssm.state_size", 128),
    ];
    for (key, v) in ints {
        b.file.kv(format!("qwen35.{key}"), Value::U32(v as u32));
    }
    b.file.kv("qwen35.rope.freq_base", Value::F32(1e7));
    b.file.kv("qwen35.attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    b.file.kv("qwen35.rope.dimension_sections", Value::Arr([11, 11, 10, 0].map(Value::I32).to_vec()));
    b.vocabulary("qwen35", VOCAB, &[(THINK, "<think>"), (IMAGE, "<|image_pad|>")]);

    b.matrix("token_embd.weight", D, VOCAB, false);
    b.values("output_norm.weight", &[D], 1.0, 0.1);
    if mixed {
        b.matrix("output.weight", D, VOCAB, false);
    }
    let (qkv, values, heads) = ((2 * K_HEADS + V_HEADS) * 128, V_HEADS * 128, HEADS * 256);
    for l in 0..=LAYERS {
        let name = |s: &str| format!("blk.{l}.{s}");
        b.values(&name("attn_norm.weight"), &[D], 1.0, 0.1);
        b.values(&name("post_attention_norm.weight"), &[D], 1.0, 0.1);
        if l == LAYERS {
            b.values(&name("nextn.enorm.weight"), &[D], 1.0, 0.1);
            b.values(&name("nextn.hnorm.weight"), &[D], 1.0, 0.1);
            b.matrix(&name("nextn.eh_proj.weight"), 2 * D, D, false);
            if mixed {
                b.values(&name("nextn.shared_head_norm.weight"), &[D], 1.0, 0.1);
            }
        }
        if l == 3 || l == LAYERS {
            b.matrix(&name("attn_q.weight"), D, 2 * heads, false);
            b.matrix(&name("attn_k.weight"), D, KV_HEADS * 256, mixed);
            b.matrix(&name("attn_v.weight"), D, KV_HEADS * 256, false);
            b.matrix(&name("attn_output.weight"), heads, D, mixed);
            b.values(&name("attn_q_norm.weight"), &[256], 1.0, 0.1);
            b.values(&name("attn_k_norm.weight"), &[256], 1.0, 0.1);
        } else {
            b.matrix(&name("attn_qkv.weight"), D, qkv, false);
            b.matrix(&name("attn_gate.weight"), D, values, mixed);
            b.matrix(&name("ssm_alpha.weight"), D, V_HEADS, mixed);
            b.matrix(&name("ssm_beta.weight"), D, V_HEADS, mixed);
            b.values(&name("ssm_dt.bias"), &[V_HEADS], -1.0, 0.5);
            // negative, so that what is remembered fades
            b.values(&name("ssm_a"), &[V_HEADS], -0.5, 0.1);
            b.values(&name("ssm_conv1d.weight"), &[4, qkv], 0.25, 0.3);
            b.values(&name("ssm_norm.weight"), &[128], 1.0, 0.1);
            b.matrix(&name("ssm_out.weight"), values, D, false);
        }
        b.matrix(&name("ffn_gate.weight"), D, FF, mixed);
        b.matrix(&name("ffn_up.weight"), D, FF, false);
        b.matrix(&name("ffn_down.weight"), FF, D, mixed);
    }
    b.file.write(&path).unwrap();
    path
}

/// Without drafts if `options` does not say how many.
fn load(mixed: bool, options: Options) -> Engine {
    let (context, drafts) = (options.context.or(Some(512)), options.drafts.or(Some(0)));
    let small = Options { context, drafts, ..options };
    Engine::load(Gguf::open(model(mixed)).unwrap(), &small, &mut |_, _| {}).unwrap()
}

/// Random tokens, but none of those with a meaning.
fn text(n: usize, seed: u64) -> Vec<u32> {
    beetle_testing::text(n, seed, VOCAB).iter().map(|t| t % THINK as u32).collect()
}

#[test]
fn chunks_and_steps() {
    let _alone = alone();
    for mixed in [false, true] {
        let load = |chunk| load(mixed, Options { chunk: Some(chunk), ..Options::default() });
        beetle_testing::chunks_and_steps(load, THINK);
    }
}

#[test]
fn on_the_cpu() {
    let _alone = alone();
    for mixed in [false, true] {
        beetle_testing::on_the_cpu(|options| load(mixed, options), 3, THINK);
    }
}

/// Every token counts, but what is long ago fades.
#[test]
fn tokens_count() {
    let _alone = alone();
    let mut e = load(false, Options::default());
    for n in [1, 2, 9] {
        let tokens = text(n, 1);
        let want = ask(&mut e, 0, &input(&tokens)).2;
        for changed in [0, n / 2, n - 1] {
            let mut other = tokens.clone();
            other[changed] = (other[changed] + 1) % THINK as u32;
            let apart = apart(&want, &ask(&mut e, 0, &input(&other)).2);
            assert!(apart > 0.5, "token {changed} of {n} changes the logits by {apart}");
        }
    }
}

#[test]
fn every_logit() {
    let _alone = alone();
    beetle_testing::every_logit(&mut load(false, Options::default()), VOCAB);
}

#[test]
fn recorded() {
    let _alone = alone();
    beetle_testing::recorded(|record| load(true, Options { record, streams: 2, ..Options::default() }), THINK);
}

#[test]
fn streams() {
    let _alone = alone();
    beetle_testing::streams(&mut load(false, Options { streams: 3, ..Options::default() }), [40, 3, 70], THINK);
}

/// A stream goes on from its last token or from the copy after its last prompt.
#[test]
fn prompts_go_on_from_what_is_known() {
    let _alone = alone();
    let mut e = load(false, Options::default());
    let (first, second) = (text(50, 8), text(20, 9));
    let long = [&first[..], &second].concat();
    begin(&mut e, 0, &long);
    let (fresh, after) = (e.logits().unwrap(), go_on(&mut e, 0, 10));
    e.reset(0).unwrap();

    assert_eq!(begin(&mut e, 0, &first).0, 0);
    go_on(&mut e, 0, 10);
    assert_eq!((e.reusable(0, &input(&long)), e.reusable(0, &input(&first[..49]))), (50, 0));
    assert_eq!(begin(&mut e, 0, &long).0, 50);
    assert!(apart(&fresh, &e.logits().unwrap()) < ROUNDING);
    assert_eq!(go_on(&mut e, 0, 10), after);
    // the whole prompt is known
    assert_eq!(begin(&mut e, 0, &long).0, 70);
    assert_eq!(go_on(&mut e, 0, 10), after);
    // what was written is known too
    let all = [e.tokens(0), &[1]].concat();
    assert_eq!(begin(&mut e, 0, &all).0, all.len() - 1);
    // reading was stopped
    let other = text(100, 10);
    let mut small = load(false, Options { chunk: Some(16), ..Options::default() });
    assert!(small.begin(GREEDY, &input(&other), true, &mut |n| n < 32).unwrap().is_none());
    assert_eq!(small.tokens(0), &other[..32]);
    assert_eq!(begin(&mut small, 0, &other).0, 32);
}

/// A prompt ends with the start of the reasoning, which the next one need not have: it goes on from before that.
#[test]
fn conversations_go_on_without_the_reasoning() {
    let _alone = alone();
    for drafts in [0, 2] {
        let mut e = load(false, Options { chunk: Some(16), drafts: Some(drafts), ..Options::default() });
        let (question, more) = (text(40, 11), text(20, 12));
        let first = [&question[..], &[THINK as u32, 10]].concat();
        let second = [&question[..], &more, &[THINK as u32, 10]].concat();
        let best = begin(&mut e, 0, &second).1;
        let (fresh, after) = (e.logits().unwrap(), go_on(&mut e, 0, 10));
        begin(&mut e, 0, &[1]);

        assert_eq!(begin(&mut e, 0, &first).0, 0);
        go_on(&mut e, 0, 10);
        // the prompt again, and the next one
        assert_eq!(begin(&mut e, 0, &first).0, 40);
        go_on(&mut e, 0, 10);
        let (known, again) = begin(&mut e, 0, &second);
        assert_eq!(known, 40);
        assert!(apart(&fresh, &e.logits().unwrap()) < ROUNDING);
        // the same text, unless rounding decides between two tokens
        let [want, got] = [(best, after), (again, go_on(&mut e, 0, 10))].map(|(t, more)| [vec![t], more].concat());
        same_text(&mut load(false, Options::default()), &second, &want, &got);
        // the copy is now further on, with all of the question
        assert_eq!(e.reusable(0, &input(&[&second[..60], &[3, 4]].concat())), 60);
    }
}

/// Images over several chunks, in several streams, kept for the next prompt, and forgotten.
#[test]
fn images_in_prompts() {
    let _alone = alone();
    let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-qwen35-vision.gguf");
    beetle_vision::tiny::write(&encoder, &beetle_vision::tiny::QWEN3, D).unwrap();
    let load = |chunk, streams, drafts| {
        let images = Some(encoder.clone());
        load(false, Options { images, chunk: Some(chunk), streams, drafts: Some(drafts), ..Options::default() })
    };
    let mut e = load(64, 1, 0);
    let words = text(60, 13);
    let (one, other) = (picture(160, 96, 1), picture(160, 96, 2));
    let spare = load(64, 1, 0);
    let reader = spare.readers().images.unwrap();
    let around = |before: &[u32], image: &Image, after: &[u32]| around(reader, before, image, after);
    let first = around(&words[..30], &one, &words[30..]);
    assert_eq!(first.len(), 75);
    let (_, token, want) = ask(&mut e, 0, &first);
    let written = [vec![token], go_on(&mut e, 0, 12)].concat();
    for chunk in [7, 33] {
        assert!(apart(&want, &ask(&mut load(chunk, 1, 0), 0, &first).2) < ROUNDING, "chunks of {chunk}");
    }
    // the next prompt has another image
    let mut longer = first.clone();
    longer.extend(written[..12].to_vec().into());
    longer.extend(around(&words[..3], &other, &words[..9]));
    let (reused, _, after) = ask(&mut e, 0, &longer);
    assert_eq!(reused, 75 + 12);
    assert!(apart(&after, &ask(&mut load(64, 1, 0), 0, &longer).2) < ROUNDING);
    // another image in the same place
    let changed = around(&words[..30], &other, &words[30..]);
    assert_eq!(e.reusable(0, &changed), 0);
    let near = [&one, &other].map(|image| ask(&mut e, 0, &around(&words[..30], image, &words[..1])).2);
    assert!(apart(&near[0], &near[1]) > 2.0 * ROUNDING);
    // text alone, as if there had never been an image
    let alone = ask(&mut load(64, 1, 0), 0, &input(&words)).2;
    assert_eq!(ask(&mut e, 0, &input(&words)).2, alone);

    // drafts, and streams with images of their own
    let (mut drafting, mut spare_text) = (load(64, 2, 2), load(64, 1, 0));
    ask(&mut drafting, 0, &first);
    ask(&mut drafting, 1, &changed);
    let (_, token, _) = ask(&mut e, 0, &changed);
    let other_text = [vec![token], go_on(&mut e, 0, 12)].concat();
    for (stream, start, want) in [(0, &first, &written), (1, &changed, &other_text)] {
        let got = go_on(&mut drafting, stream, 12);
        // the same text, unless rounding decides between two tokens
        if let Some(i) = (0..12).find(|&i| got[i] != want[i + 1]) {
            let mut start = start.clone();
            start.extend(want[..i + 1].to_vec().into());
            let (_, best, logits) = ask(&mut spare_text, 0, &start);
            for other in [got[i], want[i + 1]] {
                let ahead = (logits[best as usize] - logits[other as usize]) / logits[best as usize].abs();
                println!("stream {stream}, token {i}: {best} is {ahead} ahead of {other}");
                assert!(ahead < ROUNDING, "stream {stream}, token {i}: {best} is {ahead} ahead of {other}");
            }
        }
    }

    let mut wrong = first.clone();
    wrong.images[0].first += 1;
    assert!(e.begin(GREEDY, &wrong, true, &mut |_| true).is_err());
}

/// The text a prompt leads to without drafts: `n` tokens.
fn plain(mixed: bool, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut e = load(mixed, Options::default());
    let first = begin(&mut e, 0, prompt).1;
    [vec![first], go_on(&mut e, 0, n - 1)].concat()
}

/// `got` after `start` is the text `want`, unless rounding decides between two tokens.
fn same_text(plain: &mut Engine, start: &[u32], want: &[u32], got: &[u32]) {
    assert_eq!(want.len(), got.len());
    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
        leads_to(plain, &[start, &want[..i]].concat(), got[i]);
    }
}

/// A pass over a token and drafts, of which any number can be right, leaves the state of reading the right ones.
#[test]
fn wrong_drafts_leave_no_trace() {
    let _alone = alone();
    let n = 4;
    for mixed in [false, true] {
        let mut e = load(mixed, Options { drafts: Some(n), ..Options::default() });
        let mut never = load(mixed, Options::default());
        for length in [1, 5, 40] {
            let start = text(length, 12);
            let right = plain(mixed, &start, n + 2);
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
                let what = format!("{accepted} right drafts after {length} tokens, mixed {mixed}");
                // rounding can decide between two tokens, also for a draft that is one of them
                let read = got.len() - 1;
                assert_eq!(got[..read], right[1..=read], "{what}");
                leads_to(&mut never, &[&start[..], &right[..=read]].concat(), got[read]);
                if read < accepted {
                    continue;
                }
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
}

/// Drafts change the speed and not the text, however many there are and however tokens are chosen.
#[test]
fn drafting_does_not_change_the_text() {
    let _alone = alone();
    let prompt = text(30, 13);
    // the same as the best token
    let first = Sampling { temperature: 0.7, top_k: 1, ..Sampling::GREEDY };
    for mixed in [false, true] {
        let (want, mut single) = (plain(mixed, &prompt, 60), load(mixed, Options::default()));
        let head = Header::read(model(mixed)).unwrap();
        assert!(head.tensor("blk.5.nextn.eh_proj.weight").is_some());
        for (drafts, record) in [(1, true), (3, false), (3, true), (7, true)] {
            let mut e = load(mixed, Options { drafts: Some(drafts), record, ..Options::default() });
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
                same_text(&mut single, &prompt, &want, &out);
                let drafted = e.drafted(0);
                assert!(drafted.passes > 0 && drafted.drafts == drafts * drafted.passes, "{drafted:?}");
            }
        }
    }
}

/// Streams come and go while passes with drafts are on their way.
#[test]
fn drafts_among_streams() {
    let _alone = alone();
    let prompts = [text(40, 5), text(3, 6)];
    let want = [0, 1].map(|s| plain(false, &prompts[s], 40));
    // as many drafts as pay
    let small = Options { context: Some(512), streams: 2, ..Options::default() };
    let mut e = Engine::load(Gguf::open(model(false)).unwrap(), &small, &mut |_, _| {}).unwrap();
    assert_eq!(e.drafts(), 5);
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
        for (out, want) in out.iter().zip(&want) {
            assert_eq!(out, &want[..out.len()]);
        }
        // from the start again, with a pass still on its way
        e.reset(0).unwrap();
    }
}

#[test]
fn limits() {
    let _alone = alone();
    let mut e = load(false, Options { context: Some(20), ..Options::default() });
    assert!(e.begin(GREEDY, &input(&text(21, 1)), false, &mut |_| true).is_err());
    begin(&mut e, 0, &text(19, 1));
    assert_eq!(go_on(&mut e, 0, 1).len(), 1);
    assert!(e.decode(&[GREEDY], &mut |_, _| true).is_err());
    assert!(e.step(0, VOCAB as u32).is_err());
    drop(e);

    // without room there is no plan, and the reason is given
    let header = Header::read(model(false)).unwrap();
    let options = beetle_runtime::Options { streams: 1, ..Default::default() };
    let plan = |vram| Qwen35.plan(&header, &options, Free { vram, ram: None });
    let error = plan(1 << 26).unwrap_err().to_string();
    assert!(error.contains("does not fit in VRAM"), "{error}");
    let plan = plan(8 << 30).unwrap();
    assert_eq!((plan.context, plan.count(Place::Cpu)), (4096, 0));
}

#[test]
fn halves() {
    let _alone = alone();
    for mixed in [false, true] {
        beetle_testing::halves::<beetle_qwen35::pass::Model>(&model(mixed));
    }
}

#[test]
fn adapted() {
    let _alone = alone();
    for mixed in [false, true] {
        adapters::<beetle_qwen35::pass::Model>(&model(mixed), |changes| write(mixed, changes));
    }
}
