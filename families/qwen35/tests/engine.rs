//! The engine against itself, on small models with random weights: however a sequence is read, what follows must be the
//! same. And the family's own kernels against plain arithmetic.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use half::f16;
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Header, Sampling, Value, Writer, codecs};
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{Limits, args};
use monopoly_qwen35::{Engine, Options, Qwen35};
use monopoly_runtime::{Family, Free, Image, ImageReader, Input, Model, Placed, Row};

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

struct Build {
    file: Writer,
    rng: Rng,
}

impl Build {
    fn normal(&mut self) -> f32 {
        let (u, v) = (1.0 - self.rng.uniform(), self.rng.uniform());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    fn values(&mut self, name: &str, dims: &[usize], mean: f32, spread: f32) {
        let n = dims.iter().product::<usize>();
        let data = (0..n).flat_map(|_| (mean + spread * self.normal()).to_le_bytes()).collect();
        self.file.tensor(name, dims, codecs::F32, data);
    }

    /// Q8_0 with rows of about the same length as their input's values, or F16.
    fn matrix(&mut self, name: &str, k: usize, n: usize, half: bool) {
        let size = 1.0 / (k as f32).sqrt();
        if half {
            let data = (0..k * n).flat_map(|_| f16::from_f32(size * self.normal()).to_le_bytes()).collect();
            return self.file.tensor(name, &[k, n], codecs::F16, data);
        }
        let mut data = Vec::new();
        for _ in 0..k * n / 32 {
            let block: [f32; 32] = std::array::from_fn(|_| size * self.normal());
            let scale = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            data.extend(f16::from_f32(scale).to_le_bytes());
            data.extend(block.map(|v| (v / scale).round() as i8 as u8));
        }
        self.file.tensor(name, &[k, n], codecs::Q8_0, data);
    }
}

/// `mixed`: with an output matrix of its own, and formats that do not let tensors share a matrix.
fn model(mixed: bool) -> PathBuf {
    static PATHS: [OnceLock<PathBuf>; 2] = [OnceLock::new(), OnceLock::new()];
    PATHS[usize::from(mixed)].get_or_init(|| write(mixed)).clone()
}

fn write(mixed: bool) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-qwen35-{mixed}.gguf"));
    let mut b = Build { file: Writer::default(), rng: Rng::new(5) };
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
    let mut other = 255u32;
    let mut token = |i: usize| match i {
        33..=126 | 161..=172 | 174..=255 => char::from_u32(i as u32).unwrap().to_string(),
        THINK => "<think>".into(),
        IMAGE => "<|image_pad|>".into(),
        256.. => format!("<{i}>"),
        _ => {
            other += 1;
            char::from_u32(other).unwrap().to_string()
        }
    };
    let tokens = (0..VOCAB).map(|i| Value::Str(token(i))).collect();
    b.file.kv("tokenizer.ggml.model", Value::Str("gpt2".into()));
    b.file.kv("tokenizer.ggml.pre", Value::Str("qwen35".into()));
    b.file.kv("tokenizer.ggml.tokens", Value::Arr(tokens));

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

/// One engine at a time.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Without drafts if `options` does not say how many.
fn load(mixed: bool, options: Options) -> Engine {
    let (context, drafts) = (options.context.or(Some(512)), options.drafts.or(Some(0)));
    let small = Options { context, drafts, ..options };
    Engine::load(Gguf::open(model(mixed)).unwrap(), &small, &mut |_, _| {}).unwrap()
}

fn text(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * VOCAB as f64) as u32 % THINK as u32).collect()
}

fn input(tokens: &[u32]) -> Input {
    Input { tokens: tokens.to_vec(), images: Vec::new() }
}

const GREEDY: Row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, most: usize::MAX };

/// The largest difference between two sets of logits, as a part of the largest logit.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let largest = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 0.0 && a.iter().chain(b).all(|v| v.is_finite()));
    a.iter().zip(b).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / largest
}

fn begin(e: &mut Engine, stream: usize, tokens: &[u32]) -> (usize, u32) {
    let row = Row { stream, ..GREEDY };
    let begun = e.begin(row, &input(tokens), true, &mut |_| true).unwrap().unwrap();
    (begun.reused, begun.token)
}

/// Write until a stream has given `n` tokens.
fn go_on(e: &mut Engine, stream: usize, n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    while out.len() < n {
        let row = Row { stream, most: n - out.len(), ..GREEDY };
        e.decode(&[row], &mut |_, token| {
            out.push(token);
            true
        })
        .unwrap();
    }
    out
}

/// How far apart logits can be that were added up in another order: every product rounds its input to 8 bits, which
/// makes more of a difference in the last bit. The largest seen was 0.026.
const ROUNDING: f32 = 0.05;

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
            // what is long ago fades
            for changed in if n < 20 { vec![0, n / 2, n - 1] } else { vec![n - 1] } {
                let mut other = tokens.clone();
                other[changed] = (other[changed] + 1) % VOCAB as u32;
                let apart = apart(&steps, &read(&mut engines[3], &other));
                assert!(apart > 0.5, "token {changed} of {n} changes the logits by {apart}");
            }
        }
    }
}

/// All logits are those after each prefix.
#[test]
fn every_logit() {
    let _alone = alone();
    let mut e = load(false, Options::default());
    let tokens = text(100, 3);
    let all = e.prefill_logits(&tokens).unwrap();
    for n in [1, 64, 65, 100] {
        e.reset(0).unwrap();
        e.prefill(0, &tokens[..n], &mut |_| true).unwrap();
        let apart = apart(&e.logits().unwrap(), &all[(n - 1) * VOCAB..n * VOCAB]);
        assert!(apart < ROUNDING, "after {n}: {apart}");
    }
}

/// Recorded steps are the same steps, also when another stream or another prompt comes between them.
#[test]
fn recorded() {
    let _alone = alone();
    let prompt = text(30, 4);
    let texts = [true, false].map(|record| {
        let mut e = load(true, Options { record, streams: 2, ..Options::default() });
        begin(&mut e, 0, &prompt);
        begin(&mut e, 1, &text(5, 5));
        let mut out = go_on(&mut e, 0, 10);
        out.extend(go_on(&mut e, 1, 10));
        out.extend(go_on(&mut e, 0, 10));
        (out, e.logits().unwrap())
    });
    assert_eq!(texts[0], texts[1]);
}

/// Streams write the same together as alone.
#[test]
fn streams() {
    let _alone = alone();
    let prompts = [text(40, 5), text(3, 6), text(70, 7)];
    let mut e = load(false, Options { streams: 3, ..Options::default() });
    let alone = [0, 1, 2].map(|s| {
        let first = begin(&mut e, 0, &prompts[s]).1;
        let all = [vec![first], go_on(&mut e, 0, 24)].concat();
        e.reset(0).unwrap();
        all
    });
    let rows = [2, 0, 1].map(|stream| Row { stream, ..GREEDY });
    let mut together = rows.map(|row| vec![begin(&mut e, row.stream, &prompts[row.stream]).1]);
    for _ in 0..24 {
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
        begin(&mut e, 0, &second);
        let (fresh, after) = (e.logits().unwrap(), go_on(&mut e, 0, 10));
        begin(&mut e, 0, &[1]);

        assert_eq!(begin(&mut e, 0, &first).0, 0);
        go_on(&mut e, 0, 10);
        // the prompt again, and the next one
        assert_eq!(begin(&mut e, 0, &first).0, 40);
        go_on(&mut e, 0, 10);
        assert_eq!(begin(&mut e, 0, &second).0, 40);
        assert!(apart(&fresh, &e.logits().unwrap()) < ROUNDING);
        assert_eq!(go_on(&mut e, 0, 10), after);
        // the copy is now further on, with all of the question
        assert_eq!(e.reusable(0, &input(&[&second[..60], &[3, 4]].concat())), 60);
    }
}

fn picture(width: usize, height: usize, seed: u64) -> Image {
    let mut rng = Rng::new(seed);
    Image { width, height, rgb: (0..3 * width * height).map(|_| (rng.uniform() * 256.0) as u8).collect() }
}

/// Images over several chunks, in several streams, kept for the next prompt, and forgotten.
#[test]
fn images_in_prompts() {
    let _alone = alone();
    let encoder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-qwen35-vision.gguf");
    monopoly_vision::tiny::write(&encoder, D).unwrap();
    let load = |chunk, streams, drafts| {
        let images = Some(encoder.clone());
        load(false, Options { images, chunk: Some(chunk), streams, drafts: Some(drafts), ..Options::default() })
    };
    let mut e = load(64, 1, 0);
    let words = text(60, 13);
    let (one, other) = (picture(160, 96, 1), picture(160, 96, 2));
    let reader = e.images().unwrap().clone();
    let around = |before: &[u32], image: &Image, after: &[u32]| {
        let image = Arc::new(reader.prepare(image));
        let tokens = [before, &vec![IMAGE as u32; image.tokens()], after].concat();
        Input { tokens, images: vec![Placed { first: before.len(), image }] }
    };
    let ask = |e: &mut Engine, stream: usize, input: &Input| {
        let begun = e.begin(Row { stream, ..GREEDY }, input, true, &mut |_| true).unwrap().unwrap();
        (begun.reused, begun.token, e.logits().unwrap())
    };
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
    let mut drafting = load(64, 2, 2);
    ask(&mut drafting, 0, &first);
    ask(&mut drafting, 1, &changed);
    assert_eq!(go_on(&mut drafting, 0, 12), written[1..]);
    ask(&mut e, 0, &changed);
    let other_text = go_on(&mut e, 0, 12);
    assert_eq!(go_on(&mut drafting, 1, 12), other_text);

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
}

/// Drafts change the speed and not the text, however many there are and however tokens are chosen.
#[test]
fn drafting_does_not_change_the_text() {
    let _alone = alone();
    let prompt = text(30, 13);
    // the same as the best token
    let first = Sampling { temperature: 0.7, top_k: 1, ..Sampling::GREEDY };
    for mixed in [false, true] {
        let want = plain(mixed, &prompt, 60);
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
                assert_eq!(out, want, "{drafts} drafts, recorded {record}, mixed {mixed}");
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
    let options = monopoly_runtime::Options { streams: 1, ..Default::default() };
    let plan = |vram| Qwen35.plan(&header, &options, Free { vram, ram: None });
    let error = plan(1 << 26).unwrap_err().to_string();
    assert!(error.contains("does not fit in VRAM"), "{error}");
    let plan = plan(8 << 30).unwrap();
    assert_eq!((plan.context, plan.places.len()), (4096, 0));
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * 6.0 - 3.0) as f32).collect()
}

/// Rows of values and what they are quantized to.
fn check(what: &str, got: &[f32], quantized: (&[i8], &[f32]), want: &[f32]) {
    for (i, want) in want.iter().enumerate() {
        assert!((got[i] - want).abs() < 1e-5 * want.abs().max(1.0), "{what} {i}: {} for {want}", got[i]);
        let back = quantized.0[i] as f32 * quantized.1[i / 32];
        assert!((back - want).abs() <= 0.51 * quantized.1[i / 32], "{what} {i}: {back} for {want}");
    }
}

/// Rows of values, each divided by its root mean square, times `w`.
fn normed(rows: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    let row = |row: &[f32]| {
        let rms = (row.iter().map(|v| (v * v) as f64).sum::<f64>() / d as f64 + 1e-6).sqrt() as f32;
        row.iter().zip(w).map(|(v, w)| v / rms * w).collect::<Vec<_>>()
    };
    rows.chunks(d).flat_map(row).collect()
}

#[test]
fn norms_and_activations() {
    let _alone = alone();
    let gpu = monopoly_qwen35::gpu(Limits::default()).unwrap();
    let t = 3;
    // more and fewer values than a block has threads, and no multiple of them
    for d in [384, 1024, 2560] {
        let (h, y, w) = (noise(t * d, 1), noise(t * d, 2), noise(d, 3));
        let q = Q8Buf::new(&gpu, t * d).unwrap();
        let (weights, out) = (gpu.upload(&w).unwrap(), gpu.alloc(t * d * 4).unwrap());
        for (pending, few) in [(false, false), (true, false), (false, true), (true, true)] {
            let (hb, yb) = (gpu.upload(&h).unwrap(), gpu.upload(&y).unwrap());
            let sums: Vec<f32> = h.iter().zip(&y).map(|(h, y)| if pending { h + y } else { *h }).collect();
            let (q8, yb) = (q.q8(), if pending { yb.ptr } else { 0 });
            if few {
                let (grid, parts) = ((d.div_ceil(256), t), gpu.alloc(t * d).unwrap());
                gpu.launch("q35_norm_sum", grid, 256, args![hb.ptr, yb, parts.ptr, d as i32]).unwrap();
                gpu.launch("q35_norm_scale", grid, 256, args![
                    hb.ptr, parts.ptr, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
                ])
                .unwrap();
            } else {
                gpu.launch("q35_norm", t, 1024, args![
                    hb.ptr, yb, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
                ])
                .unwrap();
            }
            let want = normed(&sums, &w);
            let values: Vec<i8> = gpu.read(q8.values, t * d).unwrap();
            let scales: Vec<f32> = gpu.read(q8.scales, t * d / 32).unwrap();
            check("norm", &gpu.read(out.ptr, t * d).unwrap(), (&values, &scales), &want);
            assert_eq!(gpu.read::<f32>(hb.ptr, t * d).unwrap(), sums);
        }

        // the drafting head's input: the embeddings, and the states before them
        let (states, second) = (noise(t * d, 6), noise(d, 7));
        let [e, s, w2] = [&h, &states, &second].map(|v| gpu.upload(v).unwrap());
        let q = Q8Buf::new(&gpu, 2 * t * d).unwrap();
        gpu.launch("q35_head_input", (2, t), 1024, args![
            e.ptr, s.ptr, s.at(d * 4), weights.ptr, w2.ptr, q.q8().values, q.q8().scales, d as i32, 1e-6f32,
        ])
        .unwrap();
        let (e, s) = (normed(&h, &w), normed(&states, &second));
        let rows = e.chunks(d).zip(s.chunks(d)).flat_map(|(e, s)| [e, s].concat()).collect::<Vec<_>>();
        let values: Vec<i8> = gpu.read(q.q8().values, 2 * t * d).unwrap();
        let scales: Vec<f32> = gpu.read(q.q8().scales, 2 * t * d / 32).unwrap();
        check("input of the head", &rows, (&values, &scales), &rows);
    }

    let n = 640;
    let (gate, up) = (noise(t * n, 4), noise(t * n, 5));
    let want: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
    let q = Q8Buf::new(&gpu, t * n).unwrap();
    let out = gpu.alloc(t * n * 4).unwrap();
    // one after the other, then row by row
    let rows = gate.chunks(n).zip(up.chunks(n)).flat_map(|(g, u)| [g, u]).collect::<Vec<_>>().concat();
    for (both, stride, second) in [([gate, up].concat(), n, t * n), (rows, 2 * n, n)] {
        let both = gpu.upload(&both).unwrap();
        gpu.launch("q35_swiglu", (n.div_ceil(256), t), 256, args![
            both.ptr, both.at(second * 4), stride as i32, out.ptr, q.q8().values, q.q8().scales, n as i32,
        ])
        .unwrap();
        let values: Vec<i8> = gpu.read(q.q8().values, t * n).unwrap();
        let scales: Vec<f32> = gpu.read(q.q8().scales, t * n / 32).unwrap();
        check("swiglu", &gpu.read(out.ptr, t * n).unwrap(), (&values, &scales), &want);
    }
}
