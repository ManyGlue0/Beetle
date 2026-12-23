//! The engine against itself, on a small model with random weights: however a sequence is read, what follows must be
//! the same.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use half::f16;
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Sampling, Value, Writer, codecs};
use monopoly_glm::{Engine, Options};
use monopoly_runtime::{Input, Model, Row};

const D: usize = 64;
const HEADS: usize = 16;
const DELTA: usize = 128 * HEADS;
const LATENT: usize = 512;
const EXPERTS: usize = 16;
const VOCAB: usize = 288;
/// Only these tokens are ever likely, so that a random draft is right now and then.
const LIKELY: usize = 4;
/// Layers with linear attention, the drafting layer last.
const RECURRENT: [bool; 7] = [true, true, false, true, true, false, false];

struct Build {
    file: Writer,
    rng: Rng,
}

impl Build {
    fn normal(&mut self) -> f32 {
        let (u, v) = (1.0 - self.rng.uniform(), self.rng.uniform());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    fn values(&mut self, name: &str, n: usize, mean: f32, spread: f32) {
        let data = (0..n).flat_map(|_| (mean + spread * self.normal()).to_le_bytes()).collect();
        self.file.tensor(name, &[n], codecs::F32, data);
    }

    /// Q8_0 with rows of about the same length as their input's values.
    fn matrix(&mut self, name: &str, dims: &[usize]) {
        let size = 1.0 / (dims[0] as f32).sqrt();
        let mut data = Vec::new();
        for _ in 0..dims.iter().product::<usize>() / 32 {
            let block: [f32; 32] = std::array::from_fn(|_| size * self.normal());
            let scale = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            data.extend(f16::from_f32(scale).to_le_bytes());
            data.extend(block.map(|v| (v / scale).round() as i8 as u8));
        }
        self.file.tensor(name, dims, codecs::Q8_0, data);
    }
}

fn model() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    let write = || {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-glm.gguf");
        let mut b = Build { file: Writer::default(), rng: Rng::new(5) };
        b.file.kv("general.architecture", Value::Str("glm5-next".into()));
        let ints = [
            ("block_count", RECURRENT.len()),
            ("nextn_predict_layers", 1),
            ("embedding_length", D),
            ("vocab_size", VOCAB),
            ("attention.head_count", HEADS),
            ("context_length", 4096),
            ("leading_dense_block_count", 1),
            ("feed_forward_length", 128),
            ("expert_feed_forward_length", 64),
            ("expert_count", EXPERTS),
            ("expert_used_count", 4),
            ("expert_shared_count", 1),
            ("attention.q_lora_rank", 64),
            ("attention.kv_lora_rank", LATENT),
            ("attention.key_length_mla", 32),
            ("attention.value_length_mla", 32),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 32),
            ("attention.indexer.top_k", 32),
            ("attention.indexer.kpool", 4),
            ("ssm.conv_kernel", 4),
            ("kda.head_dim", 128),
            ("hyper_connection.count", 4),
            ("hyper_connection.sinkhorn_iterations", 5),
        ];
        for (key, v) in ints {
            b.file.kv(format!("glm5-next.{key}"), Value::U32(v as u32));
        }
        b.file.kv("glm5-next.attention.layer_norm_rms_epsilon", Value::F32(1e-5));
        b.file.kv("glm5-next.hyper_connection.epsilon", Value::F32(1e-6));
        b.file.kv("glm5-next.expert_weights_norm", Value::Bool(true));
        b.file.kv("glm5-next.kda.gate_lower_bound", Value::F32(-5.0));
        let shared = RECURRENT.map(|r| Value::U32(!r as u32)).to_vec();
        b.file.kv("glm5-next.attention.head_count_kv", Value::Arr(shared));
        let mut other = 255u32;
        let mut token = |i: usize| match i {
            33..=126 | 161..=172 | 174..=255 => char::from_u32(i as u32).unwrap().to_string(),
            256.. => format!("<{i}>"),
            _ => {
                other += 1;
                char::from_u32(other).unwrap().to_string()
            }
        };
        let tokens = (0..VOCAB).map(|i| Value::Str(token(i))).collect();
        b.file.kv("tokenizer.ggml.model", Value::Str("gpt2".into()));
        b.file.kv("tokenizer.ggml.pre", Value::Str("glm5".into()));
        b.file.kv("tokenizer.ggml.tokens", Value::Arr(tokens));

        b.matrix("token_embd.weight", &[D, VOCAB]);
        b.values("output_norm.weight", D, 1.0, 0.1);
        let output = (0..VOCAB * D).flat_map(|i| {
            let size = if i / D < LIKELY { 1.0 } else { 0.01 };
            (size * b.normal()).to_le_bytes()
        });
        let output = output.collect();
        b.file.tensor("output.weight", &[D, VOCAB], codecs::F32, output);
        for (l, recurrent) in RECURRENT.into_iter().enumerate() {
            let last = l + 1 == RECURRENT.len();
            let name = |s: &str| format!("blk.{l}.{s}");
            if last {
                b.matrix(&name("nextn.eh_proj.weight"), &[2 * D, D]);
                b.values(&name("nextn.enorm.weight"), D, 1.0, 0.1);
                b.values(&name("nextn.hnorm.weight"), D, 1.0, 0.1);
                b.values(&name("nextn.shared_head_norm.weight"), D, 1.0, 0.1);
            } else {
                for part in ["attn", "ffn"] {
                    b.matrix(&name(&format!("hc_{part}_fn.weight")), &[4 * D, 24]);
                    b.values(&name(&format!("hc_{part}_scale.weight")), 3, 1.0, 0.1);
                    b.values(&name(&format!("hc_{part}_base.weight")), 24, 0.0, 0.5);
                }
            }
            b.values(&name("attn_norm.weight"), D, 1.0, 0.1);
            b.values(&name("ffn_norm.weight"), D, 1.0, 0.1);
            let matrices: &[(&str, &[usize])] = if recurrent {
                b.values(&name("ssm_dt.bias"), DELTA, 0.0, 1.0);
                b.values(&name("ssm_a"), HEADS, 0.5, 0.1);
                b.values(&name("ssm_norm.weight"), 128, 1.0, 0.1);
                for s in ["q", "k", "v"] {
                    b.values(&name(&format!("ssm_conv1d_{s}.weight")), 4 * DELTA, 0.2, 0.3);
                }
                &[
                    ("attn_q.weight", &[D, DELTA]),
                    ("attn_k.weight", &[D, DELTA]),
                    ("attn_v.weight", &[D, DELTA]),
                    ("ssm_f_a.weight", &[D, 32]),
                    ("ssm_f_b.weight", &[32, DELTA]),
                    ("ssm_beta.weight", &[D, HEADS]),
                    ("ssm_g_a.weight", &[D, 32]),
                    ("ssm_g_b.weight", &[32, DELTA]),
                    ("attn_output.weight", &[DELTA, D]),
                ]
            } else {
                b.values(&name("attn_q_a_norm.weight"), 64, 1.0, 0.1);
                b.values(&name("attn_kv_a_norm.weight"), LATENT, 1.0, 0.1);
                b.values(&name("indexer.k_norm.weight"), 32, 1.0, 0.1);
                b.values(&name("indexer.k_norm.bias"), 32, 0.0, 0.1);
                b.values(&name("indexer_compressor_ape.weight"), 32 * 4, 0.0, 0.5);
                &[
                    ("attn_q_a.weight", &[D, 64]),
                    ("attn_q_b.weight", &[64, HEADS * 32]),
                    ("attn_kv_a_mqa.weight", &[D, LATENT]),
                    ("attn_k_b.weight", &[32, LATENT, HEADS]),
                    ("attn_v_b.weight", &[LATENT, 32, HEADS]),
                    ("attn_output.weight", &[HEADS * 32, D]),
                    ("indexer.attn_q_b.weight", &[64, 4 * 32]),
                    ("indexer.attn_k.weight", &[D, 32]),
                    ("indexer.proj.weight", &[D, 4]),
                    ("indexer_compressor_gate.weight", &[D, 32]),
                ]
            };
            matrices.iter().for_each(|(s, dims)| b.matrix(&name(s), dims));
            if l == 0 {
                b.matrix(&name("ffn_gate.weight"), &[D, 128]);
                b.matrix(&name("ffn_up.weight"), &[D, 128]);
                b.matrix(&name("ffn_down.weight"), &[128, D]);
                continue;
            }
            for (s, k, n) in [("gate", D, 64), ("up", D, 64), ("down", 64, D)] {
                b.matrix(&name(&format!("ffn_{s}_shexp.weight")), &[k, n]);
                b.matrix(&name(&format!("ffn_{s}_exps.weight")), &[k, n, EXPERTS]);
            }
            b.matrix(&name("ffn_gate_inp.weight"), &[D, EXPERTS]);
            b.values(&name("exp_probs_b.bias"), EXPERTS, 0.0, 0.05);
        }
        b.file.write(&path).unwrap();
        path
    };
    PATH.get_or_init(write).clone()
}

/// One engine at a time.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn load(options: Options) -> Engine {
    let small = Options { context: Some(512), vram: Some(1 << 30), ram: Some(8 << 20), readers: 2, ..options };
    Engine::load(Gguf::open(model()).unwrap(), &small, &mut |_, _, _| {}).unwrap()
}

fn text(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * VOCAB as f64) as u32).collect()
}

fn input(tokens: &[u32]) -> Input {
    Input { tokens: tokens.to_vec(), images: Vec::new() }
}

const GREEDY: Row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, aloud: None, most: usize::MAX };

/// The largest difference between two sets of logits, as a part of the largest logit.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let largest = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 0.0 && a.iter().chain(b).all(|v| v.is_finite()));
    a.iter().zip(b).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / largest
}

/// Write until a stream has given `n` tokens.
fn go_on(e: &mut Engine, stream: usize, n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    while out.len() < n {
        let row = Row { stream, most: n - out.len(), ..GREEDY };
        let each = &mut |_, token| {
            out.push(token);
            out.len() < n
        };
        e.decode(&[row], each).unwrap();
    }
    out
}

/// A prompt gives the same logits in chunks of any size, in one sweep or many, and token by token. The products of more
/// than 8 rows round to f16, which these random layers amplify.
#[test]
fn chunks_sweeps_and_steps() {
    let _alone = alone();
    let shapes = [(1, 1), (8, 8), (7, 50), (8, 512), (32, 512), (512, 512)];
    let mut engines = shapes.map(|(chunk, sweep)| load(Options { chunk, sweep, ..Options::default() }));
    // up to 32 tokens latent attention looks at every position
    for n in [1, 5, 9, 33, 150] {
        let tokens = text(n, 1);
        let mut read = |e: &mut Engine| {
            e.reset(0).unwrap();
            assert!(e.prefill(0, &tokens, &mut |_| true).unwrap());
            e.logits(0).unwrap()
        };
        let logits = engines.each_mut().map(&mut read);
        for (l, (chunk, sweep)) in logits.iter().zip(shapes) {
            let (apart, most) = (apart(&logits[0], l), if chunk > 8 && n > 8 { 0.06 } else { 1e-3 });
            assert!(apart < most, "{n} tokens, {chunk} at a time in sweeps of {sweep}: {apart}");
        }
    }
}

/// Drafts change how fast tokens come, not which.
#[test]
fn drafts() {
    let _alone = alone();
    let prompts = [text(40, 2), text(1, 3), text(9, 4)];
    let mut plain = load(Options { chunk: 8, ..Options::default() });
    let mut drafting = load(Options { drafts: 1, sweep: 16, chunk: 8, ..Options::default() });
    for prompt in &prompts {
        for e in [&mut plain, &mut drafting] {
            e.begin(GREEDY, &input(prompt), false, &mut |_| true).unwrap().unwrap();
        }
        assert_eq!(go_on(&mut plain, 0, 60), go_on(&mut drafting, 0, 60));
        assert!(apart(&plain.logits(0).unwrap(), &drafting.logits(0).unwrap()) < 1e-3);
        let d = drafting.drafted(0);
        println!("{d:?}");
        assert!(d.accepted > 0 && d.accepted < d.drafts);
    }
    // rows that cannot use drafts leave the drafting layer behind, until there is no more room
    let row = Row { most: 1, ..GREEDY };
    for e in [&mut plain, &mut drafting] {
        for _ in 0..20 {
            e.decode(&[row], &mut |_, _| true).unwrap();
        }
    }
    assert_eq!(go_on(&mut plain, 0, 20), go_on(&mut drafting, 0, 20));
}

/// Streams write the same together as alone.
#[test]
fn streams() {
    let _alone = alone();
    let prompts = [text(40, 5), text(3, 6), text(70, 7)];
    for drafts in [0, 1] {
        let mut e = load(Options { streams: 3, drafts, chunk: 8, ..Options::default() });
        let mut alone = Vec::new();
        for prompt in &prompts {
            let first = e.begin(GREEDY, &input(prompt), false, &mut |_| true).unwrap().unwrap().token;
            alone.push([vec![first], go_on(&mut e, 0, 39)].concat());
            e.reset(0).unwrap();
        }
        let rows = [2, 0, 1].map(|stream| Row { stream, ..GREEDY });
        let begin = |row: Row| e.begin(row, &input(&prompts[row.stream]), false, &mut |_| true).unwrap().unwrap();
        let mut together: Vec<Vec<u32>> = rows.map(begin).iter().map(|b| vec![b.token]).collect();
        while together.iter().any(|t| t.len() < 40) {
            let each = &mut |i: usize, token| {
                together[i].push(token);
                true
            };
            e.decode(&rows, each).unwrap();
        }
        for (row, tokens) in rows.iter().zip(&together) {
            assert_eq!(tokens[..40], alone[row.stream], "stream {} with {drafts} drafts", row.stream);
        }
    }
}

/// A stream comes back to the prompts it kept.
#[test]
fn copies() {
    let _alone = alone();
    let (first, second, third) = (text(50, 8), text(20, 9), text(20, 10));
    for drafts in [0, 1] {
        let mut e = load(Options { drafts, copies: 2, chunk: 8, ..Options::default() });
        let begin = |e: &mut Engine, tokens: &[u32]| {
            let begun = e.begin(GREEDY, &input(tokens), true, &mut |_| true).unwrap().unwrap();
            (begun, e.logits(0).unwrap())
        };
        let long = [&first[..], &second].concat();
        let other = [&first[..], &third].concat();
        let (_, fresh) = begin(&mut e, &other);
        let after = go_on(&mut e, 0, 10);
        e.reset(0).unwrap();

        assert_eq!(begin(&mut e, &first).0.reused, 0);
        go_on(&mut e, 0, 10);
        assert_eq!(begin(&mut e, &long).0.reused, 50);
        go_on(&mut e, 0, 10);
        assert_eq!(e.reusable(0, &input(&long)), 70);
        assert_eq!(e.reusable(0, &input(&first[..49])), 0);
        let (begun, logits) = begin(&mut e, &other);
        assert_eq!(begun.reused, 50);
        assert!(apart(&fresh, &logits) < 1e-3);
        assert_eq!(go_on(&mut e, 0, 10), after);
        // the whole prompt is known
        let (begun, again) = begin(&mut e, &other);
        assert_eq!((begun.reused, apart(&logits, &again)), (70, 0.0));
        assert_eq!(go_on(&mut e, 0, 10), after);
        // what was written is known too
        let all = [e.tokens(0), &[1]].concat();
        assert_eq!(begin(&mut e, &all).0.reused, all.len() - 1);
    }
}
