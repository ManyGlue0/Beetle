//! The engine against itself, on a small model with random weights: however a sequence is read, what follows must be
//! the same.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use half::f16;
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Sampling, Value, Writer, codecs};
use monopoly_deepseek::{Engine, Options};
use monopoly_runtime::{Input, Model, Row};

/// The least the experts' kernels are written for, as `FF`.
const D: usize = 2048;
const HEADS: usize = 8;
const HEAD: usize = 64;
const RANK: usize = 256;
const FF: usize = 2048;
const EXPERTS: usize = 8;
const USED: usize = 3;
const VOCAB: usize = 288;
const WINDOW: usize = 16;
/// Positions to a compressed row, per layer.
const RATIOS: [usize; 5] = [0, 4, 16, 4, 0];
const I32: u32 = 26;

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

    fn half(&mut self, name: &str, dims: &[usize]) {
        let size = 1.0 / (dims[0] as f32).sqrt();
        let n = dims.iter().product();
        let data = (0..n).flat_map(|_| f16::from_f32(size * self.normal()).to_le_bytes()).collect();
        self.file.tensor(name, dims, codecs::F16, data);
    }

    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        std::array::from_fn(|_| (self.rng.uniform() * 256.0) as u8)
    }

    /// Any bits make a block of these formats; only its scales have to be sensible.
    fn experts(&mut self, l: usize) {
        for (part, k, n) in [("gate", D, FF), ("up", D, FF)] {
            let mut data = Vec::new();
            for _ in 0..k * n * EXPERTS / 256 {
                data.extend(f16::from_f32(2e-4).to_le_bytes());
                data.extend(self.bytes::<64>());
            }
            self.file.tensor(format!("blk.{l}.ffn_{part}_exps.weight"), &[k, n, EXPERTS], codecs::IQ2_XXS, data);
        }
        let mut data = Vec::new();
        for _ in 0..FF * D * EXPERTS / 256 {
            data.extend(self.bytes::<80>());
            data.extend([0.0025, 0.00375].map(|v| f16::from_f32(v).to_le_bytes()).as_flattened());
        }
        self.file.tensor(format!("blk.{l}.ffn_down_exps.weight"), &[FF, D, EXPERTS], codecs::Q2_K, data);
    }

    fn compressor(&mut self, l: usize, part: &str, dim: usize) {
        let (ratio, name) = (RATIOS[l], |s: &str| format!("blk.{l}.{part}_compressor_{s}.weight"));
        let width = if ratio == 4 { 2 * dim } else { dim };
        self.half(&name("kv"), &[D, width]);
        self.half(&name("gate"), &[D, width]);
        self.half(&name("ape"), &[width, ratio]);
        self.values(&name("norm"), dim, 1.0, 0.1);
    }
}

fn model() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    let write = || {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("small-deepseek.gguf");
        let mut b = Build { file: Writer::default(), rng: Rng::new(5) };
        b.file.kv("general.architecture", Value::Str("deepseek4".into()));
        let ints = [
            ("block_count", RATIOS.len()),
            ("embedding_length", D),
            ("vocab_size", VOCAB),
            ("context_length", 4096),
            ("attention.head_count", HEADS),
            ("attention.key_length", HEAD),
            ("attention.sliding_window", WINDOW),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 8),
            ("rope.dimension_count", HEAD),
            ("rope.scaling.original_context_length", 256),
            ("expert_feed_forward_length", FF),
            ("expert_count", EXPERTS),
            ("expert_used_count", USED),
            ("hyper_connection.count", 4),
        ];
        for (key, v) in ints {
            b.file.kv(format!("deepseek4.{key}"), Value::U32(v as u32));
        }
        b.file.kv("deepseek4.rope.freq_base", Value::F32(10000.0));
        b.file.kv("deepseek4.rope.scaling.factor", Value::F32(16.0));
        let ratios = RATIOS.map(|r| Value::U32(r as u32)).to_vec();
        b.file.kv("deepseek4.attention.compress_ratios", Value::Arr(ratios));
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
        b.file.kv("tokenizer.ggml.pre", Value::Str("joyai-llm".into()));
        b.file.kv("tokenizer.ggml.tokens", Value::Arr(tokens));

        b.matrix("token_embd.weight", &[D, VOCAB]);
        b.values("output_norm.weight", D, 1.0, 0.1);
        b.matrix("output.weight", &[D, VOCAB]);
        b.half("output_hc_fn.weight", &[4 * D, 4]);
        b.values("output_hc_base.weight", 4, 0.0, 0.5);
        b.values("output_hc_scale.weight", 1, 1.0, 0.1);
        for (l, ratio) in RATIOS.into_iter().enumerate() {
            let name = |s: &str| format!("blk.{l}.{s}");
            for part in ["attn", "ffn"] {
                b.half(&name(&format!("hc_{part}_fn.weight")), &[4 * D, 24]);
                b.values(&name(&format!("hc_{part}_scale.weight")), 3, 1.0, 0.1);
                b.values(&name(&format!("hc_{part}_base.weight")), 24, 0.0, 0.5);
                b.values(&name(&format!("{part}_norm.weight")), D, 1.0, 0.1);
            }
            b.values(&name("attn_q_a_norm.weight"), RANK, 1.0, 0.1);
            b.values(&name("attn_kv_a_norm.weight"), HEAD, 1.0, 0.1);
            b.values(&name("attn_sinks.weight"), HEADS, 0.0, 0.5);
            // two groups of heads
            let matrices: [(&str, [usize; 2]); 8] = [
                ("attn_q_a", [D, RANK]),
                ("attn_q_b", [RANK, HEADS * HEAD]),
                ("attn_kv", [D, HEAD]),
                ("attn_output_a", [HEADS * HEAD / 2, 2 * 128]),
                ("attn_output_b", [2 * 128, D]),
                ("ffn_gate_shexp", [D, FF]),
                ("ffn_up_shexp", [D, FF]),
                ("ffn_down_shexp", [FF, D]),
            ];
            matrices.iter().for_each(|(s, dims)| b.matrix(&name(&format!("{s}.weight")), dims));
            if ratio > 0 {
                b.compressor(l, "attn", HEAD);
            }
            if ratio == 4 {
                b.compressor(l, "indexer", 128);
                b.half(&name("indexer.attn_q_b.weight"), &[RANK, 4 * 128]);
                b.half(&name("indexer.proj.weight"), &[D, 4]);
            }
            b.half(&name("ffn_gate_inp.weight"), &[D, EXPERTS]);
            if l == 0 {
                let ids = (0..VOCAB).flat_map(|t| (0..USED).map(move |i| ((t * 7 + i * 5) % EXPERTS) as i32));
                let ids = ids.flat_map(i32::to_le_bytes).collect();
                b.file.tensor(name("ffn_gate_tid2eid.weight"), &[USED, VOCAB], I32, ids);
            } else {
                b.values(&name("exp_probs_b.bias"), EXPERTS, 0.0, 0.05);
            }
            b.experts(l);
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
    let vram = options.vram.or(Some(1 << 30));
    let small = Options { context: Some(512), vram, ram: Some(96 << 20), readers: 2, ..options };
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

/// A prompt gives the same logits in chunks of any size and token by token. Past the window, chunks add up what
/// attention sees in another order than steps, and rounding to 8 bits makes more of the last bit.
#[test]
fn chunks_and_steps() {
    let _alone = alone();
    let mut engines = [1, 3, 8, 50, 512].map(|chunk| load(Options { chunk, ..Options::default() }));
    for n in [1, 4, 9, 16, 17, 33, 150, 400] {
        let tokens = text(n, 1);
        let mut read = |e: &mut Engine| {
            e.reset(0).unwrap();
            assert!(e.prefill(0, &tokens, &mut |_| true).unwrap());
            e.logits(0).unwrap()
        };
        let logits = engines.each_mut().map(&mut read);
        for (l, chunk) in logits.iter().zip([1, 3, 8, 50, 512]) {
            let apart = apart(&logits[0], l);
            assert!(apart < 1e-2, "{n} tokens, {chunk} at a time: {apart}");
        }
        // what lies before the window counts, as does what lies in it
        for changed in [0, n / 2, n.saturating_sub(8)] {
            let mut other = tokens.clone();
            other[changed] = (other[changed] + 1) % VOCAB as u32;
            let e = &mut engines[4];
            e.reset(0).unwrap();
            assert!(e.prefill(0, &other, &mut |_| true).unwrap());
            let apart = apart(&logits[4], &e.logits(0).unwrap());
            assert!(apart > 1e-2, "token {changed} of {n} changes the logits by {apart}");
        }
    }
}

/// Streams write the same together as alone.
#[test]
fn streams() {
    let _alone = alone();
    let prompts = [text(40, 5), text(3, 6), text(70, 7)];
    // with room for all experts and for some
    for vram in [1 << 30, 180 << 20] {
        let mut e = load(Options { streams: 3, chunk: 8, vram: Some(vram), ..Options::default() });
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
            assert_eq!(tokens[..40], alone[row.stream], "stream {} with {vram} bytes", row.stream);
        }
    }
}

/// A stream comes back to the prompts it kept.
#[test]
fn copies() {
    let _alone = alone();
    let (first, second, third) = (text(50, 8), text(20, 9), text(20, 10));
    let mut e = load(Options { copies: 2, chunk: 8, ..Options::default() });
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
