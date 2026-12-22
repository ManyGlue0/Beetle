//! The engine against itself, on small models with random weights: however a sequence is read, what follows must be the
//! same. And the family's own kernels against plain arithmetic.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use half::f16;
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Header, Sampling, Value, Writer, codecs};
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{Limits, args};
use monopoly_qwen35::{Engine, Options, Qwen35};
use monopoly_runtime::{Family, Free, Input, Model, Row};

const D: usize = 384;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const K_HEADS: usize = 2;
const V_HEADS: usize = 4;
const FF: usize = 640;
/// The fourth has attention.
const LAYERS: usize = 5;
const VOCAB: usize = 288;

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
        ("block_count", LAYERS),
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
    for l in 0..LAYERS {
        let name = |s: &str| format!("blk.{l}.{s}");
        b.values(&name("attn_norm.weight"), &[D], 1.0, 0.1);
        b.values(&name("post_attention_norm.weight"), &[D], 1.0, 0.1);
        if l == 3 {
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

fn load(mixed: bool, options: Options) -> Engine {
    let small = Options { context: options.context.or(Some(512)), ..options };
    Engine::load(Gguf::open(model(mixed)).unwrap(), &small, &mut |_, _| {}).unwrap()
}

fn text(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * VOCAB as f64) as u32).collect()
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
    let error = plan(1 << 30).unwrap_err().to_string();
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
        for pending in [false, true] {
            let (hb, yb) = (gpu.upload(&h).unwrap(), gpu.upload(&y).unwrap());
            let sums: Vec<f32> = h.iter().zip(&y).map(|(h, y)| if pending { h + y } else { *h }).collect();
            let q8 = q.q8();
            gpu.launch("q35_norm", t, 1024, args![
                hb.ptr, if pending { yb.ptr } else { 0 }, weights.ptr, out.ptr, q8.values, q8.scales, d as i32, 1e-6f32,
            ])
            .unwrap();
            let want: Vec<f32> = sums
                .chunks(d)
                .flat_map(|row| {
                    let rms = (row.iter().map(|v| (v * v) as f64).sum::<f64>() / d as f64 + 1e-6).sqrt() as f32;
                    row.iter().zip(&w).map(move |(v, w)| v / rms * w)
                })
                .collect();
            let values: Vec<i8> = gpu.read(q8.values, t * d).unwrap();
            let scales: Vec<f32> = gpu.read(q8.scales, t * d / 32).unwrap();
            check("norm", &gpu.read(out.ptr, t * d).unwrap(), (&values, &scales), &want);
            assert_eq!(gpu.read::<f32>(hb.ptr, t * d).unwrap(), sums);
        }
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
