//! What the families' tests share: writing small models with random weights, and driving an engine with them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use half::f16;
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Header, Sampling, Value, Writer, codecs};
use monopoly_engine::{Engine, Network, Options};
use monopoly_runtime::{Image, ImageReader, Input, Model, Placed, Row};

/// A GGUF file in the making.
pub struct Build {
    pub file: Writer,
    rng: Rng,
    /// What to add to some matrices.
    pub merged: HashMap<String, Vec<f32>>,
}

impl Build {
    pub fn new(seed: u64) -> Self {
        Self { file: Writer::default(), rng: Rng::new(seed), merged: HashMap::new() }
    }

    pub fn number(&mut self, key: &str, v: usize) {
        self.file.kv(key, Value::U32(v as u32));
    }

    pub fn float(&mut self, key: &str, v: f32) {
        self.file.kv(key, Value::F32(v));
    }

    /// A byte-level vocabulary of `n` tokens without merges: the bytes, and after them `<256>` and so on, or `special`.
    pub fn vocabulary(&mut self, pre: &str, n: usize, special: &[(usize, &str)]) {
        let mut other = 255u32;
        let mut token = |i: usize| match i {
            33..=126 | 161..=172 | 174..=255 => char::from_u32(i as u32).unwrap().to_string(),
            256.. => special.iter().find(|(at, _)| *at == i).map_or(format!("<{i}>"), |(_, name)| name.to_string()),
            _ => {
                other += 1;
                char::from_u32(other).unwrap().to_string()
            }
        };
        let tokens = (0..n).map(|i| Value::Str(token(i))).collect();
        self.file.kv("tokenizer.ggml.model", Value::Str("gpt2".into()));
        self.file.kv("tokenizer.ggml.pre", Value::Str(pre.into()));
        self.file.kv("tokenizer.ggml.tokens", Value::Arr(tokens));
    }

    fn normal(&mut self) -> f32 {
        let (u, v) = (1.0 - self.rng.uniform(), self.rng.uniform());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    /// Values around `mean`, as f32.
    pub fn values(&mut self, name: &str, dims: &[usize], mean: f32, spread: f32) {
        let n = dims.iter().product::<usize>();
        let data = (0..n).flat_map(|_| (mean + spread * self.normal()).to_le_bytes()).collect();
        self.file.tensor(name, dims, codecs::F32, data);
    }

    /// Q8_0 with rows of about the same length as their input's values, or F16; with its change in `merged`.
    pub fn matrix(&mut self, name: &str, k: usize, n: usize, half: bool) {
        let size = 1.0 / (k as f32).sqrt();
        let mut values: Vec<f32> = (0..k * n).map(|_| size * self.normal()).collect();
        if let Some(change) = self.merged.get(name) {
            assert_eq!(change.len(), values.len(), "{name}");
            values.iter_mut().zip(change).for_each(|(v, change)| *v += change);
        }
        let (format, data) = match half {
            true => (codecs::F16, values.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect()),
            false => (codecs::Q8_0, codecs::quant_q8_0(&values)),
        };
        self.file.tensor(name, &[k, n], format, data);
    }

    /// What an adapter changes of a matrix with `n` rows of `k` values, about half as much as there is. Returns the
    /// change, for `merged`.
    pub fn change(&mut self, name: &str, k: usize, n: usize, rank: usize) -> Vec<f32> {
        let scale = ALPHA / rank as f32;
        let a = self.normals(k * rank, 1.0 / (k as f32).sqrt());
        let b = self.normals(rank * n, 0.5 / scale / (rank as f32).sqrt());
        let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.file.tensor(&format!("{name}.lora_a"), &[k, rank], codecs::F32, bytes(&a));
        self.file.tensor(&format!("{name}.lora_b"), &[rank, n], codecs::F32, bytes(&b));
        let mut change = vec![0.0; k * n];
        for (row, b) in change.chunks_exact_mut(k).zip(b.chunks_exact(rank)) {
            for (a, b) in a.chunks_exact(k).zip(b) {
                row.iter_mut().zip(a).for_each(|(v, a)| *v += scale * a * b);
            }
        }
        change
    }

    fn normals(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| size * self.normal()).collect()
    }
}

const ALPHA: f32 = 8.0;

/// Write an adapter for some matrices of a model: names, values to a row, rows, and rank. Returns what it changes.
pub fn adapter(path: &Path, arch: &str, of: &[(String, usize, usize, usize)]) -> HashMap<String, Vec<f32>> {
    let mut b = Build::new(9);
    for (key, value) in [("general.architecture", arch), ("general.type", "adapter"), ("adapter.type", "lora")] {
        b.file.kv(key, Value::Str(value.into()));
    }
    b.float("adapter.lora.alpha", ALPHA);
    let changes = of.iter().map(|(name, k, n, rank)| (name.clone(), b.change(name, *k, *n, *rank))).collect();
    b.file.write(path).unwrap();
    changes
}

/// One engine at a time.
pub fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn text(n: usize, seed: u64, vocabulary: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.uniform() * vocabulary as f64) as u32).collect()
}

pub fn input(tokens: &[u32]) -> Input {
    Input { tokens: tokens.to_vec(), images: Vec::new() }
}

pub const GREEDY: Row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, most: usize::MAX };

/// The largest difference between two sets of logits, as a part of the largest logit.
pub fn apart(a: &[f32], b: &[f32]) -> f32 {
    let largest = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 0.0 && a.iter().chain(b).all(|v| v.is_finite()));
    a.iter().zip(b).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / largest
}

/// Read a prompt. Returns how many tokens were known, and the first one written.
pub fn begin(e: &mut impl Model, stream: usize, tokens: &[u32]) -> (usize, u32) {
    let row = Row { stream, ..GREEDY };
    let begun = e.begin(row, &input(tokens), true, &mut |_| true).unwrap().unwrap();
    (begun.reused, begun.token)
}

/// Write until a stream has given `n` tokens.
pub fn go_on(e: &mut impl Model, stream: usize, n: usize) -> Vec<u32> {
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
pub const ROUNDING: f32 = 0.05;

/// An image of random pixels.
pub fn picture(width: usize, height: usize, seed: u64) -> Image {
    let mut rng = Rng::new(seed);
    Image { width, height, rgb: (0..3 * width * height).map(|_| (rng.uniform() * 256.0) as u8).collect() }
}

/// A prompt with an image between two texts.
pub fn around(reader: &dyn ImageReader, before: &[u32], image: &Image, after: &[u32]) -> Input {
    let image = Arc::new(reader.prepare(image));
    let tokens = [before, &vec![reader.placeholder(); image.tokens()], after].concat();
    Input { tokens, images: vec![Placed { first: before.len(), image }] }
}

/// Read a prompt. Returns how many tokens were known, the first one written, and the logits it was taken from.
pub fn ask<N: Network>(e: &mut Engine<N>, stream: usize, prompt: &Input) -> (usize, u32, Vec<f32>) {
    let begun = e.begin(Row { stream, ..GREEDY }, prompt, true, &mut |_| true).unwrap().unwrap();
    (begun.reused, begun.token, e.logits().unwrap())
}

/// An adapter for all of a model's matrices with layers of their own, of several ranks, against the model with the same
/// changes in its weights, which `merged` writes: in chunks, token by token, and with two streams at once.
pub fn adapters<N: Network>(model: &Path, merged: impl Fn(HashMap<String, Vec<f32>>) -> PathBuf) {
    let header = Header::read(model).unwrap();
    let matrices = header.tensors.iter().filter(|t| [codecs::F16, codecs::Q8_0].contains(&t.ty.id()));
    let targets: Vec<_> = matrices
        .filter(|t| t.name != "token_embd.weight")
        .zip([5, 16, 40, 100].iter().cycle())
        .map(|(t, &rank)| (t.name.clone(), t.row_len(), t.n_rows(), rank))
        .collect();
    let path = model.with_extension("lora.gguf");
    let merged = merged(adapter(&path, header.arch().unwrap(), &targets));
    let load = |file: &Path, lora: Option<&PathBuf>, chunk| {
        let (context, chunk, drafts, lora) = (Some(512), Some(chunk), Some(0), lora.cloned());
        let options = Options { context, chunk, drafts, lora, streams: 2, ..Options::default() };
        Engine::<N>::load(Gguf::open(file).unwrap(), &options, &mut |_, _| {}).unwrap()
    };
    let tokens = text(150, 21, 256);
    let ask = |e: &mut Engine<N>| ask(e, 0, &input(&tokens)).2;
    let want = ask(&mut load(model, Some(&path), 512));
    // changed weights are rounded again, which made a difference of up to 0.08
    let off = apart(&want, &ask(&mut load(&merged, None, 512)));
    assert!(off < 3.0 * ROUNDING, "in the weights: {off}");
    let unchanged = apart(&want, &ask(&mut load(model, None, 512)));
    assert!(unchanged > 6.0 * ROUNDING, "without: {unchanged}");
    for chunk in [6, 40] {
        let mut e = load(model, Some(&path), chunk);
        assert_eq!(e.adapted_by(), Some(path.file_stem().unwrap().to_str().unwrap()));
        let off = apart(&want, &ask(&mut e));
        assert!(off < ROUNDING, "chunks of {chunk}: {off}");
    }
    let mut e = load(model, Some(&path), 32);
    tokens.iter().for_each(|&token| e.step(0, token).unwrap());
    let steps = apart(&want, &e.logits().unwrap());
    assert!(steps < ROUNDING, "steps: {steps}");
    // both streams at once, against each on its own
    let short = [&tokens[..40], &tokens[60..90]];
    let alone = short.map(|tokens| {
        let first = begin(&mut e, 0, tokens).1;
        [vec![first], go_on(&mut e, 0, 8)].concat()
    });
    let mut together = [0, 1].map(|s| vec![begin(&mut e, s, short[s]).1]);
    for _ in 0..8 {
        let rows = [0, 1].map(|stream| Row { stream, ..GREEDY });
        e.decode(&rows, &mut |i, token| {
            together[i].push(token);
            true
        })
        .unwrap();
    }
    assert_eq!(together, alone);
}
