//! A tiny model with random weights, as a GGUF file.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use monopoly_core::codecs::{BF16, F32, random_rows};
use monopoly_core::Gguf;

const Q8_0: u32 = 8;

/// Formats of the parts whose kernels depend on it.
#[derive(Clone, Copy)]
pub struct Formats {
    pub mix: u32,
    pub mixer: u32,
    pub gate: u32,
    pub up: u32,
    pub down: u32,
}

/// Formats with the fused kernels everywhere.
pub const FUSED: Formats = Formats { mix: Q8_0, mixer: 12, gate: 23, up: 23, down: 23 };
/// Formats without: Q4_0 has no fused mix or DeltaNet projection, and gate and up differ.
pub const PLAIN: Formats = Formats { mix: 2, mixer: 2, gate: 23, up: 12, down: 14 };

enum Value<'a> {
    U32(u32),
    F32(f32),
    Str(&'a str),
    U32s(&'a [u32]),
    F32s(&'a [f32]),
    Strs(&'a [String]),
}

struct Writer {
    kv: Vec<u8>,
    n_kv: u64,
    infos: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Writer {
    fn kv(&mut self, key: &str, value: Value) {
        string(&mut self.kv, key);
        self.n_kv += 1;
        let mut put = |ty: u32, bytes: &[u8]| {
            self.kv.extend(ty.to_le_bytes());
            self.kv.extend(bytes);
        };
        match value {
            Value::U32(v) => put(4, &v.to_le_bytes()),
            Value::F32(v) => put(6, &v.to_le_bytes()),
            Value::Str(s) => {
                let mut bytes = Vec::new();
                string(&mut bytes, s);
                put(8, &bytes);
            }
            Value::U32s(v) => {
                let mut bytes = 4u32.to_le_bytes().to_vec();
                bytes.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|x| bytes.extend(x.to_le_bytes()));
                put(9, &bytes);
            }
            Value::F32s(v) => {
                let mut bytes = 6u32.to_le_bytes().to_vec();
                bytes.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|x| bytes.extend(x.to_le_bytes()));
                put(9, &bytes);
            }
            Value::Strs(v) => {
                let mut bytes = 8u32.to_le_bytes().to_vec();
                bytes.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|s| string(&mut bytes, s));
                put(9, &bytes);
            }
        }
    }

    fn file(self) -> Vec<u8> {
        let mut file = b"GGUF\x03\0\0\0".to_vec();
        file.extend(self.n_tensors.to_le_bytes());
        file.extend(self.n_kv.to_le_bytes());
        file.extend(self.kv);
        file.extend(self.infos);
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(self.data);
        file
    }

    fn tensor(&mut self, name: &str, fmt: u32, k: usize, n: usize, data: &[u8]) {
        self.shaped(name, fmt, &[k, n], data);
    }

    fn shaped(&mut self, name: &str, fmt: u32, shape: &[usize], data: &[u8]) {
        string(&mut self.infos, name);
        self.infos.extend((shape.len() as u32).to_le_bytes());
        shape.iter().for_each(|&n| self.infos.extend((n as u64).to_le_bytes()));
        self.infos.extend(fmt.to_le_bytes());
        self.infos.extend((self.data.len() as u64).to_le_bytes());
        self.data.extend(data);
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        self.n_tensors += 1;
    }

    fn random(&mut self, name: &str, fmt: u32, k: usize, n: usize) {
        self.tensor(name, fmt, k, n, &random_rows(fmt, k, n, self.n_tensors + 1));
    }

    /// The matrices of all experts.
    fn experts(&mut self, name: &str, fmt: u32, k: usize, n: usize) {
        self.shaped(name, fmt, &[k, n, EXPERTS], &random_rows(fmt, k, n * EXPERTS, self.n_tensors + 1));
    }

    /// `n` values around `mean`.
    fn vector(&mut self, name: &str, n: usize, mean: f32) {
        self.spread(name, n, mean, 0.3);
    }

    fn spread(&mut self, name: &str, n: usize, mean: f32, spread: f32) {
        let data: Vec<u8> =
            super::noise(n, self.n_tensors + 1).iter().flat_map(|v| (mean + spread * v).to_le_bytes()).collect();
        self.tensor(name, F32, n, 1, &data);
    }

    fn mix(&mut self, prefix: &str, fmt: u32, inject: bool) {
        // small, or the gates of random weights are all 0 or 1 and a rounding difference can flip them
        self.spread(&format!("{prefix}_norm.weight"), HC * D, 0.002, 0.0006);
        let (name, rows) = if inject { ("down_inject", RANK + HC) } else { ("down", RANK) };
        self.random(&format!("{prefix}_{name}.weight"), fmt, HC * D, rows);
        self.random(&format!("{prefix}_up.weight"), fmt, RANK, HC * D);
    }
}

pub const D: usize = 256;
pub const HC: usize = 4;
pub const RANK: usize = 256;
pub const VOCAB: usize = 512;
const FF: usize = 256;
const EXPERTS: usize = 8;

/// A token for every byte, as vocabularies spell them, and others up to `VOCAB`.
fn vocabulary() -> Vec<String> {
    let mut others = 256..;
    let bytes = (0..=255u8).map(|b| match b {
        b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(b).to_string(),
        _ => char::from_u32(others.next().unwrap()).unwrap().to_string(),
    });
    let mut tokens: Vec<String> = bytes.collect();
    tokens.extend((tokens.len()..VOCAB).map(|i| format!("<{i}>")));
    tokens
}

/// Layer 0 and 3: DeltaNet; 1: DeltaNet with the engram; 2: attention, which chooses its cells after 16 positions;
/// 4: the drafting head, with attention.
fn write(f: Formats) -> Vec<u8> {
    let mut w = Writer { kv: vec![], n_kv: 0, infos: vec![], n_tensors: 0, data: vec![] };
    w.kv("general.architecture", Value::Str("qwen4exp"));
    w.kv("tokenizer.ggml.model", Value::Str("gpt2"));
    w.kv("tokenizer.ggml.pre", Value::Str("qwen4"));
    w.kv("tokenizer.ggml.tokens", Value::Strs(&vocabulary()));
    let numbers = [
        ("block_count", 5),
        ("nextn_predict_layers", 1),
        ("context_length", 4096),
        ("embedding_length", D),
        ("hyper_connection.count", HC),
        ("hyper_connection.low_rank", RANK),
        ("expert_count", EXPERTS),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", FF),
        ("expert_shared_feed_forward_length", FF),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 64),
        ("attention.indexer.top_k", 16),
        ("rope.dimension_count", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.state_size", 128),
        ("ssm.inner_size", 4 * 128),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 2),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 0),
        ("ple.image_token_id", IMAGE_TOKEN as usize),
        ("embedding_length_per_layer_input", 64),
    ];
    for (key, value) in numbers {
        w.kv(&format!("qwen4exp.{key}"), Value::U32(value as u32));
    }
    w.kv("qwen4exp.attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    w.kv("qwen4exp.rope.freq_base", Value::F32(1e6));
    let lists: [(&str, &[u32]); 7] = [
        ("attention.recurrent_layers", &[1, 1, 0, 1, 0]),
        ("attention.compress_ratios", &[0, 0, 4, 0, 4]),
        ("rope.dimension_sections", &[11, 11, 10, 0]),
        ("ple.layers", &[1]),
        ("ple.layer_multipliers", &[3, 5, 7]),
        ("ple.head_offsets", &[0, 50, 100, 150]),
        ("ple.head_vocab_sizes", &[47, 43, 41, 37]),
    ];
    for (key, values) in lists {
        w.kv(&format!("qwen4exp.{key}"), Value::U32s(values));
    }

    w.random("token_embd.weight", Q8_0, D, VOCAB);
    w.random("output.weight", 14, D, VOCAB);
    w.mix("output_hc", f.mix, false);
    w.random("per_layer_token_embd.weight", Q8_0, 64, 200);
    for l in 0..5 {
        let name = |s: &str| format!("blk.{l}.{s}");
        w.mix(&name("hc_attn"), f.mix, true);
        w.mix(&name("hc_ffn"), f.mix, true);
        if l == 2 || l == 4 {
            w.random(&name("attn_q.weight"), f.mixer, D, 2 * 4 * 256);
            w.random(&name("attn_k.weight"), f.mixer, D, 2 * 256);
            w.random(&name("attn_v.weight"), 14, D, 2 * 256);
            w.random(&name("attn_output.weight"), f.mixer, 4 * 256, D);
            w.random(&name("indexer.k_proj.weight"), BF16, D, 64);
            w.random(&name("indexer.q_proj.weight"), BF16, D, 2 * 64);
            for (norm, n) in [("attn_q", 256), ("attn_k", 256), ("indexer.k", 64), ("indexer.q", 64)] {
                w.vector(&name(&format!("{norm}_norm.weight")), n, 1.0);
            }
        } else {
            w.random(&name("attn_qkv_gate.weight"), f.mixer, D, 12 * 128);
            w.random(&name("ssm_beta_alpha.weight"), Q8_0, D, 2 * 4);
            w.random(&name("ssm_out.weight"), f.mixer, 4 * 128, D);
            w.vector(&name("ssm_conv1d.weight"), 8 * 128 * 4, 0.25);
            w.vector(&name("ssm_dt.bias"), 4, 0.0);
            w.vector(&name("ssm_a"), 4, -1.0);
            w.vector(&name("ssm_norm.weight"), 128, 1.0);
        }
        if l == 4 {
            w.random(&name("nextn.eh_proj.weight"), f.mixer, 2 * D, D);
            w.vector(&name("nextn.enorm.weight"), D, 1.0);
            w.vector(&name("nextn.hnorm.weight"), HC * D, 1.0);
            w.mix(&name("nextn.hc_head"), f.mix, false);
        }
        if l == 1 {
            w.random(&name("ple_key.weight"), BF16, D, HC * D);
            w.random(&name("ple_value.weight"), 14, D, D);
            for norm in ["key", "query", "conv"] {
                w.vector(&name(&format!("ple_norm_{norm}.weight")), HC * D, 1.0);
            }
            w.vector(&name("ple_conv1d.weight"), HC * D * 4, 0.25);
        }
        w.random(&name("ffn_gate_inp.weight"), F32, D, EXPERTS);
        w.random(&name("ffn_gate_inp_shexp.weight"), F32, D, 1);
        w.experts(&name("ffn_gate_exps.weight"), f.gate, D, FF);
        w.experts(&name("ffn_up_exps.weight"), f.up, D, FF);
        w.experts(&name("ffn_down_exps.weight"), f.down, FF, D);
        w.random(&name("ffn_gate_shexp.weight"), 14, D, FF);
        w.random(&name("ffn_up_shexp.weight"), 14, D, FF);
        w.random(&name("ffn_down_shexp.weight"), Q8_0, FF, D);
    }

    w.file()
}

/// Values and heads of the tiny image encoder, and the values between the matrices of its MLPs.
pub const VISION: (usize, usize, usize) = (128, 2, 200);
/// Places along a side of its grid.
pub const GRID: usize = 5;
pub const IMAGE_TOKEN: u32 = 511;

fn write_vision() -> Vec<u8> {
    let mut w = Writer { kv: vec![], n_kv: 0, infos: vec![], n_tensors: 0, data: vec![] };
    let (d, heads, hidden) = VISION;
    w.kv("general.architecture", Value::Str("clip"));
    w.kv("clip.projector_type", Value::Str("qwen3vl_merger"));
    let numbers = [
        ("embedding_length", d),
        ("attention.head_count", heads),
        ("feed_forward_length", hidden),
        ("block_count", 2),
        ("patch_size", 16),
        ("spatial_merge_size", 2),
        ("image_min_pixels", 4 * 32 * 32),
        ("image_max_pixels", 64 * 32 * 32),
    ];
    for (key, value) in numbers {
        w.kv(&format!("clip.vision.{key}"), Value::U32(value as u32));
    }
    w.kv("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6));
    w.kv("clip.vision.image_mean", Value::F32s(&[0.5, 0.4, 0.3]));
    w.kv("clip.vision.image_std", Value::F32s(&[0.5, 0.6, 0.7]));

    let mut linear = |name: &str, fmt: u32, k: usize, n: usize| {
        w.random(&format!("{name}.weight"), fmt, k, n);
        w.vector(&format!("{name}.bias"), n, 0.0);
    };
    linear("v.patch_embd", F32, 3 * 16 * 16, d);
    for l in 0..2 {
        linear(&format!("v.blk.{l}.attn_qkv"), BF16, d, 3 * d);
        linear(&format!("v.blk.{l}.attn_out"), BF16, d, d);
        linear(&format!("v.blk.{l}.ffn_up"), BF16, d, hidden);
        linear(&format!("v.blk.{l}.ffn_down"), BF16, hidden, d);
    }
    linear("mm.0", BF16, 4 * d, 4 * d);
    linear("mm.2", F32, 4 * d, D);
    w.random("v.patch_embd.weight.1", F32, 3 * 16 * 16, d);
    w.random("v.position_embd.weight", F32, d, GRID * GRID);
    for norm in ["v.blk.0.ln1", "v.blk.0.ln2", "v.blk.1.ln1", "v.blk.1.ln2", "v.post_ln"] {
        w.vector(&format!("{norm}.weight"), d, 1.0);
        w.vector(&format!("{norm}.bias"), d, 0.0);
    }
    w.file()
}

/// The file of a tiny model, deleted when dropped (after the engine that maps it).
pub struct TinyFile(PathBuf);

impl TinyFile {
    pub fn new(formats: Formats) -> Self {
        Self::with(&write(formats))
    }

    /// An image encoder for the tiny models.
    pub fn vision() -> Self {
        Self::with(&write_vision())
    }

    pub fn path(&self) -> &std::path::Path {
        &self.0
    }

    fn with(file: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("monopoly-tiny-qwen4-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, file).unwrap();
        Self(path)
    }

    pub fn open(&self) -> Gguf {
        Gguf::open(&self.0).unwrap()
    }
}

impl Drop for TinyFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
