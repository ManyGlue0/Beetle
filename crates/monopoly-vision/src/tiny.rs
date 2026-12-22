//! A small image encoder with random weights, for the tests of the families that use the real one.

use std::path::Path;

use anyhow::Result;
use monopoly_core::codecs::{BF16, F32, random_rows};
use monopoly_core::sampling::Rng;
use monopoly_core::{Value, Writer};

/// Values and heads of the encoder, and the values between the matrices of its MLPs.
pub const SIZE: (usize, usize, usize) = (128, 2, 200);
pub const LAYERS: usize = 2;
/// Places along a side of its grid.
pub const GRID: usize = 5;

/// Write the encoder for a text model with embeddings of `width` values.
pub fn write(path: &Path, width: usize) -> Result<()> {
    let mut file = Writer::default();
    let (d, heads, hidden) = SIZE;
    file.kv("general.architecture", Value::Str("clip".into()));
    file.kv("clip.projector_type", Value::Str("qwen3vl_merger".into()));
    let numbers = [
        ("embedding_length", d),
        ("attention.head_count", heads),
        ("feed_forward_length", hidden),
        ("block_count", LAYERS),
        ("patch_size", 16),
        ("spatial_merge_size", 2),
        ("image_min_pixels", 4 * 32 * 32),
        ("image_max_pixels", 64 * 32 * 32),
    ];
    for (key, value) in numbers {
        file.kv(format!("clip.vision.{key}"), Value::U32(value as u32));
    }
    file.kv("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6));
    for (key, values) in [("image_mean", [0.5, 0.4, 0.3]), ("image_std", [0.5, 0.6, 0.7])] {
        file.kv(format!("clip.vision.{key}"), Value::Arr(values.map(Value::F32).to_vec()));
    }

    let mut rng = Rng::new(1);
    let mut vector = |file: &mut Writer, name: String, n: usize, mean: f32| {
        let data = (0..n).flat_map(|_| (mean + 0.6 * (rng.uniform() - 0.5) as f32).to_le_bytes()).collect();
        file.tensor(name, &[n], F32, data);
    };
    let mut seed = 0;
    let mut matrix = |file: &mut Writer, name: &str, fmt: u32, k: usize, n: usize| {
        seed += 1;
        file.tensor(name, &[k, n], fmt, random_rows(fmt, k, n, seed));
    };
    let block = |l: usize| {
        let name = move |s: &str| format!("v.blk.{l}.{s}");
        [
            (name("attn_qkv"), BF16, d, 3 * d),
            (name("attn_out"), BF16, d, d),
            (name("ffn_up"), BF16, d, hidden),
            (name("ffn_down"), BF16, hidden, d),
        ]
    };
    let mut linear = vec![
        ("v.patch_embd".to_owned(), F32, 3 * 16 * 16, d),
        ("mm.0".to_owned(), BF16, 4 * d, 4 * d),
        ("mm.2".to_owned(), F32, 4 * d, width),
    ];
    linear.extend((0..LAYERS).flat_map(block));
    for (name, fmt, k, n) in linear {
        matrix(&mut file, &format!("{name}.weight"), fmt, k, n);
        vector(&mut file, format!("{name}.bias"), n, 0.0);
    }
    matrix(&mut file, "v.patch_embd.weight.1", F32, 3 * 16 * 16, d);
    matrix(&mut file, "v.position_embd.weight", F32, d, GRID * GRID);
    let norms = (0..LAYERS).flat_map(|l| [format!("v.blk.{l}.ln1"), format!("v.blk.{l}.ln2")]);
    for norm in norms.chain(["v.post_ln".to_owned()]) {
        vector(&mut file, format!("{norm}.weight"), d, 1.0);
        vector(&mut file, format!("{norm}.bias"), d, 0.0);
    }
    file.write(path)
}
