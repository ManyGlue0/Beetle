//! A small image encoder with random weights, for the tests of the families that use the real one.

use std::path::Path;

use anyhow::Result;
use monopoly_core::codecs::{BF16, F32, random_rows};
use monopoly_core::sampling::Rng;
use monopoly_core::{Value, Writer};

/// An encoder's name in the file and its dimensions.
#[derive(Clone, Copy)]
pub struct Tiny {
    pub name: &'static str,
    pub d: usize,
    pub heads: usize,
    /// Values between the matrices of an MLP.
    pub hidden: usize,
    pub layers: usize,
    /// Places along a side of the grid of learned embeddings.
    pub grid: usize,
    /// Pixels along a side of a patch.
    pub patch: usize,
}

pub const QWEN3: Tiny =
    Tiny { name: "qwen3vl_merger", d: 128, heads: 2, hidden: 200, layers: 2, grid: 5, patch: 16 };
pub const MUSE: Tiny =
    Tiny { name: "muse-glimmer-1.5", d: 192, heads: 2, hidden: 280, layers: 6, grid: 4, patch: 14 };

/// The same, but for the places in images that are not square.
pub const MUSE_1: Tiny = Tiny { name: "muse-glimmer", ..MUSE };

pub const INKLING: Tiny =
    Tiny { name: "inkling2v", d: 128, heads: 2, hidden: 256, layers: 2, grid: 4, patch: 20 };

pub const LFM2: Tiny = Tiny { name: "lfm2", d: 128, heads: 2, hidden: 200, layers: 2, grid: 5, patch: 16 };
/// With a convolution, and two heads that share keys and values.
pub const LFM3: Tiny = Tiny { name: "lfm3vl", d: 128, heads: 2, hidden: 256, layers: 2, grid: 0, patch: 16 };

/// With norms after everything, limits, and nine patches for a token.
pub const GEMMA: Tiny = Tiny { name: "gemma4v", d: 288, heads: 4, hidden: 200, layers: 2, grid: 30, patch: 16 };
/// Without blocks.
pub const GEMMA_12B: Tiny = Tiny { name: "gemma4uv", layers: 0, heads: 1, hidden: 0, ..GEMMA };

/// With heads of 128 values, and an embedding after each row of tokens.
pub const PIXTRAL: Tiny = Tiny { name: "pixtral", d: 256, heads: 2, hidden: 320, layers: 2, grid: 0, patch: 14 };

/// Write an encoder for a text model with embeddings of `width` values.
pub fn write(path: &Path, tiny: &Tiny, width: usize) -> Result<()> {
    let mut file = Writer::default();
    let &Tiny { name, d, heads, hidden, layers, grid, patch } = tiny;
    let [muse, qwen, inkling, lfm2, lfm3] = [MUSE, QWEN3, INKLING, LFM2, LFM3].map(|t| t.name == name);
    let muse = muse || name == MUSE_1.name;
    let gemma = [GEMMA, GEMMA_12B].iter().any(|t| t.name == name);
    let side = if gemma { 3 } else { 2 };
    let area = side * side * patch * patch;
    file.kv("general.architecture", Value::Str("clip".into()));
    file.kv("clip.projector_type", Value::Str(name.into()));
    let numbers = [
        ("embedding_length", d),
        ("attention.head_count", heads),
        ("feed_forward_length", hidden),
        ("block_count", layers),
        ("patch_size", patch),
        ("spatial_merge_size", side),
        ("image_min_pixels", 4 * area),
        ("image_max_pixels", 64 * area),
    ];
    for (key, value) in numbers {
        file.kv(format!("clip.vision.{key}"), Value::U32(value as u32));
    }
    if lfm3 {
        file.kv("clip.vision.attention.head_count_kv", Value::U32(1));
    }
    file.kv("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6));
    for (key, values) in [("image_mean", [0.5, 0.4, 0.3]), ("image_std", [0.5, 0.6, 0.7])] {
        file.kv(format!("clip.vision.{key}"), Value::Arr(values.map(Value::F32).to_vec()));
    }

    if gemma {
        write_gemma(&mut file, tiny, width);
        return file.write(path);
    }
    if name == PIXTRAL.name {
        file.kv("clip.vision.preproc_image_size", Value::U32(280));
        write_pixtral(&mut file, tiny, width);
        return file.write(path);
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
        let attention = match qwen {
            false => ["attn_q", "attn_k", "attn_v"].map(|s| (name(s), BF16, d, d)).to_vec(),
            true => vec![(name("attn_qkv"), BF16, d, 3 * d)],
        };
        let others = [
            (name("attn_out"), BF16, d, d),
            (name("ffn_up"), BF16, d, hidden),
            (name("ffn_down"), BF16, hidden, d),
        ];
        attention.into_iter().chain(others)
    };
    let pixels = 3 * patch * patch;
    let mut linear: Vec<_> = (0..layers).flat_map(block).collect();
    // without biases
    let mut plain = vec![("v.patch_embd".to_owned(), F32, pixels, d)];
    if muse {
        plain.push(("mm.0".to_owned(), BF16, 4 * d, 3 * d));
        plain.push(("mm.1".to_owned(), BF16, 3 * d, 2 * d));
        plain.push(("mm.2".to_owned(), BF16, 2 * d, width));
    } else if lfm3 {
        linear.clear();
        let head = d / heads;
        for l in 0..layers {
            let name = |s: &str| format!("v.blk.{l}.{s}");
            if l % 2 == 0 {
                plain.push((name("conv2d_in_proj"), BF16, d, 3 * d));
                plain.push((name("conv2d_out_proj"), BF16, d, d));
                plain.push((name("conv2d_spatial"), F32, 9, d));
            } else {
                plain.push((name("attn_q"), BF16, d, d));
                plain.push((name("attn_k"), BF16, d, head));
                plain.push((name("attn_v"), BF16, d, head));
                plain.push((name("attn_out"), BF16, d, d));
                vector(&mut file, name("attn_q_norm.weight"), head, 1.0);
                vector(&mut file, name("attn_k_norm.weight"), head, 1.0);
            }
            plain.push((name("ffn_gate"), BF16, d, hidden));
            plain.push((name("ffn_up"), BF16, d, hidden));
            plain.push((name("ffn_down"), BF16, hidden, d));
        }
        linear.push(("mm.0".to_owned(), BF16, 4 * d, 4 * d));
        linear.push(("mm.2".to_owned(), F32, 4 * d, width));
    } else if lfm2 {
        linear.push(("mm.1".to_owned(), BF16, 4 * d, 4 * d));
        linear.push(("mm.2".to_owned(), F32, 4 * d, width));
        linear.append(&mut plain);
    } else if inkling {
        plain.push(("mm.1".to_owned(), F32, 4 * d, 4 * d));
        plain.push(("mm.2".to_owned(), F32, 4 * d, width));
    } else {
        linear.push(("mm.0".to_owned(), BF16, 4 * d, 4 * d));
        linear.push(("mm.2".to_owned(), F32, 4 * d, width));
        linear.append(&mut plain);
    }
    for (name, fmt, k, n) in &plain {
        matrix(&mut file, &format!("{name}.weight"), *fmt, *k, *n);
    }
    for (name, fmt, k, n) in linear {
        matrix(&mut file, &format!("{name}.weight"), fmt, k, n);
        vector(&mut file, format!("{name}.bias"), n, 0.0);
    }
    if !inkling && !lfm2 {
        matrix(&mut file, "v.patch_embd.weight.1", F32, pixels, d);
    }
    if !lfm3 {
        matrix(&mut file, "v.position_embd.weight", F32, d, grid * grid);
    }
    let mut norms: Vec<_> = (0..layers).flat_map(|l| [format!("v.blk.{l}.ln1"), format!("v.blk.{l}.ln2")]).collect();
    if !inkling && !lfm3 {
        norms.push("v.post_ln".to_owned());
    }
    if muse || inkling {
        norms.push("v.pre_ln".to_owned());
    }
    if inkling {
        vector(&mut file, "v.class_embd".to_owned(), d, 0.0);
        vector(&mut file, "v.class_position_embd.weight".to_owned(), d, 0.0);
        for l in 0..layers {
            vector(&mut file, format!("v.blk.{l}.ls1.weight"), d, 0.5);
            vector(&mut file, format!("v.blk.{l}.ls2.weight"), d, 0.7);
        }
    }
    let last = if lfm3 { "mm.input_norm" } else { "v.post_ln" };
    if lfm3 {
        norms.extend(["v.embedding_norm".to_owned(), last.to_owned()]);
    }
    for norm in norms {
        vector(&mut file, format!("{norm}.weight"), d, 1.0);
        if !lfm3 || norm == last {
            vector(&mut file, format!("{norm}.bias"), d, 0.0);
        }
    }
    if lfm2 {
        vector(&mut file, "mm.input_norm.weight".to_owned(), 4 * d, 1.0);
        vector(&mut file, "mm.input_norm.bias".to_owned(), 4 * d, 0.0);
    }
    file.write(path)
}

fn write_pixtral(file: &mut Writer, tiny: &Tiny, width: usize) {
    let &Tiny { d, hidden, layers, patch, .. } = tiny;
    let mut rng = Rng::new(1);
    let mut matrices = vec![
        ("v.patch_embd".to_owned(), F32, 3 * patch * patch, d),
        ("mm.patch_merger".to_owned(), BF16, 4 * d, d),
        ("mm.1".to_owned(), BF16, d, width),
        ("mm.2".to_owned(), BF16, width, width),
    ];
    let mut vectors = vec![
        ("v.pre_ln.weight".to_owned(), d),
        ("mm.input_norm.weight".to_owned(), d),
        ("v.token_embd.img_break".to_owned(), width),
    ];
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        matrices.extend(["attn_q", "attn_k", "attn_v", "attn_out"].map(|s| (name(s), BF16, d, d)));
        matrices.extend(["ffn_gate", "ffn_up"].map(|s| (name(s), BF16, d, hidden)));
        matrices.push((name("ffn_down"), BF16, hidden, d));
        vectors.extend(["ln1.weight", "ln2.weight"].map(|s| (name(s), d)));
    }
    for (seed, (name, fmt, k, n)) in matrices.into_iter().enumerate() {
        file.tensor(format!("{name}.weight"), &[k, n], fmt, random_rows(fmt, k, n, seed as u64));
    }
    for (name, n) in vectors {
        let data = (0..n).flat_map(|_| (0.7 + 0.6 * rng.uniform() as f32).to_le_bytes()).collect();
        file.tensor(name, &[n], F32, data);
    }
}

fn write_gemma(file: &mut Writer, tiny: &Tiny, width: usize) {
    let &Tiny { d, heads, hidden, layers, grid, patch, .. } = tiny;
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
    matrix(file, "v.position_embd.weight", F32, d, 2 * grid);
    matrix(file, "mm.input_projection.weight", BF16, d, width);
    if layers == 0 {
        let pixels = 27 * patch * patch;
        matrix(file, "v.patch_embd.weight", F32, pixels, d);
        vector(file, "v.patch_embd.bias".to_owned(), d, 0.0);
        for (i, n) in [(1, pixels), (2, d), (3, d)] {
            vector(file, format!("v.patch_norm.{i}.weight"), n, 1.0);
            vector(file, format!("v.patch_norm.{i}.bias"), n, 0.0);
        }
        return;
    }
    matrix(file, "v.patch_embd.weight", F32, 3 * patch * patch, d);
    vector(file, "v.std_bias".to_owned(), d, 0.0);
    vector(file, "v.std_scale".to_owned(), d, 1.0);
    for l in 0..layers {
        let name = |s: &str| format!("v.blk.{l}.{s}");
        for norm in ["ln1", "ln2", "attn_post_norm", "ffn_post_norm"] {
            vector(file, name(&format!("{norm}.weight")), d, 1.0);
        }
        for norm in ["attn_q_norm", "attn_k_norm"] {
            vector(file, name(&format!("{norm}.weight")), d / heads, 0.4);
        }
        let matrices = [
            ("attn_q", d, d, 1.5, 0.9),
            ("attn_k", d, d, 1.5, 0.8),
            ("attn_v", d, d, 1.5, 0.7),
            ("attn_out", d, d, 0.6, 0.6),
            ("ffn_gate", d, hidden, 1.4, 1.1),
            ("ffn_up", d, hidden, 1.4, 1.0),
            ("ffn_down", hidden, d, 0.5, 0.4),
        ];
        for (s, k, n, input, output) in matrices {
            matrix(file, &name(&format!("{s}.weight")), BF16, k, n);
            for (end, most) in [("input", input), ("output", output)] {
                for (which, value) in [("min", -1.1 * most), ("max", most)] {
                    file.tensor(name(&format!("{s}.{end}_{which}")), &[1], F32, f32::to_le_bytes(value).to_vec());
                }
            }
        }
    }
}
