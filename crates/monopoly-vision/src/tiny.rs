//! Small encoders of images and of sound with random weights, for the tests of the families that use the real ones.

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

/// Write a sound encoder of a kind, by its name in the file, for a text model with embeddings of `width` values.
pub fn write_hearing(path: &Path, name: &str, width: usize) -> Result<()> {
    let mut file = Writer::default();
    hearing(&mut file, name, width);
    file.write(path)
}

fn hearing(file: &mut Writer, name: &str, width: usize) {
    const D: usize = 64;
    const HIDDEN: usize = 96;
    const BANDS: usize = 16;
    const CHANNELS: usize = 32;
    file.kv("general.architecture", Value::Str("clip".into()));
    file.kv("clip.audio.projector_type", Value::Str(name.into()));
    file.kv("clip.has_audio_encoder", Value::Bool(true));
    let (gemma, lfm) = (name == "gemma4a", name == "lfm3a");
    let numbers = [
        ("embedding_length", D),
        ("attention.head_count", 2),
        ("attention.head_count_kv", if lfm { 1 } else { 2 }),
        ("block_count", 2),
        ("num_mel_bins", BANDS),
        ("window_size", 5),
    ];
    for (key, value) in numbers {
        file.kv(format!("clip.audio.{key}"), Value::U32(value as u32));
    }
    let mut rng = Rng::new(3);
    let mut tensor = |name: String, dims: &[usize], mean: f32, spread: f32| {
        let value = |_| (mean + spread * (rng.uniform() - 0.5) as f32).to_le_bytes();
        file.tensor(name, dims, F32, (0..dims.iter().product()).flat_map(value).collect());
    };
    let spread = |k: usize| 3.0 / (k as f32).sqrt();
    if name == "gemma4ua" {
        tensor("mm.a.input_projection.weight".into(), &[640, width], 0.0, spread(640));
        return;
    }
    // with a bias, for the encoders that have them
    let matrix = |tensor: &mut dyn FnMut(String, &[usize], f32, f32), name: &str, k: usize, n: usize, bias: bool| {
        tensor(format!("{name}.weight"), &[k, n], 0.0, spread(k));
        if bias {
            tensor(format!("{name}.bias"), &[n], 0.0, 0.4);
        }
    };
    let conformer = !gemma && !lfm;
    let convolutions = if gemma { vec![(0, 1), (1, CHANNELS)] } else { vec![(0, 1), (2, 1), (5, 1)] };
    for (i, inputs) in convolutions {
        tensor(format!("a.conv1d.{i}.weight"), &[3, 3, inputs, CHANNELS], 0.0, 2.0 / (inputs as f32).sqrt());
        if gemma {
            tensor(format!("a.conv1d.{i}.norm.weight"), &[CHANNELS], 1.0, 0.5);
        } else {
            tensor(format!("a.conv1d.{i}.bias"), &[CHANNELS], 0.0, 0.4);
        }
    }
    if !gemma {
        for i in [3, 6] {
            tensor(format!("a.conv1d.{i}.weight"), &[1, 1, CHANNELS, CHANNELS], 0.0, spread(CHANNELS));
            tensor(format!("a.conv1d.{i}.bias"), &[CHANNELS], 0.0, 0.4);
        }
    }
    let inputs = BANDS / if gemma { 4 } else { 8 } * CHANNELS;
    matrix(&mut tensor, if gemma { "a.input_projection" } else { "a.pre_encode.out" }, inputs, D, !gemma);
    for l in 0..2 {
        let name = |s: &str| format!("a.blk.{l}.{s}");
        let mut norms = vec!["ln2"];
        let mut matrices = vec![("ffn_up", D, HIDDEN), ("ffn_down", HIDDEN, D)];
        if lfm {
            norms.push("ln1");
            matrices.push(("ffn_gate", D, HIDDEN));
        } else {
            norms.extend(["ffn_norm", "ffn_norm_1", "norm_conv", "conv_norm"]);
            matrices.extend([("ffn_up_1", D, HIDDEN), ("ffn_down_1", HIDDEN, D)]);
            let more = ["attn_pre_norm", "attn_post_norm", "ffn_post_norm", "ffn_post_norm_1"];
            norms.extend(if gemma { &more[..] } else { &["ln1"] });
            matrices.push((if gemma { "attn_k_rel" } else { "linear_pos" }, D, D));
        }
        // LFM's blocks have one of the two
        if !lfm || l == 1 {
            let kv = if lfm { D / 2 } else { D };
            matrices.extend([("attn_q", D, D), ("attn_k", D, kv), ("attn_v", D, kv), ("attn_out", D, D)]);
        }
        if !lfm || l == 0 {
            matrices.extend([("conv_pw1", D, if lfm { 3 * D } else { 2 * D }), ("conv_pw2", D, D)]);
            tensor(name("conv_dw.weight"), &[if conformer { 9 } else { 3 }, D], 0.0, 1.0);
        }
        for (of, k, n) in matrices {
            matrix(&mut tensor, &name(of), k, n, conformer && of != "linear_pos");
        }
        for of in norms {
            tensor(name(&format!("{of}.weight")), &[D], 1.0, 0.5);
            if conformer {
                tensor(name(&format!("{of}.bias")), &[D], 0.0, 0.4);
            }
        }
        if conformer {
            tensor(name("conv_dw.bias"), &[D], 0.0, 0.4);
            tensor(name("pos_bias_u"), &[D / 2, 2], 0.0, 0.4);
            tensor(name("pos_bias_v"), &[D / 2, 2], 0.0, 0.4);
        }
        if gemma {
            tensor(name("per_dim_scale.weight"), &[D / 2], 1.0, 0.5);
            let limits = [("input_max", 1.5), ("input_min", -1.5), ("output_max", 2.0), ("output_min", -2.0)];
            for (limit, value) in limits {
                for matrix in ["conv_pw1", "conv_pw2", "ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v"] {
                    tensor(name(&format!("{matrix}.{limit}")), &[1], value, 0.0);
                }
            }
        }
        if lfm && l == 1 {
            tensor(name("attn_q_norm.weight"), &[D / 2], 1.0, 0.5);
            tensor(name("attn_k_norm.weight"), &[D / 2], 1.0, 0.5);
        }
    }
    if gemma {
        matrix(&mut tensor, "a.pre_encode.out", D, D, true);
        matrix(&mut tensor, "mm.a.input_projection", D, width, false);
        return;
    }
    if lfm {
        tensor("a.post_ln.weight".into(), &[D], 1.0, 0.5);
    }
    tensor("mm.a.mlp.0.weight".into(), &[D], 1.0, 0.5);
    tensor("mm.a.mlp.0.bias".into(), &[D], 0.0, 0.4);
    matrix(&mut tensor, "mm.a.mlp.1", D, HIDDEN, true);
    matrix(&mut tensor, "mm.a.mlp.3", HIDDEN, width, true);
    if name == "d1omni_a" {
        tensor("mm.a.mlp.4.weight".into(), &[width], 1.0, 0.5);
        tensor("mm.a.mlp.4.bias".into(), &[width], 0.0, 0.4);
        matrix(&mut tensor, "mm.a.mlp.5", width, HIDDEN, true);
        matrix(&mut tensor, "mm.a.mlp.6", HIDDEN, width, true);
    }
}

/// Codes of a codebook of a small voice, with the end, and how many codebooks it has.
pub const VOICE: (usize, usize) = (40, 8);

/// Write a sound encoder with a voice, of the kind "lfm3a" or "lfm2a". The latter has other files beside it, so it
/// should have a folder of its own.
pub fn write_voice(path: &Path, name: &str, width: usize) -> Result<()> {
    enum Of<'a> {
        Norm(usize),
        Matrix(usize, usize),
        /// Values around 0 with this much between the least and the largest.
        Any(&'a [usize], f32),
    }
    use Of::{Any, Matrix, Norm};
    /// Values of a row that becomes codes, of one that becomes sound, of a head, and between the matrices of a layer.
    const D: usize = 128;
    const W: usize = 96;
    const HEAD: usize = 32;
    const HIDDEN: usize = 160;
    const WAVES: usize = 1282;
    let (codes, codebooks) = VOICE;
    let mut rng = Rng::new(9);
    let mut put = |file: &mut Writer, before: &str, tensors: &[(&str, Of)]| {
        for (name, of) in tensors {
            let (dims, mean, spread) = match *of {
                Norm(n) => (vec![n], 1.0, 0.5),
                Matrix(k, n) => (vec![k, n], 0.0, 3.0 / (k as f32).sqrt()),
                Any(dims, spread) => (dims.to_vec(), 0.0, spread),
            };
            let value = |_| (mean + spread * (rng.uniform() - 0.5) as f32).to_le_bytes();
            let values = (0..dims.iter().product()).flat_map(value).collect();
            file.tensor(format!("{before}{name}"), &dims, F32, values);
        }
    };
    let mut file = Writer::default();
    hearing(&mut file, name, width);
    if name == "lfm3a" {
        file.kv("clip.gen.audio.sampling.temp", Value::F32(1.0));
        file.kv("clip.gen.audio.sampling.top_k", Value::U32(8));
        file.kv("clip.gen.audio.sampling.penalty_repeat", Value::F32(1.3));
        file.kv("clip.gen.audio.sampling.penalty_last_n", Value::U32(3));
        // the last layer has a convolution
        let layers = [("code.blk.0", D), ("code.blk.1", D), ("wav.tfm.blk.0", W), ("wav.tfm.blk.1", W)];
        for (i, (of, d)) in layers.into_iter().enumerate() {
            let before = format!("a.gen.{of}.");
            put(&mut file, &before, &[
                ("ln1.weight", Norm(d)),
                ("ln2.weight", Norm(d)),
                ("attn_post_norm.weight", Norm(d)),
                ("ffn_post_norm.weight", Norm(d)),
                ("ffn_gate.weight", Matrix(d, HIDDEN)),
                ("ffn_up.weight", Matrix(d, HIDDEN)),
                ("ffn_down.weight", Matrix(HIDDEN, d)),
            ]);
            let mixer: &[_] = if i == 3 {
                &[
                    ("conv_pw1.weight", Matrix(d, 3 * d)),
                    ("conv_dw.weight", Any(&[7, W], 1.0)),
                    ("conv_pw2.weight", Matrix(d, d)),
                ]
            } else {
                &[
                    ("attn_q.weight", Matrix(d, d)),
                    ("attn_k.weight", Matrix(d, HEAD)),
                    ("attn_v.weight", Matrix(d, HEAD)),
                    ("attn_gate.weight", Matrix(d, d / HEAD)),
                    ("attn_out.weight", Matrix(d, d)),
                    ("attn_q_norm.weight", Norm(HEAD)),
                    ("attn_k_norm.weight", Norm(HEAD)),
                ]
            };
            put(&mut file, &before, mixer);
        }
        put(&mut file, "a.gen.", &[
            ("code.embd.weight", Any(&[D, codes, codebooks], 1.0)),
            ("code.mask_embd", Any(&[D], 1.0)),
            ("code.proj_in.weight", Matrix(width, codebooks * D)),
            ("code.proj_in.bias", Any(&[codebooks * D], 0.4)),
            ("code.output_norm.weight", Norm(D)),
            ("code.head_norm.weight", Any(&[D, codebooks], 2.0)),
            ("code.out_embd.weight", Any(&[width, codes * codebooks], 0.5)),
            ("wav.quant.first.codebook.weight", Any(&[4, codes - 1], 2.0)),
            ("wav.quant.first.out_proj.weight", Any(&[4 * codebooks, 48], 0.5)),
            ("wav.quant.first.out_proj.bias", Any(&[48], 0.4)),
            ("wav.tfm.in_proj.weight", Matrix(48, W)),
            ("wav.tfm.in_proj.bias", Any(&[W], 0.4)),
            ("wav.tfm.output_norm.weight", Norm(W)),
            ("wav.tfm.out_proj.weight", Matrix(W, WAVES)),
            ("wav.tfm.out_proj.bias", Any(&[WAVES], 0.4)),
        ]);
        return file.write(path);
    }
    file.kv("clip.projector_type", Value::Str(name.into()));
    let (mut talker, mut sound) = (Writer::default(), Writer::default());
    for l in 0..2 {
        put(&mut talker, &format!("depthformer.layers.{l}."), &[
            ("operator_norm.weight", Norm(D)),
            ("ffn_norm.weight", Norm(D)),
            ("feed_forward.w1.weight", Matrix(D, HIDDEN)),
            ("feed_forward.w3.weight", Matrix(D, HIDDEN)),
            ("feed_forward.w2.weight", Matrix(HIDDEN, D)),
            ("operator.qkv_proj.weight", Matrix(D, D + 2 * HEAD)),
            ("operator.out_proj.weight", Matrix(D, D)),
            ("operator.attention.q_layernorm.weight", Norm(HEAD)),
            ("operator.attention.k_layernorm.weight", Norm(HEAD)),
        ]);
        let before = format!("blk.{l}.");
        put(&mut sound, &before, &[
            ("attn_norm.weight", Norm(W)),
            ("ffn_norm.weight", Norm(W)),
            ("ffn_gate.weight", Matrix(W, HIDDEN)),
            ("ffn_up.weight", Matrix(W, HIDDEN)),
            ("ffn_down.weight", Matrix(HIDDEN, W)),
        ]);
        let mixer: &[_] = if l == 0 {
            &[
                ("shortconv.in_proj.weight", Matrix(W, 3 * W)),
                ("shortconv.conv.weight", Any(&[3, W], 1.0)),
                ("shortconv.out_proj.weight", Matrix(W, W)),
            ]
        } else {
            &[
                ("attn_q.weight", Matrix(W, W)),
                ("attn_k.weight", Matrix(W, HEAD)),
                ("attn_v.weight", Matrix(W, HEAD)),
                ("attn_output.weight", Matrix(W, W)),
                ("attn_q_norm.weight", Norm(HEAD)),
                ("attn_k_norm.weight", Norm(HEAD)),
            ]
        };
        put(&mut sound, &before, mixer);
    }
    for c in 0..codebooks {
        put(&mut talker, &format!("depth_embeddings.{c}."), &[
            ("embedding.weight", Any(&[D, codes], 1.0)),
            ("embedding_norm.weight", Norm(D)),
            ("to_logits.weight", Matrix(D, codes)),
        ]);
    }
    put(&mut talker, "", &[
        ("depth_linear.weight", Matrix(width, codebooks * D)),
        ("depth_linear.bias", Any(&[codebooks * D], 0.4)),
        ("audio_embedding.embedding.weight", Any(&[width, codes * codebooks], 0.5)),
        ("emb.emb.weight", Any(&[W, (codes - 1) * codebooks], 4.0)),
    ]);
    put(&mut sound, "", &[
        ("token_embd_norm.weight", Norm(W)),
        ("dense_2.weight", Matrix(W, WAVES)),
        ("dense_2.bias", Any(&[WAVES], 0.4)),
    ]);
    talker.write(&path.with_file_name("vocoder-small.gguf"))?;
    sound.write(&path.with_file_name("tokenizer-small.gguf"))?;
    file.write(path)
}
