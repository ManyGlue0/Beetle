//! What a model speaks with. For each moment of its voice the model computes a row of values instead of a token. A
//! small transformer makes a frame of codes from that row, one from each of some codebooks. The sum of their
//! embeddings is what the model reads next, and a decoder turns the codes into six windows of sound.
//!
//! LFM3 chooses the codes of a frame in three passes over all codebooks, some more each time, in an order that differs
//! from frame to frame. LFM2.5 chooses one after the other. Its parts are in two files beside the encoder's.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Header, TensorInfo};
use monopoly_cuda::{DevBuf, Gpu, args};
use monopoly_runtime::Tone;

use crate::ops::{Normed, norm};
use crate::weights::{Home, Linear, Norm, Packed, Packer, Part, floats};
use crate::{F16, F32};

/// Values of a window of sound, and how many come after it before the next begins.
const WINDOW: usize = 1280;
const HOP: usize = 320;
/// Windows of a frame.
const STEPS: usize = 6;
/// How far the decoder looks back, with the row itself.
const BACK: usize = 30;
const THETA: f32 = 1e6;
const EPSILON: f32 = 1e-5;
/// Codebooks whose codes are chosen in one pass, where it is more than one.
const AT_ONCE: usize = 4;
/// What the kernels can take: rows, cells of an attention, codes of a codebook.
const MOST: (usize, usize, usize) = (16, 64, 2080);

/// Nothing special.
const PLAIN: Tone = Tone { temperature: 0.0, top_k: 0, penalty: 1.0, window: 0, seed: 0 };

/// What a frame is made with, as `speech.cu` has it.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Ask {
    order: [i32; 16],
    now: i32,
    at: i32,
    temperature: f32,
    penalty: f32,
    top_k: i32,
    window: i32,
    seed: u64,
}

/// The names of the tensors of a layer, after its number.
struct Names {
    before: &'static str,
    norm: &'static str,
    norm_ff: &'static str,
    /// The gate and the other half, and what comes after them.
    feed_forward: [&'static str; 3],
    /// Of what is added, where there are such norms.
    after: [&'static str; 2],
    /// Queries, keys, values and maybe gates, or all in one.
    products: &'static [&'static str],
    out: &'static str,
    norms: [&'static str; 2],
    conv: [&'static str; 3],
}

const LFM3: Names = Names {
    before: "",
    norm: "ln1",
    norm_ff: "ln2",
    feed_forward: ["ffn_gate", "ffn_up", "ffn_down"],
    after: ["attn_post_norm", "ffn_post_norm"],
    products: &["attn_q", "attn_k", "attn_v", "attn_gate"],
    out: "attn_out",
    norms: ["attn_q_norm", "attn_k_norm"],
    conv: ["conv_pw1", "conv_dw", "conv_pw2"],
};
const LFM3_CODES: Names = Names { before: "a.gen.code.blk.", ..LFM3 };
const LFM3_WAVES: Names = Names { before: "a.gen.wav.tfm.blk.", ..LFM3 };
const LFM2_CODES: Names = Names {
    before: "depthformer.layers.",
    norm: "operator_norm",
    norm_ff: "ffn_norm",
    feed_forward: ["feed_forward.w1", "feed_forward.w3", "feed_forward.w2"],
    after: ["", ""],
    products: &["operator.qkv_proj"],
    out: "operator.out_proj",
    norms: ["operator.attention.q_layernorm", "operator.attention.k_layernorm"],
    conv: ["", "", ""],
};
const LFM2_WAVES: Names = Names {
    before: "blk.",
    norm: "attn_norm",
    norm_ff: "ffn_norm",
    feed_forward: ["ffn_gate", "ffn_up", "ffn_down"],
    after: ["", ""],
    products: &["attn_q", "attn_k", "attn_v"],
    out: "attn_output",
    norms: ["attn_q_norm", "attn_k_norm"],
    conv: ["shortconv.in_proj", "shortconv.conv", "shortconv.out_proj"],
};

/// Layers of the LFM type for a few rows at a time.
struct Layers {
    all: Vec<Layer>,
    /// Values of a row, and of one inside a feed-forward block.
    width: usize,
    inner: usize,
    heads: usize,
    kv: usize,
    /// Values of a head.
    size: usize,
    /// The values that turn together are neighbours.
    neighbours: bool,
    /// How many rows before it a row looks at, itself included; 0: all rows there are.
    window: usize,
    /// Rows for which keys and values, or what a convolution needs, are kept.
    cells: usize,
}

struct Layer {
    norm: Norm,
    mixer: Mixer,
    after: Option<Norm>,
    norm_ff: Norm,
    gate_up: Linear,
    down: Linear,
    after_ff: Option<Norm>,
}

enum Mixer {
    /// What goes in, three values for each; the convolution over so many rows; what comes out.
    Conv { products: Linear, w: u64, over: usize, out: Linear },
    /// Queries, keys, values and maybe a gate for each head.
    Attention { products: Linear, q: u64, k: u64, gated: bool, out: Linear },
}

impl Layers {
    fn load(p: &mut Packer, names: &Names, width: usize, rows: usize, window: usize, neighbours: bool) -> Result<Self> {
        let cells = if window > 0 { window - 1 + rows } else { rows };
        let mut layers = Self { all: vec![], width, inner: 0, heads: 0, kv: 0, size: 0, neighbours, window, cells };
        while p.has(&format!("{}{}.{}.weight", names.before, layers.all.len(), names.norm)) {
            layers.add(p, names)?;
        }
        let Self { inner, heads, kv, size, .. } = layers;
        ensure!(!layers.all.is_empty() && heads > 0, "there are no {} layers with attention", names.before);
        let whole = [width, inner].iter().all(|n| n.is_multiple_of(256)) && width <= 2048;
        ensure!(whole && rows <= MOST.0 && cells <= MOST.1, "{rows} rows of {width} and {inner} values, {cells} cells");
        ensure!(size > 0 && size <= 64 && size % 2 == 0 && heads * size == width, "{heads} heads of {size} values");
        ensure!(kv > 0 && heads.is_multiple_of(kv), "{heads} heads with {kv} of keys and values");
        Ok(layers)
    }

    fn add(&mut self, p: &mut Packer, names: &Names) -> Result<()> {
        let (l, d) = (self.all.len(), self.width);
        let name = |s: &str| format!("{}{l}.{s}", names.before);
        let rows = |p: &Packer, s: &str, k: usize| Ok::<_, anyhow::Error>(p.len(&format!("{}.weight", name(s)))? / k);
        let mixer = if !names.conv[0].is_empty() && p.has(&format!("{}.weight", name(names.conv[0]))) {
            let over = rows(p, names.conv[1], d)?;
            ensure!((1..=self.cells).contains(&over), "a convolution over {over} rows");
            Mixer::Conv {
                products: p.linear(&name(names.conv[0]), d, 3 * d)?,
                w: p.vector(&format!("{}.weight", name(names.conv[1])), d * over)?,
                over,
                out: p.linear(&name(names.conv[2]), d, d)?,
            }
        } else {
            let size = p.len(&format!("{}.weight", name(names.norms[0])))?;
            ensure!(size > 0 && d.is_multiple_of(size), "heads of {size} values");
            let n = names.products.iter().map(|s| rows(p, s, d)).collect::<Result<Vec<_>>>()?;
            let kv = if n.len() == 1 { n[0].saturating_sub(d) / 2 } else { n[1] };
            (self.size, self.heads, self.kv) = (size, d / size, kv / size);
            let gated = n.len() == 4;
            let expected = d + 2 * self.kv * size + if gated { self.heads } else { 0 };
            ensure!(n.iter().sum::<usize>() == expected, "layer {l}: {n:?} queries, keys and values");
            Mixer::Attention {
                products: p.joined(&names.products.iter().map(|s| name(s)).zip(n).collect::<Vec<_>>(), d)?,
                q: p.vector(&format!("{}.weight", name(names.norms[0])), size)?,
                k: p.vector(&format!("{}.weight", name(names.norms[1])), size)?,
                gated,
                out: p.linear(&name(names.out), d, d)?,
            }
        };
        let [gate, up, down] = names.feed_forward.map(name);
        self.inner = p.len(&format!("{gate}.weight"))? / d;
        let after = |p: &mut Packer, s: &str| {
            let there = !s.is_empty() && p.has(&format!("{}.weight", name(s)));
            there.then(|| p.norm(&name(s), d)).transpose()
        };
        self.all.push(Layer {
            norm: p.norm(&name(names.norm), d)?,
            mixer,
            after: after(p, names.after[0])?,
            norm_ff: p.norm(&name(names.norm_ff), d)?,
            gate_up: p.joined(&[(gate, self.inner), (up, self.inner)], d)?,
            down: p.linear(&down, self.inner, d)?,
            after_ff: after(p, names.after[1])?,
        });
        Ok(())
    }

    /// Room for what each layer keeps.
    fn room(&self, gpu: &Gpu) -> Result<Vec<DevBuf>> {
        let values = |layer: &Layer| match layer.mixer {
            Mixer::Conv { .. } => self.width,
            Mixer::Attention { .. } => 2 * self.kv * self.size,
        };
        self.all.iter().map(|layer| gpu.alloc(self.cells * values(layer) * F32)).collect()
    }

    fn frequencies(&self, gpu: &Gpu) -> Result<DevBuf> {
        let half = self.size / 2;
        gpu.upload(&(0..half).map(|i| THETA.powf(-(i as f32) / half as f32)).collect::<Vec<_>>())
    }
}

/// From a model's output to codes.
struct Talker {
    layers: Layers,
    /// A row of the model becomes the first input for every codebook.
    enter: Linear,
    /// The embeddings of the codes of each codebook, and how many rows of the table it has.
    table: u64,
    stride: usize,
    /// In place of the embedding of a code that is not known yet, if all codebooks are in the same pass.
    mask: Option<u64>,
    norm: Option<u64>,
    /// A norm for each codebook, and its matrix, which are in the same order as the table.
    norms: u64,
    output: u64,
    /// The embeddings of codes in what the model reads.
    embeddings: u64,
}

/// From codes to sound.
struct Decoder {
    layers: Layers,
    /// What each code adds to the input. All of them are then multiplied by `share`, and `bias` is added.
    table: u64,
    share: f32,
    bias: Option<u64>,
    norm: Norm,
    out: Linear,
}

/// The sizes of a model's voice.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    /// Values of a row of the model.
    model: usize,
    codebooks: usize,
    /// Codes of a codebook. One more than those that stand for sound: the last is the end.
    codes: usize,
}

pub struct Speaking {
    sizes: Sizes,
    talker: Part<Talker>,
    decoder: Part<Decoder>,
    /// How LFM3 is to sound; LFM2.5 does not say it.
    tone: Option<Tone>,
    /// The turns of values in the heads of both.
    frequencies: [DevBuf; 2],
    /// Of the talker; the decoder's belongs to a `Mouth`.
    kept: Vec<DevBuf>,
    work: Work,
}

/// What is needed between the kernels, for `MOST.0` rows.
struct Work {
    sums: DevBuf,
    normed: DevBuf,
    products: DevBuf,
    middle: DevBuf,
    added: DevBuf,
    entered: DevBuf,
    heard: DevBuf,
    logits: DevBuf,
    polar: DevBuf,
    windows: DevBuf,
}

/// What a stream needs to speak.
pub struct Mouth {
    /// The row that the model reads after a frame.
    pub next: DevBuf,
    codes: DevBuf,
    seen: DevBuf,
    ask: DevBuf,
    kept: Vec<DevBuf>,
    /// Frames since the start, and since the decoder's.
    frames: usize,
    decoded: usize,
    wave: Wave,
}

/// A moment of speech.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub codes: Vec<u16>,
    pub samples: Vec<f32>,
    /// It is the one after the last, which has no sound of its own.
    pub end: bool,
}

/// The files with the parts of a voice, if there is one for the encoder at `path`: that file itself, or two beside it.
pub(crate) fn files(path: &Path, model: &Header) -> Option<Vec<PathBuf>> {
    if model.tensor("a.gen.code.embd.weight").is_some() {
        return Some(Vec::new());
    }
    if model.str("clip.projector_type").ok() != Some("lfm2a") {
        return None;
    }
    let find = |start: &str| {
        let files = std::fs::read_dir(path.parent()?).ok()?;
        let mut files: Vec<PathBuf> = files.filter_map(|f| Some(f.ok()?.path())).collect();
        files.retain(|f| {
            let name = f.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            name.starts_with(start) && name.ends_with(".gguf")
        });
        files.sort();
        files.into_iter().next()
    };
    Some(vec![find("vocoder")?, find("tokenizer")?])
}

/// Bytes of VRAM that a voice takes.
pub(crate) fn needs(path: &Path, model: &Header) -> Result<usize> {
    let Some(files) = files(path, model) else { return Ok(0) };
    let bytes = |t: &TensorInfo| t.n_elements() as usize * if t.dims.len() > 1 { F16 } else { F32 };
    let own = |model: &Header, start: &str| -> usize {
        model.tensors.iter().filter(|t| t.name.starts_with(start)).map(bytes).sum()
    };
    let more = files.iter().map(|file| Ok(own(&Header::read(file)?, ""))).sum::<Result<usize>>()?;
    // LFM3's decoder reads a table that is made from two matrices
    let table = if files.is_empty() { 12 * 2016 * 512 * F16 } else { 0 };
    Ok(own(model, "a.gen.") + more + table + (8 << 20))
}

impl Speaking {
    /// The voice in these files, for a text model with embeddings of `width` values.
    pub(crate) fn load(gpu: &Gpu, model: &Gguf, files: &[PathBuf], width: usize) -> Result<Self> {
        match files {
            [] => Self::lfm3(gpu, model, width),
            [codes, sound] => Self::lfm2(gpu, &Gguf::open(codes)?, &Gguf::open(sound)?, width),
            _ => unreachable!("a voice is in one file or in two"),
        }
    }

    fn lfm3(gpu: &Gpu, model: &Gguf, width: usize) -> Result<Self> {
        let embd = model.require("a.gen.code.embd.weight")?;
        ensure!(embd.dims.len() == 3, "{}: {:?}", embd.name, embd.dims);
        let [d, codes, codebooks] = [0, 1, 2].map(|i| embd.dims[i] as usize);
        let sizes = Sizes { model: width, codebooks, codes };
        ensure!(codebooks > 0 && codebooks.is_multiple_of(AT_ONCE) && codebooks <= MOST.0, "{sizes:?}");
        let talker = Packed::new(model, |p| {
            let name = |s: &str| format!("a.gen.code.{s}");
            let table = p.linear(&name("embd"), d, codebooks * codes)?.w;
            Ok(Talker {
                layers: Layers::load(p, &LFM3_CODES, d, codebooks, 0, false)?,
                enter: p.linear(&name("proj_in"), width, codebooks * d)?,
                table,
                stride: codes,
                mask: Some(p.vector(&name("mask_embd"), d)?),
                norm: Some(p.vector(&name("output_norm.weight"), d)?),
                norms: p.vector(&name("head_norm.weight"), codebooks * d)?,
                output: table,
                embeddings: p.linear(&name("out_embd"), width, codebooks * codes)?.w,
            })
        })?;
        let decoder = Packed::new(model, |p| {
            let name = |s: &str| format!("a.gen.wav.{s}");
            let d = p.len(&name("tfm.output_norm.weight"))?;
            let bias = p.len(&name("quant.first.out_proj.bias"))?;
            // the levels of a code go through two matrices, of which each code has its own part
            let levels = p.all(&name("quant.first.codebook.weight"))?;
            let of = |p: &Packer, s: &str| -> Result<[Vec<f32>; 2]> {
                Ok([p.all(&name(&format!("{s}.weight")))?, p.all(&name(&format!("{s}.bias")))?])
            };
            let ([first, first_bias], [second, second_bias]) = (of(p, "quant.first.out_proj")?, of(p, "tfm.in_proj")?);
            let each = levels.len() / (codes - 1);
            let right = each > 0 && levels.len() == each * (codes - 1) && first.len() == each * codebooks * bias;
            ensure!(right && second.len() == bias * d && second_bias.len() == d, "the decoder's first matrices");
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            // [level of a codebook][value]
            let mut both = vec![0f32; each * codebooks * d];
            for (row, second) in second.chunks_exact(bias).enumerate() {
                for (first, s) in first.chunks_exact(each * codebooks).zip(second) {
                    first.iter().enumerate().for_each(|(level, v)| both[level * d + row] += v * s);
                }
            }
            let mut table = Vec::with_capacity(codebooks * codes * d);
            for part in both.chunks_exact(each * d) {
                for levels in levels.chunks_exact(each) {
                    table.extend((0..d).map(|i| (0..each).map(|l| levels[l] * part[l * d + i]).sum::<f32>()));
                }
                // the end has no sound
                table.resize(table.len() + d, 0.0);
            }
            let rows = second.chunks_exact(bias).zip(&second_bias);
            let bias: Vec<f32> = rows.map(|(w, b)| dot(w, &first_bias) + b).collect();
            Ok(Decoder {
                layers: Layers::load(p, &LFM3_WAVES, d, STEPS, BACK, false)?,
                table: p.halves(&table),
                share: 1.0,
                bias: Some(p.values(&bias)),
                norm: p.norm(&name("tfm.output_norm"), d)?,
                out: p.linear(&name("tfm.out_proj"), d, WINDOW + 2)?,
            })
        })?;
        let key = |s: &str| format!("clip.gen.audio.sampling.{s}");
        let float = |s: &str, or: f32| model.f64(&key(s)).map_or(or, |v| v as f32);
        let tone = Tone {
            temperature: float("temp", 0.4),
            top_k: float("top_k", 0.0) as u32,
            penalty: float("penalty_repeat", 1.2),
            window: float("penalty_last_n", 64.0) as u32,
            seed: 0,
        };
        Self::new(gpu, sizes, Some(tone), talker, decoder)
    }

    fn lfm2(gpu: &Gpu, codes: &Gguf, sound: &Gguf, width: usize) -> Result<Self> {
        let there = |c: &usize| codes.tensor(&format!("depth_embeddings.{c}.embedding.weight")).is_some();
        let codebooks = (0..).take_while(there).count();
        let table = codes.require("depth_embeddings.0.embedding.weight")?;
        let (d, n) = (table.row_len(), table.n_rows());
        let sizes = Sizes { model: width, codebooks, codes: n };
        ensure!((1..=MOST.0).contains(&codebooks), "{sizes:?}");
        let talker = Packed::new(codes, |p| {
            let each = |s: &str| (0..codebooks).map(|c| format!("depth_embeddings.{c}.{s}")).collect::<Vec<_>>();
            let norms = each("embedding_norm.weight");
            let norms = norms.iter().map(|name| p.all(name)).collect::<Result<Vec<_>>>()?.concat();
            ensure!(norms.len() == codebooks * d, "norms of {} values", norms.len());
            Ok(Talker {
                layers: Layers::load(p, &LFM2_CODES, d, codebooks, 0, true)?,
                enter: p.linear("depth_linear", width, codebooks * d)?,
                table: p.stack(&each("embedding"), d, n)?.w,
                stride: n.next_multiple_of(32),
                mask: None,
                norm: None,
                norms: p.values(&norms),
                output: p.stack(&each("to_logits"), d, n)?.w,
                embeddings: p.linear("audio_embedding.embedding", width, codebooks * n)?.w,
            })
        })?;
        // the embeddings of codes are in the other file
        let d = codes.require("emb.emb.weight")?.row_len();
        let mut table = floats(codes, "emb.emb.weight")?;
        ensure!(table.len() == codebooks * (n - 1) * d, "embeddings of {} values", table.len());
        let with_end = |of: &[f32]| [of, &vec![0.0; d][..]].concat();
        table = table.chunks_exact((n - 1) * d).flat_map(with_end).collect();
        let decoder = Packed::new(sound, |p| {
            Ok(Decoder {
                layers: Layers::load(p, &LFM2_WAVES, d, STEPS, BACK, false)?,
                table: p.halves(&table),
                share: 1.0 / codebooks as f32,
                bias: None,
                norm: p.norm("token_embd_norm", d)?,
                out: p.linear("dense_2", d, WINDOW + 2)?,
            })
        })?;
        Self::new(gpu, sizes, None, talker, decoder)
    }

    fn new(
        gpu: &Gpu,
        sizes: Sizes,
        tone: Option<Tone>,
        talker: Packed<Talker>,
        decoder: Packed<Decoder>,
    ) -> Result<Self> {
        ensure!((2..=MOST.2).contains(&sizes.codes) && sizes.model.is_multiple_of(256), "{sizes:?}");
        let (talker, decoder) = (Part::new(gpu, Home::Vram, talker)?, Part::new(gpu, Home::Vram, decoder)?);
        let (a, b) = (&talker.tensors.layers, &decoder.tensors.layers);
        let (width, inner) = (a.width.max(b.width), a.inner.max(b.inner));
        let (halves, floats) = (|n: usize| gpu.alloc(MOST.0 * n * F16), |n: usize| gpu.alloc(MOST.0 * n * F32));
        let work = Work {
            sums: floats(width)?,
            normed: halves(width)?,
            products: halves((3 * width + 64).max(2 * inner))?,
            middle: halves(width.max(inner))?,
            added: floats(width)?,
            entered: floats(a.width)?,
            heard: gpu.alloc(sizes.model * F16)?,
            logits: gpu.alloc(AT_ONCE * sizes.codes * F32)?,
            polar: floats(WINDOW + 2)?,
            windows: floats(WINDOW)?,
        };
        let frequencies = [a.frequencies(gpu)?, b.frequencies(gpu)?];
        Ok(Self { sizes, tone, frequencies, kept: a.room(gpu)?, work, talker, decoder })
    }

    /// How the model is to sound, if its files tell.
    pub fn tone(&self) -> Option<Tone> {
        self.tone
    }

    /// Codes of a frame.
    pub fn codebooks(&self) -> usize {
        self.sizes.codebooks
    }

    pub fn mouth(&self, gpu: &Gpu) -> Result<Mouth> {
        let Sizes { model, codebooks, codes } = self.sizes;
        Ok(Mouth {
            next: gpu.alloc(model * F32)?,
            codes: gpu.alloc(codebooks * size_of::<i32>())?,
            seen: gpu.alloc(codebooks * codes * size_of::<i32>())?,
            ask: gpu.alloc(size_of::<Ask>())?,
            kept: self.decoder.tensors.layers.room(gpu)?,
            frames: 0,
            decoded: 0,
            wave: Wave::default(),
        })
    }

    /// Start to speak.
    pub fn begin(&self, gpu: &Gpu, mouth: &mut Mouth) -> Result<()> {
        (mouth.frames, mouth.decoded, mouth.wave) = (0, 0, Wave::default());
        gpu.clear(&mouth.seen)
    }

    /// Say how the next frame is to be chosen. This comes before `frame`.
    pub fn ask(&self, gpu: &Gpu, mouth: &Mouth, tone: &Tone) -> Result<()> {
        let mut order: Vec<i32> = (0..self.sizes.codebooks as i32).collect();
        if self.talker.tensors.mask.is_some() {
            let mut rng = Rng::new(tone.seed ^ (mouth.frames as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for i in (1..order.len()).rev() {
                order.swap(i, (rng.uniform() * (i + 1) as f64) as usize);
            }
        }
        self.ask_in(gpu, mouth, tone, &order)
    }

    /// The same with an order of the codebooks.
    fn ask_in(&self, gpu: &Gpu, mouth: &Mouth, tone: &Tone, order: &[i32]) -> Result<()> {
        let mut ask = Ask {
            order: [0; 16],
            now: mouth.frames as i32,
            at: (mouth.decoded * STEPS) as i32,
            temperature: tone.temperature,
            penalty: tone.penalty,
            top_k: tone.top_k.min(1 << 30) as i32,
            window: tone.window.min(1 << 30) as i32,
            seed: tone.seed,
        };
        ask.order[..order.len()].copy_from_slice(order);
        // SAFETY: a struct of plain numbers without gaps
        gpu.write(mouth.ask.ptr, unsafe { std::slice::from_raw_parts((&raw const ask).cast::<u8>(), size_of::<Ask>()) })
    }

    /// Make a frame from the model's output at `hidden`, floats after its last norm: the codes, `mouth.next` and the
    /// sound. These are only launches, so they can be recorded.
    pub fn frame(&self, gpu: &Gpu, hidden: u64, mouth: &Mouth) -> Result<()> {
        self.choose(gpu, hidden, mouth)?;
        let (w, Sizes { model, codebooks, codes }) = (&self.work, self.sizes);
        let (base, t) = (self.talker.at(), &self.talker.tensors);
        let sum = |table: u64, d: usize, share: f32, bias: u64, times: usize, to: u64| {
            gpu.launch("say_sum", (d.div_ceil(256), times), 256, args![
                mouth.codes.ptr, codebooks as i32, table, codes as i32, codes as i32, d as i32, share, bias,
                times as i32, to,
            ])
        };
        sum(base + t.embeddings, model, 1.0, 0, 1, mouth.next.ptr)?;

        let (base, t) = (self.decoder.at(), &self.decoder.tensors);
        let d = t.layers.width;
        sum(base + t.table, d, t.share, t.bias.map_or(0, |b| base + b), STEPS, w.sums.ptr)?;
        let at = mouth.ask.ptr + std::mem::offset_of!(Ask, at) as u64;
        let (layers, turns, kept) = (&t.layers, &self.frequencies[1], &mouth.kept);
        let rows = Rows { gpu, base, layers, turns, kept, work: w, at, step: 0, n: STEPS };
        rows.run()?;
        norm(gpu, base, &t.norm, w.sums.ptr, Normed::halves(w.normed.ptr), (STEPS, d), EPSILON, true)?;
        rows.product(&t.out, w.normed.ptr, To::Floats(w.polar.ptr))?;
        gpu.launch("say_wave", (WINDOW / 256, STEPS), 256, args![w.polar.ptr, WINDOW as i32, w.windows.ptr])
    }

    fn choose(&self, gpu: &Gpu, hidden: u64, mouth: &Mouth) -> Result<()> {
        let (w, Sizes { model, codebooks, codes }) = (&self.work, self.sizes);
        let (base, t) = (self.talker.at(), &self.talker.tensors);
        let d = t.layers.width;
        let (ask, tables) = (mouth.ask.ptr, |c: usize| (c * t.stride * d * F16) as u64);
        let passes = if t.mask.is_some() { codebooks / AT_ONCE } else { codebooks };
        let choices = codebooks / passes;
        let rows = |step: usize| {
            let (layers, turns, kept) = (&t.layers, &self.frequencies[0], &self.kept);
            let n = if t.mask.is_some() { codebooks } else { 1 };
            Rows { gpu, base, layers, turns, kept, work: w, at: 0, step, n }
        };
        gpu.launch("vit_halves", model.div_ceil(256), 256, args![hidden, w.heard.ptr, model as i64])?;
        Rows { n: 1, ..rows(0) }.product(&t.enter, w.heard.ptr, To::Floats(w.entered.ptr))?;
        for pass in 0..passes {
            let first = pass * choices;
            let grid = |n: usize| (d.div_ceil(256), n);
            // where all codebooks are in a pass there is a row for each, and else only the one of the next
            let single = t.mask.is_none();
            if single {
                let (own, before) = (w.entered.at(pass * d * F32), pass.checked_sub(1));
                let code = before.map_or(0, |c| mouth.codes.at(c * 4));
                let table = base + t.table + tables(before.unwrap_or(0));
                gpu.launch("say_enter", grid(1), 256, args![
                    own, ask, 0i32, code, table, codes as i32, 0u64, w.sums.ptr, d as i32,
                ])?;
            } else {
                let mask = t.mask.map_or(0, |m| base + m);
                gpu.launch("say_enter", grid(codebooks), 256, args![
                    w.entered.ptr, ask, first as i32, mouth.codes.ptr, base + t.table, t.stride as i32, mask,
                    w.sums.ptr, d as i32,
                ])?;
            }
            rows(if single { pass } else { 0 }).run()?;
            let (norms, output) = if single {
                (base + t.norms + (pass * d * F32) as u64, base + t.output + tables(pass))
            } else {
                (base + t.norms, base + t.output)
            };
            gpu.launch("say_logits", (codes.div_ceil(8), choices), 256, args![
                w.sums.ptr, d as i32, t.norm.map_or(0, |n| base + n), norms, EPSILON, output, codes as i32,
                t.stride as i32, ask, first as i32, i32::from(single), w.logits.ptr,
            ])?;
            gpu.launch("say_choose", choices, 256, args![
                w.logits.ptr, codes as i32, ask, first as i32, mouth.seen.ptr, mouth.codes.ptr,
            ])?;
        }
        gpu.launch("say_end", 1, 32, args![
            mouth.codes.ptr, codebooks as i32, codes as i32, i32::from(t.mask.is_some()), ask, mouth.seen.ptr,
        ])
    }

    /// Frames from the outputs of a model one after the other, for comparisons (`ImageEncoder::speak`).
    pub fn speak(&self, gpu: &Gpu, outputs: &[f32]) -> Result<(Vec<u16>, Vec<f32>)> {
        let mut mouth = self.mouth(gpu)?;
        let (mut codes, mut samples) = (Vec::new(), Vec::new());
        let most_likely = Tone { temperature: 0.0, top_k: 0, seed: 0, ..self.tone.unwrap_or(PLAIN) };
        let hidden = gpu.alloc(self.sizes.model * F32)?;
        for (t, row) in outputs.chunks_exact(self.sizes.model).enumerate() {
            let mut order: Vec<i32> = (0..self.sizes.codebooks as i32).collect();
            if self.talker.tensors.mask.is_some() {
                order.rotate_left(t % self.sizes.codebooks);
            }
            gpu.write(hidden.ptr, row)?;
            self.ask_in(gpu, &mouth, &most_likely, &order)?;
            self.frame(gpu, hidden.ptr, &mouth)?;
            let frame = self.take(gpu, &mut mouth)?;
            codes.extend(frame.codes);
            samples.extend(frame.samples);
        }
        samples.extend(mouth.wave.finish());
        Ok((codes, samples))
    }

    /// The frame that was made last.
    pub fn take(&self, gpu: &Gpu, mouth: &mut Mouth) -> Result<Frame> {
        let codes: Vec<i32> = gpu.read(mouth.codes.ptr, self.sizes.codebooks)?;
        let codes: Vec<u16> = codes.into_iter().map(|c| c as u16).collect();
        if usize::from(codes[0]) + 1 == self.sizes.codes {
            // what is said after this starts anew
            mouth.decoded = 0;
            return Ok(Frame { codes, samples: std::mem::take(&mut mouth.wave).finish(), end: true });
        }
        let windows: Vec<f32> = gpu.read(self.work.windows.ptr, STEPS * WINDOW)?;
        let samples = windows.chunks_exact(WINDOW).flat_map(|window| mouth.wave.add(window)).collect();
        mouth.frames += 1;
        mouth.decoded += 1;
        Ok(Frame { codes, samples, end: false })
    }

    /// What the model reads for frames it has said before.
    pub(crate) fn embed(&self, gpu: &Gpu, codes: &[u16]) -> Result<Vec<f32>> {
        let Sizes { model, codebooks, codes: most } = self.sizes;
        let frames = codes.len() / codebooks;
        let known = codes.iter().all(|&c| usize::from(c) < most);
        ensure!(frames * codebooks == codes.len() && frames > 0 && known, "speech with unknown codes");
        let own = gpu.upload(&codes.iter().map(|&c| i32::from(c)).collect::<Vec<_>>())?;
        let rows = gpu.alloc(frames * model * F32)?;
        let table = self.talker.at() + self.talker.tensors.embeddings;
        gpu.launch("say_sum", (model.div_ceil(256), frames), 256, args![
            own.ptr, codebooks as i32, table, most as i32, most as i32, model as i32, 1f32, 0u64, 1i32, rows.ptr,
        ])?;
        gpu.read(rows.ptr, frames * model)
    }
}

/// Where the products of a matrix go.
#[derive(Clone, Copy)]
enum To {
    Halves(u64),
    Floats(u64),
    /// Added to floats.
    Added(u64),
}

/// Some rows that go through layers.
#[derive(Clone, Copy)]
struct Rows<'a> {
    gpu: &'a Gpu,
    base: u64,
    layers: &'a Layers,
    turns: &'a DevBuf,
    kept: &'a [DevBuf],
    work: &'a Work,
    /// The position of the first is what is at this address, or 0, and `step` more.
    at: u64,
    step: usize,
    n: usize,
}

impl Rows<'_> {
    fn product(&self, m: &Linear, x: u64, to: To) -> Result<()> {
        ensure!(m.k.is_multiple_of(256), "rows of {} values", m.k);
        let (halves, floats, add) = match to {
            To::Halves(y) => (y, 0, 0),
            To::Floats(y) => (0, y, 0),
            To::Added(y) => (0, y, 1),
        };
        self.gpu.launch("say_mm", m.n.div_ceil(8), 256, args![
            x, m.k as i32, self.base + m.w, m.bias.map_or(0, |b| self.base + b), m.n as i32, self.n as i32, m.n as i32,
            halves, floats, add,
        ])
    }

    /// The end of a block: its last matrix, a norm where there is one, and the sums.
    fn add(&self, m: &Linear, x: u64, after: &Option<Norm>) -> Result<()> {
        let w = self.work;
        let Some(after) = after else { return self.product(m, x, To::Added(w.sums.ptr)) };
        self.product(m, x, To::Floats(w.added.ptr))?;
        self.normed(after, w.added.ptr, Normed::added(w.sums.ptr))
    }

    fn normed(&self, w: &Norm, x: u64, to: Normed) -> Result<()> {
        norm(self.gpu, self.base, w, x, to, (self.n, self.layers.width), EPSILON, true)
    }

    /// Take the rows in `sums` through all layers.
    fn run(&self) -> Result<()> {
        let (gpu, base, w, l) = (self.gpu, self.base, self.work, self.layers);
        let (d, n, cells) = (l.width, self.n, l.cells as i32);
        for (layer, kept) in l.all.iter().zip(self.kept) {
            self.normed(&layer.norm, w.sums.ptr, Normed::halves(w.normed.ptr))?;
            let out = match &layer.mixer {
                Mixer::Conv { products, w: conv, over, out } => {
                    self.product(products, w.normed.ptr, To::Halves(w.products.ptr))?;
                    gpu.launch("say_conv", d.div_ceil(256), 256, args![
                        w.products.ptr, n as i32, d as i32, base + conv, *over as i32, self.at, cells, kept.ptr,
                        w.middle.ptr,
                    ])?;
                    out
                }
                Mixer::Attention { products, q, k, gated, out } => {
                    self.product(products, w.normed.ptr, To::Halves(w.products.ptr))?;
                    let (own, size) = (l.kv * l.size, l.size as i32);
                    let (row, near) = (products.n as i32, i32::from(l.neighbours));
                    let values = kept.at(l.cells * own * F32);
                    let keys = w.products.at(d * F16);
                    gpu.launch("say_keep", (l.kv, n), 64, args![
                        keys, row, own as i32, size, base + k, self.turns.ptr, near, EPSILON, self.at, self.step as i32,
                        cells, kept.ptr, values,
                    ])?;
                    let gate = if *gated { (d + 2 * own) as i32 } else { 0 };
                    gpu.launch("say_attend", (l.heads, n), 64, args![
                        w.products.ptr, row, gate, l.kv as i32, size, base + q, self.turns.ptr, near, EPSILON, self.at,
                        self.step as i32, l.window as i32, cells, kept.ptr, values, w.middle.ptr,
                    ])?;
                    out
                }
            };
            self.add(out, w.middle.ptr, &layer.after)?;
            self.normed(&layer.norm_ff, w.sums.ptr, Normed::halves(w.normed.ptr))?;
            self.product(&layer.gate_up, w.normed.ptr, To::Halves(w.products.ptr))?;
            gpu.launch("vit_gated", (l.inner.div_ceil(256), n), 256, args![
                w.products.ptr, w.middle.ptr, l.inner as i32, 0i32,
            ])?;
            self.add(&layer.down, w.middle.ptr, &layer.after_ff)?;
        }
        Ok(())
    }
}

/// Puts windows of sound together, which overlap.
#[derive(Clone, Default)]
struct Wave {
    /// The samples that later windows add to, and the squares of the window there.
    open: Vec<f32>,
    weights: Vec<f32>,
    /// Samples that came out, with those before the start.
    given: usize,
}

impl Wave {
    /// What is left out at the start and at the end.
    const TRIM: usize = (WINDOW - HOP) / 2;

    fn add(&mut self, window: &[f32]) -> Vec<f32> {
        self.open.resize(WINDOW, 0.0);
        self.weights.resize(WINDOW, 0.0);
        for (i, (open, weight)) in self.open.iter_mut().zip(&mut self.weights).enumerate() {
            let hann = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / WINDOW as f32).cos();
            *open += window[i];
            *weight += hann * hann;
        }
        self.give(HOP)
    }

    fn give(&mut self, n: usize) -> Vec<f32> {
        let weights: Vec<f32> = self.weights.drain(..n).collect();
        let samples = self.open.drain(..n).zip(weights).map(|(v, w)| if w > 1e-8 { v / w } else { v });
        let early = Self::TRIM.saturating_sub(self.given).min(n);
        self.given += n;
        samples.skip(early).collect()
    }

    /// The rest.
    fn finish(mut self) -> Vec<f32> {
        if self.open.is_empty() { Vec::new() } else { self.give(WINDOW - HOP - Self::TRIM) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_become_the_sound_they_were_cut_from() {
        let sound = |t: usize| (t as f32 * 0.02).sin();
        let mut wave = Wave::default();
        let mut heard = Vec::new();
        for k in 0..12 {
            // cut out with a window, and once more on the way back; the first starts so far before the sound
            let window: Vec<f32> = (0..WINDOW)
                .map(|i| {
                    let hann = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / WINDOW as f32).cos();
                    (k * HOP + i).checked_sub(Wave::TRIM).map_or(0.0, sound) * hann * hann
                })
                .collect();
            heard.extend(wave.add(&window));
        }
        heard.extend(wave.finish());
        assert_eq!(heard.len(), 12 * HOP);
        // but where a window has nothing to divide by
        assert!(heard.iter().enumerate().skip(8).all(|(t, v)| (v - sound(t)).abs() < 1e-3));
        assert!(Wave::default().finish().is_empty());
    }
}
