//! Image encoders: vision transformers in a GGUF file of their own, the "mmproj". `hearing` has those of sound.
//!
//! An image is cut into square patches. Each becomes a row of values, which gets a learned embedding of its place and
//! goes through blocks of attention over the patches, or of a convolution, and an MLP. In the end the patches of a
//! small square are joined into the embedding of one token. `kinds` has what differs between the families, and the
//! kernels are in `kernels/vision.cu`.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::{Gguf, Header, TensorInfo, Value, codecs};
use monopoly_cuda::{DevBuf, Gpu, args};
use monopoly_runtime::{Cut, ImageEncoder, ImageRows, Placed, Prepared, Readers};

mod film;
mod hearing;
mod kinds;
mod mel;
mod ops;
mod reader;
mod rope;
mod scorer;
mod speaking;
mod tiles;
#[doc(hidden)]
pub mod tiny;
mod weights;

pub use film::{Viewer, Words};
pub use hearing::{Hearing, Listener};
use kinds::{Grid, Kind};
use ops::{Normed, Then};
pub use reader::Reader;
use reader::Size;
pub use rope::place_images;
pub use scorer::{Scorer, ScorerShape};
pub use speaking::{Frame, Mouth, Speaking};
pub use tiles::Tiles;
use tiles::Tiling;
pub use weights::Home;
use weights::{Linear, Norm, Packed, Packer, Part};

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// The kernels a family that uses the encoder opens its `Gpu` with, besides its own.
pub fn kernels() -> &'static [&'static [&'static [u8]]] {
    KERNELS
}

const BREAK: &str = "v.token_embd.img_break";
/// Patches that go through an MLP at once.
const ROWS: usize = 4096;
const F32: usize = size_of::<f32>();
const F16: usize = size_of::<half::f16>();

/// What an encoder takes, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Needs {
    pub weights: usize,
    /// VRAM while it encodes, for the largest image.
    pub scratch: usize,
    /// VRAM for the weights in use, if they stay in RAM.
    pub visiting: usize,
    /// VRAM for the voice.
    pub voice: usize,
}

impl Needs {
    /// What the image encoder in a file takes.
    pub fn read(path: &Path) -> Result<Self> {
        Self::of_images(&Header::read(path)?).with_context(|| path.display().to_string())
    }

    /// What all encoders in a file take for a model that sees or hears, and its voice if it speaks.
    pub fn of_senses(path: &Path, sight: bool, sound: bool, speech: bool) -> Result<Self> {
        let read = || -> Result<Self> {
            let model = Header::read(path)?;
            let mut needs = Self { weights: 0, scratch: 0, visiting: 0, voice: 0 };
            if sight && sees(&model) {
                needs = Self::of_images(&model)?;
            }
            if sound && hearing::is_in(&model) {
                let [weights, visiting, scratch] = hearing::needs(&model)?;
                needs.weights += weights;
                needs.visiting = needs.visiting.max(visiting);
                needs.scratch = needs.scratch.max(scratch);
            }
            if speech {
                needs.voice = speaking::needs(path, &model)?;
            }
            Ok(needs)
        };
        read().with_context(|| path.display().to_string())
    }

    fn of_images(model: &Header) -> Result<Self> {
        let sizes = Sizes::read(model)?;
        // matrices become f16 and the rest f32
        let matrix = |t: &TensorInfo| t.dims.len() > 1 && !t.name.starts_with("v.position_embd");
        let bytes = |t: &TensorInfo| if matrix(t) { F16 } else { F32 } * t.n_elements() as usize;
        // and not what is for sound
        let part = |start: &str| -> usize {
            let its = |t: &&TensorInfo| t.name.starts_with(start) && !t.name.starts_with("mm.a.");
            model.tensors.iter().filter(its).map(bytes).sum()
        };
        let Sizes { d, hidden, gated, .. } = sizes;
        let patches = sizes.merge * sizes.merge * sizes.most() + 1;
        let apart = if model.tensor("v.blk.0.attn_post_norm.weight").is_some() { F32 } else { 0 };
        let blocks = patches * d * (F32 + 4 * F16 + apart);
        let pixels = patches * 3 * sizes.patch_side.pow(2) * (F32 + F16);
        Ok(Self {
            weights: part("v.") + part("mm."),
            scratch: blocks.max(pixels) + ROWS.min(patches) * hidden * if gated { 3 } else { 1 } * F16,
            visiting: part("v.blk.0.").max(part("mm.")),
            voice: 0,
        })
    }
}

/// The dimensions of an encoder.
#[derive(Clone)]
struct Sizes {
    kind: &'static Kind,
    layers: usize,
    d: usize,
    heads: usize,
    /// Values between the two matrices of an MLP, in steps of 32.
    hidden: usize,
    /// The MLPs have a matrix for a gate.
    gated: bool,
    /// Pixels along a side of a patch.
    patch_side: usize,
    /// Patches along each side of a token.
    merge: usize,
    tokens: (usize, usize),
    /// Pixels along the longest side of an image, for `Size::Edge`.
    edge: usize,
    tiling: Option<Tiling>,
    epsilon: f32,
}

impl Sizes {
    fn read(model: &Header) -> Result<Self> {
        ensure!(model.arch()? == "clip", "not an image encoder");
        // a file with encoders for images and for sound names both
        let kind = model.str("clip.vision.projector_type").or_else(|_| model.str("clip.projector_type"))?;
        let kind = kinds::named(kind)?;
        let u = |key: &str| model.u64(&format!("clip.vision.{key}")).map(|v| v as usize);
        let inner = model.get("clip.vision.is_deepstack_layers").and_then(Value::as_arr).unwrap_or(&[]);
        ensure!(inner.iter().all(|v| v.as_u64() == Some(0)), "an encoder with outputs from inner layers");
        let merge = u("spatial_merge_size").or_else(|_| u("projector.scale_factor")).unwrap_or(kind.side);
        ensure!(merge == kind.side, "tokens of {merge} x {merge} patches");
        let (d, heads, patch_side) = (u("embedding_length")?, u("attention.head_count")?, u("patch_size")?);
        let (patch_side, merge) = if kind.fused { (patch_side * merge, 1) } else { (patch_side, merge) };
        ensure!(heads > 0 && d % heads == 0 && d % 32 == 0 && d <= 8192, "{heads} heads for {d} values");
        let (head, layers) = (d / heads, u("block_count")?);
        let kernel = layers == 0 || [64, 72, 96, 128].contains(&head);
        ensure!(kernel, "heads of {head} values, and there are kernels for 64, 72, 96 and 128");
        let hidden = u("feed_forward_length")?;
        let mut names = ["layer_norm_epsilon", "layer_norm_eps"].iter();
        let epsilon = names.find_map(|name| model.f64(&format!("clip.vision.attention.{name}")).ok());
        let side = patch_side * merge;
        let pixels = |key: &str| u(key).ok().map(|n| n / (side * side));
        let edge = u("preproc_image_size").unwrap_or(kind.tokens.1.isqrt() * side);
        let most = match kind.size {
            Size::Edge => edge.div_ceil(side).pow(2),
            _ => pixels("image_max_pixels").map_or(kind.tokens.1, |n| n.clamp(1, kind.tokens.1)),
        };
        let least = pixels("image_min_pixels").unwrap_or(kind.tokens.0).clamp(1, most);
        Ok(Self {
            kind,
            layers,
            d,
            heads,
            hidden: hidden.next_multiple_of(32),
            gated: model.tensor("v.blk.0.ffn_gate.weight").is_some(),
            patch_side,
            merge,
            tokens: (least, most),
            edge,
            tiling: kind.tiled.then(|| Tiling::read(model, side)).transpose()?,
            epsilon: epsilon.unwrap_or(1e-6) as f32,
        })
    }
}

impl Sizes {
    /// Most tokens of anything that is read at once.
    fn most(&self) -> usize {
        self.tiling.map_or(0, |t| t.tokens(self.patch_side * self.merge)).max(self.tokens.1)
    }
}

/// What makes the first rows from the pixels.
struct Entry {
    /// Of a patch's pixels, and of what the matrix makes from them.
    norms: Option<[Norm; 2]>,
    patch: Linear,
    /// What is added for the difference between the second frame and the first.
    second: Option<Linear>,
    /// An embedding for each place of a square grid.
    places: Option<u64>,
    norm: Option<Norm>,
    /// A row before those of the patches, for the image as a whole.
    whole: Option<u64>,
}

struct Block {
    norm_mixer: Norm,
    mixer: Mixer,
    out: Linear,
    /// How much of the mixer's output is added, if not all of it.
    scale_mixer: Option<u64>,
    /// The norm of the mixer's output, and below of the MLP's.
    after_mixer: Option<Norm>,
    norm_mlp: Norm,
    /// With the rows of the gate first, if there is one.
    up: Linear,
    down: Linear,
    scale_mlp: Option<u64>,
    after_mlp: Option<Norm>,
}

/// What takes information from patch to patch, before its last matrix.
enum Mixer {
    Attention {
        qkv: Linear,
        /// Norms of the queries and the keys.
        norms: Option<[u64; 2]>,
    },
    /// `b * conv(a * c)` for a, b and c from one matrix, over 3 x 3 patches.
    Conv { abc: Linear, conv: u64 },
}

/// What makes the embeddings from the last rows.
struct Exit {
    norm: Option<Norm>,
    /// Of the joined patches of a token.
    joined: Option<Norm>,
    /// What is taken from the mean of a token's patches, and what the rest is multiplied by.
    shift: Option<[u64; 2]>,
    merge: Vec<Linear>,
}

pub struct Vision {
    entry: Part<Entry>,
    blocks: Vec<Part<Block>>,
    exit: Part<Exit>,
    /// Of the rotary embedding.
    frequencies: DevBuf,
    /// Places along a side of the grid of learned embeddings, or in each of two rows of them.
    grid: usize,
    sizes: Sizes,
    /// The embedding after each row of tokens but the last, if there is one.
    row_end: Option<Vec<f32>>,
    pub reader: Reader,
}

impl Vision {
    /// Load the encoder for a text model with embeddings of `width` values, where the token `placeholder` stands for a
    /// part of an image.
    pub fn load(gpu: &Gpu, path: &Path, placeholder: u32, width: usize, home: Home) -> Result<Self> {
        Self::from_file(gpu, &Gguf::open(path)?, placeholder, width, home)
            .with_context(|| format!("loading the image encoder {}", path.display()))
    }

    fn from_file(gpu: &Gpu, model: &Gguf, placeholder: u32, width: usize, home: Home) -> Result<Self> {
        let sizes = Sizes::read(model)?;
        let Sizes { kind, d, heads, patch_side, merge: side, tokens, edge, tiling, .. } = sizes;
        let three = |key: &str| -> Result<[f32; 3]> {
            let values = model.arr(&format!("clip.vision.{key}"))?.iter();
            let values: Vec<f32> = values.filter_map(Value::as_f64).map(|v| v as f32).collect();
            values.try_into().ok().with_context(|| format!("{key}: not 3 numbers"))
        };
        let (mut mean, mut std) = (three("image_mean")?, three("image_std")?);
        if kind.signed {
            // 2 v - 1 for what they make
            std = std.map(|s| s / 2.0);
            mean = [0, 1, 2].map(|c| mean[c] + std[c]);
        }
        let reader = Reader {
            placeholder,
            side: patch_side * side,
            size: kind.size,
            tokens,
            resize: kind.resize,
            mean,
            std,
            tiling,
            marked: kind.marked,
            first: model.u64("clip.vision.image_input_max_pixels").map_or(usize::MAX, |n| n.max(1) as usize),
            edge,
            breaks: model.tensor(BREAK).is_some(),
            filming: kind.filming,
            stored: false,
        };
        let values = |t: &TensorInfo| codecs::dequant_row(t.ty.id(), model.data(t), t.n_elements() as usize);
        let row_end = model.tensor(BREAK).map(values);
        ensure!(row_end.as_ref().is_none_or(|v| v.len() == width), "{BREAK} is not for a model of {width}");

        let tables = matches!(kind.grid, Grid::Tables);
        let places = model.tensor("v.position_embd.weight").map_or(1, |t| t.n_rows());
        let (grid, places) = if tables { (places / 2, places) } else { (places.isqrt(), places.isqrt().pow(2)) };
        let entry = Packed::new(model, |p| {
            let whole = ["v.class_embd", "v.class_position_embd.weight"];
            let pixels = 3 * patch_side * patch_side;
            Ok(Entry {
                norms: match kind.fused {
                    true => Some([p.norm("v.patch_norm.1", pixels)?, p.norm("v.patch_norm.2", d)?]),
                    false => None,
                },
                patch: p.patch("v.patch_embd", pixels, d, false)?,
                second: match kind.filming.is_some_and(|how| how.pairs) {
                    true => Some(p.patch("v.patch_embd", pixels, d, true)?),
                    false => None,
                },
                places: p.optional("v.position_embd.weight", places * d)?,
                norm: first_norm(p, &["v.pre_ln", "v.embedding_norm", "v.patch_norm.3"], d)?,
                whole: p.has(whole[0]).then(|| p.sum(&whole, d)).transpose()?,
            })
        })?;
        let hidden = model.tensor("v.blk.0.ffn_up.weight").map_or(0, |t| t.n_rows());
        let kv = model.u64("clip.vision.attention.head_count_kv").map_or(heads, |n| n as usize);
        let head = d / heads;
        let block = |l: usize| {
            Packed::new(model, |p| {
                let name = |s: &str| format!("v.blk.{l}.{s}");
                let qkv = ["attn_q", "attn_k", "attn_v"].map(name);
                let norms = ["attn_q_norm.weight", "attn_k_norm.weight"].map(name);
                let conv = p.has(&name("conv2d_in_proj.weight"));
                let mixer = if conv {
                    let conv = p.vector(&name("conv2d_spatial.weight"), 9 * d)?;
                    Mixer::Conv { abc: p.linear(&name("conv2d_in_proj"), d, 3 * d)?, conv }
                } else {
                    let qkv = match p.has(&name("attn_qkv.weight")) {
                        true => p.linear(&name("attn_qkv"), d, 3 * d)?,
                        false if kv != heads => p.shared_heads(&qkv, d, heads, kv)?,
                        false => p.stack(&qkv, d, d)?,
                    };
                    let normed = p.has(&norms[0]);
                    let factor = if kind.unit_values { (head as f32).sqrt() } else { 1.0 };
                    let mut norm = |i: usize| p.times(&norms[i], head, if i == 0 { factor } else { 1.0 });
                    Mixer::Attention { qkv, norms: if normed { Some([norm(0)?, norm(1)?]) } else { None } }
                };
                Ok(Block {
                    norm_mixer: p.norm(&name("ln1"), d)?,
                    mixer,
                    out: p.linear(&name(if conv { "conv2d_out_proj" } else { "attn_out" }), d, d)?,
                    scale_mixer: p.optional(&name("ls1.weight"), d)?,
                    after_mixer: first_norm(p, &[&name("attn_post_norm")], d)?,
                    norm_mlp: p.norm(&name("ln2"), d)?,
                    up: match sizes.gated {
                        true => p.stack(&["ffn_gate", "ffn_up"].map(name), d, hidden)?,
                        false => p.linear(&name("ffn_up"), d, hidden)?,
                    },
                    down: p.linear(&name("ffn_down"), hidden, d)?,
                    scale_mlp: p.optional(&name("ls2.weight"), d)?,
                    after_mlp: first_norm(p, &[&name("ffn_post_norm")], d)?,
                })
            })
        };
        // most of the time goes into the matrices' new format
        let mut blocks = Vec::with_capacity(sizes.layers);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        for first in (0..sizes.layers).step_by(threads) {
            let packed: Vec<_> = std::thread::scope(|scope| {
                let workers: Vec<_> =
                    (first..sizes.layers.min(first + threads)).map(|l| scope.spawn(move || block(l))).collect();
                workers.into_iter().map(|w| w.join().expect("reading a block panicked")).collect()
            });
            for block in packed {
                blocks.push(Part::new(gpu, home, block?)?);
            }
        }
        let exit = Packed::new(model, |p| {
            let mut merge = Vec::new();
            let joined = if kind.pooled { d } else { side * side * d };
            let mut k = joined;
            for (i, name) in kind.merge.iter().enumerate() {
                let n = model.require(&format!("{name}.weight"))?.n_rows();
                merge.push(match i == 0 && kind.interleaved {
                    true => p.sorted(name, d, side * side, n)?,
                    false => p.linear(name, k, n)?,
                });
                k = n;
            }
            ensure!(k == width, "embeddings of {k} values for a model of {width}");
            // the same name, for a norm of each patch or of all of a token
            let input = model.tensor("mm.input_norm.weight").map_or(0, |t| t.n_elements() as usize);
            let of_patch = ["v.post_ln", "mm.input_norm"];
            let norm = first_norm(p, if input == d { &of_patch } else { &of_patch[..1] }, d)?;
            let joined = (input == joined && joined != d).then(|| p.norm("mm.input_norm", joined)).transpose()?;
            let shift = match p.has("v.std_bias") && kind.pooled {
                true => Some([p.vector("v.std_bias", d)?, p.vector("v.std_scale", d)?]),
                false => None,
            };
            Ok(Exit { norm, joined, shift, merge })
        })?;
        // of the pairs that turn with the first coordinate, and then of the others
        let (base, between) = kind.turn.as_ref().map_or((1.0, false), |turn| (turn.base, turn.between));
        let of = |half: usize| {
            let start = if half == 1 && between { 0.5 } else { 0.0 };
            (0..head / 4).map(move |i| base.powf(-4.0 * (i as f32 + start) / head as f32))
        };
        let frequencies: Vec<f32> = of(0).chain(of(1)).collect();
        let (entry, exit) = (Part::new(gpu, home, entry)?, Part::new(gpu, home, exit)?);
        Ok(Self { entry, blocks, exit, frequencies: gpu.upload(&frequencies)?, grid, sizes, row_end, reader })
    }

    /// The embeddings of the images of a prompt that are not wholly within its first `known` tokens.
    pub fn encode_new(&self, gpu: &Gpu, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        let new = images.iter().filter(|p| p.first + p.image.tokens() > known);
        new.map(|p| Ok(ImageRows { first: p.first, sound: false, values: self.encode(gpu, &p.image)? })).collect()
    }

    /// The embeddings of an image's tokens, one after the other.
    pub fn encode(&self, gpu: &Gpu, image: &Prepared) -> Result<Vec<f32>> {
        let &Sizes { kind, d, heads, hidden, patch_side: side, merge, epsilon, .. } = &self.sizes;
        let (columns, rows) = (image.width / side, image.height / side);
        // patches along a side of what becomes one before they are joined, which is more in some videos
        let pool = columns / (merge * image.columns).max(1);
        let whole = columns == merge * pool * image.columns && rows == merge * pool * image.rows;
        let pooled = pool == 1 || kind.filming.is_some_and(|how| how.pool == pool);
        let size = 3 * image.width * image.height;
        let right = whole && pooled && image.tokens() > 0 && [size, 2 * size].contains(&image.pixels.len());
        ensure!(right, "not a prepared image");
        let (pixels, second) = image.pixels.split_at(size);
        let most = self.sizes.most();
        ensure!(image.columns * image.rows * pool * pool <= most, "an image of {} tokens", image.tokens());
        if matches!(kind.grid, Grid::Tables) {
            ensure!(columns.max(rows) <= self.grid, "{columns} x {rows} patches for {} places", self.grid);
        }
        let window = kind.whole.map(|_| self.grid / (merge * pool));
        let order = Order::new(image.columns, image.rows, merge, pool, window);
        // a row for the whole image comes first, one place before the patches on each side
        let before = usize::from(self.entry.tensors.whole.is_some());
        let mut places = vec![[-1; 2]; before];
        places.extend(order.places());
        let n = places.len();
        // where each patch takes its place from
        let side_places = kind.lying.then(|| {
            let taken = |&[row, column]: &[i32; 2]| {
                let at = row * columns as i32 + column;
                [at / rows as i32, at % rows as i32]
            };
            gpu.upload(places[before..].iter().map(taken).collect::<Vec<_>>().as_flattened())
        });
        let side_places = side_places.transpose()?;
        let places = gpu.upload(places.as_flattened())?;

        let product = |base: u64, m: &Linear, scale: Option<u64>, x: u64, y: u64, to: usize, t: usize, then: Then| {
            ops::product(gpu, base, m, scale, x, y, to, t, then)
        };
        let norm_of = |base: u64, norm: &Norm, x: u64, to: Normed, size: (usize, usize), epsilon, rms| {
            ops::norm(gpu, base, norm, x, to, size, epsilon, rms)
        };
        let norm = |base: u64, norm: &Norm, x: &DevBuf, to: Normed| {
            norm_of(base, norm, x.ptr, to, (n, d), epsilon, kind.rms)
        };
        let parts = self.blocks.iter().map(Part::visiting);
        let room = parts.chain([self.entry.visiting(), self.exit.visiting()]).max().unwrap_or(0);
        let room = gpu.alloc(room)?;

        let (x, y) = (gpu.alloc(n * d * F32)?, gpu.alloc(n * d * F16)?);
        {
            let (base, entry) = (self.entry.bring(gpu, &room)?, &self.entry.tensors);
            let (n, k) = (n - before, entry.patch.k);
            let (x_patches, places) = (x.at(before * d * F32), places.at(before * 8));
            let patches = gpu.alloc(n * k * F16)?;
            let raw = entry.norms.as_ref().map(|_| gpu.alloc(n * k * F32)).transpose()?;
            let (halves, floats) = raw.as_ref().map_or((patches.ptr, 0), |raw| (0, raw.ptr));
            let cut = |pixels: &[f32]| {
                let pixels = gpu.upload(pixels)?;
                gpu.launch("vit_patch", n, 256, args![
                    pixels.ptr, image.width as i32, image.height as i32, side as i32, places, halves, floats, k as i32,
                ])
            };
            cut(pixels)?;
            let mut bias = entry.patch.bias;
            if let Some([of_pixels, made]) = &entry.norms {
                ensure!(3 * side * side == k, "patches of {side} pixels a side with a norm");
                norm_of(base, of_pixels, floats, Normed::halves(patches.ptr), (n, k), 1e-5, false)?;
                product(base, &entry.patch, None, patches.ptr, x_patches, d, n, Then::Floats)?;
                norm_of(base, made, x_patches, Normed::floats(x_patches), (n, d), 1e-5, false)?;
                bias = None;
            } else {
                product(base, &Linear { bias: None, ..entry.patch }, None, patches.ptr, x_patches, d, n, Then::Floats)?;
            }
            if !second.is_empty() {
                let matrix = entry.second.as_ref().context("an encoder that takes one frame at a time")?;
                cut(&second.iter().zip(pixels).map(|(second, first)| second - first).collect::<Vec<_>>())?;
                product(base, matrix, None, patches.ptr, x_patches, d, n, Then::Add)?;
            }
            ensure!(entry.places.is_some() || bias.is_none(), "a bias of the patches without a grid");
            if let Some(grid) = entry.places {
                let (rows, columns, places) = match &side_places {
                    Some(places) => (columns, rows, places.ptr),
                    None => (rows, columns, places),
                };
                gpu.launch("vit_pos", n, 256, args![
                    x_patches, bias.map_or(0, |b| base + b), base + grid, self.grid as i32, rows as i32,
                    columns as i32, places, kind.grid as i32, d as i32,
                ])?;
            }
            if let Some(whole) = entry.whole {
                gpu.copy(x.ptr, base + whole, d * F32)?;
            }
            if let Some(first) = &entry.norm {
                match kind.fused {
                    true => norm_of(base, first, x.ptr, Normed::floats(x.ptr), (n, d), 1e-5, false)?,
                    false => norm(base, first, &x, Normed::floats(x.ptr))?,
                }
            }
        }
        if let Some(first) = self.blocks.first() {
            let normed = first.tensors.after_mixer.is_some();
            // what is added to `x` only after a norm
            let apart = normed.then(|| gpu.alloc(n * d * F32)).transpose()?;
            let add_normed = |base: u64, norm: &Norm| {
                let from = apart.as_ref().context("a norm after a block")?;
                norm_of(base, norm, from.ptr, Normed::added(x.ptr), (n, d), epsilon, kind.rms)
            };
            let target = |after: &Option<Norm>| match (after, &apart) {
                (Some(_), Some(apart)) => (apart, Then::Floats),
                _ => (&x, Then::Add),
            };
            // or what goes into a convolution
            let qkv = gpu.alloc(n * 3 * d * F16)?;
            // parts of the same size, in whole tiles
            let rows = n.div_ceil(n.div_ceil(ROWS)).next_multiple_of(128);
            let inner = gpu.alloc(rows * hidden * F16)?;
            let gated = self.sizes.gated.then(|| gpu.alloc(rows * 2 * hidden * F16)).transpose()?;
            let head = d / heads;
            let attention = format!("vit_attn_{head}");
            for (l, part) in self.blocks.iter().enumerate() {
                let (base, b) = (part.bring(gpu, &room)?, &part.tensors);
                norm(base, &b.norm_mixer, &x, Normed::halves(y.ptr))?;
                match &b.mixer {
                    Mixer::Conv { abc, conv } => {
                        product(base, abc, None, y.ptr, qkv.ptr, 3 * d, n, Then::Halves)?;
                        gpu.launch("vit_conv", n, 256, args![
                            qkv.ptr, base + conv, places.ptr, columns as i32, image.height as i32 / side as i32, y.ptr,
                            d as i32,
                        ])?;
                    }
                    Mixer::Attention { qkv: matrix, norms } => {
                        product(base, matrix, None, y.ptr, qkv.ptr, 3 * d, n, Then::Halves)?;
                        if let Some([q, k]) = norms {
                            let parts = if kind.unit_values { 3 } else { 2 };
                            gpu.launch("vit_head_norm", (n, heads, parts), 128, args![
                                qkv.ptr, d as i32, head as i32, base + q, base + k, epsilon,
                            ])?;
                        }
                        if let Some(turn) = &kind.turn {
                            gpu.launch("vit_rope", n, 256, args![
                                qkv.ptr, d as i32, head as i32, places.ptr, self.frequencies.ptr,
                                i32::from(turn.column_first), turn.from as i32, turn.pairs as i32,
                            ])?;
                        }
                        let last = l + 1 == self.blocks.len();
                        let everywhere = kind.whole.is_none_or(|every| (l + 1) % every == 0 || last);
                        let (all, mut first) = ([n], 0);
                        for &size in if everywhere { &all[..] } else { &order.windows } {
                            gpu.launch(&attention, (size.div_ceil(64), heads), 128, args![
                                qkv.at(first * 3 * d * F16), y.at(first * d * F16), size as i32, d as i32,
                            ])?;
                            first += size;
                        }
                    }
                }
                let (to, then) = target(&b.after_mixer);
                product(base, &b.out, b.scale_mixer, y.ptr, to.ptr, d, n, then)?;
                if let Some(after) = &b.after_mixer {
                    add_normed(base, after)?;
                }

                norm(base, &b.norm_mlp, &x, Normed::halves(y.ptr))?;
                let (to, then) = target(&b.after_mlp);
                for first in (0..n).step_by(rows) {
                    let t = rows.min(n - first);
                    let from = y.at(first * d * F16);
                    match &gated {
                        None => product(base, &b.up, None, from, inner.ptr, hidden, t, kind.activation)?,
                        Some(gated) => {
                            product(base, &b.up, None, from, gated.ptr, 2 * hidden, t, Then::Halves)?;
                            gpu.launch("vit_gated", (hidden.div_ceil(256), t), 256, args![
                                gated.ptr, inner.ptr, hidden as i32, i32::from(!matches!(kind.activation, Then::Silu)),
                            ])?;
                        }
                    }
                    product(base, &b.down, b.scale_mlp, inner.ptr, to.at(first * d * F32), d, t, then)?;
                }
                if let Some(after) = &b.after_mlp {
                    add_normed(base, after)?;
                }
            }
        }
        let (base, exit) = (self.exit.bring(gpu, &room)?, &self.exit.tensors);
        let tokens = image.columns * image.rows;
        match &exit.norm {
            _ if kind.pooled => {
                ensure!(before == 0 && exit.norm.is_none(), "a last norm or row where none is expected");
                // the root only matters for what is taken away
                let factor = if merge > 1 { (d as f32).sqrt() } else { 1.0 };
                let [less, scale] = exit.shift.map_or([0; 2], |shift| shift.map(|at| base + at));
                gpu.launch("vit_pool", tokens, 256, args![
                    x.ptr, (merge * merge) as i32, factor, less, scale, y.ptr, d as i32, epsilon,
                ])?
            }
            // the usual norm, whatever those of the blocks are
            Some(last) => {
                let more = exit.joined.is_some() || pool > 1;
                let to = if more { Normed::floats(x.ptr) } else { Normed::halves(y.ptr) };
                let epsilon = if kind.rms && !kind.rms_last { 1e-6 } else { epsilon };
                norm_of(base, last, x.ptr, to, (n, d), epsilon, kind.rms_last)?;
                if pool > 1 {
                    ensure!(exit.joined.is_none(), "a norm of joined patches where it is not expected");
                    let squares = (n - before) / (pool * pool);
                    gpu.launch("vit_mean", (d.div_ceil(256), squares), 256, args![
                        x.at(before * d * F32), (pool * pool) as i32, y.at(before * d * F16), d as i32,
                    ])?;
                }
            }
            None => gpu.launch("vit_halves", (n * d).div_ceil(256), 256, args![x.ptr, y.ptr, (n * d) as i64])?,
        }
        // the patches of a token follow each other
        if let Some(joined) = &exit.joined {
            ensure!(before == 0 && exit.norm.is_some(), "a norm of joined patches where it is not expected");
            norm_of(base, joined, x.ptr, Normed::halves(y.ptr), (tokens, merge * merge * d), 1e-5, false)?;
        }
        let mut from = y.at(before * d * F16);
        let mut kept = Vec::new();
        for (i, matrix) in exit.merge.iter().enumerate() {
            let last = i + 1 == exit.merge.len();
            let y = gpu.alloc(tokens * matrix.n.next_multiple_of(32) * if last { F32 } else { F16 })?;
            let row = if last { matrix.n } else { matrix.n.next_multiple_of(32) };
            let then = match i {
                _ if last => Then::Floats,
                0 if kind.plain_first => Then::Halves,
                _ => kind.merging,
            };
            product(base, matrix, None, from, y.ptr, row, tokens, then)?;
            from = y.ptr;
            kept.push(y);
        }
        let k = exit.merge.last().map_or(0, |m| m.n);
        let values = gpu.read(from, tokens * k)?;
        let values = order.sorted(values, k);
        let Some(row_end) = &self.row_end else { return Ok(values) };
        Ok(values.chunks(image.columns * k).collect::<Vec<_>>().join(&row_end[..]))
    }
}

/// The norm with the first of these names that is there.
fn first_norm(p: &mut Packer, names: &[&str], n: usize) -> Result<Option<Norm>> {
    let name = names.iter().find(|name| p.has(&format!("{name}.weight")));
    name.map(|name| p.norm(name, n)).transpose()
}

/// The order in which the patches of an image are kept: by window, then by token, then by square.
struct Order {
    columns: usize,
    /// Squares along each side of a token.
    merge: usize,
    /// Patches along each side of a square, whose mean is taken. One in images.
    pool: usize,
    /// The tokens, counted row by row.
    tokens: Vec<usize>,
    /// Patches of each window.
    windows: Vec<usize>,
}

impl Order {
    /// For `columns` x `rows` tokens of `merge` x `merge` squares of `pool` x `pool` patches, in windows of so many
    /// tokens a side if there are any.
    fn new(columns: usize, rows: usize, merge: usize, pool: usize, window: Option<usize>) -> Self {
        let side = window.unwrap_or(columns.max(rows));
        let (mut tokens, mut windows) = (Vec::with_capacity(columns * rows), Vec::new());
        for top in (0..rows).step_by(side) {
            for left in (0..columns).step_by(side) {
                let before = tokens.len();
                for row in top..rows.min(top + side) {
                    tokens.extend((left..columns.min(left + side)).map(|column| row * columns + column));
                }
                windows.push((tokens.len() - before) * (merge * pool).pow(2));
            }
        }
        Self { columns, merge, pool, tokens, windows }
    }

    /// The row and the column of each patch.
    fn places(&self) -> Vec<[i32; 2]> {
        let (merge, pool) = (self.merge, self.pool);
        let patches = |&token: &usize| {
            let (row, column) = (token / self.columns, token % self.columns);
            let patch = move |i: usize| {
                let (square, i) = (i / (pool * pool), i % (pool * pool));
                let (row, column) = (row * merge + square / merge, column * merge + square % merge);
                [row * pool + i / pool, column * pool + i % pool].map(|v| v as i32)
            };
            (0..(merge * pool).pow(2)).map(patch)
        };
        self.tokens.iter().flat_map(patches).collect()
    }

    /// The `k` values of each token, row by row.
    fn sorted(&self, values: Vec<f32>, k: usize) -> Vec<f32> {
        if self.windows.len() == 1 {
            return values;
        }
        let mut sorted = vec![0.0; values.len()];
        for (&token, values) in self.tokens.iter().zip(values.chunks_exact(k)) {
            sorted[token * k..][..k].copy_from_slice(values);
        }
        sorted
    }
}

/// What a model sees, hears and speaks with. One file has all of it, but for the voice of LFM2.5.
pub struct Senses {
    pub vision: Option<Vision>,
    pub hearing: Option<Hearing>,
    pub speaking: Option<Speaking>,
    /// The token that stands for a moment of speech.
    speech: Option<u32>,
}

/// The tokens that stand for a part of an image, of a sound and of speech, for models that have to do with them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Placeholders {
    pub image: Option<u32>,
    pub sound: Option<u32>,
    pub speech: Option<u32>,
}

impl Senses {
    /// Load the encoders in a file for a text model with embeddings of `width` values.
    pub fn load(gpu: &Gpu, path: &Path, tokens: Placeholders, width: usize, home: Home) -> Result<Self> {
        let load = || -> Result<Self> {
            let model = Gguf::open(path)?;
            let vision = tokens.image.filter(|_| sees(&model));
            let vision = vision.map(|token| Vision::from_file(gpu, &model, token, width, home)).transpose()?;
            let hearing = tokens.sound.filter(|_| hearing::is_in(&model));
            let hearing = hearing.map(|token| Hearing::load(gpu, &model, token, width, home)).transpose()?;
            ensure!(vision.is_some() || hearing.is_some(), "there is no encoder that this model can use");
            let files = tokens.speech.and_then(|_| speaking::files(path, &model));
            let speaking = files.map(|files| Speaking::load(gpu, &model, &files, width)).transpose()?;
            Ok(Self { vision, hearing, speech: tokens.speech.filter(|_| speaking.is_some()), speaking })
        };
        load().with_context(|| format!("loading the encoder {}", path.display()))
    }

    /// Nothing but an encoder of images.
    pub fn of_images(vision: Vision) -> Self {
        Self { vision: Some(vision), hearing: None, speaking: None, speech: None }
    }

    pub fn readers(&self) -> Readers<'_> {
        Readers {
            images: self.vision.as_ref().map(|v| &v.reader as _),
            sounds: self.hearing.as_ref().map(|h| &h.listener as _),
            speech: self.speech,
        }
    }

    /// How images are prepared, for what needs more than `readers` tell.
    pub fn reader(&self) -> Option<&Reader> {
        self.vision.as_ref().map(|v| &v.reader)
    }

    pub fn listener(&self) -> Option<&Listener> {
        self.hearing.as_ref().map(|h| &h.listener)
    }

    /// The embeddings of what a prompt has besides text and that is not wholly within its first `known` tokens.
    pub fn encode_new(&self, gpu: &Gpu, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        let new = images.iter().filter(|p| p.first + p.image.tokens() > known);
        // the pieces of the sound of a video follow each other
        let mut last: Option<(Arc<Prepared>, Vec<f32>)> = None;
        let mut rows = |p: &Placed| {
            let Some(cut) = &p.image.cut else { return self.encode(gpu, &p.image) };
            if last.as_ref().is_none_or(|(encoded, _)| !Arc::ptr_eq(encoded, &cut.whole)) {
                last = Some((cut.whole.clone(), self.encode(gpu, &cut.whole)?));
            }
            Ok(cut_out(last.as_ref().map_or(&[], |(_, values)| values), cut, &p.image))
        };
        new.map(|p| Ok(ImageRows { first: p.first, sound: p.image.sound, values: rows(p)? })).collect()
    }

    /// The embeddings of the tokens of an image or a part of a sound, one after the other.
    pub fn encode(&self, gpu: &Gpu, image: &Prepared) -> Result<Vec<f32>> {
        if let Some(cut) = &image.cut {
            return Ok(cut_out(&self.encode(gpu, &cut.whole)?, cut, image));
        }
        if let (false, Some(speaking)) = (image.codes.is_empty(), &self.speaking) {
            return speaking.embed(gpu, &image.codes);
        }
        match (image.sound, &self.vision, &self.hearing) {
            (false, Some(vision), _) => vision.encode(gpu, image),
            (true, _, Some(hearing)) => hearing.encode(gpu, image),
            _ => bail!("the model was loaded without an encoder for that"),
        }
    }
}

/// The embeddings of a piece from those of the whole.
fn cut_out(values: &[f32], cut: &Cut, piece: &Prepared) -> Vec<f32> {
    let width = values.len() / cut.whole.tokens();
    values[cut.first * width..][..piece.tokens() * width].to_vec()
}

/// Whether a file has an encoder of images. Some only have one of sound.
fn sees(model: &Header) -> bool {
    model.tensors.iter().any(|t| t.name.starts_with("v."))
}

/// Encoders alone on the GPU.
pub struct Encoder {
    pub senses: Senses,
    pub gpu: Gpu,
}

impl ImageEncoder for Encoder {
    fn readers(&self) -> Readers<'_> {
        self.senses.readers()
    }

    fn encode(&self, image: &Prepared) -> Result<Vec<f32>> {
        self.senses.encode(&self.gpu, image)
    }

    fn speak(&self, outputs: &[f32]) -> Result<(Vec<u16>, Vec<f32>)> {
        let speaking = self.senses.speaking.as_ref().context("there is no voice in this file")?;
        speaking.speak(&self.gpu, outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::Order;

    #[test]
    fn windows() {
        let order = Order::new(5, 3, 2, 1, Some(2));
        assert_eq!(order.windows, [16, 16, 8, 8, 8, 4]);
        assert_eq!(order.tokens, [0, 1, 5, 6, 2, 3, 7, 8, 4, 9, 10, 11, 12, 13, 14]);
        assert_eq!(order.places()[4 * 5..][..4], [[0, 6], [0, 7], [1, 6], [1, 7]]);
        let values = order.tokens.iter().flat_map(|&t| [t as f32, 0.5]).collect();
        assert!(order.sorted(values, 2).chunks(2).enumerate().all(|(i, v)| v == [i as f32, 0.5]));
        let whole = Order::new(3, 2, 2, 1, None);
        assert_eq!((whole.windows, whole.tokens), (vec![24], vec![0, 1, 2, 3, 4, 5]));
        let nine = Order::new(2, 1, 3, 1, None).places();
        assert_eq!((nine.len(), &nine[8..12]), (18, &[[2, 2], [0, 3], [0, 4], [0, 5]][..]));
        // two by two squares of two by two patches
        let squares = Order::new(2, 1, 2, 2, None).places();
        assert_eq!((squares.len(), &squares[3..6]), (32, &[[1, 1], [0, 2], [0, 3]][..]));
        assert_eq!((squares[8], squares[15], squares[16]), ([2, 0], [3, 3], [0, 4]));
    }
}
