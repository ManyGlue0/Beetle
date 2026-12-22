//! The image encoder of the Qwen families: a vision transformer (Qwen3-VL's) in a GGUF file of its own, the "mmproj".
//!
//! An image is cut into patches of 16 x 16 pixels. Each becomes a row of values, which gets a learned embedding of its
//! place and goes through blocks of attention over all patches and an MLP. In the end every 2 x 2 patches are joined
//! into the embedding of one token. The kernels are in `kernels/vision.cu`.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use monopoly_core::codecs::{self, F32};
use monopoly_core::{Gguf, Header, Value};
use monopoly_cuda::ops::{self, Matrix, Rows};
use monopoly_cuda::{DevBuf, Gpu, args, as_bytes};
use monopoly_runtime::{Image, ImageEncoder, ImageReader, ImageRows, Placed, Prepared, Span};

#[doc(hidden)]
pub mod tiny;

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// The kernels a family that uses the encoder opens its `Gpu` with, besides its own.
pub fn kernels() -> &'static [&'static [&'static [u8]]] {
    KERNELS
}

/// Patches along each side of a token.
const MERGE: usize = 2;
/// Patches the MLP takes at once.
const MLP_ROWS: usize = 1024;
/// Tokens of an image if the file does not say.
const TOKENS: (usize, usize) = (8, 2116);

/// How images are prepared for the encoder.
#[derive(Clone, Debug)]
pub struct Reader {
    placeholder: u32,
    /// Pixels along a side of a token.
    side: usize,
    /// An image is resized to have at least and at most so many tokens.
    tokens: (usize, usize),
    mean: [f32; 3],
    std: [f32; 3],
}

impl ImageReader for Reader {
    fn placeholder(&self) -> u32 {
        self.placeholder
    }

    fn prepare(&self, image: &Image) -> Prepared {
        let (width, height) = self.size(image.width, image.height);
        let resized = image.resized(width, height);
        let channel = |c: usize| {
            let normal = move |v: &u8| (f32::from(*v) / 255.0 - self.mean[c]) / self.std[c];
            resized.rgb.iter().skip(c).step_by(3).map(normal)
        };
        Prepared {
            width,
            height,
            pixels: (0..3).flat_map(channel).collect(),
            columns: width / self.side,
            rows: height / self.side,
            hash: image.hash(&[width, height]),
        }
    }
}

impl Reader {
    /// The size an image is resized to: whole tokens, close to its own size and shape. It is the size llama.cpp takes,
    /// so the arithmetic is in f32 as there.
    fn size(&self, width: usize, height: usize) -> (usize, usize) {
        let side = self.side as f32;
        let (w, h) = (width as f32, height as f32);
        let area = self.side * self.side;
        let (least, most) = (self.tokens.0 * area, self.tokens.1 * area);
        let near = |v: f32| ((v / side).round_ties_even() as usize).max(1) * self.side;
        let size = (near(w), near(h));
        if size.0 * size.1 > most {
            let scale = (h * w / most as f32).sqrt();
            let below = |v: f32| ((v / scale / side).floor() as usize).max(1) * self.side;
            return (below(w), below(h));
        }
        if size.0 * size.1 < least {
            let scale = (least as f32 / (h * w)).sqrt();
            let above = |v: f32| (v * scale / side).ceil() as usize * self.side;
            return (above(w), above(h));
        }
        size
    }
}

/// A matrix and what is added to its products.
struct Linear {
    w: Matrix,
    bias: DevBuf,
}

struct Norm {
    w: DevBuf,
    bias: DevBuf,
}

struct Block {
    norm_attention: Norm,
    qkv: Linear,
    out: Linear,
    norm_mlp: Norm,
    up: Linear,
    down: Linear,
}

pub struct Vision {
    patch: Linear,
    /// An embedding for each place of a square grid, `grid` places a side.
    places: DevBuf,
    grid: usize,
    blocks: Vec<Block>,
    norm: Norm,
    merge: [Linear; 2],
    /// Of the rotary embedding.
    frequencies: DevBuf,
    /// Pixels along a side of a patch.
    patch_side: usize,
    d: usize,
    heads: usize,
    /// Values between the two matrices of an MLP, and the length of their rows, which the products need in steps of 32.
    hidden: usize,
    hidden_row: usize,
    epsilon: f32,
    pub reader: Reader,
}

/// What `vit_bias` applies after it added the bias.
#[derive(Clone, Copy)]
enum Activation {
    None = 0,
    GeluTanh = 1,
    Gelu = 2,
}

struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
}

impl Loader<'_> {
    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.model.require(name)?;
        ensure!(codecs::is_float(t.ty.id()), "{name}: {} where a float format is expected", t.ty);
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        Ok(codecs::dequant_row(t.ty.id(), self.model.data(t), n))
    }

    fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        self.gpu.upload(&self.floats(name, n)?)
    }

    fn norm(&self, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm { w: self.vector(&format!("{name}.weight"), n)?, bias: self.vector(&format!("{name}.bias"), n)? })
    }

    /// `n` rows of `k` values, each filled up with zeros to `row` values.
    fn linear(&self, name: &str, k: usize, row: usize, n: usize) -> Result<Linear> {
        let weight = format!("{name}.weight");
        let t = self.model.require(&weight)?;
        let fmt = t.ty.id();
        ensure!(codecs::is_float(fmt), "{weight}: {} where a float format is expected", t.ty);
        ensure!(t.row_len() == k && t.n_rows() == n, "{weight}: {:?} where {n} rows of {k} are expected", t.dims);
        let (size, full) = (codecs::row_bytes(fmt, k), codecs::row_bytes(fmt, row));
        let mut data = vec![0; n * full];
        for (to, from) in data.chunks_exact_mut(full).zip(self.model.data(t).chunks_exact(size)) {
            to[..size].copy_from_slice(from);
        }
        let w = Matrix::upload(self.gpu, fmt, row, &data)?;
        Ok(Linear { w, bias: self.vector(&format!("{name}.bias"), n)? })
    }
}

/// VRAM for the weights of the encoder in a file.
pub fn vram_bytes(path: &Path) -> Result<usize> {
    Ok(Header::read(path)?.tensors.iter().map(|t| t.n_bytes as usize).sum())
}

impl Vision {
    /// Load the encoder for a text model with embeddings of `width` values, where the token `placeholder` stands for a
    /// part of an image.
    pub fn load(gpu: &Gpu, path: &Path, placeholder: u32, width: usize) -> Result<Self> {
        let model = Gguf::open(path)?;
        let file = path.display();
        ensure!(model.arch()? == "clip", "{file} is not an image encoder");
        let kind = model.str("clip.projector_type")?;
        ensure!(kind == "qwen3vl_merger", "{file}: an image encoder of type `{kind}` and not `qwen3vl_merger`");
        let u = |key: &str| model.u64(&format!("clip.vision.{key}")).map(|v| v as usize);
        let layers = model.get("clip.vision.is_deepstack_layers").and_then(Value::as_arr).unwrap_or(&[]);
        ensure!(layers.iter().all(|v| v.as_u64() == Some(0)), "{file}: an encoder with outputs from inner layers");
        let merge = u("spatial_merge_size").unwrap_or(MERGE);
        ensure!(merge == MERGE, "{file}: tokens of {merge} x {merge} patches");
        let (d, heads, patch_side) = (u("embedding_length")?, u("attention.head_count")?, u("patch_size")?);
        ensure!(heads > 0 && d % heads == 0 && d % 32 == 0, "{file}: {heads} heads for {d} values");
        let head = d / heads;
        ensure!([64, 72].contains(&head), "{file}: heads of {head} values, and there are kernels for 64 and 72");
        let hidden = u("feed_forward_length")?;
        let hidden_row = hidden.next_multiple_of(32);

        let three = |key: &str| -> Result<[f32; 3]> {
            let values = model.arr(&format!("clip.vision.{key}"))?.iter();
            let values: Vec<f32> = values.filter_map(Value::as_f64).map(|v| v as f32).collect();
            values.try_into().ok().with_context(|| format!("{key}: not 3 numbers"))
        };
        let side = patch_side * MERGE;
        let pixels = |key: &str| u(key).ok().map(|n| n / (side * side));
        let most = pixels("image_max_pixels").map_or(TOKENS.1, |n| n.clamp(1, TOKENS.1));
        let least = pixels("image_min_pixels").unwrap_or(TOKENS.0).clamp(1, most);
        let reader =
            Reader { placeholder, side, tokens: (least, most), mean: three("image_mean")?, std: three("image_std")? };

        let load = Loader { gpu, model: &model };
        // The encoder is for videos, with a kernel for each of two frames. An image is the same frame twice.
        let pixels = 3 * patch_side * patch_side;
        let [first, second] = ["v.patch_embd.weight", "v.patch_embd.weight.1"].map(|n| load.floats(n, d * pixels));
        let kernels: Vec<f32> = first?.iter().zip(second?).map(|(a, b)| a + b).collect();
        let patch = Linear {
            w: Matrix::upload(gpu, F32, pixels, as_bytes(&kernels))?,
            bias: load.vector("v.patch_embd.bias", d)?,
        };
        let grid = model.require("v.position_embd.weight")?.n_rows().isqrt();
        let block = |l: usize| -> Result<Block> {
            let name = |s: &str| format!("v.blk.{l}.{s}");
            Ok(Block {
                norm_attention: load.norm(&name("ln1"), d)?,
                qkv: load.linear(&name("attn_qkv"), d, d, 3 * d)?,
                out: load.linear(&name("attn_out"), d, d, d)?,
                norm_mlp: load.norm(&name("ln2"), d)?,
                up: load.linear(&name("ffn_up"), d, d, hidden)?,
                down: load.linear(&name("ffn_down"), hidden, hidden_row, d)?,
            })
        };
        let joined = MERGE * MERGE * d;
        // half of a head's pairs of values turn with the row of a patch and half with its column
        let base = 10000f32.powf(-2.0 / (head / 2) as f32);
        let frequencies: Vec<f32> = (0..head as i32 / 4).map(|i| base.powi(i)).collect();
        Ok(Self {
            patch,
            places: load.vector("v.position_embd.weight", grid * grid * d)?,
            grid,
            blocks: (0..u("block_count")?).map(block).collect::<Result<_>>()?,
            norm: load.norm("v.post_ln", d)?,
            merge: [load.linear("mm.0", joined, joined, joined)?, load.linear("mm.2", joined, joined, width)?],
            frequencies: gpu.upload(&frequencies)?,
            patch_side,
            d,
            heads,
            hidden,
            hidden_row,
            epsilon: model.f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32,
            reader,
        })
    }

    /// The embeddings of the images of a prompt that are not wholly within its first `known` tokens.
    pub fn encode_new(&self, gpu: &Gpu, images: &[Placed], known: usize) -> Result<Vec<ImageRows>> {
        let new = images.iter().filter(|p| p.first + p.image.tokens() > known);
        new.map(|p| Ok(ImageRows { first: p.first, values: self.encode(gpu, &p.image)? })).collect()
    }

    /// The embeddings of an image's tokens, one after the other.
    pub fn encode(&self, gpu: &Gpu, image: &Prepared) -> Result<Vec<f32>> {
        let (side, d) = (self.patch_side, self.d);
        let (columns, rows) = (image.width / side, image.height / side);
        let n = columns * rows;
        let whole = columns == MERGE * image.columns && rows == MERGE * image.rows;
        ensure!(n > 0 && whole && image.pixels.len() == 3 * image.width * image.height, "not a prepared image");
        let alloc = |values: usize| gpu.alloc(values * 4);
        let row = |buf: &DevBuf, stride: usize| Rows { ptr: buf.ptr, stride };
        let from = |rows: Rows, first: usize| Rows { ptr: rows.ptr + (first * rows.stride * 4) as u64, ..rows };
        let product = |l: &Linear, x: Rows, y: Rows, t: usize| ops::matmul_float(gpu, &l.w, x, y, t, None);
        // out = f(y + bias) + add
        let bias = |l: &Linear, n: usize, t: usize, y: Rows, f: Activation, add: u64, out: u64| {
            gpu.launch("vit_bias", (n.div_ceil(256), t), 256, args![
                y.ptr, y.stride as i32, n as i32, l.bias.ptr, f as i32, add, out,
            ])
        };
        let norm = |norm: &Norm, x: &DevBuf, y: &DevBuf| {
            gpu.launch("vit_norm", n, 256, args![
                x.ptr, norm.w.ptr, norm.bias.ptr, y.ptr, d as i32, self.epsilon,
            ])
        };

        let x = alloc(n * d)?;
        {
            let (pixels, patches) = (gpu.upload(&image.pixels)?, alloc(n * self.patch.w.k)?);
            gpu.launch("vit_patch", n, 256, args![
                pixels.ptr, image.width as i32, image.height as i32, side as i32, patches.ptr,
            ])?;
            product(&self.patch, row(&patches, self.patch.w.k), row(&x, d), n)?;
        }
        gpu.launch("vit_pos", n, 256, args![
            x.ptr, self.patch.bias.ptr, self.places.ptr, self.grid as i32, rows as i32, columns as i32, d as i32,
        ])?;

        let y = alloc(n * d)?;
        {
            let (qkv, out) = (alloc(n * 3 * d)?, alloc(n * d)?);
            let hidden = alloc(MLP_ROWS.min(n) * self.hidden_row)?;
            let head = d / self.heads;
            let attention = format!("vit_attn_{head}");
            for b in &self.blocks {
                norm(&b.norm_attention, &x, &y)?;
                product(&b.qkv, row(&y, d), row(&qkv, 3 * d), n)?;
                gpu.launch("vit_qkv", n, 256, args![
                    qkv.ptr, b.qkv.bias.ptr, d as i32, head as i32, columns as i32, self.frequencies.ptr,
                ])?;
                gpu.launch(&attention, (n.div_ceil(128), self.heads), 128, args![
                    qkv.ptr, out.ptr, n as i32, d as i32, 1.0 / (head as f32).sqrt(),
                ])?;
                product(&b.out, row(&out, d), row(&y, d), n)?;
                bias(&b.out, d, n, row(&y, d), Activation::None, x.ptr, x.ptr)?;

                norm(&b.norm_mlp, &x, &y)?;
                for first in (0..n).step_by(MLP_ROWS) {
                    let t = MLP_ROWS.min(n - first);
                    let [x, y, out] = [&x, &y, &out].map(|buf| from(row(buf, d), first));
                    let hidden = row(&hidden, self.hidden_row);
                    product(&b.up, y, hidden, t)?;
                    bias(&b.up, self.hidden, t, hidden, Activation::GeluTanh, 0, hidden.ptr)?;
                    product(&b.down, hidden, out, t)?;
                    bias(&b.down, d, t, out, Activation::None, x.ptr, x.ptr)?;
                }
            }
        }
        norm(&self.norm, &x, &y)?;
        // the patches of a token follow each other
        let (tokens, joined) = (image.tokens(), MERGE * MERGE * d);
        let [first, second] = &self.merge;
        let (inner, size) = (alloc(tokens * joined)?, second.w.n);
        product(first, row(&y, joined), row(&inner, joined), tokens)?;
        bias(first, joined, tokens, row(&inner, joined), Activation::Gelu, 0, inner.ptr)?;
        let out = alloc(tokens * size)?;
        product(second, row(&inner, joined), row(&out, size), tokens)?;
        bias(second, size, tokens, row(&out, size), Activation::None, 0, out.ptr)?;
        gpu.read(out.ptr, tokens * size)
    }
}

/// An encoder alone on the GPU.
pub struct Encoder {
    pub vision: Vision,
    pub gpu: Gpu,
}

impl ImageEncoder for Encoder {
    fn reader(&self) -> &dyn ImageReader {
        &self.vision.reader
    }

    fn encode(&self, image: &Prepared) -> Result<Vec<f32>> {
        self.vision.encode(&self.gpu, image)
    }
}

/// Say where the images of a stream are, of which some were known already if there are any. `table` is the stream's
/// `rope_table` for `n_rot` values, followed by room for 3 more per position.
pub fn place_images(gpu: &Gpu, table: u64, n_rot: usize, images: &[Span]) -> Result<()> {
    gpu.write(table + (n_rot * 4) as u64, &rope_places(images))
}

/// The part of the rope table that depends on the images, as the shared kernels' `mrope_pos` reads it: a header, and
/// a (time, height, width) for each position up to the end of the last image. In an image the time stands still, and
/// the text after it goes on as if it had been as long as its longer side.
fn rope_places(images: &[Span]) -> Vec<i32> {
    let (mut places, mut skipped) = (Vec::new(), 0);
    for image in images {
        let next = places.len() / 3;
        places.extend((next..image.first).flat_map(|p| [(p - skipped) as i32; 3]));
        let start = image.first - skipped;
        let tokens = image.columns * image.rows;
        places.extend((0..tokens).flat_map(|i| {
            [start, start + i / image.columns, start + i % image.columns].map(|p| p as i32)
        }));
        skipped += tokens - image.columns.max(image.rows);
    }
    let header = [skipped as i32, (places.len() / 3) as i32, 0, 0];
    [&header[..], &places].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        let reader = Reader { placeholder: 1, side: 32, tokens: (8, 2116), mean: [0.5; 3], std: [0.5; 3] };
        assert_eq!(reader.size(640, 480), (640, 480));
        assert_eq!(reader.size(650, 470), (640, 480));
        // half way: to the even number of tokens
        assert_eq!(reader.size(80, 1008), (64, 1024));
        for size in [(4000, 3000), (10000, 100), (10, 10), (33, 3), (1, 5000)] {
            let (w, h) = reader.size(size.0, size.1);
            let tokens = w / 32 * (h / 32);
            assert!(w % 32 == 0 && h % 32 == 0 && (8..=2116).contains(&tokens), "{size:?}: {w} x {h}");
        }
        let image = Image { width: 64, height: 128, rgb: [0, 255, 51].repeat(64 * 128) };
        let p = reader.prepare(&image);
        assert_eq!((p.width, p.height, p.columns, p.rows, p.pixels.len()), (64, 128, 2, 4, 3 * 64 * 128));
        assert_eq!([p.pixels[0], p.pixels[64 * 128], p.pixels[2 * 64 * 128]], [-1.0, 1.0, (0.2 - 0.5) / 0.5]);
        let mut other = image.clone();
        other.rgb[5] ^= 1;
        assert_ne!(reader.prepare(&other).hash, p.hash);
    }

    #[test]
    fn places_of_images() {
        assert_eq!(rope_places(&[]), [0; 4]);
        let span = |first, columns, rows| Span { first, columns, rows, hash: 0 };
        // text at 0 and 1, 3 x 2 tokens from 2 on, text at 5, 1 x 2 tokens from 6 on; then text from 8 on
        let places = rope_places(&[span(2, 3, 2), span(9, 1, 2)]);
        assert_eq!(places[..4], [3, 11, 0, 0]);
        let want = [
            [0, 0, 0], [1, 1, 1],
            [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6], [6, 7, 6],
        ];
        assert_eq!(places[4..], want.concat());
    }
}
