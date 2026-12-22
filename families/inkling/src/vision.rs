//! The image encoder: a vision transformer in a GGUF file of its own, the "mmproj".
//!
//! An image is cut into patches of 20 x 20 pixels, filled up at the right and at the bottom to whole tokens. Each patch
//! becomes a row of values, which gets a learned embedding of its place and goes, after a row for the image as a whole,
//! through blocks of attention over all of them and an MLP. In the end every 2 x 2 patches are joined into the
//! embedding of one token. The kernels are in `kernels/vision.part.cuh`; their matrices are f16.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use half::f16;
use monopoly_core::{Gguf, Header, Value, codecs};
use monopoly_cuda::{DevBuf, Gpu, args};
use monopoly_runtime::{Image, ImageReader, Prepared};

use crate::config::WIDTH;

/// Patches along each side of a token.
const MERGE: usize = 2;
/// Tokens of an image, as in llama.cpp. Larger ones are made smaller.
const TOKENS: usize = 4096;
/// Values per patch and heads of the attention, for which the kernels are made.
const D: usize = 1024;
const HEADS: usize = 16;
const BASE: f32 = 10000.0;

/// How images are prepared for the encoder.
#[derive(Clone, Debug)]
pub struct Reader {
    placeholder: u32,
    /// Pixels along a side of a token.
    side: usize,
    mean: [f32; 3],
    std: [f32; 3],
}

impl ImageReader for Reader {
    fn placeholder(&self) -> u32 {
        self.placeholder
    }

    fn prepare(&self, image: &Image) -> Prepared {
        let (width, height) = self.size(image.width, image.height);
        let resized = match (width, height) == (image.width, image.height) {
            true => Cow::Borrowed(image),
            false => Cow::Owned(resized(image, width, height)),
        };
        let [full_width, full_height] = [width, height].map(|n| n.next_multiple_of(self.side));
        let normal = |c: usize, v: f32| (v - self.mean[c] * 255.0) / (self.std[c] * 255.0);
        let mut pixels = Vec::with_capacity(3 * full_width * full_height);
        for c in 0..3 {
            // what is added has the value -1, as in the reference
            let empty = normal(c, -1.0);
            for row in resized.rgb.chunks_exact(3 * width) {
                pixels.extend(row.iter().skip(c).step_by(3).map(|&v| normal(c, f32::from(v))));
                pixels.resize(pixels.len().next_multiple_of(full_width), empty);
            }
            pixels.resize((c + 1) * full_width * full_height, empty);
        }
        Prepared {
            width: full_width,
            height: full_height,
            pixels,
            columns: full_width / self.side,
            rows: full_height / self.side,
            hash: image.hash(&[width, height]),
        }
    }
}

impl Reader {
    /// The size an image is resized to: its own, unless it has too many tokens.
    fn size(&self, width: usize, height: usize) -> (usize, usize) {
        let side = self.side;
        let tokens = |w: usize, h: usize| w.div_ceil(side) * h.div_ceil(side);
        if tokens(width, height) <= TOKENS {
            return (width, height);
        }
        let scale = ((TOKENS * side * side) as f64 / (width * height) as f64).sqrt();
        let below = |v: usize| ((v as f64 * scale) as usize / side * side).max(side);
        let (mut w, mut h) = (below(width), below(height));
        while tokens(w, h) > TOKENS {
            if w >= h { w -= side } else { h -= side }
        }
        (w, h)
    }
}

/// An image in another size, between its pixels. The reference does it this way, without smoothing smaller ones.
fn resized(image: &Image, width: usize, height: usize) -> Image {
    // for every pixel of a side, the ones it is between and how far from the first
    let places = |from: usize, to: usize| -> Vec<(usize, usize, f32)> {
        let scale = from as f32 / to as f32;
        let place = |i: usize| {
            let at = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
            let first = (at as usize).min(from - 1);
            (first, (first + 1).min(from - 1), at - first as f32)
        };
        (0..to).map(place).collect()
    };
    let (columns, rows) = (places(image.width, width), places(image.height, height));
    let mut rgb = Vec::with_capacity(3 * width * height);
    for &(y0, y1, dy) in &rows {
        for &(x0, x1, dx) in &columns {
            for c in 0..3 {
                let p = |x: usize, y: usize| f32::from(image.rgb[3 * (y * image.width + x) + c]);
                let above = p(x0, y0) * (1.0 - dx) * (1.0 - dy) + p(x1, y0) * dx * (1.0 - dy);
                let v = above + p(x0, y1) * (1.0 - dx) * dy + p(x1, y1) * dx * dy;
                rgb.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    Image { width, height, rgb }
}

/// A matrix (f16) and what is added to its products.
struct Linear {
    w: DevBuf,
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
    /// How much of the attention's output, and of the MLP's, is added.
    scale_attention: DevBuf,
    norm_mlp: Norm,
    up: Linear,
    down: Linear,
    scale_mlp: DevBuf,
}

pub struct Vision {
    /// The values of a patch, filled up with zeros to `patch_row`, to a row.
    patch: DevBuf,
    patch_row: usize,
    /// An embedding for each place of a square grid, `grid` places a side.
    places: DevBuf,
    grid: usize,
    /// The row for the image as a whole, and its place.
    whole: DevBuf,
    whole_place: DevBuf,
    norm: Norm,
    blocks: Vec<Block>,
    merge: [DevBuf; 2],
    /// Pixels along a side of a patch.
    patch_side: usize,
    /// Values between the two matrices of an MLP.
    hidden: usize,
    epsilon: f32,
    pub reader: Reader,
}

/// What `ink_vit_gemm` does with the products: f16 out, f16 after GELU, scaled and added to f32, or f32 out.
#[derive(Clone, Copy)]
enum Then {
    Keep = 0,
    Gelu = 1,
    Add = 2,
    Floats = 3,
}

struct Loader<'a> {
    gpu: &'a Gpu,
    model: &'a Gguf,
}

impl Loader<'_> {
    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.model.require(name)?;
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        let row = t.row_len();
        let rows = self.model.data(t).chunks_exact(codecs::row_bytes(t.ty.id(), row));
        Ok(rows.flat_map(|data| codecs::dequant_row(t.ty.id(), data, row)).collect())
    }

    fn vector(&self, name: &str, n: usize) -> Result<DevBuf> {
        self.gpu.upload(&self.floats(name, n)?)
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm { w: self.vector(&format!("{name}.weight"), D)?, bias: self.vector(&format!("{name}.bias"), D)? })
    }

    fn halves(&self, name: &str, n: usize) -> Result<Vec<u16>> {
        Ok(self.floats(name, n)?.into_iter().map(|v| f16::from_f32(v).to_bits()).collect())
    }

    fn matrix(&self, name: &str, n: usize) -> Result<DevBuf> {
        self.gpu.upload(&self.halves(name, n)?)
    }

    /// Matrices from `k` to `n` values, one after the other.
    fn linear(&self, names: &[String], k: usize, n: usize) -> Result<Linear> {
        let (mut w, mut bias) = (Vec::with_capacity(names.len() * k * n), Vec::new());
        for name in names {
            w.extend(self.halves(&format!("{name}.weight"), k * n)?);
            bias.extend(self.floats(&format!("{name}.bias"), n)?);
        }
        Ok(Linear { w: self.gpu.upload(&w)?, bias: self.gpu.upload(&bias)? })
    }
}

/// The VRAM the encoder in a file takes, with the scratch for the largest image.
pub fn bytes(path: &Path) -> Result<usize> {
    let model = Header::read(path)?;
    let hidden = model.u64("clip.vision.feed_forward_length")? as usize;
    let weights: usize = model.tensors.iter().map(|t| 2 * t.n_elements() as usize).sum();
    // the vectors are f32, and allocations are rounded up
    Ok(weights + scratch(TOKENS, hidden) + (32 << 20))
}

fn scratch(tokens: usize, hidden: usize) -> usize {
    let patches = MERGE * MERGE * tokens + 1;
    patches * (2 * 1280 + D * (4 + 2 + 3 * 2) + 2 * hidden.max(4 * D)) + tokens * WIDTH * 4
}

impl Vision {
    pub fn load(gpu: &Gpu, path: &Path, placeholder: u32) -> Result<Self> {
        let model = Gguf::open(path)?;
        let file = path.display();
        ensure!(model.arch()? == "clip", "{file} is not an image encoder");
        let kind = model.str("clip.vision.projector_type")?;
        ensure!(kind == "inkling2v", "{file}: an image encoder of type `{kind}`, which Inkling does not have");
        let u = |key: &str| model.u64(&format!("clip.vision.{key}")).map(|v| v as usize);
        let (d, heads, hidden) = (u("embedding_length")?, u("attention.head_count")?, u("feed_forward_length")?);
        let ours = d == D && heads == HEADS;
        ensure!(ours, "{file}: {heads} heads for {d} values, and the kernels are for {HEADS} and {D}");
        ensure!(hidden % 128 == 0, "{file}: {hidden} values in the MLP");
        let merge = u("spatial_merge_size")?;
        ensure!(merge == MERGE, "{file}: tokens of {merge} x {merge} patches");
        let mut epsilon = ["layer_norm_eps", "layer_norm_epsilon"].iter();
        let epsilon = epsilon.find_map(|key| model.f64(&format!("clip.vision.attention.{key}")).ok());
        let three = |key: &str| -> Result<[f32; 3]> {
            let values = model.arr(&format!("clip.vision.{key}"))?.iter();
            let values: Vec<f32> = values.filter_map(Value::as_f64).map(|v| v as f32).collect();
            values.try_into().ok().with_context(|| format!("{key}: not 3 numbers"))
        };
        let patch_side = u("patch_size")?;
        let (mean, std) = (three("image_mean")?, three("image_std")?);
        let reader = Reader { placeholder, side: patch_side * MERGE, mean, std };

        let load = Loader { gpu, model: &model };
        let values = 3 * patch_side * patch_side;
        let patch_row = values.next_multiple_of(32);
        let mut patch = vec![0u16; D * patch_row];
        let kernels = load.halves("v.patch_embd.weight", D * values)?;
        for (to, from) in patch.chunks_exact_mut(patch_row).zip(kernels.chunks_exact(values)) {
            to[..values].copy_from_slice(from);
        }
        let grid = model.require("v.position_embd.weight")?.n_rows().isqrt();
        let block = |l: usize| -> Result<Block> {
            let name = |s: &str| format!("v.blk.{l}.{s}");
            Ok(Block {
                norm_attention: load.norm(&name("ln1"))?,
                qkv: load.linear(&["attn_q", "attn_k", "attn_v"].map(name), D, D)?,
                out: load.linear(&[name("attn_out")], D, D)?,
                scale_attention: load.vector(&name("ls1.weight"), D)?,
                norm_mlp: load.norm(&name("ln2"))?,
                up: load.linear(&[name("ffn_up")], D, hidden)?,
                down: load.linear(&[name("ffn_down")], hidden, D)?,
                scale_mlp: load.vector(&name("ls2.weight"), D)?,
            })
        };
        let joined = MERGE * MERGE * D;
        Ok(Self {
            patch: gpu.upload(&patch)?,
            patch_row,
            places: load.vector("v.position_embd.weight", grid * grid * D)?,
            grid,
            whole: load.vector("v.class_embd", D)?,
            whole_place: load.vector("v.class_position_embd.weight", D)?,
            norm: load.norm("v.pre_ln")?,
            blocks: (0..u("block_count")?).map(block).collect::<Result<_>>()?,
            merge: [load.matrix("mm.1.weight", joined * joined)?, load.matrix("mm.2.weight", joined * WIDTH)?],
            patch_side,
            hidden,
            epsilon: epsilon.context("the file does not say what epsilon the norms have")? as f32,
            reader,
        })
    }

    /// The values of the patches as the first matrix takes them.
    fn patches(&self, image: &Prepared) -> Vec<u16> {
        let (side, columns) = (self.patch_side, image.width / self.patch_side);
        let mut patches = vec![0u16; columns * (image.height / side) * self.patch_row];
        for (i, patch) in patches.chunks_exact_mut(self.patch_row).enumerate() {
            let first = i / columns * side * image.width + i % columns * side;
            for (j, to) in patch.chunks_exact_mut(side).take(3 * side).enumerate() {
                let from = j / side * image.width * image.height + first + j % side * image.width;
                let row = &image.pixels[from..from + side];
                to.iter_mut().zip(row).for_each(|(to, &v)| *to = f16::from_f32(v).to_bits());
            }
        }
        patches
    }

    /// The embeddings of an image's tokens, one after the other.
    pub fn encode(&self, gpu: &Gpu, image: &Prepared) -> Result<Vec<f32>> {
        let (columns, rows) = (image.width / self.patch_side, image.height / self.patch_side);
        let whole = columns == MERGE * image.columns && rows == MERGE * image.rows;
        let tokens = image.tokens();
        ensure!(tokens > 0 && whole && image.pixels.len() == 3 * image.width * image.height, "not a prepared image");
        ensure!(tokens <= TOKENS, "an image of {tokens} tokens; {TOKENS} are the most");
        // the row for the whole image comes first
        let (n, joined) = (columns * rows + 1, MERGE * MERGE * D);
        let patches = gpu.upload(&self.patches(image))?;
        let x = gpu.alloc(n * D * 4)?;
        let y = gpu.alloc(n * D * 2)?;
        let qkv = gpu.alloc(n * 3 * D * 2)?;
        let hidden = gpu.alloc(n * self.hidden.max(joined) * 2)?;
        let out = gpu.alloc(tokens * WIDTH * 4)?;

        // `t` rows of `k` values times a matrix to `to` values, plus the bias
        let product = |w: &DevBuf, bias: u64, scale: u64, x: (u64, usize), y: (u64, usize), t: usize, then: Then| {
            let ((x, k), (y, to)) = (x, y);
            gpu.launch("ink_vit_gemm", (to / 128, t.div_ceil(128)), 256, args![
                x, k as i32, w.ptr, bias, scale, y, to as i32, t as i32, k as i32, then as i32,
            ])
        };
        let linear = |l: &Linear, scale: u64, x: (u64, usize), y: (u64, usize), then: Then| {
            product(&l.w, l.bias.ptr, scale, x, y, n, then)
        };
        let norm = |norm: &Norm, halves: u64, floats: u64| {
            gpu.launch("ink_vit_ln", n, 256, args![
                x.ptr, norm.w.ptr, norm.bias.ptr, halves, floats, D as i32, self.epsilon,
            ])
        };

        product(&self.patch, 0, 0, (patches.ptr, self.patch_row), (x.at(D * 4), D), n - 1, Then::Floats)?;
        gpu.launch("ink_vit_embed", n, 256, args![
            x.ptr, self.places.ptr, self.grid as i32, self.whole.ptr, self.whole_place.ptr, columns as i32,
            rows as i32, D as i32,
        ])?;
        norm(&self.norm, 0, x.ptr)?;
        for b in &self.blocks {
            norm(&b.norm_attention, y.ptr, 0)?;
            linear(&b.qkv, 0, (y.ptr, D), (qkv.ptr, 3 * D), Then::Keep)?;
            gpu.launch("ink_vit_rope", n, 256, args![qkv.ptr, columns as i32, BASE])?;
            gpu.launch("ink_vit_attn", (n.div_ceil(64), HEADS), 128, args![qkv.ptr, y.ptr, n as i32])?;
            linear(&b.out, b.scale_attention.ptr, (y.ptr, D), (x.ptr, D), Then::Add)?;
            norm(&b.norm_mlp, y.ptr, 0)?;
            linear(&b.up, 0, (y.ptr, D), (hidden.ptr, self.hidden), Then::Gelu)?;
            linear(&b.down, b.scale_mlp.ptr, (hidden.ptr, self.hidden), (x.ptr, D), Then::Add)?;
        }
        gpu.launch("ink_vit_merge", tokens, 256, args![x.ptr, hidden.ptr, columns as i32, D as i32])?;
        let [first, second] = &self.merge;
        product(first, 0, 0, (hidden.ptr, joined), (qkv.ptr, joined), tokens, Then::Gelu)?;
        product(second, 0, 0, (qkv.ptr, joined), (out.ptr, WIDTH), tokens, Then::Floats)?;
        gpu.read(out.ptr, tokens * WIDTH)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const READER: Reader = Reader { placeholder: 1, side: 40, mean: [0.5; 3], std: [0.5; 3] };

    #[test]
    fn sizes() {
        assert_eq!(READER.size(641, 3), (641, 3));
        assert_eq!(READER.size(2560, 2560), (2560, 2560));
        for (w, h) in [(4000, 3000), (2561, 2560), (100_000, 100), (30, 200_000)] {
            let (width, height) = READER.size(w, h);
            assert!(width.is_multiple_of(40) && height.is_multiple_of(40), "{w} x {h}: {width} x {height}");
            assert!((1..=TOKENS).contains(&(width / 40 * (height / 40))), "{w} x {h}: {width} x {height}");
        }
    }

    #[test]
    fn prepared() {
        let image = Image { width: 50, height: 41, rgb: [0, 255, 51].repeat(50 * 41) };
        let p = READER.prepare(&image);
        assert_eq!((p.width, p.height, p.columns, p.rows, p.pixels.len()), (80, 80, 2, 2, 3 * 80 * 80));
        let at = |c: usize, x: usize, y: usize| p.pixels[(c * 80 + y) * 80 + x];
        let empty = (-1.0 - 127.5) / 127.5;
        assert_eq!([at(0, 49, 40), at(1, 0, 0), at(2, 3, 7)], [-1.0, 1.0, (51.0 - 127.5) / 127.5]);
        assert_eq!([at(0, 50, 0), at(1, 0, 41), at(2, 79, 79)], [empty; 3]);
        let mut other = image.clone();
        other.rgb[5] ^= 1;
        assert_ne!(READER.prepare(&other).hash, p.hash);
    }

    #[test]
    fn resizing() {
        let ramp = Image { width: 8, height: 2, rgb: (0..16).flat_map(|i| [i % 8 * 10, 7, 255]).collect() };
        let half = resized(&ramp, 4, 1);
        assert_eq!(half.rgb, [5, 7, 255, 25, 7, 255, 45, 7, 255, 65, 7, 255]);
    }

    /// Prints what `inkling visiontest` of InklingEngine and llama.cpp's `llama-mtmd-debug --image rainbow` print.
    #[test]
    #[ignore = "needs an image encoder and a GPU"]
    fn rainbow() {
        const N: usize = 400;
        let path = std::env::var("INKLING_IMAGES").expect("INKLING_IMAGES names an mmproj file");
        let gpu = crate::gpu(Default::default()).unwrap();
        let vision = Vision::load(&gpu, Path::new(&path), 1).unwrap();
        let color = |i: usize| {
            let center = N as f32 / 2.0;
            let (dx, dy) = ((i % N) as f32 - center, (i / N) as f32 - center);
            let hue = (dy.atan2(dx) / (2.0 * 3.14159265)).rem_euclid(1.0) * 6.0;
            let s = ((dx * dx + dy * dy).sqrt() / (2.0 * center * center).sqrt()).min(1.0);
            let f = hue.fract();
            let (p, q, t) = (1.0 - s, 1.0 - s * f, 1.0 - s * (1.0 - f));
            [[1.0, t, p], [q, 1.0, p], [p, 1.0, t], [p, q, 1.0], [t, p, 1.0], [1.0, p, q]][hue as usize % 6]
        };
        let pixels = (0..3).flat_map(|c| (0..N * N).map(move |i| color(i)[c])).collect();
        let image = Prepared { width: N, height: N, pixels, columns: N / 40, rows: N / 40, hash: 0 };
        let rows = vision.encode(&gpu, &image).unwrap();
        for i in [0, 1, 2, 97, 98, 99] {
            let r = &rows[i * WIDTH..][..WIDTH];
            println!("{:.4?} ... {:.4?}", &r[..3], &r[WIDTH - 3..]);
        }
        println!("sum = {:.6}", rows.iter().map(|&v| f64::from(v)).sum::<f64>());
        for side in [640, 1280, 2560] {
            let image = vision.reader.prepare(&Image { width: side, height: side, rgb: vec![128; 3 * side * side] });
            vision.encode(&gpu, &image).unwrap();
            let start = std::time::Instant::now();
            vision.encode(&gpu, &image).unwrap();
            println!("{side} x {side}: {} tokens in {:.1} ms", image.tokens(), start.elapsed().as_secs_f64() * 1e3);
        }
    }
}
