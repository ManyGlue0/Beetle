//! Images in prompts.

use std::fmt;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use image::ImageReader as FileReader;
use monopoly_core::Tokenizer;
use monopoly_core::chat::Prompt;

/// Most pixels of an image that is taken.
const PIXELS: u64 = 64 << 20;

/// 8 bits for red, green and blue of every pixel, in rows from top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    /// Decode a PNG, JPEG, WebP, GIF, BMP or PNM file. Transparency is dropped.
    pub fn decode(file: &[u8]) -> Result<Self> {
        let open = || FileReader::new(std::io::Cursor::new(file)).with_guessed_format();
        // the size first: a small file can claim to be huge
        let (width, height) = open()?.into_dimensions().context("reading an image")?;
        let pixels = u64::from(width) * u64::from(height);
        ensure!(pixels > 0, "an empty image");
        ensure!(pixels <= PIXELS, "an image of {width} x {height} pixels; {} million are the most", PIXELS >> 20);
        let rgb = open()?.decode().context("decoding an image")?.to_rgb8();
        Ok(Self { width: rgb.width() as usize, height: rgb.height() as usize, rgb: rgb.into_raw() })
    }

    /// The image in another size: bicubic, and smoothed when it gets smaller, as Pillow does it.
    pub fn resized(&self, width: usize, height: usize) -> Self {
        if (self.width, self.height) == (width, height) {
            return self.clone();
        }
        let mut wide = Vec::with_capacity(3 * width * self.height);
        let columns = resampling(self.width, width);
        for row in self.rgb.chunks_exact(3 * self.width) {
            for (first, weights) in &columns {
                let mut sum = [0f32; 3];
                for (pixel, w) in row[3 * first..].chunks_exact(3).zip(weights) {
                    (0..3).for_each(|c| sum[c] += w * f32::from(pixel[c]));
                }
                wide.extend(sum.map(rounded));
            }
        }
        let mut rgb = Vec::with_capacity(3 * width * height);
        for (first, weights) in &resampling(self.height, height) {
            let mut sum = vec![0f32; 3 * width];
            for (row, w) in wide[3 * width * first..].chunks_exact(3 * width).zip(weights) {
                sum.iter_mut().zip(row).for_each(|(sum, v)| *sum += w * f32::from(*v));
            }
            rgb.extend(sum.into_iter().map(rounded));
        }
        Self { width, height, rgb }
    }

    /// FNV-1a over the size and the pixels, then over `more`.
    pub fn hash(&self, more: &[usize]) -> u64 {
        let sizes = [self.width, self.height].into_iter().chain(more.iter().copied()).flat_map(usize::to_le_bytes);
        let add = |hash: u64, byte: u8| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        sizes.chain(self.rgb.iter().copied()).fold(0xcbf2_9ce4_8422_2325, add)
    }
}

fn rounded(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// For every pixel of a side that goes from `from` to `to` pixels: the first pixel it is made of, and the weights of
/// that one and the next ones.
fn resampling(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let cubic = |x: f64| match x.abs() {
        x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
        x if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
        _ => 0.0,
    };
    let scale = from as f64 / to as f64;
    let spread = scale.max(1.0);
    let of_pixel = |i: usize| {
        let center = (i as f64 + 0.5) * scale;
        let first = (center - 2.0 * spread + 0.5).floor().max(0.0) as usize;
        let end = ((center + 2.0 * spread + 0.5).floor() as usize).min(from);
        let weights: Vec<f64> = (first..end).map(|j| cubic((j as f64 - center + 0.5) / spread)).collect();
        let sum: f64 = weights.iter().sum();
        let normal = |w: f64| (if sum == 0.0 { w } else { w / sum }) as f32;
        (first, weights.into_iter().map(normal).collect())
    };
    (0..to).map(of_pixel).collect()
}

/// An image as a model's encoder takes it.
#[derive(Clone, PartialEq)]
pub struct Prepared {
    pub width: usize,
    pub height: usize,
    /// All red values, then the green and the blue ones, normalized.
    pub pixels: Vec<f32>,
    /// The tokens it becomes, which are read row by row.
    pub columns: usize,
    pub rows: usize,
    /// The same for images that give the same tokens.
    pub hash: u64,
}

impl Prepared {
    pub fn tokens(&self) -> usize {
        self.columns * self.rows
    }
}

impl fmt::Debug for Prepared {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Prepared({} x {}, {:016x})", self.width, self.height, self.hash)
    }
}

/// The part of a model's image encoder that needs no GPU.
pub trait ImageReader: Send + Sync {
    /// The token that stands for an image in a prompt.
    fn placeholder(&self) -> u32;

    fn prepare(&self, image: &Image) -> Prepared;
}

/// An image among the tokens of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// The first of its tokens. They are placeholders, as many as it has.
    pub first: usize,
    pub image: Arc<Prepared>,
}

/// What a model reads: tokens and the images among them, in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Input {
    pub tokens: Vec<u32>,
    pub images: Vec<Placed>,
}

impl From<Vec<u32>> for Input {
    fn from(tokens: Vec<u32>) -> Self {
        Self { tokens, images: Vec::new() }
    }
}

impl From<&[u32]> for Input {
    fn from(tokens: &[u32]) -> Self {
        tokens.to_vec().into()
    }
}

impl Input {
    /// The tokens of a prompt, with its images decoded.
    pub fn read(prompt: &Prompt, tokenizer: &Tokenizer, reader: Option<&dyn ImageReader>) -> Result<Self> {
        let tokens = prompt.tokens(tokenizer)?;
        if prompt.images.is_empty() {
            return Ok(tokens.into());
        }
        let reader = reader.context("for images the model has to be loaded with its image encoder (--images)")?;
        let prepare = |file: &Arc<[u8]>| Ok(Arc::new(reader.prepare(&Image::decode(file)?)));
        Self::place(&tokens, reader.placeholder(), prompt.images.iter().map(prepare).collect::<Result<_>>()?)
    }

    /// Give every image as many placeholders as it has tokens, where there is one now.
    fn place(tokens: &[u32], placeholder: u32, images: Vec<Arc<Prepared>>) -> Result<Self> {
        let places = tokens.iter().filter(|&&t| t == placeholder).count();
        ensure!(places == images.len(), "{} images for {places} places in the prompt", images.len());
        let mut images = images.into_iter();
        let mut input = Self::default();
        for &token in tokens {
            if token != placeholder {
                input.tokens.push(token);
                continue;
            }
            let image = images.next().expect("counted above");
            let first = input.tokens.len();
            input.tokens.resize(first + image.tokens(), placeholder);
            input.images.push(Placed { first, image });
        }
        Ok(input)
    }

    /// Add what comes after.
    pub fn extend(&mut self, more: Self) {
        let n = self.tokens.len();
        self.tokens.extend(more.tokens);
        self.images.extend(more.images.into_iter().map(|p| Placed { first: n + p.first, ..p }));
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files() {
        // two pixels, one row
        let ppm = b"P6 2 1 255\n\x01\x02\x03\xff\x00\x80";
        let image = Image::decode(ppm).unwrap();
        assert_eq!(image, Image { width: 2, height: 1, rgb: vec![1, 2, 3, 255, 0, 128] });
        assert!(Image::decode(b"P6 100000 100000 255\n").is_err());
        assert!(Image::decode(b"not an image").is_err());
        assert!(Image::decode(b"").is_err());
    }

    #[test]
    fn sizes() {
        let rgb = |f: &dyn Fn(usize, usize) -> u8, w: usize, h: usize| Image {
            width: w,
            height: h,
            rgb: (0..w * h).flat_map(|i| [f(i % w, i / w), 7, 255]).collect(),
        };
        // a ramp stays one, away from the borders
        let ramp = rgb(&|x, y| (2 * x + y) as u8, 64, 48);
        let half = ramp.resized(32, 24);
        assert_eq!((half.width, half.height, half.rgb.len()), (32, 24, 3 * 32 * 24));
        for (x, y) in [(4, 4), (16, 12), (27, 19)] {
            let at = 3 * (y * 32 + x);
            let want = 2.0 * (2.0 * x as f32 + 0.5) + 2.0 * y as f32 + 0.5;
            assert!((f32::from(half.rgb[at]) - want).abs() <= 1.0, "{x}, {y}: {} for {want}", half.rgb[at]);
            assert_eq!(half.rgb[at + 1..at + 3], [7, 255]);
        }
        assert_eq!(rgb(&|_, _| 90, 5, 9).resized(40, 3), rgb(&|_, _| 90, 40, 3));
        for (first, weights) in resampling(100, 33) {
            assert!(first + weights.len() <= 100 && (weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn places() {
        let image = |columns, rows| {
            Arc::new(Prepared { width: 0, height: 0, pixels: Vec::new(), columns, rows, hash: columns as u64 })
        };
        let mut input = Input::place(&[1, 9, 2, 9], 9, vec![image(2, 2), image(3, 1)]).unwrap();
        assert_eq!(input.tokens, [1, 9, 9, 9, 9, 2, 9, 9, 9]);
        input.extend(Input::place(&[4, 9], 9, vec![image(1, 1)]).unwrap());
        assert_eq!(input.images.iter().map(|p| (p.first, p.image.hash)).collect::<Vec<_>>(), [(1, 2), (6, 3), (10, 1)]);
        assert!(Input::place(&[1, 9], 9, Vec::new()).is_err());
    }
}
