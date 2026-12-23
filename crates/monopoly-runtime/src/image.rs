//! Images, sounds and videos in prompts.

use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use image::ImageReader as FileReader;
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Media, MediaFile, Prompt};

use crate::{Answer, Film, Sound, SoundReader};

/// Most pixels of an image that is taken.
const PIXELS: usize = 64 << 20;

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
        Self::check_size(width as usize, height as usize)?;
        let rgb = open()?.decode().context("decoding an image")?.to_rgb8();
        Ok(Self { width: rgb.width() as usize, height: rgb.height() as usize, rgb: rgb.into_raw() })
    }

    pub(crate) fn check_size(width: usize, height: usize) -> Result<()> {
        let pixels = width.saturating_mul(height);
        ensure!(pixels > 0, "an empty image");
        ensure!(pixels <= PIXELS, "an image of {width} x {height} pixels; {} million are the most", PIXELS >> 20);
        Ok(())
    }

    /// The image in another size, smoothed when it gets smaller, as Pillow does it.
    pub fn resized(&self, width: usize, height: usize, filter: Filter) -> Self {
        if (self.width, self.height) == (width, height) {
            return self.clone();
        }
        let mut wide = Vec::with_capacity(3 * width * self.height);
        let columns = resampling(self.width, width, filter);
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
        for (first, weights) in &resampling(self.height, height, filter) {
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

/// What a pixel of an image in another size is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Linear,
    Cubic,
    Lanczos,
}

impl Filter {
    /// How many pixels away it reaches.
    fn reach(self) -> f64 {
        match self {
            Self::Linear => 1.0,
            Self::Cubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    /// The weight of a pixel at a distance.
    fn weight(self, x: f64) -> f64 {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
        match (self, x.abs()) {
            (_, x) if x >= self.reach() => 0.0,
            (Self::Linear, x) => 1.0 - x,
            (Self::Cubic, x) if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
            (Self::Cubic, x) => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
            (Self::Lanczos, x) => sinc(x) * sinc(x / 3.0),
        }
    }
}

/// For every pixel of a side that goes from `from` to `to` pixels: the first pixel it is made of, and the weights of
/// that one and the next ones.
fn resampling(from: usize, to: usize, filter: Filter) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f64 / to as f64;
    let spread = scale.max(1.0);
    let reach = filter.reach() * spread;
    let of_pixel = |i: usize| {
        let center = (i as f64 + 0.5) * scale;
        let first = (center - reach + 0.5).floor().max(0.0) as usize;
        let end = ((center + reach + 0.5).floor() as usize).min(from);
        let weights: Vec<f64> = (first..end).map(|j| filter.weight((j as f64 - center + 0.5) / spread)).collect();
        let sum: f64 = weights.iter().sum();
        let normal = |w: f64| (if sum == 0.0 { w } else { w / sum }) as f32;
        (first, weights.into_iter().map(normal).collect())
    };
    (0..to).map(of_pixel).collect()
}

fn tokens(columns: usize, rows: usize, breaks: bool) -> usize {
    columns * rows + if breaks { rows.saturating_sub(1) } else { 0 }
}

/// An image, two frames of a video that become one, or a part of a sound, as a model's encoder takes it.
#[derive(Clone, Default, PartialEq)]
pub struct Prepared {
    pub width: usize,
    pub height: usize,
    /// All red values, then the green and the blue ones, normalized. Then those of the second frame, if there is one.
    pub pixels: Vec<f32>,
    /// The tokens it becomes, which are read row by row. For a video each can be made of more pixels than for an image.
    pub columns: usize,
    pub rows: usize,
    /// One more token follows each row but the last.
    pub breaks: bool,
    /// It is a part of a sound: `width` rows of `height` values that follow each other, which become `columns` tokens.
    pub sound: bool,
    /// It is speech of the model: the codes of `columns` frames, one after the other. It counts as a sound too.
    pub codes: Vec<u16>,
    /// The same for images that give the same tokens.
    pub hash: u64,
    /// It is only some of the tokens of another one, which has the pixels.
    pub cut: Option<Cut>,
}

/// Some of the tokens of a sound that is encoded as a whole: `columns` of them.
#[derive(Clone, PartialEq)]
pub struct Cut {
    pub whole: Arc<Prepared>,
    /// How many tokens come before.
    pub first: usize,
}

impl Prepared {
    pub fn tokens(&self) -> usize {
        tokens(self.columns, self.rows, self.breaks)
    }
}

impl fmt::Debug for Prepared {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Self { width, height, columns, rows, hash, .. } = self;
        write!(f, "Prepared({width} x {height} for {columns} x {rows}, {hash:016x})")
    }
}

/// The part of a model's image encoder that needs no GPU.
pub trait ImageReader: Send + Sync {
    /// The token that stands for an image in a prompt.
    fn placeholder(&self) -> u32;

    fn prepare(&self, image: &Image) -> Prepared;

    /// What stands for an image in a prompt, each part after some tokens: the image, unless it is read in parts.
    fn parts(&self, image: &Image) -> Vec<(Vec<u32>, Prepared)> {
        vec![(Vec::new(), self.prepare(image))]
    }

    /// Whether the model takes videos.
    fn films(&self) -> bool {
        false
    }

    /// What stands for a video in a prompt, in place of one placeholder.
    fn film(&self, _film: &Film) -> Result<Parts> {
        bail!("this model does not take videos")
    }
}

/// What takes the place of an image, a sound or a video in a prompt.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    /// Each comes after some tokens.
    pub parts: Vec<(Vec<u32>, Prepared)>,
    /// What comes after the last.
    pub after: Vec<u32>,
}

const NO_IMAGES: &str = "for images the model has to be loaded with its image encoder (--images)";
const NO_SOUNDS: &str = "for sounds a model is needed that can hear, loaded with its encoder (--images)";

const NO_SPEECH: &str = "for speech a model is needed that can speak, loaded with its voice (--images)";

/// How a model takes images and videos, and sounds, if it does.
#[derive(Clone, Copy, Default)]
pub struct Readers<'a> {
    pub images: Option<&'a dyn ImageReader>,
    pub sounds: Option<&'a dyn SoundReader>,
    /// The token that stands for a moment of the model's own speech.
    pub speech: Option<u32>,
}

impl<'a, R: ImageReader> From<Option<&'a R>> for Readers<'a> {
    fn from(images: Option<&'a R>) -> Self {
        Self { images: images.map(|reader| reader as _), ..Self::default() }
    }
}

/// An image among the tokens of a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// The first of its tokens. They are placeholders, as many as it has.
    pub first: usize,
    pub image: Arc<Prepared>,
}

/// An image in the context of a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Its first position; it takes one for each token.
    pub first: usize,
    pub columns: usize,
    pub rows: usize,
    pub breaks: bool,
    pub sound: bool,
    /// The sound is the model's own speech.
    pub spoken: bool,
    pub hash: u64,
}

impl Span {
    pub fn end(&self) -> usize {
        self.first + tokens(self.columns, self.rows, self.breaks)
    }
}

/// The embeddings of the tokens of an image or a sound.
pub struct ImageRows {
    /// The position of the first.
    pub first: usize,
    /// They are of a sound.
    pub sound: bool,
    pub values: Vec<f32>,
}

impl ImageRows {
    /// The position after the last, for embeddings of `width` values.
    pub fn end(&self, width: usize) -> usize {
        self.first + self.values.len() / width
    }

    /// The embeddings, of `width` values each, that belong to the `n` positions from `start` on, and how many
    /// positions after `start` they begin.
    pub fn within(&self, start: usize, n: usize, width: usize) -> Option<(usize, &[f32])> {
        let from = start.max(self.first);
        let to = (start + n).min(self.end(width));
        (from < to).then(|| (from - start, &self.values[(from - self.first) * width..(to - self.first) * width]))
    }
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
    /// The tokens of a prompt, with its images, sounds and videos decoded.
    pub fn read(prompt: &Prompt, tokenizer: &Tokenizer, readers: Readers) -> Result<Self> {
        Self::with_media(prompt.tokens(tokenizer)?, &prompt.media, readers)
    }

    /// Tokens with an image, a sound or a video for each of their placeholders, in order.
    pub fn with_media(tokens: Vec<u32>, media: &[MediaFile], readers: Readers) -> Result<Self> {
        if media.is_empty() {
            return Ok(tokens.into());
        }
        let prepare = |file: &MediaFile| -> Result<(u32, Parts)> {
            let mut parts = Parts::default();
            if file.kind == Media::Speech {
                return Ok((readers.speech.context(NO_SPEECH)?, Answer::from_bytes(&file.data)?.parts()));
            }
            if file.kind == Media::Sound {
                let reader = readers.sounds.context(NO_SOUNDS)?;
                let sound = reader.parts(&Sound::decode(&file.data)?);
                parts.parts = sound.into_iter().map(|part| (Vec::new(), part)).collect();
                return Ok((reader.placeholder(), parts));
            }
            let reader = readers.images.context(NO_IMAGES)?;
            match file.kind {
                Media::Video => parts = reader.film(&Film::open(file.data.clone())?)?,
                _ => parts.parts = reader.parts(&Image::decode(&file.data)?),
            }
            Ok((reader.placeholder(), parts))
        };
        let sound = readers.sounds.map(|reader| reader.placeholder());
        Self::place(&tokens, media.iter().map(prepare).collect::<Result<_>>()?, sound)
    }

    /// Give every part of an image, a sound or a video as many of its placeholder as it has tokens, where there is one
    /// for all of it now. `sounds`: the placeholder of the sounds in videos.
    fn place(tokens: &[u32], media: Vec<(u32, Parts)>, sounds: Option<u32>) -> Result<Self> {
        let mut media = media.into_iter().peekable();
        let mut input = Self::default();
        for &token in tokens {
            let Some((placeholder, parts)) = media.next_if(|(placeholder, _)| *placeholder == token) else {
                input.tokens.push(token);
                continue;
            };
            for (before, image) in parts.parts {
                input.tokens.extend(before);
                let first = input.tokens.len();
                let heard = image.sound && image.codes.is_empty();
                let token = if heard { sounds.unwrap_or(placeholder) } else { placeholder };
                input.tokens.resize(first + image.tokens(), token);
                input.images.push(Placed { first, image: Arc::new(image) });
            }
            input.tokens.extend(parts.after);
        }
        ensure!(media.next().is_none(), "an image, a sound or a video has no place in the prompt");
        Ok(input)
    }

    /// Add what comes after.
    pub fn extend(&mut self, more: Self) {
        let n = self.tokens.len();
        self.tokens.extend(more.tokens);
        self.images.extend(more.images.into_iter().map(|p| Placed { first: n + p.first, ..p }));
    }

    /// Its first `n` tokens, which end between two images.
    pub fn first(&self, n: usize) -> Self {
        let images = self.images.iter().filter(|p| p.first < n).cloned().collect();
        Self { tokens: self.tokens[..n].to_vec(), images }
    }

    /// Where its images are.
    pub fn spans(&self) -> impl Iterator<Item = Span> {
        self.images.iter().map(|&Placed { first, ref image }| Span {
            first,
            columns: image.columns,
            rows: image.rows,
            breaks: image.breaks,
            sound: image.sound,
            spoken: !image.codes.is_empty(),
            hash: image.hash,
        })
    }

    /// Whether it starts with these tokens. `images` are those among them; some can be past the last token.
    pub fn starts_with(&self, tokens: &[u32], images: &[Span]) -> bool {
        // the tokens of all images are the same
        let known = images.iter().copied().filter(|image| image.first < tokens.len());
        self.tokens.starts_with(tokens) && known.eq(self.spans().filter(|image| image.first < tokens.len()))
    }

    /// Whether the images and sounds are where it says, and the model takes them.
    pub fn check_images(&self, readers: Readers) -> Result<()> {
        let mut end = 0;
        for image in self.spans() {
            let placeholder = match (image.sound, image.spoken) {
                (_, true) => readers.speech.context(NO_SPEECH)?,
                (true, _) => readers.sounds.context(NO_SOUNDS)?.placeholder(),
                (false, _) => readers.images.context(NO_IMAGES)?.placeholder(),
            };
            let tokens = self.tokens.get(image.first..image.end());
            let placeholders = |tokens: &[u32]| tokens.iter().all(|&t| t == placeholder);
            let ok = image.first >= end && image.end() > image.first && tokens.is_some_and(placeholders);
            ensure!(ok, "there are no places for the image or sound at token {}", image.first);
            end = image.end();
        }
        Ok(())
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
        let half = ramp.resized(32, 24, Filter::Cubic);
        assert_eq!((half.width, half.height, half.rgb.len()), (32, 24, 3 * 32 * 24));
        for (x, y) in [(4, 4), (16, 12), (27, 19)] {
            let at = 3 * (y * 32 + x);
            let want = 2.0 * (2.0 * x as f32 + 0.5) + 2.0 * y as f32 + 0.5;
            assert!((f32::from(half.rgb[at]) - want).abs() <= 1.0, "{x}, {y}: {} for {want}", half.rgb[at]);
            assert_eq!(half.rgb[at + 1..at + 3], [7, 255]);
        }
        for filter in [Filter::Linear, Filter::Cubic, Filter::Lanczos] {
            assert_eq!(rgb(&|_, _| 90, 5, 9).resized(40, 3, filter), rgb(&|_, _| 90, 40, 3));
            for (first, weights) in resampling(100, 33, filter) {
                assert!(first + weights.len() <= 100 && (weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn places() {
        let part = |columns, rows| {
            let hash = columns as u64;
            Prepared { columns, rows, hash, ..Prepared::default() }
        };
        let image = |columns, rows| (9, Parts { parts: vec![(Vec::new(), part(columns, rows))], after: Vec::new() });
        let mut input = Input::place(&[1, 9, 2, 9], vec![image(2, 2), image(3, 1)], None).unwrap();
        assert_eq!(input.tokens, [1, 9, 9, 9, 9, 2, 9, 9, 9]);
        input.extend(Input::place(&[4, 9], vec![image(1, 1)], None).unwrap());
        assert_eq!(input.images.iter().map(|p| (p.first, p.image.hash)).collect::<Vec<_>>(), [(1, 2), (6, 3), (10, 1)]);
        assert!(Input::place(&[1, 9], vec![image(1, 1), image(1, 1)], None).is_err());
        let heard = Prepared { sound: true, ..part(2, 1) };
        let tiled = vec![(vec![5], part(1, 2)), (vec![6, 7], part(1, 1)), (Vec::new(), heard)];
        let tiled = Input::place(&[1, 9, 2], vec![(9, Parts { parts: tiled, after: vec![4] })], Some(8)).unwrap();
        assert_eq!(tiled.tokens, [1, 5, 9, 9, 6, 7, 9, 8, 8, 4, 2]);
        assert_eq!(tiled.images.iter().map(|p| p.first).collect::<Vec<_>>(), [2, 6, 7]);

        let spans: Vec<Span> = input.spans().collect();
        assert!(input.starts_with(&input.tokens[..8], &spans[..2]) && input.starts_with(&input.tokens[..1], &spans));
        assert!(!input.starts_with(&input.tokens[..8], &spans[..1]) && !input.starts_with(&[1, 9, 3], &spans));
        let other = [Span { hash: 7, ..spans[0] }];
        assert!(!input.starts_with(&input.tokens[..3], &other) && input.starts_with(&input.tokens[..1], &other));

        let rows = ImageRows { first: 10, sound: false, values: (0..12).map(|i| i as f32).collect() };
        assert_eq!(rows.within(0, 10, 3), None);
        assert_eq!(rows.within(8, 4, 3), Some((2, &rows.values[..6])));
        assert_eq!(rows.within(12, 9, 3), Some((0, &rows.values[6..])));
        assert_eq!(rows.within(14, 9, 3), None);
    }
}
