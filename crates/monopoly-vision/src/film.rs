//! From videos to what an encoder takes: some of the frames, and when they are shown.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use monopoly_core::Tokenizer;
use monopoly_runtime::{Cut, Film, Image, ImageReader, Parts, Prepared, Sound, SoundReader};

use crate::{Listener, Reader};

/// Frames that are looked at for each second, where the number depends on the length.
const PER_SECOND: f64 = 2.0;
/// Fewest and most pixels of all frames together, for `Frames::Together`.
const PIXELS: (usize, usize) = (4096, 25_165_824);
/// Frames that are made smaller at once.
const AT_ONCE: usize = 16;

/// How an encoder takes videos.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Filming {
    pub pick: Pick,
    /// Most frames that are looked at.
    pub most: usize,
    /// Two frames become one image.
    pub pairs: bool,
    pub frames: Frames,
    /// The outputs for so many patches along each side of a square become their mean, and a token is made of as many
    /// of them as it is of patches in an image.
    pub pool: usize,
}

/// Which frames are looked at.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pick {
    /// As many as there can be, at the same distances from the first one on.
    Steps,
    /// From the first to the last one, four at least, and those that are nearest to equal distances.
    Nearest,
    /// The same with an even number of them, two at least, and those right before.
    Before,
}

/// The size of the frames.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Frames {
    /// All of them share a number of pixels.
    Together,
    /// Its shape is kept as well as it goes, with at most so many tokens.
    Shape(usize),
    /// The same, and small ones become larger.
    Filled(usize),
}

impl Pick {
    /// The numbers of the frames to look at.
    fn numbers(self, frames: usize, rate: f64, most: usize) -> Vec<usize> {
        let last = frames - 1;
        let mut numbers: Vec<usize> = match self {
            Self::Steps => {
                let n = most.min(frames);
                (0..n).map(|i| i * frames / n).collect()
            }
            Self::Nearest => {
                let n = ((frames as f64 / rate * PER_SECOND) as usize).clamp(4, most).min(frames);
                let step = last as f64 / (n - 1).max(1) as f64;
                (0..n).map(|i| (i as f64 * step).round_ties_even() as usize).collect()
            }
            Self::Before => {
                let n = ((frames as f64 * PER_SECOND / rate) as usize).min(most.min(frames));
                let n = (n / 2 * 2).max(2).min(frames);
                // as torch.linspace does it: each half from its own end, in f32
                let step = last as f32 / (n - 1).max(1) as f32;
                let from_end = |i: usize| (-step).mul_add((n - 1 - i) as f32, last as f32);
                let number = |i: usize| if i < n / 2 { i as f32 * step } else { from_end(i) };
                (0..n).map(|i| number(i) as usize).collect()
            }
        };
        numbers.dedup();
        numbers
    }
}

impl Reader {
    /// The frames of a video that the model gets, or pairs of them, with the times of the first and the last of each
    /// in seconds.
    fn frames(&self, film: &Film) -> Result<Vec<([f64; 2], Prepared)>> {
        let how = self.filming.context("this model does not take videos")?;
        let numbers = how.pick.numbers(film.frames, film.rate, how.most);
        let (mut size, mut waiting, mut ready) = (None, Vec::new(), Vec::with_capacity(numbers.len()));
        film.show(&numbers, self.stored, &mut |image| {
            size.get_or_insert_with(|| self.frame_size(how, image.width, image.height, numbers.len()));
            waiting.push(image);
            if waiting.len() == AT_ONCE {
                ready.extend(self.sized(&std::mem::take(&mut waiting), size, how.pool));
            }
            Ok(())
        })?;
        ready.extend(self.sized(&waiting, size, how.pool));
        let time = |number: usize| number as f64 / film.rate;
        if !how.pairs {
            return Ok(numbers.iter().map(|&number| [time(number); 2]).zip(ready).collect());
        }
        let times = numbers.chunks(2).map(|pair| [pair[0], pair[pair.len() - 1]].map(time));
        let mut ready = ready.into_iter();
        // the last one of an odd number is an image
        let pair = |times| Some((times, together(ready.next()?, ready.next())));
        Ok(times.map_while(pair).collect())
    }

    /// Images in the size of a video's frames.
    fn sized(&self, images: &[Image], size: Option<(usize, usize)>, pool: usize) -> Vec<Prepared> {
        let Some((width, height)) = size else { return Vec::new() };
        let sized = |image: &Image| {
            let prepared = self.normalized(&self.resize(image, width, height));
            Prepared { columns: prepared.columns / pool, rows: prepared.rows / pool, breaks: false, ..prepared }
        };
        std::thread::scope(|scope| {
            let workers: Vec<_> = images.iter().map(|image| scope.spawn(move || sized(image))).collect();
            workers.into_iter().map(|worker| worker.join().expect("resizing a frame panicked")).collect()
        })
    }

    fn frame_size(&self, how: Filming, width: usize, height: usize, n: usize) -> (usize, usize) {
        let side = self.side * how.pool;
        match how.frames {
            Frames::Together => {
                let (w, h) = shared_size(width, height, n, side);
                // a short video has room for frames that are larger than any image
                if w * h > self.tokens.1 * side * side { self.by_sides(width, height, true) } else { (w, h) }
            }
            Frames::Shape(most) => Self { side, tokens: (1, most), ..self.clone() }.by_shape(width, height),
            Frames::Filled(most) => {
                let scale = ((most * side * side) as f64 / (width * height) as f64).sqrt();
                let below = |v: usize| (v as f64 * scale / side as f64).floor() as usize;
                let (w, h) = match (below(width), below(height)) {
                    (0, _) => (1, (height / width).min(most)),
                    (_, 0) => ((width / height).min(most), 1),
                    size => size,
                };
                (w * side, h * side)
            }
        }
    }
}

/// The size of each of `n` frames that share `PIXELS`, as the Qwen models' own code computes it.
fn shared_size(width: usize, height: usize, n: usize, side: usize) -> (usize, usize) {
    let (mut w, mut h) = (width as f64, height as f64);
    let (step, n) = (side as f64, n as f64);
    if w < step || h < step {
        let scale = (step / h).max(step / w);
        (w, h) = ((w * scale).trunc(), (h * scale).trunc());
    }
    let whole = |v: f64, round: fn(f64) -> f64| round(v / step) as usize * side;
    let pixels = |w: usize, h: usize| (n / 2.0).round_ties_even() as usize * 2 * w * h;
    let size = [w, h].map(|v| whole(v, f64::round_ties_even));
    let size = if pixels(size[0], size[1]) > PIXELS.1 {
        let scale = (n * h * w / PIXELS.1 as f64).sqrt();
        [w, h].map(|v| whole(v / scale, f64::floor))
    } else if pixels(size[0], size[1]) < PIXELS.0 {
        let scale = (PIXELS.0 as f64 / (n * h * w)).sqrt();
        [w, h].map(|v| whole(v * scale, f64::ceil))
    } else {
        size
    };
    (size[0].max(side), size[1].max(side))
}

/// Two frames as one image.
fn together(mut first: Prepared, second: Option<Prepared>) -> Prepared {
    if let Some(second) = second {
        first.pixels.extend(second.pixels);
        first.hash = first.hash.rotate_left(17) ^ second.hash;
    }
    first
}

/// What is written around the frames of a video.
#[derive(Clone, Copy)]
pub struct Words {
    /// Before each image: how many there were before, and when its first and its last frame are shown, in seconds.
    pub before: fn(usize, [f64; 2]) -> String,
    /// After each.
    pub after: &'static str,
}

/// How a model takes images, and videos with words around their frames.
#[derive(Clone)]
pub struct Viewer {
    reader: Reader,
    tokenizer: Arc<Tokenizer>,
    words: Words,
    /// The model hears the sound of a video.
    listener: Option<Listener>,
}

impl Viewer {
    pub fn new(reader: Reader, tokenizer: Arc<Tokenizer>, words: Words) -> Self {
        Self { reader, tokenizer, words, listener: None }
    }

    /// It looks at no more frames of a video than that.
    pub fn at_most(mut self, frames: usize) -> Self {
        if let Some(how) = &mut self.reader.filming {
            how.most = how.most.min(frames);
        }
        self
    }

    /// It takes frames as they are stored, even if their pixels are not square.
    pub fn as_stored(mut self) -> Self {
        self.reader.stored = true;
        self
    }

    /// It hears the sound of videos with this too.
    pub fn hearing(self, listener: Listener) -> Self {
        Self { listener: Some(listener), ..self }
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
    }
}

impl ImageReader for Viewer {
    fn placeholder(&self) -> u32 {
        self.reader.placeholder()
    }

    fn prepare(&self, image: &Image) -> Prepared {
        self.reader.prepare(image)
    }

    fn films(&self) -> bool {
        self.reader.films()
    }

    fn film(&self, film: &Film) -> Result<Parts> {
        let frames = self.reader.frames(film)?;
        let mut pieces = Vec::new();
        if let Some(listener) = &self.listener && let Some(sound) = film.sound()? {
            let starts: Vec<f64> = frames.iter().skip(1).map(|(times, _)| times[0]).collect();
            let mut whole = listener.parts(&sound);
            ensure!(whole.len() == 1, "a sound in {} parts for a video", whole.len());
            pieces = cut(whole.remove(0), sound.samples.len(), listener.samples_per_token(), &starts);
        }
        let mut pieces = pieces.into_iter();
        let (mut parts, mut text) = (Vec::new(), String::new());
        for (i, (times, image)) in frames.into_iter().enumerate() {
            text += &(self.words.before)(i, times);
            parts.push((self.tokenizer.encode_prompt(&text, &[])?, image));
            text = self.words.after.to_owned();
            if let Some(Some(piece)) = pieces.next() {
                parts.push((self.tokenizer.encode_prompt(&text, &[])?, piece));
                text.clear();
            }
        }
        Ok(Parts { parts, after: self.tokenizer.encode_prompt(&text, &[])? })
    }
}

/// The tokens of a sound of `n` samples, which is encoded as a whole, cut at these times in seconds. A piece can be too
/// short for a token of `per_token` samples.
fn cut(whole: Prepared, n: usize, per_token: usize, times: &[f64]) -> Vec<Option<Prepared>> {
    let tokens = whole.columns;
    let whole = Arc::new(whole);
    let samples = |time: &f64| ((time * Sound::RATE as f64).round_ties_even() as usize).min(n);
    // the pieces after the end of the sound are empty, and the last one with something in it has all of the rest
    let mut ends: Vec<usize> = times.iter().map(samples).take_while(|&end| end < n).collect();
    ends.push(n);
    let last = ends.len() - 1;
    let mut first = 0;
    let piece = |(i, end): (usize, usize)| {
        let end = (end as f64 / per_token as f64).round_ties_even() as usize;
        let end = if i == last { tokens } else { end.clamp(first, tokens) };
        let part = Prepared {
            columns: end - first,
            rows: 1,
            sound: true,
            hash: whole.hash.wrapping_add((first << 32 | end) as u64),
            cut: Some(Cut { whole: whole.clone(), first }),
            ..Prepared::default()
        };
        first = end;
        (part.columns > 0).then_some(part)
    };
    ends.into_iter().enumerate().map(piece).collect()
}

impl Reader {
    /// The frames alone, for models that write nothing between them.
    pub(crate) fn bare(&self, film: &Film) -> Result<Parts> {
        let parts = self.frames(film)?.into_iter().map(|(_, image)| (Vec::new(), image)).collect();
        Ok(Parts { parts, after: Vec::new() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tests::READER;

    #[test]
    fn picked() {
        assert_eq!(Pick::Steps.numbers(100, 30.0, 32)[..4], [0, 3, 6, 9]);
        assert_eq!(Pick::Steps.numbers(3, 30.0, 32), [0, 1, 2]);
        // ten seconds
        let numbers = Pick::Nearest.numbers(240, 24.0, 768);
        assert_eq!((numbers.len(), &numbers[..4], numbers[19]), (20, &[0, 13, 25, 38][..], 239));
        assert_eq!(Pick::Nearest.numbers(3, 24.0, 768), [0, 1, 2]);
        assert_eq!(Pick::Nearest.numbers(1, 24.0, 768), [0]);
        let numbers = Pick::Before.numbers(240, 24.0, 600);
        assert_eq!((numbers.len(), &numbers[..4], numbers[19]), (20, &[0, 12, 25, 37][..], 239));
        assert_eq!(Pick::Before.numbers(5, 24.0, 600), [0, 4]);
        assert_eq!(Pick::Before.numbers(1, 24.0, 600), [0]);
        for pick in [Pick::Steps, Pick::Nearest, Pick::Before] {
            for frames in [1, 2, 7, 100, 5000, 100_003] {
                let numbers = pick.numbers(frames, 29.97, 96);
                assert!(numbers.is_sorted_by(|a, b| a < b) && numbers.len() <= 96, "{frames}: {numbers:?}");
                assert!(numbers[0] == 0 && numbers[numbers.len() - 1] < frames);
            }
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(shared_size(1920, 1080, 4, 32), (1920, 1088));
        // 120 frames of 209715 pixels at most
        assert_eq!(shared_size(1920, 1080, 120, 32), (608, 320));
        assert_eq!(shared_size(20, 10, 4, 32), (64, 32));
        let sizes = |how: Frames, pool: usize, width: usize, height: usize| {
            let reader = Reader { tokens: (8, 2116), ..READER };
            let how = Filming { pick: Pick::Nearest, most: 768, pairs: true, frames: how, pool };
            let (w, h) = reader.frame_size(how, width, height, 4);
            assert!(w % (32 * pool) == 0 && h % (32 * pool) == 0);
            (w / (32 * pool), h / (32 * pool))
        };
        // no larger than an image can be
        assert_eq!(sizes(Frames::Together, 1, 3840, 2160), (61, 34));
        assert_eq!(sizes(Frames::Shape(256), 2, 1920, 1080), (21, 12));
        assert_eq!(sizes(Frames::Filled(70), 1, 1920, 1080), (11, 6));
        assert_eq!(sizes(Frames::Filled(70), 1, 64, 36), (11, 6));
        assert_eq!(sizes(Frames::Filled(70), 1, 9000, 10), (70, 1));
        assert_eq!(sizes(Frames::Filled(70), 1, 10, 9000), (1, 70));
    }

    #[test]
    fn sound_in_pieces() {
        let whole = |columns| Prepared { columns, rows: 1, sound: true, hash: 5, ..Prepared::default() };
        let pieces = |seconds: f64, times: &[f64]| -> Vec<Option<(usize, usize)>> {
            let n = (seconds * 16000.0) as usize;
            let pieces = cut(whole(n.div_ceil(1280)), n, 1280, times);
            pieces.iter().map(|p| p.as_ref().map(|p| (p.cut.as_ref().unwrap().first, p.columns))).collect()
        };
        assert_eq!(pieces(3.0, &[1.0, 2.0]), [Some((0, 12)), Some((12, 13)), Some((25, 13))]);
        // the last one with something in it has the rest
        assert_eq!(pieces(1.5, &[1.0, 2.0, 3.0]), [Some((0, 12)), Some((12, 7))]);
        assert_eq!(pieces(1.0, &[0.01, 0.5]), [None, Some((0, 6)), Some((6, 7))]);
        assert_eq!(pieces(1.0, &[]), [Some((0, 13))]);
    }

    #[test]
    fn films() {
        let mut file = b"YUV4MPEG2 W64 H32 F2:1 Ip A1:1 Cmono\n".to_vec();
        for i in 0..5u8 {
            file.extend(b"FRAME\n");
            file.resize(file.len() + 64 * 32, 50 * i);
        }
        let film = match Film::open(file.into()) {
            Err(e) if e.to_string().contains("not installed") => return eprintln!("skipped: {e}"),
            film => film.unwrap(),
        };
        let filming = Filming { pick: Pick::Nearest, most: 768, pairs: true, frames: Frames::Together, pool: 1 };
        let reader = Reader { filming: Some(filming), ..READER };
        let frames = reader.frames(&film).unwrap();
        assert_eq!(frames.iter().map(|(times, _)| *times).collect::<Vec<_>>(), [[0.0, 0.5], [1.0, 1.5], [2.0; 2]]);
        let size = 3 * 64 * 32;
        for (i, (_, pair)) in frames.iter().enumerate() {
            assert_eq!((pair.columns, pair.rows, pair.pixels.len()), (2, 1, if i < 2 { 2 * size } else { size }));
            for (frame, pixels) in pair.pixels.chunks(size).enumerate() {
                let want = (50 * (2 * i + frame)) as f32 / 255.0 * 2.0 - 1.0;
                assert!(pixels.iter().all(|v| (v - want).abs() < 0.01), "{} for {want}", pixels[0]);
            }
        }
        let alone = Filming { pick: Pick::Steps, most: 2, pairs: false, frames: Frames::Filled(8), pool: 1 };
        let frames = Reader { filming: Some(alone), ..READER }.frames(&film).unwrap();
        assert_eq!(frames.iter().map(|(times, _)| times[0]).collect::<Vec<_>>(), [0.0, 1.0]);
        assert_eq!((frames[0].1.width, frames[0].1.height), (128, 64));
        assert!(READER.frames(&film).unwrap_err().to_string().contains("does not take videos"));
    }
}
