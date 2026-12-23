//! From pixels to what an encoder takes.

use anyhow::Result;
use monopoly_runtime::{Film, Filter, Image, ImageReader, Parts, Prepared};

use crate::film::Filming;
use crate::tiles::Tiling;

/// How images are prepared for an encoder.
#[derive(Clone, Debug)]
pub struct Reader {
    pub(crate) placeholder: u32,
    /// Pixels along a side of a token.
    pub(crate) side: usize,
    pub(crate) size: Size,
    /// An image is resized to have at least and at most so many tokens.
    pub(crate) tokens: (usize, usize),
    pub(crate) resize: Resize,
    pub(crate) mean: [f32; 3],
    pub(crate) std: [f32; 3],
    /// How large images are cut, if they are.
    pub(crate) tiling: Option<Tiling>,
    /// The model wants to be told which part of the image each tile is.
    pub(crate) marked: bool,
    /// An image with more pixels is brought down to so many first.
    pub(crate) first: usize,
    /// The longest side of an image for `Size::Edge`.
    pub(crate) edge: usize,
    /// The encoder gives a token of its own after each row but the last.
    pub(crate) breaks: bool,
    /// How videos are prepared, if the model takes them.
    pub(crate) filming: Option<Filming>,
    /// Frames are taken as they are stored, even if their pixels are not square.
    pub(crate) stored: bool,
}

/// How the size is chosen to which an image is resized.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Size {
    /// Each side to the next whole number of tokens, or from half way to the `even` one or else upwards, then both by
    /// the same factor if there are too few or too many.
    Sides { even: bool },
    /// The whole numbers of tokens next to its own size, or to the largest one there is, that keep its shape best.
    Shape,
    /// Its own, filled up to whole tokens, unless it has too many of them.
    Own,
    /// Its own, or brought down to a longest side, and then both up to whole tokens.
    Edge,
}

/// How an image is brought to another size.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Resize {
    /// As Pillow does it.
    Smooth(Filter),
    /// Between the four pixels around each place, without smoothing images that get smaller.
    Between,
    /// From the sixteen pixels around each place, without smoothing either, and without rounding or limits. As OpenCV
    /// does it.
    Cubic,
}

impl ImageReader for Reader {
    fn placeholder(&self) -> u32 {
        self.placeholder
    }

    fn prepare(&self, image: &Image) -> Prepared {
        let pixels = image.width * image.height;
        if pixels > self.first {
            let scale = (self.first as f64 / pixels as f64).sqrt();
            let [width, height] = [image.width, image.height].map(|n| ((n as f64 * scale) as usize).max(1));
            return self.prepare(&self.resize(image, width, height));
        }
        let (width, height) = match self.size {
            Size::Sides { even } => self.by_sides(image.width, image.height, even),
            Size::Shape => self.by_shape(image.width, image.height),
            Size::Own => self.its_own(image.width, image.height),
            Size::Edge => self.by_edge(image.width, image.height),
        };
        let prepared = match self.resize {
            Resize::Cubic => self.from_floats(width, height, &cubic(image, width, height)),
            _ => self.normalized(&self.resize(image, width, height)),
        };
        Prepared { hash: image.hash(&[width, height]), ..prepared }
    }

    fn films(&self) -> bool {
        self.filming.is_some()
    }

    fn film(&self, film: &Film) -> Result<Parts> {
        self.bare(film)
    }
}

impl Reader {
    pub(crate) fn resize(&self, image: &Image, width: usize, height: usize) -> Image {
        match self.resize {
            Resize::Smooth(filter) => image.resized(width, height, filter),
            Resize::Between => between(image, width, height),
            Resize::Cubic => {
                let rgb = cubic(image, width, height).into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect();
                Image { width, height, rgb }
            }
        }
    }

    /// An image in the size it is read in, but for what is missing to whole tokens.
    pub(crate) fn normalized(&self, image: &Image) -> Prepared {
        let rgb: Vec<f32> = image.rgb.iter().map(|&v| f32::from(v)).collect();
        Prepared { hash: image.hash(&[]), ..self.from_floats(image.width, image.height, &rgb) }
    }

    /// The same for values that are not rounded, without a hash.
    fn from_floats(&self, width: usize, height: usize, rgb: &[f32]) -> Prepared {
        let [full_width, full_height] = [width, height].map(|n| n.next_multiple_of(self.side));
        let normal = |c: usize, v: f32| (v / 255.0 - self.mean[c]) / self.std[c];
        let mut pixels = Vec::with_capacity(3 * full_width * full_height);
        for c in 0..3 {
            // what is added has the value -1, as in llama.cpp
            let empty = normal(c, -1.0);
            for row in rgb.chunks_exact(3 * width) {
                pixels.extend(row.iter().skip(c).step_by(3).map(|&v| normal(c, v)));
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
            breaks: self.breaks,
            ..Prepared::default()
        }
    }

    /// The arithmetic is in f64, as in the models' own code and in llama.cpp.
    pub(crate) fn by_sides(&self, width: usize, height: usize, even: bool) -> (usize, usize) {
        let (w, h) = self.near_sides(width as f64, height as f64, even);
        // one side was already as short as it can be
        let limited = |short: usize| (self.tokens.1 / (short / self.side)).max(1) * self.side;
        match w * h > self.tokens.1 * self.side * self.side {
            true if w > h => (limited(h), h),
            true => (w, limited(w)),
            false => (w, h),
        }
    }

    fn near_sides(&self, w: f64, h: f64, even: bool) -> (usize, usize) {
        let side = self.side as f64;
        let area = self.side * self.side;
        let (least, most) = (self.tokens.0 * area, self.tokens.1 * area);
        let round = if even { f64::round_ties_even } else { f64::round };
        let near = |v: f64| (round(v / side) as usize).max(1) * self.side;
        let size = (near(w), near(h));
        if size.0 * size.1 > most {
            let scale = (h * w / most as f64).sqrt();
            let below = |v: f64| ((v / scale / side).floor() as usize).max(1) * self.side;
            return (below(w), below(h));
        }
        if size.0 * size.1 < least {
            let scale = (least as f64 / (h * w)).sqrt();
            let above = |v: f64| (v * scale / side).ceil() as usize * self.side;
            return (above(w), above(h));
        }
        size
    }

    pub(crate) fn by_shape(&self, width: usize, height: usize) -> (usize, usize) {
        let most = self.tokens.1;
        let (mut columns, mut rows) = (width as f64 / self.side as f64, height as f64 / self.side as f64);
        if rows * columns > most as f64 {
            let ratio = columns / rows;
            rows = (most as f64 / ratio).sqrt();
            columns = rows * ratio;
        }
        let shape = height as f64 / width as f64;
        let mut best: Option<(f64, usize, usize)> = None;
        for r in [rows.floor(), rows.ceil()] {
            for c in [columns.floor(), columns.ceil()] {
                let tokens = (r * c) as usize;
                if !(1..=most).contains(&tokens) {
                    continue;
                }
                let off = (r / c - shape).abs();
                if best.is_none_or(|(least, r, c)| off < least || off == least && tokens > r * c) {
                    best = Some((off, r as usize, c as usize));
                }
            }
        }
        let near = |v: f64| (v.round() as usize).clamp(1, most);
        let (rows, columns) = best.map_or((near(rows), near(columns)), |(_, r, c)| (r, c));
        (columns * self.side, rows * self.side)
    }

    fn by_edge(&self, width: usize, height: usize) -> (usize, usize) {
        let ratio = width.max(height) as f64 / self.edge as f64;
        let size = |n: usize| {
            let n = if ratio > 1.0 { ((n as f64 / ratio).round_ties_even() as usize).max(1) } else { n };
            n.next_multiple_of(self.side)
        };
        (size(width), size(height))
    }

    fn its_own(&self, width: usize, height: usize) -> (usize, usize) {
        let (side, most) = (self.side, self.tokens.1);
        let tokens = |w: usize, h: usize| w.div_ceil(side) * h.div_ceil(side);
        if tokens(width, height) <= most {
            return (width, height);
        }
        let scale = ((most * side * side) as f64 / (width * height) as f64).sqrt();
        let below = |v: usize| ((v as f64 * scale) as usize / side * side).max(side);
        let (mut w, mut h) = (below(width), below(height));
        while tokens(w, h) > most {
            if w >= h { w -= side } else { h -= side }
        }
        (w, h)
    }
}

fn cubic(image: &Image, width: usize, height: usize) -> Vec<f32> {
    if (image.width, image.height) == (width, height) {
        return image.rgb.iter().map(|&v| f32::from(v)).collect();
    }
    // for every pixel of a side, the four it is made of and their weights
    let places = |from: usize, to: usize| -> Vec<([usize; 4], [f32; 4])> {
        const A: f32 = -0.75;
        let scale = from as f64 / to as f64;
        let place = |i: usize| {
            let at = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let (x, y) = (at - at.floor(), 1.0 - (at - at.floor()));
            let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let (first, second, third) = (A * x * y * y, near(x), near(y));
            let pixel = |j: i64| (at.floor() as i64 + j - 1).clamp(0, from as i64 - 1) as usize;
            ([0, 1, 2, 3].map(pixel), [first, second, third, 1.0 - first - second - third])
        };
        (0..to).map(place).collect()
    };
    let (columns, rows) = (places(image.width, width), places(image.height, height));
    // the rows of the image in their new width
    let wide = |row: &[u8]| -> Vec<f32> {
        let value = |(from, weights): &([usize; 4], [f32; 4]), c: usize| -> f32 {
            from.iter().zip(weights).map(|(x, w)| w * f32::from(row[3 * x + c])).sum()
        };
        columns.iter().flat_map(|place| [0, 1, 2].map(|c| value(place, c))).collect()
    };
    let wide: Vec<Vec<f32>> = image.rgb.chunks_exact(3 * image.width).map(wide).collect();
    let row = |(from, weights): &([usize; 4], [f32; 4])| {
        let [a, b, c, d] = from.map(|y| &wide[y][..]);
        let &[p, q, r, s] = weights;
        (0..3 * width).map(move |i| p * a[i] + q * b[i] + r * c[i] + s * d[i]).collect::<Vec<_>>()
    };
    rows.iter().flat_map(row).collect()
}

fn between(image: &Image, width: usize, height: usize) -> Image {
    if (image.width, image.height) == (width, height) {
        return image.clone();
    }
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const READER: Reader = Reader {
        placeholder: 1,
        side: 32,
        size: Size::Sides { even: true },
        tokens: (8, 2116),
        resize: Resize::Smooth(Filter::Cubic),
        mean: [0.5; 3],
        std: [0.5; 3],
        tiling: None,
        marked: false,
        first: usize::MAX,
        edge: 0,
        breaks: false,
        filming: None,
        stored: false,
    };

    #[test]
    fn sizes() {
        let reader = READER;
        assert_eq!(reader.by_sides(640, 480, true), (640, 480));
        assert_eq!(reader.by_sides(650, 470, true), (640, 480));
        // half way: to the even number of tokens
        assert_eq!(reader.by_sides(80, 1008, true), (64, 1024));
        assert_eq!(reader.by_sides(80, 1008, false), (96, 1024));
        for size in [(4000, 3000), (10000, 100), (10, 10), (33, 3), (1, 5000), (200_000, 10), (10, 200_000)] {
            let (w, h) = reader.by_sides(size.0, size.1, true);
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
    fn sizes_that_keep_the_shape() {
        let reader = Reader { side: 28, size: Size::Shape, tokens: (1, 4096), ..READER };
        assert_eq!(reader.by_shape(280, 560), (280, 560));
        // 23.4 x 17.1 tokens: 23 x 17 is closer to 4 : 3 than 24 x 18 is not
        assert_eq!(reader.by_shape(655, 480), (23 * 28, 17 * 28));
        assert_eq!(reader.by_shape(4000, 3000), (73 * 28, 55 * 28));
        for size in [(1, 1), (5000, 2), (2, 5000), (9000, 9000), (40, 40)] {
            let (w, h) = reader.by_shape(size.0, size.1);
            assert!(w % 28 == 0 && h % 28 == 0 && (1..=4096).contains(&(w * h / 784)), "{size:?}: {w} x {h}");
        }
    }

    const OWN: Reader =
        Reader { side: 40, size: Size::Own, resize: Resize::Between, tokens: (1, 4096), ..READER };

    #[test]
    fn sizes_of_their_own() {
        assert_eq!(OWN.its_own(641, 3), (641, 3));
        assert_eq!(OWN.its_own(2560, 2560), (2560, 2560));
        for (w, h) in [(4000, 3000), (2561, 2560), (100_000, 100), (30, 200_000)] {
            let (width, height) = OWN.its_own(w, h);
            assert!(width.is_multiple_of(40) && height.is_multiple_of(40), "{w} x {h}: {width} x {height}");
            assert!((1..=4096).contains(&(width / 40 * (height / 40))), "{w} x {h}: {width} x {height}");
        }
    }

    #[test]
    fn prepared() {
        let image = Image { width: 50, height: 41, rgb: [0, 255, 51].repeat(50 * 41) };
        let p = OWN.prepare(&image);
        assert_eq!((p.width, p.height, p.columns, p.rows, p.pixels.len()), (80, 80, 2, 2, 3 * 80 * 80));
        let at = |c: usize, x: usize, y: usize| p.pixels[(c * 80 + y) * 80 + x];
        let empty = (-1.0 / 255.0 - 0.5) / 0.5;
        assert_eq!([at(0, 49, 40), at(1, 0, 0), at(2, 3, 7)], [-1.0, 1.0, (0.2 - 0.5) / 0.5]);
        assert_eq!([at(0, 50, 0), at(1, 0, 41), at(2, 79, 79)], [empty; 3]);
        let mut other = image.clone();
        other.rgb[5] ^= 1;
        assert_ne!(OWN.prepare(&other).hash, p.hash);
    }

    #[test]
    fn resizing() {
        let ramp = Image { width: 8, height: 2, rgb: (0..16).flat_map(|i| [i % 8 * 10, 7, 255]).collect() };
        let half = between(&ramp, 4, 1);
        assert_eq!(half.rgb, [5, 7, 255, 25, 7, 255, 45, 7, 255, 65, 7, 255]);
    }
    #[test]
    fn longest_sides() {
        let reader = Reader { side: 28, size: Size::Edge, resize: Resize::Cubic, edge: 1540, breaks: true, ..READER };
        assert_eq!(reader.by_edge(100, 28), (112, 28));
        assert_eq!(reader.by_edge(1540, 1541), (1540, 1540));
        assert_eq!(reader.by_edge(3080, 101), (1540, 56));
        assert_eq!(reader.by_edge(3080, 1), (1540, 28));
        let ramp = Image { width: 8, height: 1, rgb: (0..8).flat_map(|i| [i * 10, 7, 255]).collect() };
        let p = reader.prepare(&ramp);
        assert_eq!((p.columns, p.rows, p.tokens()), (1, 1, 1));
        // 20, 30, 40 and 50 times what the cubic with -0.75 gives them 0.643 past the second
        let at = |x: usize| (p.pixels[x] * 0.5 + 0.5) * 255.0;
        assert!((at(14) - 36.1005).abs() < 1e-3, "{}", at(14));
        assert!(at(0) < 0.0, "{}", at(0));
        assert_eq!(Prepared { columns: 3, rows: 4, ..p }.tokens(), 15);
    }
}
