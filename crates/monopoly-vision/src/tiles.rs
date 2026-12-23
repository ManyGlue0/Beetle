//! Large images cut into square tiles, each of which an encoder reads on its own, and the whole image small.

use anyhow::{Result, ensure};
use monopoly_core::Header;
use monopoly_runtime::{Image, Prepared};

use crate::reader::Reader;

/// How images are cut.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tiling {
    /// Fewest and most tiles of an image.
    count: (usize, usize),
    /// Pixels along a side of a tile.
    side: usize,
    /// An image is cut from so many times the pixels on that it is resized to at most without.
    tolerance: f64,
}

/// An image in tiles.
pub struct Tiles {
    pub columns: usize,
    /// Row by row.
    pub tiles: Vec<Prepared>,
    pub whole: Prepared,
    /// The model wants to be told which is which.
    pub marked: bool,
}

impl Tiling {
    /// `side`: pixels along a side of a token.
    pub fn read(model: &Header, side: usize) -> Result<Self> {
        let u = |key: &str| model.u64(&format!("clip.vision.preproc_{key}")).map(|v| v as usize);
        let count = (u("min_tiles").unwrap_or(2), u("max_tiles").unwrap_or(10));
        ensure!(count.0 >= 1 && count.0 <= count.1 && count.1 <= 100, "from {} to {} tiles", count.0, count.1);
        let tile = u("tile_size").unwrap_or(512);
        ensure!(tile > 0 && tile <= 4096 && tile % side == 0, "tiles of {tile} pixels a side");
        let tolerance = model.f64("clip.vision.preproc_max_pixels_tolerance").unwrap_or(2.0);
        Ok(Self { count, side: tile, tolerance })
    }

    /// Tokens of a tile.
    pub fn tokens(&self, side: usize) -> usize {
        (self.side / side).pow(2)
    }

    /// The columns and rows of tiles whose shape is closest to an image's.
    fn grid(&self, width: usize, height: usize) -> (usize, usize) {
        let (least, most) = self.count;
        let all = (1..=most).flat_map(|w| (1..=most).map(move |h| (w, h)));
        let mut grids: Vec<_> = all.filter(|(w, h)| (least..=most).contains(&(w * h))).collect();
        grids.sort_by_key(|&(w, h)| (w * h, w.max(h)));
        let shape = width as f64 / height as f64;
        let (mut best, mut least) = ((1, 1), f64::MAX);
        for (w, h) in grids {
            let off = (shape - w as f64 / h as f64).abs();
            // of the same shape the larger one, if the image has enough pixels
            let filled = (width * height) as f64 > 0.5 * (self.side * self.side * w * h) as f64;
            if off < least || off == least && filled {
                (best, least) = ((w, h), off);
            }
        }
        best
    }
}

impl Reader {
    /// The tiles of an image, if it is large enough to be cut.
    pub fn tiles(&self, image: &Image) -> Option<Tiles> {
        let tiling = self.tiling?;
        let near = |n: usize| (n as f64 / self.side as f64).round_ties_even().max(0.5) * self.side as f64;
        let most = (self.tokens.1 * self.side * self.side) as f64;
        if tiling.count.1 < 2 || near(image.width) * near(image.height) <= most * tiling.tolerance {
            return None;
        }
        let ((columns, rows), side) = (tiling.grid(image.width, image.height), tiling.side);
        let resized = self.resize(image, columns * side, rows * side);
        let tile = |i: usize| {
            let (row, column) = (i / columns, i % columns);
            let line = |y: usize| &resized.rgb[3 * ((row * side + y) * resized.width + column * side)..][..3 * side];
            let rgb = (0..side).flat_map(line).copied().collect();
            self.normalized(&Image { width: side, height: side, rgb })
        };
        let whole = monopoly_runtime::ImageReader::prepare(self, image);
        Some(Tiles { columns, tiles: (0..rows * columns).map(tile).collect(), whole, marked: self.marked })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TILING: Tiling = Tiling { count: (2, 10), side: 512, tolerance: 2.0 };

    #[test]
    fn grids() {
        // columns by rows
        let grids = [
            ((1024, 1024), (2, 2)),
            ((2000, 2000), (3, 3)),
            ((1920, 1080), (4, 2)),
            ((1500, 1000), (3, 2)),
            ((1000, 3000), (1, 3)),
            ((9000, 300), (10, 1)),
            // half way between 2 by 4 and 2 by 5: the second has more tiles
            ((720, 1600), (2, 4)),
            ((1440, 3200), (2, 5)),
        ];
        for ((width, height), grid) in grids {
            assert_eq!(TILING.grid(width, height), grid, "{width} x {height}");
        }
    }
}
