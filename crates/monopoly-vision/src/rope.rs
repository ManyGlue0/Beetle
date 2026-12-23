//! The positions of images for the families whose rope has one for time, one for the row and one for the column.

use anyhow::Result;
use monopoly_cuda::Gpu;
use monopoly_runtime::Span;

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
    fn places_of_images() {
        assert_eq!(rope_places(&[]), [0; 4]);
        let (breaks, sound, spoken, hash) = (false, false, false, 0);
        let span = |first, columns, rows| Span { first, columns, rows, breaks, sound, spoken, hash };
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
