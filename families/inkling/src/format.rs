//! Weight formats, and the layouts in which the kernels read them.
//!
//! The kernels with a tuned path want a tensor's scales apart from its values, so that the values are aligned.
//! Splitting moves bytes and changes no value.

use anyhow::{Result, ensure};
use monopoly_core::GgmlType;
use monopoly_core::codecs::*;

pub const NVFP4: u32 = 40;

/// How the experts of a layer are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Q8_0, split.
    Q8,
    /// NVFP4, split.
    Nvfp4,
    /// Another format, split, by its ggml id.
    Split(u32),
    /// As in the file, by its ggml id.
    Stored(u32),
}

impl Format {
    /// The layout the GPU reads a file's format in, None if there are no kernels for it.
    pub fn of(id: u32) -> Option<Self> {
        match id {
            Q8_0 => Some(Self::Q8),
            NVFP4 => Some(Self::Nvfp4),
            Q5_0 | Q5_1 | IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | IQ1_M | IQ3_XXS | IQ3_S | IQ4_NL | IQ4_XS | MXFP4 | Q2_0 => {
                Some(Self::Split(id))
            }
            Q3_K | Q4_K | Q5_K | Q6_K => Some(Self::Stored(id)),
            _ => None,
        }
    }

    /// The number the kernels know it by.
    pub fn code(self) -> i32 {
        match self {
            Self::Q8 => 0,
            Self::Nvfp4 => 1,
            Self::Stored(id) => id as i32,
            Self::Split(id) => id as i32 + 64,
        }
    }

    pub fn id(self) -> u32 {
        match self {
            Self::Q8 => Q8_0,
            Self::Nvfp4 => NVFP4,
            Self::Stored(id) | Self::Split(id) => id,
        }
    }

    /// Bytes of `values` values: the values, and their scales if they are apart.
    pub fn sizes(self, values: usize) -> (usize, usize) {
        match self {
            Self::Stored(id) => {
                let (per_block, bytes) = block(id);
                (values / per_block * bytes, 0)
            }
            _ => split_sizes(self.id(), values),
        }
    }

    /// Whether the kernels that do a token's experts in one go take it.
    pub fn is_fused(self) -> bool {
        matches!(self, Self::Q8 | Self::Nvfp4)
    }
}

/// The parts (offset, length) of a block that go with the scales, padded there to so many bytes.
fn scales(id: u32) -> (&'static [(usize, usize)], usize) {
    match id {
        NVFP4 | Q5_1 => (&[(0, 4)], 4),
        MXFP4 => (&[(0, 1)], 1),
        IQ4_XS => (&[(0, 8)], 8),
        IQ3_S => (&[(0, 2), (66, 8), (106, 4)], 16),
        IQ1_M => (&[(48, 8)], 8),
        _ => (&[(0, 2)], 2),
    }
}

/// Bytes of `values` values split: the values, and their scales.
pub fn split_sizes(id: u32, values: usize) -> (usize, usize) {
    let (per_block, bytes) = block(id);
    let (parts, padded) = scales(id);
    let moved: usize = parts.iter().map(|p| p.1).sum();
    (values / per_block * (bytes - moved), values / per_block * padded)
}

fn block(id: u32) -> (usize, usize) {
    let (values, bytes) = GgmlType::from_id(id).expect("a format with kernels").block();
    (values as usize, bytes as usize)
}

/// Split rows of `k` values, with several threads, into memory of `split_sizes`.
pub fn split(id: u32, k: usize, data: &[u8], values: &mut [u8], scales_out: &mut [u8]) -> Result<()> {
    let (per_block, bytes) = block(id);
    let (parts, padded) = scales(id);
    // Q5_0 and Q5_1 also put the low bits of four blocks before their high bits
    let group = if matches!(id, Q5_0 | Q5_1) { 4 } else { 1 };
    ensure!(k % (per_block * group) == 0, "rows of {k} values do not fit the kernels for this format");
    let blocks = data.len() / bytes;
    let sizes = split_sizes(id, blocks * per_block);
    ensure!(data.len() % bytes == 0 && blocks % group == 0, "a tensor does not end with a whole block");
    ensure!((values.len(), scales_out.len()) == sizes, "a split tensor does not fit its memory");
    if blocks == 0 {
        return Ok(());
    }
    let left = sizes.0 / blocks;
    // what stays with the values
    let mut rest = Vec::new();
    let mut at = 0;
    for &(offset, n) in parts.iter().chain([&(bytes, 0)]) {
        if offset > at {
            rest.push(at..offset);
        }
        at = offset + n;
    }
    let one = |blocks: &[u8], mut values: &mut [u8], scales: &mut [u8]| {
        for (from, to) in blocks.chunks_exact(bytes).zip(scales.chunks_exact_mut(padded)) {
            let mut at = 0;
            for &(offset, n) in parts {
                to[at..at + n].copy_from_slice(&from[offset..offset + n]);
                at += n;
            }
        }
        if group == 4 {
            let head = parts[0].1;
            for (from, to) in blocks.chunks_exact(4 * bytes).zip(values.chunks_exact_mut(4 * left)) {
                for (b, from) in from.chunks_exact(bytes).enumerate() {
                    to[16 * b..16 * b + 16].copy_from_slice(&from[head + 4..head + 20]);
                    to[64 + 4 * b..64 + 4 * b + 4].copy_from_slice(&from[head..head + 4]);
                }
            }
            return;
        }
        for from in blocks.chunks_exact(bytes) {
            for part in &rest {
                let (to, next) = std::mem::take(&mut values).split_at_mut(part.len());
                to.copy_from_slice(&from[part.clone()]);
                values = next;
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let share = blocks.div_ceil(threads).next_multiple_of(1024);
    std::thread::scope(|s| {
        let values = values.chunks_mut(share * left);
        for ((data, values), scales) in data.chunks(share * bytes).zip(values).zip(scales_out.chunks_mut(share * padded)) {
            let one = &one;
            s.spawn(move || one(data, values, scales));
        }
    });
    if id == NVFP4 {
        // the kernels turn a scale into a float by shifting its bits, which only works for ordinary positive ones
        let ordinary = scales_out.iter().all(|&s| s & 0x78 != 0 && s & 0x80 == 0);
        ensure!(ordinary, "a scale of an NVFP4 tensor is zero, negative or very small, which the kernels cannot read");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks whose bytes tell where they come from.
    fn numbered(id: u32, blocks: usize) -> Vec<u8> {
        (0..blocks * block(id).1).map(|i| (i % 251) as u8).collect()
    }

    fn split_blocks(id: u32, blocks: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let data = numbered(id, blocks);
        let sizes = split_sizes(id, blocks * block(id).0);
        let (mut values, mut scales) = (vec![0; sizes.0], vec![0; sizes.1]);
        split(id, block(id).0 * 4, &data, &mut values, &mut scales).unwrap();
        (data, values, scales)
    }

    #[test]
    fn splits_plain_blocks() {
        // enough for several threads
        let (data, values, scales) = split_blocks(Q8_0, 40_000);
        assert!((0..40_000).all(|b| scales[2 * b..2 * b + 2] == data[34 * b..34 * b + 2]));
        assert!((0..40_000).all(|b| values[32 * b..32 * b + 32] == data[34 * b + 2..34 * b + 34]));
    }

    #[test]
    fn splits_blocks_with_scattered_scales() {
        let (data, values, scales) = split_blocks(IQ3_S, 8);
        for b in 0..8 {
            let from = &data[110 * b..110 * b + 110];
            assert_eq!(scales[16 * b..16 * b + 14], [&from[..2], &from[66..74], &from[106..110]].concat());
            assert_eq!(values[96 * b..96 * b + 96], [&from[2..66], &from[74..106]].concat());
        }
    }

    #[test]
    fn groups_the_blocks_of_q5() {
        let (data, values, scales) = split_blocks(Q5_1, 8);
        let block = |b: usize| &data[24 * b..24 * b + 24];
        assert_eq!(scales[4 * 5..4 * 6], block(5)[..4]);
        // block 5 is the second one of the second group
        assert_eq!(values[80 + 16..80 + 32], block(5)[8..24]);
        assert_eq!(values[80 + 64 + 4..80 + 64 + 8], block(5)[4..8]);
    }

    #[test]
    fn refuses_scales_the_kernels_cannot_read() {
        let (mut values, mut scales) = (vec![0; 128], vec![0; 16]);
        let mut data = vec![0x30; 4 * 36];
        split(NVFP4, 256, &data, &mut values, &mut scales).unwrap();
        data[36] = 0;
        assert!(split(NVFP4, 256, &data, &mut values, &mut scales).is_err());
    }
}
