//! Woven weights (`kernels/woven.cuh`): 16 rows at a time are sorted into the order in which the tensor cores want
//! them. Products of a few tokens then take little longer than reading the weights, whatever the format.
//!
//! `ops` sends the products of such matrices here. They are for nothing but products: no kernel gathers rows of them.

use anyhow::{Result, ensure};
use beetle_core::codecs;

use crate::ops::{PAD, Q8, Rows, SHORT, Weights, slices, slices_of_all};
use crate::{DevBuf, Gpu, Param, args};

/// Rows that are woven together. A part of a matrix starts at a multiple of them.
pub const TOGETHER: usize = 16;

/// Formats that can be woven.
const FORMATS: [u32; 11] = [8, 10, 12, 13, 14, 16, 17, 18, 21, 22, 23];

/// Matrices that go into one launch.
const MATRICES: usize = 4;

/// Bytes that wait on the GPU at a time while a matrix is sorted.
const STAGE: usize = 32 << 20;

/// Whether rows of `k` values in format `fmt` can be woven, for a GPU that is faster with that.
pub fn fits(gpu: &Gpu, fmt: u32, k: usize) -> bool {
    gpu.info.compute_capability.0 >= 8 && k % 256 == 0 && FORMATS.contains(&fmt)
}

/// Bytes of `n` rows.
fn bytes(fmt: u32, n: usize, k: usize) -> usize {
    n.next_multiple_of(TOGETHER) * codecs::row_bytes(fmt, k)
}

/// The rows of several pieces, one after the other, as one woven matrix. All pieces but the last have a multiple of 16
/// rows.
pub(crate) fn weave(gpu: &Gpu, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<(Weights, DevBuf)> {
    let row = codecs::row_bytes(fmt, k);
    let rows = |piece: &[u8]| piece.len() / row;
    let n: usize = pieces.iter().map(|piece| rows(piece)).sum();
    let to = gpu.alloc(bytes(fmt, n, k) + PAD)?;
    // rows past the last are not written, and their products not read, but they should not be anything at random
    gpu.clear(&to)?;
    let most = (STAGE / row).max(TOGETHER) / TOGETHER * TOGETHER;
    let longest = pieces.iter().map(|piece| rows(piece)).max().unwrap_or(0).min(most);
    let stage = gpu.alloc(longest * row + PAD)?;
    let name = format!("bt_weave_{fmt}");
    let mut first = 0;
    for part in pieces.iter().flat_map(|piece| piece.chunks(most * row)) {
        ensure!(first % TOGETHER == 0, "a piece of a woven matrix starts at row {first}");
        gpu.write(stage.ptr, part)?;
        let args = args![stage.ptr, to.at(first * row), rows(part) as i32, k as i32];
        gpu.launch(&name, rows(part).div_ceil(TOGETHER), 256, args)?;
        gpu.sync()?;
        first += rows(part);
    }
    Ok((Weights { ptr: to.ptr, fmt: codecs::WOVEN + fmt, n, k }, to))
}

/// As `mmq::Part`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Part {
    w: u64,
    y: u64,
    n: i32,
    stride: i32,
    end: i32,
    fmt: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Parts([Part; MATRICES]);

// SAFETY: it is laid out like the struct of the kernels
unsafe impl Param for Parts {}

impl Parts {
    /// The matrices, and how many blocks they take, of which one of `n` rows takes `blocks(n)`.
    fn new(products: &[(Weights, Rows)], blocks: impl Fn(usize) -> usize) -> (Self, usize) {
        let (mut parts, mut end) = (Self::default(), 0);
        for (part, (w, y)) in parts.0.iter_mut().zip(products) {
            end += blocks(w.n);
            let fmt = (w.fmt - codecs::WOVEN) as i32;
            *part = Part { w: w.ptr, y: y.ptr, n: w.n as i32, stride: y.stride as i32, end: end as i32, fmt };
        }
        (parts, end)
    }
}

/// Y = X W^T for `t` tokens and any number of woven matrices of one format and `k`; the rest as in `ops::matmuls`.
pub(crate) fn products(
    gpu: &Gpu,
    products: &[(Weights, Rows)],
    q: Q8,
    t: usize,
    scratch: Option<&DevBuf>,
) -> Result<()> {
    products.chunks(MATRICES).try_for_each(|products| {
        if t <= SHORT { few(gpu, products, q, t, split(gpu, products)) } else { many(gpu, products, q, t, scratch) }
    })
}

/// The products of up to 8 tokens with the woven matrices among `all`, if they are of several formats, with as few
/// launches as that takes. The matrices that are left for others to multiply.
pub(crate) fn mixed(gpu: &Gpu, all: &[(Weights, Rows)], q: Q8, t: usize) -> Result<Vec<(Weights, Rows)>> {
    let k = all.iter().find(|(w, _)| w.is_woven()).map_or(0, |(w, _)| w.k);
    let (woven, others): (Vec<_>, Vec<_>) = all.iter().partition(|(w, _)| w.is_woven() && w.k == k);
    if t > SHORT || woven.iter().all(|(w, _)| w.fmt == woven[0].0.fmt) {
        return Ok(all.to_vec());
    }
    woven.chunks(MATRICES).try_for_each(|products| few(gpu, products, q, t, split(gpu, products)))?;
    Ok(others)
}

/// In how many parts of K to cut the matrices, for enough warps to wait for the memory at once: 6 per multiprocessor
/// (measured on an RTX 3090).
fn split(gpu: &Gpu, products: &[(Weights, Rows)]) -> usize {
    let tiles: usize = products.iter().map(|(w, _)| w.n.div_ceil(TOGETHER)).sum();
    let most = 8.min(products[0].0.k / 256);
    let mut split = 1;
    while 2 * split <= most && tiles * split < 6 * gpu.info.sm_count {
        split *= 2;
    }
    split
}

/// `products` for up to 8 tokens, cut into `split` parts of K: 1, 2, 4 or 8. The formats can differ.
pub fn few(gpu: &Gpu, products: &[(Weights, Rows)], q: Q8, t: usize, split: usize) -> Result<()> {
    let w = products[0].0;
    let (parts, blocks) = Parts::new(products, |n| n.div_ceil(TOGETHER * 8 / split));
    let args = args![parts, w.k as i32, q.values, q.scales, t as i32, split as i32];
    if products.iter().any(|(other, _)| other.fmt != w.fmt) {
        return gpu.launch("bt_wv_mixed", blocks, 256, args);
    }
    gpu.launch(&format!("bt_wv_{}", w.fmt - codecs::WOVEN), blocks, 256, args)
}

fn many(gpu: &Gpu, products: &[(Weights, Rows)], q: Q8, t: usize, scratch: Option<&DevBuf>) -> Result<()> {
    const ROWS: usize = 128;
    let (w, width) = (products[0].0, t.next_power_of_two().clamp(32, 128));
    let (parts, tiles) = Parts::new(products, |n| n.div_ceil(ROWS) * t.div_ceil(width));
    let room = scratch.map_or(0, |s| s.bytes / (ROWS * width * 4));
    let (whole, slices) = if width == 32 {
        slices_of_all(gpu.info.sm_count, tiles, ROWS * codecs::row_bytes(w.fmt, w.k), w.k, room)
    } else {
        slices(gpu.info.sm_count, tiles, w.k, room)
    };
    let slice = w.k.div_ceil(slices).next_multiple_of(256);
    let (slices, left) = (w.k.div_ceil(slice), tiles - whole);
    let sums = scratch.map_or(0, |s| s.ptr);
    let args = args![
        parts, w.k as i32, q.values, q.scales, t as i32, whole as i32, slices as i32, slice as i32, sums,
    ];
    let name = format!("bt_wm_{}_{width}", w.fmt - codecs::WOVEN);
    gpu.launch(&name, whole + left * slices, if width == 128 { 512 } else { 256 }, args)?;
    if left == 0 {
        return Ok(());
    }
    gpu.launch("bt_sum_tiles", left * ROWS * width / 256, 256, args![
        sums, slices as i32, whole as i32, tiles as i32, ROWS as i32, width as i32, parts, t as i32,
    ])
}
