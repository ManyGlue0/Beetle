//! Products with weight matrices in their GGUF formats, through the shared kernels (`kernels/*.cu`).
//!
//! Quantized weights are multiplied with activations quantized to q8_1, float weights with f32 activations. For the
//! same row and activations every path sums the same terms; only the order of the sum differs.

use std::ops::Deref;

use anyhow::{Result, ensure};
use beetle_core::codecs::{self, Q8_0R};
use beetle_core::{Gguf, TensorInfo};

use crate::lora::Change;
use crate::{DevBuf, Gpu, HostBuf, Param, args, woven};

/// Zero bytes kept after a matrix: the decoders' unaligned loads read up to 4 bytes past the last row.
pub const PAD: usize = 16;

/// Most token rows of a short pass, whose products read each weight once for all of them.
pub const SHORT: usize = 8;

/// Formats of the kernels that take the routed experts and a shared expert in one launch.
const ROUTED: [u32; 11] = [12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29];
const SHARED: [u32; 3] = [13, 14, Q8_0R];

/// Rows of weights the GPU can read: `n` rows of `k` values in format `fmt` (a ggml type id or `codecs::Q8_0R`).
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub ptr: u64,
    pub fmt: u32,
    pub n: usize,
    pub k: usize,
}

impl Weights {
    /// Whether the rows are woven together, which only products can read.
    pub fn is_woven(&self) -> bool {
        self.fmt >= codecs::WOVEN
    }

    /// `n` rows from row `first` on, a multiple of 16 if they are woven.
    pub fn rows(&self, first: usize, n: usize) -> Self {
        assert!(!self.is_woven() || first % woven::TOGETHER == 0, "woven rows from row {first} on");
        assert!(first + n <= self.n, "rows {first}..{} of a matrix of {}", first + n, self.n);
        Self { ptr: self.ptr + (first * codecs::row_bytes(self.fmt, self.k)) as u64, n, ..*self }
    }
}

/// Weights with the memory that holds them.
pub struct Matrix {
    weights: Weights,
    /// What adapters add to the products of a `Step`.
    pub changes: Vec<Change>,
    _memory: Memory,
}

enum Memory {
    Vram { _buf: DevBuf },
    Pinned { _buf: HostBuf },
    /// Somebody else has it.
    Elsewhere,
}

impl Deref for Matrix {
    type Target = Weights;

    fn deref(&self) -> &Weights {
        &self.weights
    }
}

impl Matrix {
    /// Weights in memory that the caller keeps.
    pub fn view(weights: Weights) -> Self {
        Self { weights, changes: Vec::new(), _memory: Memory::Elsewhere }
    }

    pub fn upload(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<Self> {
        Self::stack(gpu, fmt, k, &[data])
    }

    /// One matrix from the rows of several pieces, one after the other.
    pub fn stack(gpu: &Gpu, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<Self> {
        let n = pieces.iter().map(|data| whole_rows(fmt, k, data)).sum::<Result<usize>>()?;
        let buf = gpu.alloc(pieces.iter().map(|data| data.len()).sum::<usize>() + PAD)?;
        let mut weights = Weights { ptr: buf.ptr, fmt, n, k };
        let mut at = 0;
        for piece in pieces {
            let (packed, data) = codecs::repack(fmt, k, piece);
            gpu.write(buf.at(at), &data[..])?;
            weights.fmt = packed;
            at += data.len();
        }
        Ok(Self { weights, changes: Vec::new(), _memory: Memory::Vram { _buf: buf } })
    }

    /// `stack` for a matrix that is only used for products: woven if that is possible, which makes them faster.
    pub fn for_products(gpu: &Gpu, fmt: u32, k: usize, pieces: &[&[u8]]) -> Result<Self> {
        let rows = pieces.iter().map(|data| whole_rows(fmt, k, data)).collect::<Result<Vec<_>>>()?;
        let joined = rows[..rows.len().saturating_sub(1)].iter().all(|n| n % woven::TOGETHER == 0);
        if !joined || !woven::fits(gpu, fmt, k) {
            return Self::stack(gpu, fmt, k, pieces);
        }
        let (weights, buf) = woven::weave(gpu, fmt, k, pieces)?;
        Ok(Self { weights, changes: Vec::new(), _memory: Memory::Vram { _buf: buf } })
    }

    /// Keep the matrix in RAM, where kernels read it over PCIe: for tables of which a step needs a few rows.
    pub fn pin(gpu: &Gpu, fmt: u32, k: usize, data: &[u8]) -> Result<Self> {
        let n = whole_rows(fmt, k, data)?;
        let (fmt, data) = codecs::repack(fmt, k, data);
        let buf = gpu.alloc_pinned(data.len() + PAD)?;
        // SAFETY: the new buffer is large enough and nothing else uses it
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr, data.len()) };
        let weights = Weights { ptr: buf.dev, fmt, n, k };
        Ok(Self { weights, changes: Vec::new(), _memory: Memory::Pinned { _buf: buf } })
    }

    /// A whole tensor: rows of `dims[0]` values, over all the other dimensions.
    pub fn load(gpu: &Gpu, model: &Gguf, t: &TensorInfo) -> Result<Self> {
        ensure!(codecs::supported(t.ty.id()), "{}: no decoder for {}", t.name, t.ty);
        Self::upload(gpu, t.ty.id(), t.row_len(), model.data(t))
    }
}

fn whole_rows(fmt: u32, k: usize, data: &[u8]) -> Result<usize> {
    ensure!(codecs::supported(fmt), "no decoder for format {fmt}");
    let row = codecs::row_bytes(fmt, k);
    ensure!(row > 0 && data.len() % row == 0, "{} bytes are not whole rows of {row}", data.len());
    Ok(data.len() / row)
}

/// Where q8_1 activations are: int8 values and a scale per 32 of them.
#[derive(Clone, Copy, Debug)]
pub struct Q8 {
    pub values: u64,
    pub scales: u64,
}

impl Q8 {
    /// From value `i` on, a multiple of 32.
    pub fn at(self, i: usize) -> Self {
        debug_assert!(i % 32 == 0);
        Self { values: self.values + i as u64, scales: self.scales + (i / 32 * 4) as u64 }
    }

    /// Quantize the `n` f32 values at `x`; `n` is a multiple of 32.
    pub fn quantize(self, gpu: &Gpu, x: u64, n: usize) -> Result<()> {
        ensure!(n % 32 == 0, "cannot quantize {n} values in groups of 32");
        gpu.launch("bt_quant_q8_1", n.div_ceil(256), 256, args![x, self.values, self.scales, n as i32])
    }
}

/// Room for `k` q8_1 values.
pub struct Q8Buf {
    pub values: DevBuf,
    pub scales: DevBuf,
}

impl Q8Buf {
    pub fn new(gpu: &Gpu, k: usize) -> Result<Self> {
        Ok(Self { values: gpu.alloc(k)?, scales: gpu.alloc(k.div_ceil(32) * 4)? })
    }

    pub fn q8(&self) -> Q8 {
        Q8 { values: self.values.ptr, scales: self.scales.ptr }
    }
}

/// Rows of f32 values, `stride` values apart.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub ptr: u64,
    pub stride: usize,
}

/// Threads per row of a quantized product of `slots` matrices of `n` rows: one per group of 32 values up to 32, then
/// more as long as the blocks would not fill the GPU twice over.
pub fn threads_per_row(gpu: &Gpu, n: usize, k: usize, slots: usize) -> usize {
    let groups = k / 32;
    let mut t = match groups {
        32.. => 32,
        16.. => 16,
        _ => 8,
    };
    while t < 128 && groups >= 2 * t && (n * slots * t).div_ceil(256) < 2 * gpu.info.sm_count {
        t *= 2;
    }
    t
}

/// y = W x, or y += W x with `add`. A quantized W reads the activations from `q`, a float W the f32 values at `x`.
pub fn matvec(gpu: &Gpu, w: &Weights, x: u64, q: Q8, y: u64, add: bool) -> Result<()> {
    if codecs::is_float(w.fmt) {
        let args = args![w.ptr, w.fmt as i32, x, y, w.n as i32, w.k as i32, add as i32];
        return gpu.launch("bt_mv_f", w.n.div_ceil(8), 256, args);
    }
    if w.is_woven() {
        ensure!(!add, "no kernel adds a woven matrix's product");
        return woven::products(gpu, &[(*w, Rows { ptr: y, stride: w.n })], q, 1, None);
    }
    matvec_with(gpu, w, q, y, add, threads_per_row(gpu, w.n, w.k, 1))
}

/// `matvec` of a quantized W with 8, 16, 32, 64 or 128 threads per row.
pub fn matvec_with(gpu: &Gpu, w: &Weights, q: Q8, y: u64, add: bool, threads: usize) -> Result<()> {
    let args = args![w.ptr, q.values, q.scales, y, w.n as i32, w.k as i32, add as i32, threads as i32];
    gpu.launch(&format!("bt_mv_q_{}", w.fmt), (w.n * threads).div_ceil(256), 256, args)
}

/// Formats that `bt_mv_q_multi` and `bt_mv_mixed` have.
const TOGETHER: [u32; 5] = [12, 13, 14, 23, Q8_0R];

/// As in `bt_mv_mixed`, and in `bt_mv_mixed_T` with the values between two rows of `y`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixedPart {
    w: u64,
    y: u64,
    n: i32,
    fmt: i32,
    end: i32,
    stride: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixedParts([MixedPart; 8]);

// SAFETY: it is laid out like the struct of the kernel
unsafe impl Param for MixedParts {}

/// y = W x for several matrices with the same x, with one launch for those whose formats have the kernels for it.
pub fn matvecs(gpu: &Gpu, products: &[(Weights, u64)], x: u64, q: Q8) -> Result<()> {
    let all: Vec<_> = products.iter().map(|&(w, y)| (w, Rows { ptr: y, stride: w.n })).collect();
    let products: Vec<_> = woven::mixed(gpu, &all, q, 1)?.into_iter().map(|(w, y)| (w, y.ptr)).collect();
    let k = products.first().map_or(0, |(w, _)| w.k);
    let mixable = |w: &Weights| w.k == k && (TOGETHER.contains(&w.fmt) || codecs::is_float(w.fmt));
    let (mixed, mut left): (Vec<_>, Vec<_>) = products.iter().partition(|(w, _)| mixable(w));
    if mixed.iter().any(|(w, _)| w.fmt != mixed[0].0.fmt) {
        mixed.chunks(8).try_for_each(|products| matvecs_mixed(gpu, products, x, q))?;
    } else {
        left = products.to_vec();
    }
    while let Some(&(first, _)) = left.first() {
        let (alike, others): (Vec<_>, Vec<_>) =
            left.into_iter().partition(|(w, _)| w.fmt == first.fmt && w.k == first.k);
        alike.chunks(4).try_for_each(|products| matvecs_alike(gpu, products, x, q))?;
        left = others;
    }
    Ok(())
}

fn matvecs_mixed(gpu: &Gpu, products: &[(Weights, u64)], x: u64, q: Q8) -> Result<()> {
    let k = products[0].0.k;
    let threads = threads_per_row(gpu, products.iter().map(|(w, _)| w.n).sum(), k, 1);
    let (mut parts, mut blocks) = (MixedParts::default(), 0);
    for (part, (w, y)) in parts.0.iter_mut().zip(products) {
        blocks += w.n.div_ceil(if codecs::is_float(w.fmt) { 8 } else { 256 / threads });
        *part = MixedPart { w: w.ptr, y: *y, n: w.n as i32, fmt: w.fmt as i32, end: blocks as i32, stride: 0 };
    }
    gpu.launch("bt_mv_mixed", blocks, 256, args![parts, x, q.values, q.scales, k as i32, threads as i32])
}

fn matvecs_alike(gpu: &Gpu, products: &[(Weights, u64)], x: u64, q: Q8) -> Result<()> {
    let first = products[0].0;
    let product = |i: usize| products.get(i).map_or((0, 0, 0), |&(w, y)| (w.ptr, y, w.n as i32));
    let (a, b, c, d) = (product(0), product(1), product(2), product(3));
    if first.is_woven() {
        let products: Vec<_> = products.iter().map(|&(w, y)| (w, Rows { ptr: y, stride: w.n })).collect();
        return woven::products(gpu, &products, q, 1, None);
    }
    if products.len() == 2 && codecs::is_float(first.fmt) {
        let blocks = products.iter().map(|(w, _)| w.n.div_ceil(8)).sum::<usize>();
        let args = args![first.fmt as i32, x, first.k as i32, a.0, a.1, a.2, b.0, b.1, b.2];
        return gpu.launch("bt_mv_f_multi", blocks, 256, args);
    }
    if products.len() >= 2 && TOGETHER.contains(&first.fmt) {
        let threads = threads_per_row(gpu, products.iter().map(|(w, _)| w.n).sum(), first.k, 1);
        let blocks = products.iter().map(|(w, _)| w.n.div_ceil(256 / threads)).sum::<usize>();
        let args = args![
            q.values, q.scales, first.k as i32, threads as i32,
            a.0, a.1, a.2, b.0, b.1, b.2, c.0, c.1, c.2, d.0, d.1, d.2,
        ];
        return gpu.launch(&format!("bt_mv_q_multi_{}", first.fmt), blocks, 256, args);
    }
    products.iter().try_for_each(|&(w, y)| matvec(gpu, &w, x, q, y, false))
}

/// One product per routed expert. `w` stacks `n` rows per expert; slot s of `slots` multiplies the rows of expert
/// `ids[s]` (i32, on the device) with the activations `stride` values after those of slot s - 1 and writes row s of
/// `y`.
#[derive(Clone, Copy)]
pub struct Routed {
    pub n: usize,
    pub ids: u64,
    pub slots: usize,
    /// 0 when every slot reads the same activations.
    pub stride: usize,
}

/// The routed experts of one token.
pub fn experts(gpu: &Gpu, w: &Weights, r: Routed, q: Q8, y: Rows) -> Result<()> {
    let threads = threads_per_row(gpu, r.n, w.k, r.slots);
    let args = args![
        w.ptr, r.ids, q.values, q.scales, r.stride as i32, y.ptr, y.stride as i32, r.n as i32, w.k as i32,
        threads as i32,
    ];
    gpu.launch(&format!("bt_mv_q_ex_{}", w.fmt), ((r.n * threads).div_ceil(256), r.slots), 256, args)
}

/// `experts` and the shared expert `shared`, as the slot after the last: in one launch when both formats allow it.
pub fn experts_and_shared(gpu: &Gpu, w: &Weights, shared: &Weights, r: Routed, q: Q8, y: Rows) -> Result<()> {
    ensure!(shared.n == r.n && shared.k == w.k, "the shared expert has another shape than the routed ones");
    if !ROUTED.contains(&w.fmt) || !SHARED.contains(&shared.fmt) {
        experts(gpu, w, r, q, y)?;
        let last = y.ptr + (r.slots * y.stride * 4) as u64;
        ensure!(!codecs::is_float(shared.fmt), "no kernel for a shared expert in float format {}", shared.fmt);
        return matvec(gpu, shared, 0, q.at(r.slots * r.stride), last, false);
    }
    let slots = r.slots + 1;
    let threads = threads_per_row(gpu, r.n, w.k, slots);
    let args = args![
        w.ptr, shared.ptr, r.ids, q.values, q.scales, r.stride as i32, y.ptr, y.stride as i32, r.n as i32, w.k as i32,
        threads as i32,
    ];
    let name = format!("bt_mv_q_ex2_{}_{}", w.fmt, shared.fmt);
    gpu.launch(&name, ((r.n * threads).div_ceil(256), slots), 256, args)
}

/// The rows `ids[0..count]` (i32, on the device) of W as f32, one after the other from `out` on.
pub fn gather_rows(gpu: &Gpu, w: &Weights, ids: u64, count: usize, out: u64) -> Result<()> {
    gpu.launch("bt_rows", count, 128, args![w.ptr, w.fmt as i32, ids, w.k as i32, out])
}

/// The routed experts of a batch, grouped so that tokens which use the same expert are multiplied together. Entry e of
/// the batch is slot e % used of token e / used.
#[derive(Clone, Copy)]
pub struct Groups {
    /// The entries, sorted by expert.
    entries: u64,
    /// Runs of at most `width` entries of one expert, and on the device how many there are.
    tiles: u64,
    count: u64,
    width: usize,
    most: usize,
    /// Tokens of the batch.
    t: usize,
}

/// Room for the groups of a batch in memory that the caller keeps.
#[derive(Clone, Copy)]
pub struct GroupRoom {
    entries: u64,
    tiles: u64,
    count: u64,
    most: usize,
}

/// `GroupRoom` with its memory.
pub struct GroupBuf {
    room: GroupRoom,
    _memory: DevBuf,
}

impl GroupBuf {
    pub fn new(gpu: &Gpu, entries: usize) -> Result<Self> {
        let memory = gpu.alloc(GroupRoom::values(entries) * 4)?;
        Ok(Self { room: GroupRoom::new(memory.ptr, entries), _memory: memory })
    }
}

impl Deref for GroupBuf {
    type Target = GroupRoom;

    fn deref(&self) -> &GroupRoom {
        &self.room
    }
}

impl GroupRoom {
    /// Values of 4 bytes that so many entries take; for several times as many it is enough to take as much each time.
    pub const fn values(entries: usize) -> usize {
        // no tile is empty; the number of tiles takes one more, and keeps the tiles where they may be
        5 * entries + 1
    }

    /// Room for `entries` at `ptr`, a multiple of 16.
    pub fn new(ptr: u64, entries: usize) -> Self {
        assert!(ptr.is_multiple_of(16), "tiles have to start at a multiple of 16 bytes");
        let at = |values: usize| ptr + (values * 4) as u64;
        Self { tiles: ptr, entries: at(4 * entries), count: at(5 * entries), most: entries }
    }

    /// Group the entries of `t` tokens that use `used` experts each, `ids` (i32, on the device), with `width` (8, 16,
    /// 32 or 64) entries to a tile.
    pub fn group(&self, gpu: &Gpu, ids: u64, t: usize, used: usize, n_experts: usize, width: usize) -> Result<Groups> {
        let n = t * used;
        ensure!(n <= self.most && n_experts <= 1024, "cannot group {n} uses of {n_experts} experts");
        let [entries, tiles, count] = self.parts();
        let args = args![ids, n as i32, n_experts as i32, width as i32, entries, tiles, count];
        gpu.launch("bt_moe_group", 1, 1024, args)?;
        Ok(self.grouped(t, used, n_experts, width))
    }

    /// What `group` returns, when another kernel does its work with `moe_group`.
    pub fn grouped(&self, t: usize, used: usize, n_experts: usize, width: usize) -> Groups {
        let ([entries, tiles, count], n) = (self.parts(), t * used);
        Groups { entries, tiles, count, width, most: (n.div_ceil(width) + n_experts).min(n), t }
    }

    /// Where `moe_group` puts the entries, the tiles and their number.
    pub fn parts(&self) -> [u64; 3] {
        [self.entries, self.tiles, self.count]
    }
}

/// Tokens per tile of a dense product. Each weight that is decoded is used for all of a tile's.
fn tile_width(t: usize) -> usize {
    match t {
        65.. => 128,
        33.. => 64,
        17.. => 32,
        9.. => 16,
        _ => 8,
    }
}

/// How many of a product's tiles are computed whole, and in how many slices of K the others: those that are left over
/// when all multiprocessors have had the same number of them. `room` is how many slices the scratch can take.
pub(crate) fn slices(sms: usize, tiles: usize, k: usize, room: usize) -> (usize, usize) {
    let left = tiles % sms;
    // how long they take, in tiles, and a little for adding up
    let time = |slices: usize| (left * slices).div_ceil(sms) as f64 / slices as f64 + 0.01 * (slices - 1) as f64;
    let most = 16.min(k / 256).min(room / left.max(1)).max(1);
    let best = (1..=most).min_by(|&a, &b| time(a).total_cmp(&time(b))).unwrap();
    if left == 0 || best == 1 { (tiles, 1) } else { (tiles - left, best) }
}

/// Tokens of the narrow tiles, whose time is that of reading the weights.
const FEW: usize = 16;

/// The same for narrow tiles, of `bytes` of weights each, which are all cut alike. Two of their blocks fit on a
/// multiprocessor. The fewer run at once, the less of the memory's bandwidth they get: n blocks n / (n + half as many
/// as there are multiprocessors) of it, so the last ones take long. Adding up takes as long as reading 3 MB (all
/// measured on an RTX 3090).
pub(crate) fn slices_of_all(sms: usize, tiles: usize, bytes: usize, k: usize, room: usize) -> (usize, usize) {
    let time = |slices: usize| {
        let rounds = (tiles * slices).div_ceil(2 * sms) as f64;
        let adding = if slices > 1 { 3e6 / bytes as f64 } else { 0.0 };
        tiles as f64 + sms as f64 / 2.0 * rounds / slices as f64 + adding
    };
    let most = 8.min(k / 512).min(room / tiles).max(1);
    let best = (1..=most).min_by(|&a, &b| time(a).total_cmp(&time(b))).unwrap();
    if best == 1 { (tiles, 1) } else { (0, best) }
}

/// Rows a block of the kernel for tiles of so many tokens takes (`BT_MM_Q_TILE`).
fn rows_per_tile(width: usize) -> usize {
    if width <= 32 { 64 } else { 128 }
}

/// And its threads (`mmq::threads`).
fn threads_per_tile(width: usize) -> usize {
    if width == 128 { 512 } else { 256 }
}

fn has_matmul(w: &Weights) -> bool {
    w.k % 64 == 0 && !codecs::is_float(w.fmt)
}

/// From how many tokens on the kernel whose threads take several rows of a large matrix is the faster one (measured on
/// an RTX 3090): the sooner, the less work it is to decode a format.
fn shared_from(fmt: u32) -> usize {
    match fmt {
        18 | 21 => 3,
        10 | 11 => usize::MAX,
        _ => 2,
    }
}

/// The same for the kernel for tiles, with enough rows for most of the GPU. Several matrices that are too small to
/// fill it one by one are always faster together, which only the tiles can do.
fn tiled_from(products: &[(Weights, Rows)], sms: usize) -> usize {
    let tiles = |(w, _): &(Weights, Rows)| w.n.div_ceil(rows_per_tile(SHORT));
    if products.len() > 1 && products.iter().all(|p| tiles(p) < sms) {
        return 2;
    }
    if products.iter().map(tiles).sum::<usize>() < 3 * sms / 4 {
        return SHORT + 1;
    }
    match products[0].0.fmt {
        23 => 4,
        12 | 13 | 19 | 29 => 5,
        8 | 17 | 22 | 108 => 6,
        2 | 3 | 6 | 7 | 14 | 16 | 18 | 20 | 21 | 39 | 42 => 7,
        _ => SHORT + 1,
    }
}

/// As in `mmq::Part`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TilePart {
    w: u64,
    y: u64,
    n: i32,
    stride: i32,
    end: i32,
    unused: i32,
}

/// Matrices that go into one launch of the kernels for tiles.
const TOGETHER_IN_TILES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TileParts([TilePart; TOGETHER_IN_TILES]);

// SAFETY: it is laid out like the struct of the kernel
unsafe impl Param for TileParts {}

impl TileParts {
    /// The matrices of some products, and how many tiles they have.
    fn new(products: &[(Weights, Rows)], tiles: impl Fn(usize) -> usize) -> (Self, usize) {
        let (mut parts, mut end) = (Self::default(), 0);
        for (part, (w, y)) in parts.0.iter_mut().zip(products) {
            end += tiles(w.n);
            *part = TilePart { w: w.ptr, y: y.ptr, n: w.n as i32, stride: y.stride as i32, end: end as i32, unused: 0 };
        }
        (parts, end)
    }
}

/// Y = X W^T for `t` tokens: row i of `y` is W times the `w.k` activations from `q.at(i * w.k)`. With `scratch`, a
/// product too small to fill the GPU is split along K and its parts are summed.
pub fn matmul(gpu: &Gpu, w: &Weights, q: Q8, y: Rows, t: usize, scratch: Option<&DevBuf>) -> Result<()> {
    matmuls(gpu, &[(*w, y)], q, t, scratch)
}

/// `matmul` of several quantized matrices with the same activations, with one launch for those of the same format.
pub fn matmuls(gpu: &Gpu, products: &[(Weights, Rows)], q: Q8, t: usize, scratch: Option<&DevBuf>) -> Result<()> {
    let mut left = woven::mixed(gpu, products, q, t)?;
    while let Some(&(first, _)) = left.first() {
        let (alike, others): (Vec<_>, Vec<_>) =
            left.into_iter().partition(|(w, _)| (w.fmt, w.k) == (first.fmt, first.k));
        alike.chunks(TOGETHER_IN_TILES).try_for_each(|products| matmuls_alike(gpu, products, q, t, scratch))?;
        left = others;
    }
    Ok(())
}

fn matmuls_alike(gpu: &Gpu, products: &[(Weights, Rows)], q: Q8, t: usize, scratch: Option<&DevBuf>) -> Result<()> {
    let first = &products[0].0;
    if first.is_woven() {
        return woven::products(gpu, products, q, t, scratch);
    }
    if !has_matmul(first) {
        ensure!(!codecs::is_float(first.fmt), "matmul takes quantized weights, not format {}", first.fmt);
        return products.iter().try_for_each(|(w, y)| {
            (0..t).try_for_each(|i| matvec(gpu, w, 0, q.at(i * w.k), y.ptr + (i * y.stride * 4) as u64, false))
        });
    }
    if t > SHORT || (t > 1 && t >= tiled_from(products, gpu.info.sm_count)) {
        return matmul_with(gpu, products, q, t, scratch, tile_width(t));
    }
    products.iter().try_for_each(|(w, y)| {
        if t >= shared_from(w.fmt) && threads_per_row(gpu, w.n, w.k, 1) == 32 {
            let args = args![w.ptr, w.n as i32, w.k as i32, q.values, q.scales, y.ptr, y.stride as i32];
            return gpu.launch(&format!("bt_mv_qr_{}_{t}", w.fmt), w.n.div_ceil(32), 256, args);
        }
        short(gpu, w, w.n, q, *y, t, None)
    })
}

/// `matmuls` of up to four matrices of one format and width, with 8, 16, 32, 64 or 128 tokens to a tile.
pub fn matmul_with(
    gpu: &Gpu,
    products: &[(Weights, Rows)],
    q: Q8,
    t: usize,
    scratch: Option<&DevBuf>,
    width: usize,
) -> Result<()> {
    let (first, rows) = (products[0].0, rows_per_tile(width));
    let alike = products.iter().all(|(w, _)| (w.fmt, w.k) == (first.fmt, first.k));
    ensure!(alike && products.len() <= TOGETHER_IN_TILES, "{} matrices of several kinds at once", products.len());
    let (to, tiles) = TileParts::new(products, |n| n.div_ceil(rows) * t.div_ceil(width));
    let room = scratch.map_or(0, |s| s.bytes / (rows * width * 4));
    let (whole, slices) = if width <= FEW {
        slices_of_all(gpu.info.sm_count, tiles, rows * codecs::row_bytes(first.fmt, first.k), first.k, room)
    } else {
        slices(gpu.info.sm_count, tiles, first.k, room)
    };
    let slice = first.k.div_ceil(slices).next_multiple_of(128);
    let slices = first.k.div_ceil(slice);
    let parts = scratch.map_or(0, |s| s.ptr);
    let args = args![
        to, first.k as i32, q.values, q.scales, t as i32, 0u64, 1i32, 0u64, 0u64, whole as i32, slices as i32,
        slice as i32, parts,
    ];
    let left = tiles - whole;
    gpu.launch(&format!("bt_mm_q_{}_{width}", first.fmt), whole + left * slices, threads_per_tile(width), args)?;
    if left == 0 {
        return Ok(());
    }
    gpu.launch("bt_sum_tiles", left * rows * width / 256, 256, args![
        parts, slices as i32, whole as i32, tiles as i32, rows as i32, width as i32, to, t as i32,
    ])
}

/// Most tokens `bt_mv_mixed_T` takes: with more, it is faster to read every weight once per tile (measured on an RTX
/// 3090).
const MIXED: usize = 4;

/// `matmuls` and `matmul_float` for matrices of any formats that read the same activations: `x`, and `q` for the
/// quantized ones.
pub fn products(
    gpu: &Gpu,
    all: &[(Weights, Rows)],
    x: u64,
    q: Q8,
    t: usize,
    scratch: Option<&DevBuf>,
) -> Result<()> {
    let k = all.first().map_or(0, |(w, _)| w.k);
    let mixable = |w: &Weights| {
        // the float kernel loads 16 bytes at a time
        let float = matches!(w.fmt, codecs::F32 | codecs::BF16) && k % 128 == 0 && x % 16 == 0 && w.ptr % 16 == 0;
        w.k == k && threads_per_row(gpu, w.n, k, 1) >= 32 && (TOGETHER.contains(&w.fmt) || float)
    };
    let (mixed, mut left): (Vec<_>, Vec<_>) = all.iter().partition(|(w, _)| mixable(w));
    if (2..=MIXED).contains(&t) && mixed.len() > 1 {
        mixed.chunks(8).try_for_each(|products| products_mixed(gpu, products, x, q, t))?;
    } else {
        left = all.to_vec();
    }
    let (float, quantized): (Vec<_>, Vec<_>) = left.into_iter().partition(|(w, _)| codecs::is_float(w.fmt));
    matmuls(gpu, &quantized, q, t, scratch)?;
    float.into_iter().try_for_each(|(w, y)| matmul_float(gpu, &w, Rows { ptr: x, stride: w.k }, y, t, scratch))
}

fn products_mixed(gpu: &Gpu, products: &[(Weights, Rows)], x: u64, q: Q8, t: usize) -> Result<()> {
    let (mut parts, mut blocks) = (MixedParts::default(), 0);
    for (part, (w, y)) in parts.0.iter_mut().zip(products) {
        blocks += w.n.div_ceil(if codecs::is_float(w.fmt) { 8 } else { 32 });
        let (n, fmt, end, stride) = (w.n as i32, w.fmt as i32, blocks as i32, y.stride as i32);
        *part = MixedPart { w: w.ptr, y: y.ptr, n, fmt, end, stride };
    }
    let args = args![parts, x, q.values, q.scales, products[0].0.k as i32];
    gpu.launch(&format!("bt_mv_mixed_{t}"), blocks, 256, args)
}

/// Every entry's product with its expert's `n` rows of the stacked `w`: entry e reads the activations of row
/// e / `share` and writes row e of `y`. `share` is the number of experts a token uses when they all read the token's
/// activations, 1 when every entry has its own.
pub fn matmul_experts(gpu: &Gpu, w: &Weights, n: usize, q: Q8, y: Rows, g: &Groups, share: usize) -> Result<()> {
    ensure!(has_matmul(w), "no batched kernel for experts of {} values in format {}", w.k, w.fmt);
    if g.t <= SHORT && g.width <= SHORT {
        return short(gpu, w, n, q, y, 0, Some((g, share)));
    }
    let (to, _) = TileParts::new(&[(Weights { n, ..*w }, y)], |_| 0);
    let args = args![
        to, w.k as i32, q.values, q.scales, 0i32, g.entries, share as i32, g.tiles, g.count, i32::MAX, 1i32,
        w.k as i32, 0u64,
    ];
    let grid = (n.div_ceil(rows_per_tile(g.width)), g.most);
    gpu.launch(&format!("bt_mm_q_{}_{}", w.fmt, g.width), grid, threads_per_tile(g.width), args)
}

fn short(
    gpu: &Gpu,
    w: &Weights,
    n: usize,
    q: Q8,
    y: Rows,
    t: usize,
    groups: Option<(&Groups, usize)>,
) -> Result<()> {
    let (entries, share, tiles, count, most) =
        groups.map_or((0, 1, 0, 0, 1), |(g, share)| (g.entries, share, g.tiles, g.count, g.most));
    let threads = threads_per_row(gpu, n, w.k, most);
    let args = args![
        w.ptr, n as i32, w.k as i32, q.values, q.scales, y.ptr, y.stride as i32, t as i32,
        entries, share as i32, tiles, count, threads as i32,
    ];
    let rows = if groups.is_some() { expert_rows(threads) } else { 1 };
    gpu.launch(&format!("bt_mv_qt_{}", w.fmt), ((n * threads).div_ceil(256 * rows), most), 256, args)
}

/// Rows of an expert that a thread takes when so many share each: as in `short.cu`.
fn expert_rows(threads: usize) -> usize {
    match threads {
        16 => 4,
        32 => 2,
        _ => 1,
    }
}

/// The shared expert of a batch: `t` tokens, their activations and where the products go.
#[derive(Clone, Copy)]
pub struct SharedExpert {
    pub w: Weights,
    pub q: Q8,
    pub y: Rows,
    pub t: usize,
}

/// `matmul_experts` and the shared expert's `matmul`: in one launch on a short pass when both formats allow it.
#[allow(clippy::too_many_arguments)]
pub fn matmul_experts_and_shared(
    gpu: &Gpu,
    w: &Weights,
    q: Q8,
    y: Rows,
    g: &Groups,
    share: usize,
    shared: SharedExpert,
    scratch: Option<&DevBuf>,
) -> Result<()> {
    let SharedExpert { w: ws, q: qs, y: ys, t } = shared;
    let n = ws.n;
    let threads = threads_per_row(gpu, n, w.k, g.most);
    let together = t <= SHORT
        && g.width <= SHORT
        && ROUTED.contains(&w.fmt)
        && SHARED.contains(&ws.fmt)
        && ws.k == w.k
        && w.k % 128 == 0
        && (threads == 16 || threads == 32);
    if !together {
        matmul_experts(gpu, w, n, q, y, g, share)?;
        return matmul(gpu, &ws, qs, ys, t, scratch);
    }
    let args = args![
        w.ptr, ws.ptr, n as i32, w.k as i32, q.values, q.scales, y.ptr, y.stride as i32, t as i32,
        g.entries, share as i32, g.tiles, g.count, threads as i32, qs.values, qs.scales, ys.ptr, ys.stride as i32,
    ];
    let grid = ((n * threads).div_ceil(256 * expert_rows(threads)), g.most + 1);
    gpu.launch(&format!("bt_mv_qt_g2_{}_{}", w.fmt, ws.fmt), grid, 256, args)
}

/// `matmul` of float weights with the f32 activations `x`; `w.k` is a multiple of 16.
pub fn matmul_float(gpu: &Gpu, w: &Weights, x: Rows, y: Rows, t: usize, scratch: Option<&DevBuf>) -> Result<()> {
    ensure!(codecs::is_float(w.fmt) && w.k % 16 == 0, "no kernel for {} values in format {}", w.k, w.fmt);
    // the faster kernels have no F16 and load 16 bytes at a time
    let aligned = w.fmt != codecs::F16 && x.stride % 4 == 0 && x.ptr % 16 == 0 && w.ptr % 16 == 0;
    let (n, k) = (w.n, w.k);
    if t <= SHORT && aligned && k % 128 == 0 {
        // more warps per row, up to 8, while there are fewer than 16 per SM
        let mut warps = 1;
        while warps < 8 && k % (256 * warps) == 0 && n * warps < 128 * gpu.info.sm_count {
            warps *= 2;
        }
        let args = args![
            w.ptr, w.fmt as i32, n as i32, k as i32, x.ptr, x.stride as i32, y.ptr, y.stride as i32, t as i32,
            warps as i32,
        ];
        return gpu.launch("bt_mv_ft", n.div_ceil(8 / warps), 256, args);
    }
    let tensor_cores = gpu.info.compute_capability.0 >= 8 && aligned && k % 32 == 0;
    let (name, rows, unit) = if tensor_cores { ("bt_mm_fm", 128, 32) } else { ("bt_mm_f", 64, 16) };
    let grid = (n.div_ceil(rows), t.div_ceil(64));
    let split = Split::new(gpu, grid.0 * grid.1, k, unit, t * y.stride, scratch);
    let args = args![
        w.ptr, w.fmt as i32, n as i32, k as i32, x.ptr, x.stride as i32, split.out(y).ptr, y.stride as i32, t as i32,
        split.k as i32, (t * y.stride) as i64,
    ];
    gpu.launch(name, (grid.0, grid.1, split.parts), 256, args)?;
    split.sum(gpu, y, n, t)
}

/// A product cut along K into parts of `k` values, each with its own partial sums.
struct Split {
    parts: usize,
    k: usize,
    scratch: u64,
}

impl Split {
    /// Enough parts for `blocks` blocks to fill the GPU one and a half times, as far as `scratch` holds `size` values
    /// for each. If they are a few more than the multiprocessors, a second round would leave most of the GPU idle:
    /// three parts of long rows all run at once (measured on an RTX 3090, where two parts of more blocks do not pay).
    fn new(gpu: &Gpu, blocks: usize, k: usize, unit: usize, size: usize, scratch: Option<&DevBuf>) -> Self {
        let whole = Self { parts: 1, k, scratch: 0 };
        let sms = gpu.info.sm_count;
        let wanted = match blocks {
            _ if blocks < sms => (3 * sms / 2).div_ceil(blocks),
            _ if 3 * blocks <= 4 * sms && k >= 3072 => 3,
            _ => return whole,
        };
        let Some(scratch) = scratch else { return whole };
        let parts = wanted.min(16).min(k / (2 * unit)).min(scratch.bytes / (4 * size));
        if parts <= 1 {
            return whole;
        }
        let part = k.div_ceil(parts).next_multiple_of(unit);
        Self { parts: k.div_ceil(part), k: part, scratch: scratch.ptr }
    }

    /// Where the kernel writes.
    fn out(&self, y: Rows) -> Rows {
        if self.parts > 1 { Rows { ptr: self.scratch, ..y } } else { y }
    }

    fn sum(&self, gpu: &Gpu, y: Rows, n: usize, t: usize) -> Result<()> {
        if self.parts == 1 {
            return Ok(());
        }
        let size = (t * y.stride) as i64;
        let args = args![self.scratch, self.parts as i32, size, y.ptr, y.stride as i32, n as i32, t as i32];
        gpu.launch("bt_sum_parts", (n * t).div_ceil(256), 256, args)
    }
}
