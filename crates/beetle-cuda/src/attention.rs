//! Attention over what a stream has read: heads of several sizes, with or without a gate on the output, over all
//! positions, the last ones, or a list of them (`attention.cu`, `attention_prefix.cu`). A family launches it through a
//! `Step`, with weights, state and scratch of its own.

use anyhow::{Result, ensure};
use beetle_core::codecs;

use crate::gated::{Step, Tokens};
use crate::kv::KvFormats;
use crate::ops::{self, Matrix};
use crate::{DevBuf, Gpu, PerStream, args};

pub struct Attention {
    pub q: Matrix,
    pub gate: Gate,
    /// Without it the layer reads what another one remembers.
    pub k: Option<Matrix>,
    /// Without it the values are the keys, before their norm.
    pub v: Option<Matrix>,
    /// Whether a head's values are divided by their root mean square.
    pub unit_values: bool,
    /// Weights of the norms of a head's queries and keys, if it has them.
    pub q_norm: Option<DevBuf>,
    pub k_norm: Option<DevBuf>,
    pub out: Matrix,
}

/// What the output is multiplied by, after a sigmoid: a value for each of its own, but for `Heads`.
pub enum Gate {
    None,
    /// The matrix of the queries has the rows of the gate too: after those of each head,
    PerHead,
    /// or after those of all heads.
    Behind,
    Own(Matrix),
    /// One value for all of a head's.
    Heads(Matrix),
}

#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub queries: usize,
    /// Heads of keys and values.
    pub kv: usize,
    /// Values per head.
    pub size: usize,
    pub n_rot: usize,
    pub eps: f32,
    /// What the scores are multiplied by.
    pub scale: f32,
}

/// Values of the largest heads.
const WIDEST: usize = 512;

impl Heads {
    /// With the usual scale.
    pub fn new(queries: usize, kv: usize, size: usize, n_rot: usize, eps: f32) -> Self {
        Self { queries, kv, size, n_rot, eps, scale: 1.0 / (size as f32).sqrt() }
    }

    /// Query heads per KV head.
    fn group(&self) -> usize {
        self.queries / self.kv
    }

    /// Whether the kernels are there for it.
    pub fn check(&self) -> Result<()> {
        ensure!((1..=256).contains(&self.queries) && (1..=self.queries).contains(&self.kv), "{self:?}");
        let groups: &[usize] = match self.size {
            WIDEST => &[1, 2, 4, 8, 16],
            256 => &[1, 2, 4, 6, 8, 16],
            128 => &[1, 2, 4, 8, 16],
            64 => &[1, 2, 4, 8],
            size => anyhow::bail!("heads of {size} values are not supported"),
        };
        let supported = self.queries % self.kv == 0 && groups.contains(&self.group());
        ensure!(supported, "{} query heads over {} KV heads are not supported", self.queries, self.kv);
        ensure!(self.n_rot <= self.size && self.n_rot % 2 == 0, "{} of {} values rotated", self.n_rot, self.size);
        Ok(())
    }

    /// Blocks of threads that share the query heads of a KV head, as in `bt_attn_split_HD_G`.
    fn split(&self) -> usize {
        match self.size {
            WIDEST => self.group().div_ceil(4),
            256 => self.group().div_ceil(8),
            _ => 1,
        }
    }

    /// Bytes of shared memory that `bt_attn_prefix_HD_G` has to ask for: room for 64 rows of queries, 16 of keys and 16
    /// of values.
    fn shared(size: usize) -> usize {
        if size > 256 { 96 * size * 2 } else { 0 }
    }

    /// Values of all query heads.
    pub fn values(&self) -> usize {
        self.queries * self.size
    }

    /// Values per token of each part of `Scratch`.
    pub fn scratch(&self, chunks: usize) -> [usize; 7] {
        let (q, kv) = (self.values(), self.kv * self.size);
        [2 * q, kv, kv, q, q, q * chunks, 2 * self.queries * chunks]
    }
}

pub struct Scratch {
    /// Queries, and the output gate.
    pub q_gate: u64,
    pub k: u64,
    pub v: u64,
    pub q: u64,
    pub out: u64,
    /// Per chunk of cells: the partial output, and its largest score with its sum of weights.
    pub partial: u64,
    pub partial_sums: u64,
    pub chunks: usize,
}

impl Scratch {
    /// Of the parts that `Heads::scratch` gives the sizes of.
    pub fn new(parts: &[u64], chunks: usize) -> Self {
        let &[q_gate, k, v, q, out, partial, partial_sums] = parts else { panic!("attention has seven parts") };
        Self { q_gate, k, v, q, out, partial, partial_sums, chunks }
    }
}

/// The keys and values an attention layer remembers.
#[derive(Clone, Copy)]
pub struct Cache<'a> {
    pub k: &'a PerStream,
    pub v: &'a PerStream,
    pub formats: KvFormats,
    /// Cells of a stream.
    pub cells: usize,
    /// The cells are a ring: a position past the last one takes the place of the oldest.
    pub ring: bool,
}

impl Cache<'_> {
    fn wrap(&self) -> i32 {
        if self.ring { self.cells as i32 } else { 0 }
    }
}

/// Where the tokens are: the first one's position on the device (not read with `Tokens::OfStreams`), and each
/// stream's rope table (`rope_table`).
#[derive(Clone, Copy)]
pub struct Places<'a> {
    pub position: u64,
    pub rope: &'a PerStream,
}

/// The cells each token attends to.
#[derive(Clone, Copy)]
pub enum Cells {
    /// `count[t]` cells listed at `list[t * stride]` (i32).
    Listed { list: u64, count: u64, stride: usize },
    /// Those that `Step::spans` wrote, with room for `SPAN` bytes per token.
    Spans(u64),
}

/// Bytes of a row of `Step::spans`.
pub const SPAN: usize = 16;

/// Which positions the tokens of a chunk attend to: from the last one of so many before each (0: from the first) to the
/// token itself. `end`: the position after the last token's, if it is known: not if the pass is recorded, to be
/// replayed at any position.
#[derive(Clone, Copy)]
pub struct Prefix {
    pub position: u64,
    pub end: Option<usize>,
    pub window: usize,
    /// For tokens that attend to some after them too, up to a position (i32) for each, which never decreases; or 0.
    pub ends: u64,
}

/// Which cells the tokens of a prompt that is read whole attend to, also those after them: the first `shared`, and for
/// token t those from `own[2 t]` up to `own[2 t + 1]` (i32). The prompt starts at cell 0.
#[derive(Clone, Copy)]
pub struct Sets {
    pub position: u64,
    pub own: u64,
    pub shared: usize,
}

impl Sets {
    /// Heads that `Step::attend_sets` is there for.
    pub fn check(h: Heads) -> Result<()> {
        let supported = [64, 128].contains(&h.size) && [1, 2, 4, 8].contains(&h.group());
        ensure!(supported, "reading both ways with {} heads of {} values over {}", h.queries, h.size, h.kv);
        Ok(())
    }

    /// The table `own` of a prompt of which the first `shared` tokens are read by all, and by those the whole prompt,
    /// or with `apart` only they themselves. The others are in sets that do not read each other: each ends where the
    /// next one starts, at one of `ends`.
    pub fn table(shared: usize, ends: &[usize], apart: bool) -> Vec<[i32; 2]> {
        let end = ends.last().copied().filter(|_| !apart).unwrap_or(shared);
        let mut table = vec![[0, end as i32]; shared];
        for &end in ends {
            let start = table.len();
            table.resize(end, [start as i32, end as i32]);
        }
        table
    }

    /// The same as lists for GPUs without `has_prefix`: a row of cells for each token, as long as the prompt, and how
    /// many each has.
    pub fn cells(shared: usize, table: &[[i32; 2]]) -> (Vec<i32>, Vec<i32>) {
        let (t, shared) = (table.len(), shared as i32);
        let (mut cells, mut counts) = (Vec::with_capacity(t * t), Vec::with_capacity(t));
        for (i, &[from, to]) in table.iter().enumerate() {
            cells.extend((0..shared).chain(from.max(shared)..to));
            counts.push((cells.len() - i * t) as i32);
            cells.resize((i + 1) * t, 0);
        }
        (cells, counts)
    }
}

/// Rows of the queries or the gate: value i of a head is at `ptr + y * row + h * head + i * value`, in values.
struct HeadRows {
    ptr: u64,
    row: i32,
    head: i32,
    value: i32,
}

/// Where the queries and the gate are after their products, for `t` tokens.
fn layout(w: &Attention, h: Heads, m: &Scratch, t: usize) -> (HeadRows, HeadRows) {
    let (n, size) = (h.values(), h.size);
    let rows = |at: usize, row: usize, head: usize| HeadRows {
        ptr: m.q_gate + (at * 4) as u64,
        row: row as i32,
        head: head as i32,
        value: 1,
    };
    match w.gate {
        Gate::None => (rows(0, n, size), HeadRows { ptr: 0, row: 0, head: 0, value: 0 }),
        Gate::PerHead => (rows(0, 2 * n, 2 * size), rows(size, 2 * n, 2 * size)),
        Gate::Behind => (rows(0, 2 * n, size), rows(n, 2 * n, size)),
        Gate::Own(_) => (rows(0, n, size), rows(t * n, n, size)),
        Gate::Heads(_) => (rows(0, n, size), HeadRows { value: 0, ..rows(t * n, h.queries, 1) }),
    }
}

impl Step<'_> {
    /// The products that attention over `x` starts with.
    pub fn attention_in<'a>(&self, w: &'a Attention, h: Heads, m: &Scratch) -> Vec<(&'a Matrix, u64)> {
        let mut products = vec![(&w.q, m.q_gate)];
        products.extend(w.k.iter().map(|k| (k, m.k)).chain(w.v.iter().map(|v| (v, m.v))));
        if let Gate::Own(gate) | Gate::Heads(gate) = &w.gate {
            products.push((gate, layout(w, h, m, self.t).1.ptr));
        }
        products
    }

    /// Norm and rotate the queries, and add the keys and values, if the layer has some, to the cache. The products are
    /// in `m` already.
    pub fn remember(&self, w: &Attention, h: Heads, cache: Cache, at: Places, m: &Scratch) -> Result<()> {
        self.prepare(w, h, h.queries, cache, at, m)
    }

    /// Only add the keys and values.
    pub fn remember_only(&self, w: &Attention, h: Heads, cache: Cache, at: Places, m: &Scratch) -> Result<()> {
        self.prepare(w, h, 0, cache, at, m)
    }

    fn prepare(&self, w: &Attention, h: Heads, queries: usize, cache: Cache, at: Places, m: &Scratch) -> Result<()> {
        let (hd, kv) = (h.size, if w.k.is_some() { h.kv } else { 0 });
        let values = if w.v.is_some() { m.v } else { m.k };
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let (q, _) = layout(w, h, m, self.t);
        let norm = |w: &Option<DevBuf>| w.as_ref().map_or(0, |w| w.ptr);
        let (s, rows) = match self.tokens {
            Tokens::Next { stream } => (stream, 0),
            Tokens::OfStreams(rows) => (0, rows),
        };
        self.gpu.launch_shared("bt_attn_prep", (queries + kv, self.t), hd, hd * 4, args![
            q.ptr, q.row, q.head, m.k, values, norm(&w.q_norm), norm(&w.k_norm), m.q, cache.k.of(s), cache.v.of(s), kf,
            vf, at.position, rows, cache.cells as i32, cache.wrap(), queries as i32, h.kv as i32, hd as i32,
            h.n_rot as i32, at.rope.of(s), at.rope.stride() as i32, h.eps, w.unit_values as i32,
        ])
    }

    /// Whether the tensor cores can do a chunk whose tokens all attend to what is before them (`attend_prefix`).
    pub fn has_prefix(&self) -> bool {
        let info = &self.gpu.info;
        let can = info.compute_capability.0 >= 8 && Heads::shared(WIDEST) <= info.shared;
        can && !self.single && matches!(self.tokens, Tokens::Next { .. })
    }

    /// Attention of the next tokens of a stream over what is before each; the output at `y`.
    pub fn attend_prefix(&self, w: &Attention, h: Heads, cache: Cache, p: Prefix, m: &Scratch, y: u64) -> Result<()> {
        let (gpu, t, hd, group) = (self.gpu, self.t, h.size, h.group());
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let (width, chunks) = match p.end {
            Some(end) => {
                let first = if p.window == 0 { 0 } else { (end - t + 1).saturating_sub(p.window) };
                let cells = end - first;
                let width = cells.div_ceil(m.chunks).next_multiple_of(16).max(128);
                (width, cells.div_ceil(width))
            }
            None => (0, m.chunks),
        };
        let grid = (t.div_ceil(64 / group), h.kv, chunks);
        let (window, threads) = (p.window as i32, if hd > 256 { 256 } else { 128 });
        gpu.launch_shared(&format!("bt_attn_prefix_{hd}_{group}"), grid, threads, Heads::shared(hd), args![
            m.q, cache.k.of(self.stream()), cache.v.of(self.stream()), kf, vf, p.position, m.partial, m.partial_sums,
            t as i32, h.kv as i32, m.chunks as i32, width as i32, h.scale, window, cache.wrap(),
            p.ends,
        ])?;
        let (_, gate) = layout(w, h, m, t);
        gpu.launch("bt_attn_prefix_combine", (h.queries, t), hd, args![
            m.partial, m.partial_sums, gate.ptr, gate.row, gate.head, gate.value, m.out, p.position,
            h.queries as i32, m.chunks as i32, width as i32, hd as i32, window, 0i32,
            p.ends,
        ])?;
        self.attention_out(w, h, m, y)
    }

    /// Attention of a whole prompt that is read both ways, where `has_prefix`; the output at `y`.
    pub fn attend_sets(&self, w: &Attention, h: Heads, cache: Cache, s: Sets, m: &Scratch, y: u64) -> Result<()> {
        let (gpu, t, hd, group) = (self.gpu, self.t, h.size, h.group());
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let width = t.div_ceil(m.chunks).next_multiple_of(16).max(128);
        let grid = (t.div_ceil(64 / group), h.kv, t.div_ceil(width));
        gpu.launch(&format!("bt_attn_sets_{hd}_{group}"), grid, 128, args![
            m.q, cache.k.of(self.stream()), cache.v.of(self.stream()), kf, vf, s.position, m.partial, m.partial_sums,
            t as i32, h.kv as i32, m.chunks as i32, width as i32, h.scale, s.own, s.shared as i32,
        ])?;
        let (_, gate) = layout(w, h, m, t);
        gpu.launch("bt_attn_prefix_combine", (h.queries, t), hd, args![
            m.partial, m.partial_sums, gate.ptr, gate.row, gate.head, gate.value, m.out, s.position,
            h.queries as i32, m.chunks as i32, width as i32, hd as i32, 0i32, 1i32,
            0u64,
        ])?;
        self.attention_out(w, h, m, y)
    }

    /// Write which cells of a cache the tokens of a pass attend to, if that is everything before them or the last
    /// `window` positions: once, whatever the number of layers. Streams have `cells` cells each.
    pub fn spans(&self, position: u64, window: usize, cells: usize, ring: bool, spans: u64) -> Result<()> {
        self.write_spans(position, window, (cells, ring), (false, 0), spans)
    }

    /// The same for tokens that also attend to some after them: up to the position `ends` (i32) has for each.
    pub fn spans_until(
        &self,
        position: u64,
        window: usize,
        (cells, ring): (usize, bool),
        ends: u64,
        spans: u64,
    ) -> Result<()> {
        self.write_spans(position, window, (cells, ring), (false, ends), spans)
    }

    /// The same for tokens that attend to all of the pass, also to those after them.
    pub fn block_spans(&self, position: u64, window: usize, cells: usize, ring: bool, spans: u64) -> Result<()> {
        self.write_spans(position, window, (cells, ring), (true, 0), spans)
    }

    fn write_spans(
        &self,
        at: u64,
        window: usize,
        (cells, ring): (usize, bool),
        (block, ends): (bool, u64),
        y: u64,
    ) -> Result<()> {
        let rows = match self.tokens {
            Tokens::Next { .. } => 0u64,
            Tokens::OfStreams(rows) => rows,
        };
        self.gpu.launch("bt_attn_spans", self.t.div_ceil(256), 256, args![
            at, rows, cells as i32, window as i32, if ring { cells as i32 } else { 0 }, self.t as i32, block as i32,
            ends, y,
        ])
    }

    /// Attention over each token's cells; the output at `y`.
    pub fn attend(&self, w: &Attention, h: Heads, cache: Cache, cells: Cells, m: &Scratch, y: u64) -> Result<()> {
        // with a row table the cells are numbered over all streams
        let (k, v) = (cache.k.of(self.stream()), cache.v.of(self.stream()));
        let (kf, vf) = (cache.formats.keys as i32, cache.formats.values as i32);
        let (hd, chunks, heads, kv) = (h.size, m.chunks, h.queries as i32, h.kv as i32);
        let (list, count, stride) = match cells {
            Cells::Listed { list, count, stride } => (list, count, stride as i32),
            Cells::Spans(spans) => (0, spans, 0),
        };
        self.gpu.launch(&format!("bt_attn_split_{hd}_{}", h.group()), (h.kv * h.split(), chunks, self.t), 256, args![
            m.q, k, v, kf, vf, list, count, m.partial, m.partial_sums, kv, h.scale, stride, cache.wrap(),
        ])?;
        let (_, gate) = layout(w, h, m, self.t);
        self.gpu.launch("bt_attn_combine", (h.queries, self.t), hd, args![
            m.partial, m.partial_sums, gate.ptr, gate.row, gate.head, gate.value, m.out, heads, kv, chunks as i32,
            hd as i32, list, count,
        ])?;
        self.attention_out(w, h, m, y)
    }

    fn attention_out(&self, w: &Attention, h: Heads, m: &Scratch, y: u64) -> Result<()> {
        if !codecs::is_float(w.out.fmt) || !w.out.changes.is_empty() {
            self.q8.quantize(self.gpu, m.out, self.t * h.values())?;
        }
        self.products(m.out, &[(&w.out, y)])
    }
}

/// Chunks that the cells are split into per KV head, for `tokens` at once: two blocks per SM for one token, or for
/// three of a few.
pub fn chunks(gpu: &Gpu, kv: usize, tokens: usize) -> usize {
    let blocks = 2 * gpu.info.sm_count;
    match tokens {
        1 => (blocks / kv).clamp(1, MOST_CHUNKS),
        2..=ops::SHORT => (blocks / (3 * kv)).clamp(8, MOST_CHUNKS),
        _ => 8,
    }
}

/// The most there can be.
pub const MOST_CHUNKS: usize = 64;

/// What the kernels' `rope_at` reads: the frequency of each rotated pair as ggml computes it, then as integers the
/// position (0 time, 1 height, 2 width) each pair turns with, then a header that says there are no images, and whether
/// pairs are `neighbours` or half of the rotated values apart. `factors`: what each frequency is divided by, if not
/// empty.
pub fn rope_table(
    base: f32,
    n_rot: usize,
    sections: [u32; 4],
    neighbours: bool,
    factors: &[f32],
) -> Result<Vec<f32>> {
    let scale = base.powf(-2.0 / n_rot as f32);
    let pairs = n_rot / 2;
    // not powi, which rounds differently
    let mut table: Vec<f32> = (0..pairs).map(|p| scale.powf(p as f32)).collect();
    ensure!(factors.is_empty() || factors.len() == pairs, "{} factors for {pairs} frequencies", factors.len());
    table.iter_mut().zip(factors).for_each(|(frequency, factor)| *frequency /= factor);
    let plain = sections.iter().all(|&s| s == 0);
    for p in 0..pairs {
        let section = p % 3;
        // a pair outside the three sections would turn text differently from plain rope
        ensure!(plain || p < 3 * sections[section] as usize, "rope sections {sections:?} do not cover pair {p}");
        table.push(f32::from_bits(if plain { 0 } else { section as u32 }));
    }
    table.extend([0.0, 0.0, f32::from_bits(neighbours as u32), 0.0]);
    Ok(table)
}
