//! What a pass reads and writes on the GPU besides the weights: the state of the streams and the scratch.

use anyhow::{Result, ensure};
use monopoly_cuda::ops::{GroupBuf, Q8Buf};
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::Config;
use crate::kv::KvFormats;
use crate::vision::{Span, rope_places};

const F32: usize = size_of::<f32>();

/// A buffer with a part for each stream, one after the other.
pub struct PerStream {
    buf: DevBuf,
    /// Bytes of a part.
    pub part: usize,
}

impl PerStream {
    fn new(gpu: &Gpu, streams: usize, part: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(streams * part)?, part })
    }

    /// The address of a stream's part.
    pub fn of(&self, stream: usize) -> u64 {
        self.buf.at(stream * self.part)
    }

    /// The address of the first part, for the kernels that find each row's.
    pub fn all(&self) -> u64 {
        self.buf.ptr
    }

    /// 4-byte values of a part.
    pub fn stride(&self) -> usize {
        self.part / 4
    }
}

pub enum LayerState {
    /// The last inputs of the causal conv, and the recurrent state of each head.
    DeltaNet { conv: PerStream, s: PerStream },
    /// Keys and values per position; the indexer's raw keys of the unfinished block, and its pooled key per block.
    Attention { k: PerStream, v: PerStream, idx_ring: PerStream, idx_pool: PerStream },
}

/// The state of every stream: a sequence of its own each.
pub struct State {
    /// The trunk's layers, then the drafting head's if there is one.
    pub layers: Vec<LayerState>,
    /// The last inputs of the engram's causal conv.
    pub engram: Option<PerStream>,
    /// With a drafting head: the hyper-connection streams after the last token, which the head reads with the next.
    pub residual: Option<PerStream>,
    /// The rope table (`rope_table`), followed by room for a (t, h, w) position per cell for images.
    pub rope: PerStream,
    pub kv: KvFormats,
    /// Positions of each stream.
    pub positions: usize,
    /// The last positions the head's cache holds, or 0 when it holds all.
    pub window: usize,
}

/// How much state to make.
#[derive(Clone, Copy)]
pub struct Shape {
    pub kv: KvFormats,
    pub positions: usize,
    pub streams: usize,
    /// For the drafting head too.
    pub head: bool,
    pub window: usize,
}

impl State {
    pub fn new(gpu: &Gpu, c: &Config, shape: Shape) -> Result<Self> {
        let Shape { kv, positions, streams, head, window } = shape;
        let window = if window < positions { window } else { 0 };
        let part = |bytes: usize| PerStream::new(gpu, streams, bytes);
        let layer = |l: usize| -> Result<LayerState> {
            Ok(if c.is_recurrent[l] {
                LayerState::DeltaNet {
                    conv: part((c.ssm_conv - 1) * c.ssm_conv_dim() * F32)?,
                    s: part(c.ssm_value_dim() * c.ssm_head_dim * F32)?,
                }
            } else {
                let cells = if l == c.n_layer && window > 0 { window } else { positions };
                LayerState::Attention {
                    k: part(cells * c.n_head_kv * kv.keys.row_bytes())?,
                    v: part(cells * c.n_head_kv * kv.values.row_bytes())?,
                    idx_ring: part(c.idx_block * c.idx_head_dim * F32)?,
                    idx_pool: part(cells / c.idx_block * c.idx_head_dim * F32)?,
                }
            })
        };
        let mut table = rope_table(c.rope_base, c.n_rot, c.rope_sections)?;
        table.resize(table.len() + 3 * positions, 0.0);
        let rope = part(table.len() * F32)?;
        (0..streams).try_for_each(|s| gpu.write(rope.of(s), &table))?;
        Ok(Self {
            layers: (0..c.n_layer + usize::from(head)).map(layer).collect::<Result<_>>()?,
            engram: match &c.engram {
                Some(e) => Some(part((e.conv_kernel - 1) * e.ngram * c.hc_dim() * F32)?),
                None => None,
            },
            residual: if head { Some(part(c.hc_dim() * F32)?) } else { None },
            rope,
            kv,
            positions,
            window,
        })
    }

    /// Say where the images of a stream are, of which some were known already if there are any.
    pub fn place_images(&self, gpu: &Gpu, c: &Config, stream: usize, images: &[Span]) -> Result<()> {
        gpu.write(self.rope.of(stream) + (c.n_rot * F32) as u64, &rope_places(images))
    }

    /// The pieces of a stream's state that every token changes, as (address, bytes). The rest is per position, and
    /// what the first positions hold stays valid whatever follows them. `trunk`: without the drafting head's.
    pub fn recurrent(&self, c: &Config, stream: usize, trunk: bool) -> Vec<(u64, usize)> {
        let layers = if trunk { &self.layers[..c.n_layer] } else { &self.layers[..] };
        let mut pieces: Vec<&PerStream> = Vec::new();
        for layer in layers {
            match layer {
                LayerState::DeltaNet { conv, s } => pieces.extend([s, conv]),
                LayerState::Attention { idx_ring, .. } => pieces.push(idx_ring),
            }
        }
        pieces.extend(&self.engram);
        if !trunk {
            pieces.extend(&self.residual);
        }
        pieces.iter().map(|p| (p.of(stream), p.part)).collect()
    }

    /// VRAM per position of a stream.
    pub fn bytes_per_position(c: &Config, kv: KvFormats, head: bool, window: usize) -> usize {
        let layers = c.n_attention_layers() + usize::from(head && window == 0);
        layers * Self::layer_bytes_per_position(c, kv) + 3 * F32
    }

    fn layer_bytes_per_position(c: &Config, kv: KvFormats) -> usize {
        c.n_head_kv * kv.row_bytes() + (c.idx_head_dim * F32).div_ceil(c.idx_block)
    }

    /// VRAM of a stream besides its positions.
    pub fn bytes_per_stream(c: &Config, kv: KvFormats, head: bool, window: usize) -> usize {
        let layer = |l: usize| match c.is_recurrent[l] {
            true => (c.ssm_conv - 1) * c.ssm_conv_dim() + c.ssm_value_dim() * c.ssm_head_dim,
            false => c.idx_block * c.idx_head_dim,
        };
        let engram = c.engram.as_ref().map_or(0, |e| (e.conv_kernel - 1) * e.ngram * c.hc_dim());
        let values = (0..c.n_layer).map(layer).sum::<usize>() + engram + c.hc_dim();
        values * F32 + if head { window * Self::layer_bytes_per_position(c, kv) } else { 0 }
    }
}

/// The recurrent state after each token of a short pass but the last, so that drafts can be taken back.
pub struct Slots {
    /// For each piece of `State::recurrent` of the trunk, its states one after the other.
    pub pieces: Vec<DevBuf>,
    pub count: usize,
}

impl Slots {
    pub fn new(gpu: &Gpu, c: &Config, state: &State, count: usize) -> Result<Self> {
        let sizes = state.recurrent(c, 0, true);
        let pieces = sizes.iter().map(|&(_, bytes)| gpu.alloc(count * bytes)).collect::<Result<_>>()?;
        Ok(Self { pieces, count })
    }

    /// The pieces of layer `l` in the order of `State::recurrent`: the state and the conv's, or the ring.
    pub fn layer(&self, c: &Config, l: usize) -> (u64, u64) {
        let first = c.is_recurrent[..l].iter().map(|&r| if r { 2 } else { 1 }).sum::<usize>();
        let second = if c.is_recurrent[l] { self.pieces[first + 1].ptr } else { 0 };
        (self.pieces[first].ptr, second)
    }

    pub fn engram(&self) -> u64 {
        self.pieces.last().expect("a model without layers").ptr
    }
}

/// What the kernels' `mrope_pos` reads: the frequency of each rotated pair as ggml computes it, then as integers the
/// position (0 time, 1 height, 2 width) each pair turns with, then a header that says there are no images.
fn rope_table(base: f32, n_rot: usize, sections: [u32; 4]) -> Result<Vec<f32>> {
    let scale = base.powf(-2.0 / n_rot as f32);
    let pairs = n_rot / 2;
    // not powi, which rounds differently
    let mut table: Vec<f32> = (0..pairs).map(|p| scale.powf(p as f32)).collect();
    let plain = sections.iter().all(|&s| s == 0);
    for p in 0..pairs {
        let section = p % 3;
        // a pair outside the three sections would turn text differently from plain rope
        ensure!(plain || p < 3 * sections[section] as usize, "rope sections {sections:?} do not cover pair {p}");
        table.push(f32::from_bits(if plain { 0 } else { section as u32 }));
    }
    table.extend([0.0; 4]);
    Ok(table)
}

/// Rows of a chunk whose block scores are held at once: they take 4 bytes per block of the context each.
pub const SCORE_ROWS: usize = 128;

/// Room for the values between the kernels of a pass over up to `cap` tokens; row t of a buffer belongs to token t.
pub struct Scratch {
    pub cap: usize,
    /// The tokens (i32) and the position of the first.
    pub tokens: DevBuf,
    pub position: DevBuf,
    /// A block's input and output, and the hyper-connection streams.
    pub x: DevBuf,
    pub y: DevBuf,
    pub h: DevBuf,
    /// The input of the product at hand, quantized.
    pub q8: Q8Buf,
    /// Partial sums of products that are split along K; the mix keeps its sums of squares here.
    pub parts: DevBuf,

    pub low: DevBuf,
    pub inv_rms: DevBuf,
    pub inject: DevBuf,
    pub gate: DevBuf,

    pub router: DevBuf,
    /// Blocks of the router kernel that are done; 0 between launches.
    pub router_done: DevBuf,
    pub ids: DevBuf,
    pub shares: DevBuf,
    pub groups: GroupBuf,
    /// Gate and up values of each routed slot of all tokens, then of the shared expert for each token.
    pub gate_up: DevBuf,
    /// The outputs, in the same order.
    pub experts: DevBuf,

    /// The engram rows, written by the CPU.
    pub engram: DevBuf,
    pub scores: DevBuf,
    /// Chunks the cells are split into per KV head.
    pub cell_chunks: usize,
    pub delta: DeltaScratch,
    pub attention: AttentionScratch,
    pub memory: EngramScratch,
    pub head: Option<HeadScratch>,
    /// Holds the last three, of which only one is in use at a time.
    _region: DevBuf,
}

/// For the drafting head.
pub struct HeadScratch {
    /// The hyper-connection streams that go with each token: those after the token before it. One row more than tokens.
    pub residuals: DevBuf,
    /// The input: for each stream, the embedding and the stream's values.
    pub input: DevBuf,
}

pub struct DeltaScratch {
    pub qkvz: u64,
    pub beta_alpha: u64,
    pub conv: u64,
    pub out: u64,
}

pub struct AttentionScratch {
    /// Queries with the output gate.
    pub q_gate: u64,
    pub k: u64,
    pub v: u64,
    pub q: u64,
    pub out: u64,
    /// Per chunk of cells: the partial output, and its largest score with its sum of weights.
    pub partial: u64,
    pub partial_sums: u64,
    pub idx_q: u64,
    pub idx_k: u64,
    pub cells: u64,
    pub n_cells: u64,
}

pub struct EngramScratch {
    pub key: u64,
    pub key_normed: u64,
    pub query: u64,
    pub gate: u64,
    pub value: u64,
    pub gated: u64,
    pub conv_in: u64,
    pub conv_out: u64,
}

/// Cells a token attends to at most.
pub fn max_cells(c: &Config) -> usize {
    c.idx_top_k + c.idx_block
}

impl Scratch {
    /// For chunks of up to `cap` tokens of a context of `positions`, with `head` of the drafting head too. A scratch
    /// for one token is for decoding: passes over it use the kernels that are fused for that.
    pub fn new(gpu: &Gpu, c: &Config, positions: usize, cap: usize, head: bool) -> Result<Self> {
        let (d, hcd, ff, slots) = (c.n_embd, c.hc_dim(), c.n_ff_exp, c.n_expert_used + 1);
        let f = |per_token: usize| gpu.alloc(cap * per_token * F32);
        // for one token, two blocks per SM over the KV heads
        let cell_chunks = if cap == 1 { (2 * gpu.info.sm_count / c.n_head_kv).clamp(1, 64) } else { 8 };
        let (q, kv, idx) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim, c.idx_head_dim);

        let delta = [c.ssm_conv_dim() + c.ssm_value_dim(), 2 * c.ssm_v_heads, c.ssm_conv_dim(), c.ssm_value_dim()];
        let attention = [
            2 * q, kv, kv, q, q, q * cell_chunks, 2 * c.n_head * cell_chunks, c.idx_n_head * idx, idx, max_cells(c), 1,
        ];
        let memory = [hcd, hcd, hcd, c.hc, d, hcd, hcd, hcd];
        let size = |per_token: usize| (cap * per_token * F32).next_multiple_of(256);
        let total = |parts: &[usize]| parts.iter().map(|&n| size(n)).sum::<usize>();
        let region = gpu.alloc(total(&delta).max(total(&attention)).max(total(&memory)))?;
        let at = |parts: &[usize], i: usize| region.at(total(&parts[..i]));

        let widest = (if head { 2 * hcd } else { hcd }).max(slots * ff).max(q).max(c.ssm_value_dim());
        Ok(Self {
            cap,
            tokens: f(1)?,
            position: gpu.alloc(size_of::<i32>())?,
            x: f(d)?,
            y: f(d)?,
            h: f(hcd)?,
            q8: Q8Buf::new(gpu, cap * widest)?,
            parts: f(hcd)?,
            low: f(c.hc_rank + c.hc)?,
            inv_rms: f(c.hc)?,
            inject: f(c.hc)?,
            gate: f(hcd)?,
            router: f(c.n_expert + 1)?,
            router_done: gpu.alloc(size_of::<u32>())?,
            ids: f(c.n_expert_used)?,
            shares: f(c.n_expert_used)?,
            groups: GroupBuf::new(gpu, cap * c.n_expert_used)?,
            gate_up: f(slots * 2 * ff)?,
            experts: f(slots * d)?,
            engram: f(d)?,
            scores: gpu.alloc(cap.min(SCORE_ROWS) * positions.div_ceil(c.idx_block) * F32)?,
            cell_chunks,
            delta: DeltaScratch {
                qkvz: at(&delta, 0),
                beta_alpha: at(&delta, 1),
                conv: at(&delta, 2),
                out: at(&delta, 3),
            },
            attention: AttentionScratch {
                q_gate: at(&attention, 0),
                k: at(&attention, 1),
                v: at(&attention, 2),
                q: at(&attention, 3),
                out: at(&attention, 4),
                partial: at(&attention, 5),
                partial_sums: at(&attention, 6),
                idx_q: at(&attention, 7),
                idx_k: at(&attention, 8),
                cells: at(&attention, 9),
                n_cells: at(&attention, 10),
            },
            memory: EngramScratch {
                key: at(&memory, 0),
                key_normed: at(&memory, 1),
                query: at(&memory, 2),
                gate: at(&memory, 3),
                value: at(&memory, 4),
                gated: at(&memory, 5),
                conv_in: at(&memory, 6),
                conv_out: at(&memory, 7),
            },
            head: match head {
                true => Some(HeadScratch { residuals: gpu.alloc((cap + 1) * hcd * F32)?, input: f(2 * hcd)? }),
                false => None,
            },
            _region: region,
        })
    }
}
