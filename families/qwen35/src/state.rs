//! What a pass reads and writes on the GPU besides the weights: the state of the streams and the scratch.

use anyhow::Result;
use monopoly_cuda::gated::{AttentionScratch, DeltaScratch, rope_table};
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::ops::Q8Buf;
use monopoly_cuda::{DevBuf, Gpu, PerStream};
use monopoly_runtime::Span;

use crate::config::Config;

const F32: usize = size_of::<f32>();
/// Numbers that say where in an image a position is.
const PLACE: usize = 3;

pub enum LayerState {
    /// The last inputs of the causal conv, and the recurrent state of each head.
    DeltaNet { conv: PerStream, heads: PerStream },
    /// Keys and values per position.
    Attention { k: PerStream, v: PerStream },
}

/// The state of every stream: a sequence of its own each.
pub struct State {
    pub layers: Vec<LayerState>,
    /// The drafting head's layer, and the trunk's normed output at the last token, which the head reads with the next.
    pub head: Option<(LayerState, PerStream)>,
    /// The rope table (`rope_table`), followed by room for a (t, h, w) position per cell for images.
    pub rope: PerStream,
    pub kv: KvFormats,
    /// Positions of each stream.
    pub positions: usize,
}

impl State {
    pub fn new(gpu: &Gpu, c: &Config, kv: KvFormats, positions: usize, streams: usize, head: bool) -> Result<Self> {
        let part = |bytes: usize| PerStream::new(gpu, streams, bytes);
        let (conv, heads) = c.delta.state_bytes();
        let cells = positions * c.heads.kv;
        let layer = |recurrent: bool| -> Result<LayerState> {
            Ok(match recurrent {
                true => LayerState::DeltaNet { conv: part(conv)?, heads: part(heads)? },
                false => LayerState::Attention {
                    k: part(cells * kv.keys.row_bytes())?,
                    v: part(cells * kv.values.row_bytes())?,
                },
            })
        };
        let mut table = rope_table(c.rope_base, c.heads.n_rot, c.rope_sections)?;
        table.resize(table.len() + PLACE * positions, 0.0);
        let rope = part(table.len() * F32)?;
        (0..streams).try_for_each(|s| gpu.write(rope.of(s), &table))?;
        let layers = c.is_recurrent.iter().map(|&recurrent| layer(recurrent)).collect::<Result<_>>()?;
        let head = if head { Some((layer(false)?, part(c.n_embd * F32)?)) } else { None };
        Ok(Self { layers, head, rope, kv, positions })
    }

    /// Say where the images of a stream are, of which some were known already if there are any.
    pub fn place_images(&self, gpu: &Gpu, c: &Config, stream: usize, images: &[Span]) -> Result<()> {
        monopoly_vision::place_images(gpu, self.rope.of(stream), c.heads.n_rot, images)
    }

    /// The pieces of a stream's state that every token changes, as (address, bytes). The rest is per position, and
    /// what the first positions hold stays valid whatever follows them.
    pub fn recurrent(&self, stream: usize) -> Vec<(u64, usize)> {
        let pieces = self.layers.iter().flat_map(|layer| match layer {
            LayerState::DeltaNet { conv, heads } => vec![heads, conv],
            LayerState::Attention { .. } => Vec::new(),
        });
        pieces.map(|p| (p.of(stream), p.part)).collect()
    }

    /// VRAM per position of a stream, with or without the drafting head.
    pub fn bytes_per_position(c: &Config, kv: KvFormats, head: bool) -> usize {
        (c.attention_layers() + usize::from(head)) * c.heads.kv * kv.row_bytes() + PLACE * F32
    }

    /// Bytes of a stream's recurrent state.
    pub fn recurrent_bytes(c: &Config) -> usize {
        let (conv, heads) = c.delta.state_bytes();
        (c.n_layer - c.attention_layers()) * (conv + heads)
    }
}

/// The recurrent state after each token of a short pass but the last, so that drafts can be taken back.
pub struct Slots {
    /// For each piece of `State::recurrent`, its states one after the other.
    pub pieces: Vec<DevBuf>,
    pub count: usize,
}

impl Slots {
    pub fn new(gpu: &Gpu, state: &State, count: usize) -> Result<Self> {
        let sizes = state.recurrent(0).into_iter();
        let pieces = sizes.map(|(_, bytes)| gpu.alloc(count * bytes)).collect::<Result<_>>()?;
        Ok(Self { pieces, count })
    }
}

/// Room for the values between the kernels of a pass over up to `cap` tokens; row t of a buffer belongs to token t.
pub struct Scratch {
    pub cap: usize,
    /// The tokens (i32) and the position of the first.
    pub tokens: DevBuf,
    pub position: DevBuf,
    /// The sums over the blocks so far; a block's input, which is their norm, and its output.
    pub h: DevBuf,
    pub x: DevBuf,
    pub y: DevBuf,
    /// The input of the product at hand, quantized.
    pub q8: Q8Buf,
    /// Partial sums of products that are split along K.
    pub parts: DevBuf,
    /// The cells each token attends to, for `Cells::All`.
    pub spans: DevBuf,
    pub delta: DeltaScratch,
    pub attention: AttentionScratch,
    pub ff: FeedForwardScratch,
    /// Holds the last three, of which only one is in use at a time.
    _region: DevBuf,
}

pub struct FeedForwardScratch {
    /// The products of the gate and of up, in rows of both or one after the other.
    pub gate_up: u64,
    pub inner: u64,
}

/// Chunks of cells in a scratch for one token at most, for when there is no GPU to ask yet.
const MOST_CHUNKS: usize = 64;

/// Values per token of the parts of the region: the DeltaNet's, the attention's, the feed-forward block's.
fn region(c: &Config, chunks: usize) -> [Vec<usize>; 3] {
    [c.delta.scratch().to_vec(), c.heads.scratch(chunks).to_vec(), vec![2 * c.n_ff, c.n_ff]]
}

/// Bytes of parts for `cap` tokens.
fn total(cap: usize, parts: &[usize]) -> usize {
    parts.iter().map(|&n| (cap * n * F32).next_multiple_of(256)).sum()
}

/// The widest input of a product.
fn widest(c: &Config) -> usize {
    let attention = c.heads.queries * monopoly_cuda::gated::ATTENTION_HEAD;
    let input = if c.has_head { 2 * c.n_embd } else { c.n_embd };
    input.max(c.n_ff).max(attention).max(c.delta.values())
}

impl Scratch {
    /// For chunks of up to `cap` tokens. A scratch for one token is for decoding: passes over it use the kernels that
    /// are fused for that.
    pub fn new(gpu: &Gpu, c: &Config, cap: usize) -> Result<Self> {
        let f = |per_token: usize| gpu.alloc(cap * per_token * F32);
        let chunks = c.heads.chunks(gpu, cap);
        let [delta, attention, ff] = region(c, chunks);
        let most = [&delta, &attention, &ff].map(|parts| total(cap, parts)).into_iter().max();
        let region = gpu.alloc(most.unwrap_or(0))?;
        let at = |parts: &[usize], i: usize| region.at(total(cap, &parts[..i]));
        Ok(Self {
            cap,
            tokens: f(1)?,
            position: gpu.alloc(size_of::<i32>())?,
            h: f(c.n_embd)?,
            x: f(c.n_embd)?,
            y: f(c.n_embd)?,
            q8: Q8Buf::new(gpu, cap * widest(c))?,
            parts: f(2 * c.n_ff)?,
            spans: f(2)?,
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
                chunks,
            },
            ff: FeedForwardScratch { gate_up: at(&ff, 0), inner: at(&ff, 1) },
            _region: region,
        })
    }

    /// About how much VRAM that takes.
    pub fn bytes(c: &Config, cap: usize) -> usize {
        let chunks = if cap == 1 { MOST_CHUNKS } else { 8 };
        let region = region(c, chunks).iter().map(|parts| total(cap, parts)).max().unwrap_or(0);
        region + cap * ((3 * c.n_embd + 2 * c.n_ff + 3) * F32 + widest(c) * 9 / 8)
    }
}
