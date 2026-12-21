//! What a pass reads and writes on the GPU besides the weights: the sequence's state and the scratch.

use anyhow::{Result, ensure};
use monopoly_cuda::ops::{GroupBuf, Q8Buf};
use monopoly_cuda::{DevBuf, Gpu};

use crate::config::Config;
use crate::kv::KvFormats;

const F32: usize = size_of::<f32>();

pub enum LayerState {
    /// The last inputs of the causal conv, and the recurrent state of each head.
    DeltaNet { conv: DevBuf, s: DevBuf },
    /// Keys and values per position; the indexer's raw keys of the unfinished block, and its pooled key per block.
    Attention { k: DevBuf, v: DevBuf, idx_ring: DevBuf, idx_pool: DevBuf },
}

/// The state of one sequence.
pub struct State {
    pub layers: Vec<LayerState>,
    /// The last inputs of the engram's causal conv.
    pub engram: Option<DevBuf>,
    /// The rope table (`rope_table`), followed by room for a (t, h, w) position per cell for images.
    pub rope: DevBuf,
    pub kv: KvFormats,
    pub positions: usize,
}

impl State {
    pub fn new(gpu: &Gpu, c: &Config, kv: KvFormats, positions: usize) -> Result<Self> {
        let layer = |l: usize| -> Result<LayerState> {
            Ok(if c.is_recurrent[l] {
                LayerState::DeltaNet {
                    conv: gpu.alloc((c.ssm_conv - 1) * c.ssm_conv_dim() * F32)?,
                    s: gpu.alloc(c.ssm_value_dim() * c.ssm_head_dim * F32)?,
                }
            } else {
                let rows = positions * c.n_head_kv;
                LayerState::Attention {
                    k: gpu.alloc(rows * kv.keys.row_bytes())?,
                    v: gpu.alloc(rows * kv.values.row_bytes())?,
                    idx_ring: gpu.alloc(c.idx_block * c.idx_head_dim * F32)?,
                    idx_pool: gpu.alloc(positions.div_ceil(c.idx_block) * c.idx_head_dim * F32)?,
                }
            })
        };
        let mut rope = rope_table(c.rope_base, c.n_rot, c.rope_sections)?;
        rope.resize(rope.len() + 3 * positions, 0.0);
        Ok(Self {
            layers: (0..c.n_layer).map(layer).collect::<Result<_>>()?,
            engram: match &c.engram {
                Some(e) => Some(gpu.alloc((e.conv_kernel - 1) * e.ngram * c.hc_dim() * F32)?),
                None => None,
            },
            rope: gpu.upload(&rope)?,
            kv,
            positions,
        })
    }

    /// Back to before the first token. The KV cache needs nothing: positions not written yet are never read.
    pub fn reset(&self, gpu: &Gpu) -> Result<()> {
        for layer in &self.layers {
            if let LayerState::DeltaNet { conv, s } = layer {
                gpu.clear(conv)?;
                gpu.clear(s)?;
            }
        }
        self.engram.iter().try_for_each(|b| gpu.clear(b))
    }

    /// VRAM per position, with the block scores of a step and of a slice of a chunk.
    pub fn bytes_per_position(c: &Config, kv: KvFormats) -> usize {
        let layers = c.n_attention_layers();
        let per_block = layers * c.idx_head_dim * F32 + (1 + SCORE_ROWS) * F32;
        layers * c.n_head_kv * kv.row_bytes() + per_block.div_ceil(c.idx_block) + 3 * F32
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
    /// Holds the last three, of which only one is in use at a time.
    _region: DevBuf,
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
    /// For chunks of up to `cap` tokens of a context of `positions`. A scratch for one token is for decoding: passes
    /// over it use the kernels that are fused for that.
    pub fn new(gpu: &Gpu, c: &Config, positions: usize, cap: usize) -> Result<Self> {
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

        let widest = hcd.max(slots * ff).max(q).max(c.ssm_value_dim());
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
            _region: region,
        })
    }
}
