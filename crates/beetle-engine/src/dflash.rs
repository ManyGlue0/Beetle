//! DFlash, a drafter that guesses a block of tokens at once, in its first version and the second one.
//!
//! * Memory: the inputs of some of the model's layers, side by side, go through a matrix and a norm. Each layer of the
//!   drafter makes its own keys and values of that.
//! * Guess: the last token and as many mask tokens as there are guesses, with the model's embeddings, go through a few
//!   layers that see each other and the memory. The best token for each place is the guess.
//! * In DFlash2, what goes into and comes out of the layers' parts passes a convolution over the block, whose weights
//!   depend on the row. Of the best tokens for each place, a selector takes the one that fits best after the token before.
//!
//! Follows `dflash.cpp` and `dflash2.cpp` of llama.cpp.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use beetle_core::{Gguf, Header, Value, codecs};
use beetle_cpu::Gating;
use beetle_cuda::attention::{self, Attention, Cache, Heads, Places};
use beetle_cuda::gated::Step;
use beetle_cuda::kv::KvFormats;
use beetle_cuda::ops::{self, Matrix, Rows};
use beetle_cuda::selector::{BEST, Guesses, RANK, Selector};
use beetle_cuda::{DevBuf, Gpu, args};

use crate::draft::{Drafter, PassRows};
use crate::engine::{Engine, Work};
use crate::load::{FeedForward, Loader, Soften, check, room};
use crate::network::{DrafterShape, Memory, Network, Rope, Shape};
use crate::pass::{After, Pass, Tokens};
use crate::plan::Options;
use crate::state::{Room, Scratch};

const ARCHITECTURE: &str = "dflash";
const F32: usize = size_of::<f32>();
/// Values that share a weight of a convolution, and the weights of a row for each: two taps before and after a part of
/// a layer.
const GROUP: usize = 16;
const WEIGHTS: usize = 4;

/// The numbers of a drafter.
struct Config {
    /// DFlash2, with convolutions and a selector.
    second: bool,
    width: usize,
    vocab: usize,
    n_ff: usize,
    heads: Heads,
    /// The window of each layer, 0 for none.
    windows: Vec<usize>,
    taps: Vec<usize>,
    /// Rows of a block: the last token, and the guesses.
    block: usize,
    mask: u32,
    eps: f32,
    rope: Rope,
    soften: Soften,
}

impl Config {
    fn from_gguf(m: &Header, model: &Shape) -> Result<Self> {
        ensure!(m.arch()? == ARCHITECTURE, "the drafter is not a {ARCHITECTURE} model");
        let key = |s: &str| format!("{ARCHITECTURE}.{s}");
        let int = |s: &str| m.u64(&key(s)).map(|v| v as usize);
        let float = |s: &str| m.f64(&key(s)).map(|v| v as f32);
        let second = m.tensor("selector_hidden.weight").is_some();
        for unknown in ["embedding_scale", "attention.scale", "attention.value_scale", "hyper_connection.count"] {
            ensure!(m.get(&key(unknown)).is_none(), "drafters with {unknown} are not supported");
        }
        for unknown in ["token_embd.weight", "output.weight", "fc_norm.weight", "d2t.weight"] {
            ensure!(m.tensor(unknown).is_none(), "drafters with a tensor {unknown} are not supported");
        }
        let sizes = [("conv_kernel_size", 2), ("conv_group_size", GROUP), ("selector_rank", RANK), ("selector_top_k", BEST)];
        for (name, expected) in sizes.into_iter().filter(|_| second) {
            let found = int(name)?;
            ensure!(found == expected, "{name} is {found}: there are only kernels for {expected}");
        }
        let (layers, width) = (int("block_count")?, int("embedding_length")?);
        ensure!(width == model.width, "a drafter for {width} values, where the model has {}", model.width);
        ensure!((1..=64).contains(&layers), "{layers} layers");
        // three around the layers, and eleven in each
        let known = second || m.tensors.len() == 3 + 11 * layers;
        ensure!(known, "a drafter with {} tensors is neither a DFlash nor a DFlash2", m.tensors.len());
        let window = m.u64(&key("attention.sliding_window")).unwrap_or(0) as usize;
        let list = |s: &str| m.get(&key(s)).and_then(Value::as_arr);
        let pattern = list("attention.sliding_window_pattern").map(|all| all.iter().map(|v| *v == Value::Bool(true)));
        let pattern: Vec<bool> = pattern.map_or(vec![window > 0; layers], Iterator::collect);
        ensure!(pattern.len() >= layers && window < 1 << 24, "a window of {window} in {} layers", pattern.len());
        let taps = list("target_layers").context("no target_layers")?.iter().map(Value::as_u64);
        let taps = taps.map(|l| l.map(|l| l as usize)).collect::<Option<Vec<_>>>().context("target_layers")?;
        ensure!(!taps.is_empty() && taps.iter().all(|&l| l < model.layers.len()), "it reads layers {taps:?}");
        let eps = float("attention.layer_norm_rms_epsilon").context("no epsilon")?;
        let size = int("attention.key_length")?;
        let heads = Heads::new(int("attention.head_count")?, int("attention.head_count_kv")?, size, size, eps);
        heads.check()?;
        let (block, n_ff) = (int("block_size")?, int("feed_forward_length")?);
        ensure!((2..=64).contains(&block), "blocks of {block} tokens");
        ensure!(n_ff > 0 && n_ff % 128 == 0 && n_ff <= 1 << 16, "feed-forward size {n_ff}");
        let mask = m.u64("tokenizer.ggml.mask_token_id")? as u32;
        ensure!((mask as usize) < model.vocab, "its mask is not a token of the model");
        Ok(Self {
            second,
            width,
            vocab: model.vocab,
            n_ff,
            heads,
            windows: pattern[..layers].iter().map(|&w| if w { window } else { 0 }).collect(),
            taps,
            block,
            mask,
            eps,
            rope: Rope {
                base: float("rope.freq_base").context("no rope base")?,
                n_rot: size,
                sections: [0; 4],
                factors: None,
                neighbours: false,
            },
            soften: Soften {
                scale: float("logit_scale").unwrap_or(1.0),
                cap: float("final_logit_softcapping").unwrap_or(0.0),
            },
        })
    }

    fn room(&self, chunks: usize) -> Room {
        let mut windows = self.windows.clone();
        windows.sort();
        windows.dedup();
        Room {
            width: self.width,
            widest: self.width.max(self.n_ff).max(self.heads.values()),
            parts: 2 * self.n_ff,
            windows,
            lists: vec![self.heads.scratch(chunks).to_vec(), vec![2 * self.n_ff, self.n_ff]],
            own_lists: 2,
            tapped: Vec::new(),
        }
    }

    /// Weights of the convolutions of a row.
    fn conv(&self) -> usize {
        if self.second { WEIGHTS * self.width / GROUP } else { 0 }
    }
}

/// How the planner sees the drafter in a file. `pass`: how long a pass takes without drafts, in units of what each
/// draft adds, and the same with only what it takes to check a draft.
pub fn shape(path: &Path, model: &Shape, kv: KvFormats, (pass, check): (f32, f32)) -> Result<DrafterShape> {
    let file = Header::read(path)?;
    let c = Config::from_gguf(&file, model).with_context(|| path.display().to_string())?;
    let kv_values = c.heads.kv * c.heads.size;
    let rows = |window: usize| [kv.keys, kv.values].map(|f| (c.heads.kv * f.row_bytes(c.heads.size), window));
    let rows = c.windows.iter().flat_map(|&window| rows(window));
    let own = c.block * (c.vocab + c.conv()) * F32 + if c.second { Selector::bytes(c.block) } else { 0 };
    Ok(DrafterShape {
        vram: room(file.tensors.iter()) + own + c.room(8).bytes(c.block),
        memory: rows.map(|(bytes, window)| Memory::Rows { bytes, window }).collect(),
        ropes: vec![c.rope],
        taps: c.taps,
        scratch: vec![vec![kv_values; 2]],
        single: false,
        most: c.block - 1,
        usual: c.block - 1,
        // half a block costs as much as less; those that are not worth checking are left out later
        counts: if c.block < 16 || c.second { vec![c.block - 1] } else { vec![c.block / 2 - 1, c.block - 1] },
        pass,
        // without a selector it does not tell how sure it is
        check: if c.second { check } else { 0.0 },
    })
}

/// Whether a file with this name, in lower case, has such a drafter.
pub fn named(name: &str) -> bool {
    name.contains("dflash") && name.ends_with(".gguf")
}

/// The options with the drafter that is beside the model in the file `path`, if there is one, unless they name another
/// or want none.
pub fn beside(options: Options, path: &Path, model: &Shape) -> Options {
    if options.drafter.is_some() || options.drafts == Some(0) {
        return options;
    }
    let drafter = beetle_runtime::beside(path, |path, name| {
        let fits = || Header::read(path).is_ok_and(|file| Config::from_gguf(&file, model).is_ok());
        (named(name) && fits()).then(|| name.to_owned())
    });
    Options { drafter, ..options }
}

pub struct DFlash {
    cfg: Config,
    layers: Vec<Layer>,
    /// From the inputs of the model's layers to a row, and its norm.
    join: Matrix,
    join_norm: DevBuf,
    norm: DevBuf,
    selector: Option<Selector>,
    /// For blocks. Its tokens: the last one, then mask tokens.
    b: Scratch,
    /// The weights of the convolutions that depend on the row.
    weights: DevBuf,
    logits: DevBuf,
    /// The last token, and the guesses after it.
    tokens: DevBuf,
}

struct Layer {
    norm: DevBuf,
    attention: Attention,
    attention_conv: Option<Convolution>,
    norm_ff: DevBuf,
    ff: FeedForward,
    ff_conv: Option<Convolution>,
}

struct Convolution {
    /// From a row to what is added to the weights.
    weights: Matrix,
    /// The weights, before and after.
    base: DevBuf,
}

/// The bits of a tensor's values in BF16.
fn bf16(file: &Gguf, name: &str, n: usize, k: usize) -> Result<Vec<u16>> {
    let t = file.require(name)?;
    ensure!(t.n_rows() == n && t.row_len() == k, "{name} has {:?} values, not {k} by {n}", t.dims);
    let bits = |v: &f32| half::bf16::from_f32(*v).to_bits();
    let row = t.n_bytes as usize / n;
    let rows = file.data(t).chunks(row);
    Ok(rows.flat_map(|row| codecs::dequant_row(t.ty.id(), row, k).iter().map(bits).collect::<Vec<_>>()).collect())
}

impl Convolution {
    fn load(loader: &Loader, c: &Config, name: &str) -> Result<Self> {
        Ok(Self {
            weights: loader.matrix(&format!("{name}_proj.weight"), c.conv(), c.width)?,
            base: loader.vector(&format!("{name}_base"), WEIGHTS * c.width)?,
        })
    }
}

impl DFlash {
    pub fn load(gpu: &Gpu, path: &Path, model: &Shape) -> Result<Self> {
        let file = Gguf::open(path)?;
        Self::read(gpu, &file, model).with_context(|| path.display().to_string())
    }

    fn read(gpu: &Gpu, file: &Gguf, model: &Shape) -> Result<Self> {
        let c = Config::from_gguf(file, model)?;
        let loader = Loader::new(gpu, file);
        let layer = |l: usize| {
            let name = |s: &str| format!("blk.{l}.{s}");
            let conv = |s: &str| c.second.then(|| Convolution::load(&loader, &c, &name(s))).transpose();
            anyhow::Ok(Layer {
                norm: loader.vector(&name("attn_norm.weight"), c.width)?,
                attention: loader.attention(l, c.width, c.heads)?,
                attention_conv: conv("attn_conv")?,
                norm_ff: loader.vector(&name("ffn_norm.weight"), c.width)?,
                ff: loader.feed_forward(l, c.width, c.n_ff, Gating::Silu)?,
                ff_conv: conv("ffn_conv")?,
            })
        };
        let layers = (0..c.windows.len()).map(layer).collect::<Result<_>>()?;
        let join = loader.quantized("fc.weight", c.width, c.taps.len() * c.width)?;
        check(&join, c.width, c.taps.len() * c.width, "fc.weight")?;
        let selector = || {
            let gate = bf16(file, "selector_hidden.weight", RANK, c.width)?;
            let before = bf16(file, "selector_predecessor.weight", c.vocab, RANK)?;
            let after = bf16(file, "selector_successor.weight", c.vocab, RANK)?;
            Selector::new(gpu, &gate, &before, &after, c.block)
        };
        let selector = c.second.then(selector).transpose()?;
        let b = Scratch::with(gpu, c.room(attention::chunks(gpu, c.heads.kv, c.block)), c.block)?;
        gpu.write(b.tokens.ptr, &vec![c.mask; c.block])?;
        let rows = |values: usize| gpu.alloc(c.block * values * F32);
        Ok(Self {
            layers,
            join,
            join_norm: loader.vector("enc.output_norm.weight", c.width)?,
            norm: loader.vector("output_norm.weight", c.width)?,
            selector,
            b,
            weights: rows(c.conv().max(1))?,
            logits: rows(c.vocab)?,
            tokens: rows(1)?,
            cfg: c,
        })
    }

    /// What layer `l` remembers of a stream is keys and values.
    fn cache<'a, N: Network>(&self, e: &'a Engine<N>, l: usize) -> Cache<'a> {
        let state = e.state();
        let (cells, ring) = state.rooms.cells(self.cfg.windows[l]);
        let [k, v] = [2 * l, 2 * l + 1].map(|i| &state.drafter[i].all);
        Cache { k, v, formats: state.kv, cells, ring }
    }

    /// Add tokens to the memory. What the pass left in `h`, `x` and the lists is overwritten.
    fn remember<N: Network>(&self, e: &Engine<N>, stream: usize, rows: PassRows) -> Result<()> {
        let (c, b) = (&self.cfg, rows.b);
        let next = Tokens::Next { stream, first: None, slots: None };
        let p = Pass { eps: c.eps, ..e.pass(b, rows.n, next) };
        let taps = b.taps.q8().at(rows.first * self.join.k);
        Step { q8: taps, ..p.step() }.product(&self.join, b.h.ptr)?;
        p.norm(&self.join_norm, 0, rows.n, After::Nothing)?;
        let &[k, v] = b.drafter_list(0) else { unreachable!("keys and values") };
        let m = attention::Scratch { q_gate: 0, k, v, q: 0, out: 0, partial: 0, partial_sums: 0, chunks: 0 };
        let rope = &e.state().ropes.last().expect("the drafter's rope").all;
        for (l, layer) in self.layers.iter().enumerate() {
            let w = &layer.attention;
            let products: Vec<_> = w.k.iter().zip([k]).chain(w.v.iter().zip([v])).collect();
            p.step().products(b.x.ptr, &products)?;
            p.step().remember_only(w, c.heads, self.cache(e, l), Places { position: rows.position, rope }, &m)?;
        }
        Ok(())
    }

    /// Guess `n` tokens after the one in `b.tokens`, which is at `b.position`.
    fn guess<N: Network>(&self, e: &Engine<N>, stream: usize, n: usize) -> Result<()> {
        let (c, b, gpu, t) = (&self.cfg, &self.b, e.gpu(), 1 + n);
        let trunk = e.net().trunk();
        ops::gather_rows(gpu, trunk.embeddings(), b.tokens.ptr, t, b.h.ptr)?;
        let p = Pass { eps: c.eps, ..e.pass(b, t, Tokens::Next { stream, first: None, slots: None }) };
        for &window in &b.windows {
            let (cells, ring) = e.state().rooms.cells(window);
            p.step().block_spans(b.position.ptr, window, cells, ring, b.spans(window))?;
        }
        // before a part of a layer, over its input, and after it, if there are convolutions
        let q = b.q8.q8();
        let enter = |conv: &Option<Convolution>| {
            let Some(conv) = conv else { return Ok(()) };
            p.step().products(b.x.ptr, &[(&conv.weights, self.weights.ptr)])?;
            self.convolve(gpu, conv, 0, b.x.ptr, t, [q.values, q.scales])
        };
        let leave = |conv: &Option<Convolution>| {
            conv.iter().try_for_each(|conv| self.convolve(gpu, conv, 1, b.y.ptr, t, [0, 0]))
        };
        let rope = e.state().ropes.len() - 1;
        for (l, layer) in self.layers.iter().enumerate() {
            p.norm(&layer.norm, 0, t, if l == 0 { After::Nothing } else { After::Add })?;
            enter(&layer.attention_conv)?;
            p.attention(&layer.attention, c.heads, &e.state().drafter[2 * l..2 * l + 2], rope, b.list(0))?;
            leave(&layer.attention_conv)?;
            p.norm(&layer.norm_ff, 0, t, After::Add)?;
            enter(&layer.ff_conv)?;
            p.feed_forward(&layer.ff, b.list(1))?;
            leave(&layer.ff_conv)?;
        }
        p.norm(&self.norm, 0, t, After::Add)?;
        // the first row is the last token's own
        let (vocabulary, logits) = (e.vocabulary(stream), Rows { ptr: self.logits.ptr, stride: c.vocab });
        let head = Step { q8: q.at(c.width), t: n, ..p.step() };
        if vocabulary == c.vocab {
            head.product(&trunk.output, logits.ptr)?;
        } else {
            ops::matmul(gpu, &trunk.output.rows(0, vocabulary), head.q8, logits, n, Some(head.parts))?;
        }
        let Some(selector) = &self.selector else {
            return e.sampler().greedy_rows(gpu, logits, vocabulary, n, e.drafts_at(0));
        };
        gpu.copy(self.tokens.ptr, b.tokens.ptr, 4)?;
        let guesses = Guesses {
            logits,
            vocabulary,
            scale: c.soften.scale,
            cap: c.soften.cap,
            hidden: b.x.at(c.width * F32),
            count: n,
            chances: e.chance_at(0),
        };
        selector.choose(gpu, guesses, self.tokens.ptr)?;
        gpu.copy(e.drafts_at(0), self.tokens.at(4), n * 4)
    }

    fn convolve(&self, gpu: &Gpu, conv: &Convolution, side: i32, x: u64, t: usize, q8: [u64; 2]) -> Result<()> {
        let d = self.cfg.width;
        gpu.launch("bt_block_conv", d.div_ceil(256), 256, args![
            x, self.weights.ptr, conv.base.ptr, side, t as i32, d as i32, q8[0], q8[1],
        ])
    }
}

impl<N: Network> Drafter<N> for DFlash {
    fn read(&self, e: &Engine<N>, stream: usize, pass: &Pass<N>) -> Result<()> {
        self.remember(e, stream, PassRows { b: pass.b, first: 0, n: pass.t, position: pass.b.position.ptr })
    }

    fn after(&self, e: &Engine<N>, stream: usize, rows: PassRows) -> Result<()> {
        self.remember(e, stream, rows)
    }

    fn draft(&self, e: &Engine<N>, stream: usize, rows: &[u32], n: usize, fresh: bool) -> Result<()> {
        if !fresh {
            let (b, n) = (&e.short().scratch, rows.len());
            let rows = PassRows { b, first: 0, n, position: b.position.ptr };
            e.run(Work::DraftRead { stream, rows: n }, || self.remember(e, stream, rows))?;
        }
        e.gpu().write(self.b.tokens.ptr, &rows[rows.len() - 1..])?;
        e.gpu().write(self.b.position.ptr, &[e.read(stream).len() as i32])?;
        let vocabulary = e.vocabulary(stream);
        e.run(Work::DraftBlock { stream, n, vocabulary }, || self.guess(e, stream, n))
    }
}
