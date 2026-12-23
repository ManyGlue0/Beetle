//! Encoders of sound: what a model hears of it, in the same file as its image encoder or in one of its own.
//!
//! A sound becomes a spectrogram, a row of bands for every hundredth of a second. Two or three convolutions join four
//! or eight rows into one, and blocks of attention, convolutions over the time and MLPs follow. What comes out are the
//! embeddings of the sound's tokens, 25 or 12.5 a second. Or there is no encoder: a matrix takes the samples.

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use monopoly_core::{Gguf, Header, TensorInfo, Value};
use monopoly_cuda::{Gpu, args};
use monopoly_runtime::{Prepared, Sound, SoundReader};

use crate::mel::{Mel, Scale, hann};
use crate::ops::{Normed, Then, norm, product};
use crate::weights::{Home, Linear, Norm, Packed, Packer, Part};

const F32: usize = size_of::<f32>();
const F16: usize = size_of::<f16>();
/// Samples from one row of a spectrogram to the next.
const HOP: usize = 160;
/// Rows of a spectrogram that go through the convolutions at once, and those before them that are read again.
const PIECE: usize = 1024;
const BEFORE: usize = 8;

/// What differs between the encoders.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// LFM2.5-Audio: a Conformer, whose attention sees all of a part.
    Conformer { residual: bool },
    /// LFM3: LFM's own blocks, with short convolutions or attention to the last moments.
    Lfm,
    /// Gemma 4 E2B and E4B: a Conformer that only looks back.
    Gemma,
    /// Gemma 4 12B: the samples and a matrix.
    Samples,
}

/// The names of the parts of the file that belong to what hears; the others are for speaking or for images.
const OWN: [&str; 6] = ["a.blk.", "a.conv1d.", "a.pre_encode.", "a.post_ln.", "a.input_projection.", "mm.a."];

/// The dimensions of an encoder.
#[derive(Clone)]
struct Sizes {
    kind: Kind,
    layers: usize,
    d: usize,
    heads: usize,
    kv: usize,
    /// Values between the two matrices of an MLP.
    hidden: usize,
    /// Values of a row that goes in: bands, or samples.
    bands: usize,
    /// Moments that attention sees at most, itself with them; 0 for all.
    window: usize,
    /// Values for a moment and a frequency after the first convolution, and after the last.
    channels: (usize, usize),
}

impl Sizes {
    fn read(model: &Header) -> Result<Self> {
        let kind = model.str("clip.audio.projector_type").or_else(|_| model.str("clip.projector_type"))?;
        let kind = match kind {
            "lfm2a" => Kind::Conformer { residual: false },
            "d1omni_a" => Kind::Conformer { residual: true },
            "lfm3a" => Kind::Lfm,
            "gemma4a" => Kind::Gemma,
            "gemma4ua" => Kind::Samples,
            other => bail!("a sound encoder of the kind {other}"),
        };
        if kind == Kind::Samples {
            let bands = model.require("mm.a.input_projection.weight")?.row_len();
            let none = (0, 0);
            return Ok(Self { kind, layers: 0, d: 0, heads: 1, kv: 1, hidden: 0, bands, window: 0, channels: none });
        }
        let u = |key: &str| model.u64(&format!("clip.audio.{key}")).map(|v| v as usize);
        let (d, heads) = (u("embedding_length")?, u("attention.head_count")?);
        ensure!(heads > 0 && d % heads == 0 && d % 32 == 0 && d <= 2048, "{heads} heads for {d} values");
        ensure!([32, 64, 96, 128].contains(&(d / heads)), "heads of {} values", d / heads);
        let bands = u("num_mel_bins")?;
        ensure!((8..=256).contains(&bands) && bands % 8 == 0, "{bands} bands of frequencies");
        let channels = |i: usize| -> Result<usize> {
            let dims = &model.require(&format!("a.conv1d.{i}.weight"))?.dims;
            Ok(*dims.get(3).with_context(|| format!("convolution {i}: {dims:?}"))? as usize)
        };
        let channels = (channels(0)?, if kind == Kind::Gemma { channels(1)? } else { channels(0)? });
        Ok(Self {
            kind,
            layers: u("block_count")?,
            d,
            heads,
            kv: u("attention.head_count_kv").unwrap_or(heads),
            hidden: model.require("a.blk.0.ffn_up.weight")?.n_rows(),
            bands,
            window: match kind {
                Kind::Lfm => u("window_size")?,
                Kind::Gemma => 12,
                _ => 0,
            },
            channels,
        })
    }

    /// Rows of the spectrogram for a token.
    fn joined(&self) -> usize {
        match self.kind {
            Kind::Samples => 1,
            Kind::Gemma => 4,
            _ => 8,
        }
    }

    /// Longest part of a sound that goes through the blocks at once, in seconds, if there is one.
    fn longest(&self) -> Option<usize> {
        match self.kind {
            Kind::Conformer { .. } | Kind::Gemma => Some(30),
            Kind::Lfm | Kind::Samples => None,
        }
    }
}

/// Whether a file has an encoder of sound.
pub(crate) fn is_in(model: &Header) -> bool {
    model.get("clip.has_audio_encoder").is_some_and(|v| *v == Value::Bool(true))
}

/// The bytes of its weights, of the largest part that is in use at once, and of what it needs to work.
pub(crate) fn needs(model: &Header) -> Result<[usize; 3]> {
    let sizes = Sizes::read(model)?;
    let bytes = |t: &TensorInfo| {
        let halves = t.dims.len() == 2 && !t.name.contains("conv_dw");
        t.n_elements() as usize * if halves { F16 } else { F32 }
    };
    let part = |names: &[&str]| -> usize {
        let its = |t: &&TensorInfo| names.iter().any(|name| t.name.starts_with(name));
        model.tensors.iter().filter(its).map(bytes).sum()
    };
    // the first convolution's output, what the others make of it, and a minute of moments
    let rows = PIECE + BEFORE;
    let convolutions = rows / 2 * sizes.bands / 2 * sizes.channels.0 * (F32 + F16);
    let blocks = 60 * 25 * sizes.d.max(sizes.bands) * (2 * F32 + 8 * F16);
    let visiting = part(&["a.blk.0."]).max(part(&["mm.a."])).max(part(&["a.conv1d.", "a.pre_encode."]));
    Ok([part(&OWN), visiting, convolutions.max(blocks)])
}

/// What needs no GPU: from samples to what the encoder takes.
#[derive(Clone, Debug)]
pub struct Listener {
    placeholder: u32,
    kind: Kind,
    /// Values of a row that goes in.
    bands: usize,
    joined: usize,
    /// Most samples of a part, if there is a limit.
    longest: Option<usize>,
    mel: Option<Mel>,
}

impl Listener {
    fn new(sizes: &Sizes, placeholder: u32) -> Self {
        let mel = |window: Vec<f64>, scale: Scale, magnitudes: bool| {
            Some(Mel::new(window, Sound::RATE, sizes.bands, scale, magnitudes))
        };
        let within = |window: Vec<f64>, before: usize| {
            let mut all = vec![0.0; 512];
            all[before..][..window.len()].copy_from_slice(&window);
            all
        };
        Self {
            placeholder,
            kind: sizes.kind,
            bands: sizes.bands,
            joined: sizes.joined(),
            longest: sizes.longest().map(|seconds| seconds * Sound::RATE),
            mel: match sizes.kind {
                Kind::Conformer { .. } => mel(within(hann(400, false), 56), Scale::Slaney, false),
                Kind::Lfm => mel(hann(400, true), Scale::Slaney, false),
                Kind::Gemma => mel(within(hann(320, true), 0), Scale::Htk, true),
                Kind::Samples => None,
            },
        }
    }

    pub(crate) fn samples_per_token(&self) -> usize {
        HOP * self.joined
    }

    /// The rows for a part of a sound.
    fn rows(&self, samples: &[f32]) -> Vec<f32> {
        let n = samples.len();
        let Some(mel) = &self.mel else {
            let mut rows = samples.to_vec();
            rows.resize(n.next_multiple_of(self.bands), 0.0);
            return rows;
        };
        let after = |silence: usize, samples: &[f32]| [&vec![0.0; silence], samples].concat();
        match self.kind {
            Kind::Lfm => {
                let frames = 1 + n.saturating_sub(400).div_ceil(HOP);
                mel.rows(samples, HOP, frames, |v| ((v.max(1e-12).log10() + 4.0) / 4.0) as f32)
            }
            Kind::Gemma => {
                let frames = 1 + (n + 160).saturating_sub(321) / HOP;
                mel.rows(&after(160, samples), HOP, frames, |v| v.max(1e-3).ln() as f32)
            }
            _ => {
                // the difference to most of the sample before, and each window in the middle of 512 samples
                let before = [0.0].iter().chain(samples);
                let sharp: Vec<f32> = samples.iter().zip(before).map(|(v, before)| v - 0.97 * before).collect();
                let whole = n / HOP;
                // the last row is only half a window, and counts as silence
                let more = usize::from(self.kind == Kind::Conformer { residual: false });
                let mut rows = mel.rows(&after(256, &sharp), HOP, whole + more, |v| (v + 2f64.powi(-24)).ln() as f32);
                self.normalize(&mut rows, whole);
                rows
            }
        }
    }

    /// Give each band the mean 0 and the variance 1 over the first `n` rows, and the others zeros.
    fn normalize(&self, rows: &mut [f32], n: usize) {
        let bands = self.bands;
        for band in 0..bands {
            let values = || rows.iter().skip(band).step_by(bands).take(n).map(|&v| f64::from(v));
            let mean = values().sum::<f64>() / n.max(1) as f64;
            let variance = values().map(|v| (v - mean).powi(2)).sum::<f64>() / n.saturating_sub(1).max(1) as f64;
            let scale = 1.0 / (variance.sqrt() + 1e-5);
            for (i, v) in rows.iter_mut().skip(band).step_by(bands).enumerate() {
                *v = if i < n { ((f64::from(*v) - mean) * scale) as f32 } else { 0.0 };
            }
        }
    }
}

impl SoundReader for Listener {
    fn placeholder(&self) -> u32 {
        self.placeholder
    }

    fn parts(&self, sound: &Sound) -> Vec<Prepared> {
        let mut samples = sound.samples.clone();
        let longest = self.longest.unwrap_or(usize::MAX);
        let mut part = longest;
        match self.kind {
            // half a second at least and only the start of a long sound, as the model's own code does it
            Kind::Conformer { residual: true } => {
                samples.truncate(longest);
                samples.resize(samples.len().max(Sound::RATE / 2), 0.0);
            }
            // parts of the same length
            Kind::Conformer { residual: false } => {
                samples.resize(samples.len().max(2 * HOP), 0.0);
                part = samples.len().div_ceil(samples.len().div_ceil(longest));
            }
            _ => {}
        }
        let hash = sound.hash();
        let parts = samples.chunks(part).enumerate();
        let prepared = parts.map(|(i, samples)| {
            let values = self.rows(samples);
            let rows = values.len() / self.bands;
            Prepared {
                width: rows,
                height: self.bands,
                pixels: values,
                columns: rows.div_ceil(self.joined),
                rows: 1,
                breaks: false,
                sound: true,
                codes: Vec::new(),
                hash: hash.wrapping_add(i as u64),
                cut: None,
            }
        });
        prepared.collect()
    }
}

/// A convolution over three moments and three frequencies.
struct Conv {
    w: u64,
    bias: Option<u64>,
    /// Joins the channels after it, or a norm does something to them.
    then: Joint,
}

enum Joint {
    Nothing,
    Matrix(Linear),
    Norm(Norm),
}

struct Entry {
    convs: Vec<Conv>,
    out: Linear,
}

/// Matrices with an activation between them. Half of what they make is added, or all of it.
struct Mlp {
    norm: Norm,
    /// With the rows of the gate first, if there is one.
    up: Linear,
    down: Linear,
    half: Option<u64>,
    after: Option<Norm>,
}

struct Attention {
    norm: Norm,
    qkv: Linear,
    /// Norms of the queries and the keys.
    norms: Option<[u64; 2]>,
    /// Makes keys from distances.
    distances: Option<Linear>,
    /// What is added to the queries, for the keys and for the distances.
    biases: Option<[u64; 2]>,
    /// What the queries are multiplied by.
    factors: Option<u64>,
    out: Linear,
    after: Option<Norm>,
}

/// A convolution over the time.
struct Shift {
    norm: Norm,
    into: Linear,
    w: u64,
    bias: Option<u64>,
    reach: usize,
    after: Option<Norm>,
    out: Linear,
}

struct Block {
    first: Option<Mlp>,
    attention: Option<Attention>,
    shift: Option<Shift>,
    last: Mlp,
    norm: Option<Norm>,
}

/// From the last rows to the embeddings.
struct Exit {
    /// Before all, and without taking the mean away.
    rms: Option<Norm>,
    /// A matrix before the last norm.
    before: Option<Linear>,
    norm: Norm,
    merge: Vec<Linear>,
    /// A norm and two matrices whose output is added.
    residual: Option<(Norm, [Linear; 2])>,
}

pub struct Hearing {
    sizes: Sizes,
    entry: Option<Part<Entry>>,
    blocks: Vec<Part<Block>>,
    exit: Part<Exit>,
    pub listener: Listener,
}

impl Hearing {
    /// Load the encoder for a text model with embeddings of `width` values, where the token `placeholder` stands for a
    /// part of a sound.
    pub(crate) fn load(gpu: &Gpu, model: &Gguf, placeholder: u32, width: usize, home: Home) -> Result<Self> {
        let sizes = Sizes::read(model)?;
        let Sizes { kind, d, layers, .. } = sizes;
        let entry = (layers > 0).then(|| Packed::new(model, |p| entry(p, &sizes))).transpose()?;
        let mut blocks = Vec::with_capacity(layers);
        for l in 0..layers {
            blocks.push(Part::new(gpu, home, Packed::new(model, |p| block(p, &sizes, l))?)?);
        }
        let rows = |name: &str| Ok::<_, anyhow::Error>(model.require(&format!("{name}.weight"))?.n_rows());
        let exit = Packed::new(model, |p| {
            let exit = match kind {
                Kind::Samples | Kind::Gemma => {
                    let k = if layers > 0 { rows("a.pre_encode.out")? } else { sizes.bands };
                    let own = "mm.a.soft_emb_norm";
                    Exit {
                        rms: None,
                        before: (layers > 0).then(|| p.linear("a.pre_encode.out", d, k)).transpose()?,
                        norm: if p.has(&format!("{own}.weight")) { p.norm(own, k)? } else { p.even(k, 1.0) },
                        merge: vec![p.linear("mm.a.input_projection", k, rows("mm.a.input_projection")?)?],
                        residual: None,
                    }
                }
                _ => {
                    let (inner, last) = (rows("mm.a.mlp.1")?, rows("mm.a.mlp.3")?);
                    let more = kind == Kind::Conformer { residual: true };
                    let more = more.then(|| {
                        let between = rows("mm.a.mlp.5")?;
                        let two = [p.linear("mm.a.mlp.5", last, between)?, p.linear("mm.a.mlp.6", between, last)?];
                        Ok::<_, anyhow::Error>((p.norm("mm.a.mlp.4", last)?, two))
                    });
                    Exit {
                        rms: (kind == Kind::Lfm).then(|| p.norm("a.post_ln", d)).transpose()?,
                        before: None,
                        norm: p.norm("mm.a.mlp.0", d)?,
                        merge: vec![p.linear("mm.a.mlp.1", d, inner)?, p.linear("mm.a.mlp.3", inner, last)?],
                        residual: more.transpose()?,
                    }
                }
            };
            let made = exit.merge.last().map_or(0, |m| m.n);
            ensure!(made == width, "embeddings of {made} values for a model of {width}");
            Ok(exit)
        })?;
        Ok(Self {
            entry: entry.map(|entry| Part::new(gpu, home, entry)).transpose()?,
            blocks,
            exit: Part::new(gpu, home, exit)?,
            listener: Listener::new(&sizes, placeholder),
            sizes,
        })
    }

    /// The embeddings of a sound's tokens, one after the other.
    pub(crate) fn encode(&self, gpu: &Gpu, sound: &Prepared) -> Result<Vec<f32>> {
        let &Sizes { kind, bands, d, .. } = &self.sizes;
        let n = sound.columns;
        let right = sound.sound && sound.height == bands && sound.pixels.len() == sound.width * bands;
        ensure!(right && n > 0 && n == sound.width.div_ceil(self.sizes.joined()), "not a prepared sound");
        let parts = self.blocks.iter().map(Part::visiting).chain(self.entry.iter().map(Part::visiting));
        let room = gpu.alloc(parts.chain([self.exit.visiting()]).max().unwrap_or(0))?;
        let (x, d) = match &self.entry {
            None => (gpu.upload(&sound.pixels)?, bands),
            Some(part) => {
                let x = gpu.alloc(n * d * F32)?;
                self.enter(gpu, part.bring(gpu, &room)?, &part.tensors, sound, x.ptr)?;
                (x, d)
            }
        };
        self.think(gpu, &room, x.ptr, n)?;

        let (base, exit) = (self.exit.bring(gpu, &room)?, &self.exit.tensors);
        let y = gpu.alloc(n * d * F16)?;
        if let Some(rms) = &exit.rms {
            norm(gpu, base, rms, x.ptr, Normed::floats(x.ptr), (n, d), 1e-5, true)?;
        }
        let mut kept = Vec::new();
        let (epsilon, rms) = if matches!(kind, Kind::Gemma | Kind::Samples) { (1e-6, true) } else { (1e-5, false) };
        let mut from = match &exit.before {
            None => {
                norm(gpu, base, &exit.norm, x.ptr, Normed::halves(y.ptr), (n, d), epsilon, rms)?;
                y.ptr
            }
            Some(matrix) => {
                gpu.launch("vit_halves", (n * d).div_ceil(256), 256, args![x.ptr, y.ptr, (n * d) as i64])?;
                let (made, halves) = (gpu.alloc(n * matrix.n * F32)?, gpu.alloc(n * matrix.n * F16)?);
                product(gpu, base, matrix, None, y.ptr, made.ptr, matrix.n, n, Then::Floats)?;
                norm(gpu, base, &exit.norm, made.ptr, Normed::halves(halves.ptr), (n, matrix.n), epsilon, rms)?;
                kept.push(made);
                kept.push(halves);
                kept[1].ptr
            }
        };
        let width = exit.merge.last().map_or(0, |m| m.n);
        for (i, matrix) in exit.merge.iter().enumerate() {
            let last = i + 1 == exit.merge.len();
            let row = if last { matrix.n } else { matrix.n.next_multiple_of(32) };
            let made = gpu.alloc(n * row * if last { F32 } else { F16 })?;
            let then = if last { Then::Floats } else { Then::Gelu };
            product(gpu, base, matrix, None, from, made.ptr, row, n, then)?;
            from = made.ptr;
            kept.push(made);
        }
        if let Some((first, [up, down])) = &exit.residual {
            ensure!(width % 32 == 0 && up.n % 32 == 0, "a last block of {width} and {} values", up.n);
            let (normed, inner) = (gpu.alloc(n * width * F16)?, gpu.alloc(n * up.n * F16)?);
            norm(gpu, base, first, from, Normed::halves(normed.ptr), (n, width), 1e-5, false)?;
            product(gpu, base, up, None, normed.ptr, inner.ptr, up.n, n, Then::Gelu)?;
            product(gpu, base, down, None, inner.ptr, from, width, n, Then::Add)?;
        }
        gpu.read(from, n * width)
    }

    /// Through the convolutions, in pieces: each output needs only a few rows before its own.
    fn enter(&self, gpu: &Gpu, base: u64, entry: &Entry, sound: &Prepared, x: u64) -> Result<()> {
        let &Sizes { kind, d, bands, channels: (channels, last), .. } = &self.sizes;
        let joined = self.sizes.joined();
        let gemma = kind == Kind::Gemma;
        // the activation after each convolution, which the next kernel applies
        let after = match kind {
            Kind::Lfm => 2,
            _ => 1,
        };
        for start in (0..sound.width).step_by(PIECE) {
            let before = start.min(BEFORE);
            let rows = &sound.pixels[(start - before) * bands..];
            let (mut t, mut f) = ((rows.len() / bands).min(before + PIECE), bands);
            let (mut now, mut c, mut act) = (gpu.upload(&rows[..t * f])?, 1, 0);
            for conv in &entry.convs {
                let apart = c != 1 && !gemma;
                let to = if gemma && c != 1 { last } else { channels };
                let (new_t, new_f) = (t.div_ceil(2), f.div_ceil(2));
                let made = gpu.alloc(new_t * new_f * to * F32)?;
                let bias = conv.bias.map_or(0, |b| base + b);
                let through = match &conv.then {
                    Joint::Matrix(_) => Some(gpu.alloc(new_t * new_f * to * F16)?),
                    _ => None,
                };
                let (halves, floats) = through.as_ref().map_or((0, made.ptr), |y| (y.ptr, 0));
                gpu.launch("hear_conv", (new_f, new_t), 256, args![
                    now.ptr, t as i32, f as i32, c as i32, act, base + conv.w, bias, to as i32, i32::from(apart),
                    halves, floats,
                ])?;
                match &conv.then {
                    Joint::Nothing => {}
                    Joint::Matrix(m) => {
                        product(gpu, base, m, None, halves, made.ptr, to, new_t * new_f, Then::Floats)?;
                    }
                    Joint::Norm(of) => {
                        let size = (new_t * new_f, to);
                        norm(gpu, base, of, made.ptr, Normed::floats(made.ptr), size, 1e-6, false)?;
                    }
                }
                (now, c, act, t, f) = (made, to, after, new_t, new_f);
            }
            let flat = gpu.alloc(t * f * c * F16)?;
            gpu.launch("hear_flat", ((f * c).div_ceil(256), t), 256, args![
                now.ptr, f as i32, c as i32, act, i32::from(gemma), flat.ptr,
            ])?;
            let skip = before / joined;
            let from = flat.at(skip * f * c * F16);
            let to = x + (start / joined * d * F32) as u64;
            product(gpu, base, &entry.out, None, from, to, d, t - skip, Then::Floats)?;
        }
        Ok(())
    }

    /// `n` rows through the blocks.
    fn think(&self, gpu: &Gpu, room: &monopoly_cuda::DevBuf, x: u64, n: usize) -> Result<()> {
        let &Sizes { kind, d, heads, hidden, window, .. } = &self.sizes;
        if self.blocks.is_empty() {
            return Ok(());
        }
        let head = d / heads;
        let rms = matches!(kind, Kind::Lfm | Kind::Gemma);
        let epsilon = if kind == Kind::Gemma { 1e-6 } else { 1e-5 };
        let size = (n, d);
        let y = gpu.alloc(n * d * F16)?;
        let wide = gpu.alloc(n * 3 * d * F16)?;
        let gated = kind == Kind::Lfm;
        let inner = gpu.alloc(n * hidden * F16)?;
        let gates = gated.then(|| gpu.alloc(n * 2 * hidden * F16)).transpose()?;
        let apart = gpu.alloc(n * d * F32)?;
        // what is made of `from`, with a norm or not, is added to `x`
        let add = |base: u64, m: &Linear, half: Option<u64>, after: &Option<Norm>, from: u64| {
            if after.is_none() && m.limits.is_none() {
                return product(gpu, base, m, half, from, x, d, n, Then::Add);
            }
            product(gpu, base, m, half, from, apart.ptr, d, n, Then::Floats)?;
            match after {
                Some(after) => norm(gpu, base, after, apart.ptr, Normed::added(x), size, epsilon, rms),
                None => gpu.launch("hear_add", (n * d).div_ceil(256), 256, args![x, apart.ptr, (n * d) as i64]),
            }
        };
        let mlp = |base: u64, mlp: &Mlp| {
            norm(gpu, base, &mlp.norm, x, Normed::halves(y.ptr), size, epsilon, rms)?;
            match &gates {
                Some(gates) => {
                    product(gpu, base, &mlp.up, None, y.ptr, gates.ptr, 2 * hidden, n, Then::Halves)?;
                    gpu.launch("vit_gated", (hidden.div_ceil(256), n), 256, args![
                        gates.ptr, inner.ptr, hidden as i32, 0,
                    ])?;
                }
                None if mlp.up.limits.is_some() => {
                    product(gpu, base, &mlp.up, None, y.ptr, inner.ptr, hidden, n, Then::Halves)?;
                    let all = n * hidden;
                    gpu.launch("hear_silu", all.div_ceil(256), 256, args![inner.ptr, all as i64])?;
                }
                None => product(gpu, base, &mlp.up, None, y.ptr, inner.ptr, hidden, n, Then::Silu)?,
            }
            add(base, &mlp.down, mlp.half, &mlp.after, inner.ptr)
        };
        // how far attention reaches, and what it makes of the distances
        let (back, ahead) = if window > 0 { (window - 1, 0) } else { (n - 1, n - 1) };
        ensure!(back + ahead < 2 * 1024, "attention over {n} moments");
        let distances = distances(kind, d, back, ahead);
        let steps = distances.len() / d;
        let distances = (steps > 0).then(|| gpu.upload(&distances)).transpose()?;
        let keys = gpu.alloc(steps * d * F16)?;
        // where the moments are, for a rotary embedding that takes two coordinates
        let turning = kind == Kind::Lfm;
        let places = turning.then(|| {
            let places: Vec<i32> = (0..n as i32).flat_map(|t| [t, t]).collect();
            let frequency = |i: usize| 1e6f32.powf(-2.0 * i as f32 / head as f32);
            let frequencies: Vec<f32> = (0..head / 2).map(frequency).collect();
            Ok::<_, anyhow::Error>((gpu.upload(&places)?, gpu.upload(&frequencies)?))
        });
        let places = places.transpose()?;
        let root = 1.0 / (head as f32).sqrt();
        // of all scores, and of the keys before
        let (scale, of_keys, cap) = match kind {
            Kind::Gemma => (root / 2f32.ln(), (1.0 + 1f32.exp()).ln() / 2f32.ln(), 50f32),
            _ => (root, 1f32, 0f32),
        };
        for part in &self.blocks {
            let (base, b) = (part.bring(gpu, room)?, &part.tensors);
            let at = |place: Option<u64>| place.map_or(0, |p| base + p);
            if let Some(first) = &b.first {
                mlp(base, first)?;
            }
            if let Some(a) = &b.attention {
                norm(gpu, base, &a.norm, x, Normed::halves(y.ptr), size, epsilon, rms)?;
                product(gpu, base, &a.qkv, None, y.ptr, wide.ptr, 3 * d, n, Then::Halves)?;
                if let Some([q, k]) = a.norms {
                    gpu.launch("vit_head_norm", (n, heads, 2), 128, args![
                        wide.ptr, d as i32, head as i32, base + q, base + k, epsilon,
                    ])?;
                }
                if let Some((places, frequencies)) = &places {
                    gpu.launch("vit_rope", n, 256, args![
                        wide.ptr, d as i32, head as i32, places.ptr, frequencies.ptr, 0, 0, 0,
                    ])?;
                }
                let mut pos = 0;
                if let (Some(matrix), Some(distances)) = (&a.distances, &distances) {
                    let halves = gpu.alloc(steps * d * F16)?;
                    let all = steps * d;
                    gpu.launch("vit_halves", all.div_ceil(256), 256, args![distances.ptr, halves.ptr, all as i64])?;
                    product(gpu, base, matrix, None, halves.ptr, keys.ptr, d, steps, Then::Halves)?;
                    pos = keys.ptr;
                }
                let [u, v] = a.biases.map_or([None; 2], |b| b.map(Some)).map(at);
                gpu.launch("hear_attn", (n, heads), 128, args![
                    wide.ptr, y.ptr, n as i32, d as i32, head as i32, back as i32, ahead as i32, scale, of_keys,
                    at(a.factors), pos, ahead as i32, u, v, cap,
                ])?;
                add(base, &a.out, None, &a.after, y.ptr)?;
            }
            if let Some(s) = &b.shift {
                let parts = s.into.n / d;
                norm(gpu, base, &s.norm, x, Normed::halves(y.ptr), size, epsilon, rms)?;
                product(gpu, base, &s.into, None, y.ptr, wide.ptr, parts * d, n, Then::Halves)?;
                let left = if window > 0 { s.reach - 1 } else { s.reach / 2 };
                let (w, bias) = s.after.as_ref().map_or((0, 0), |after| (base + after.w, at(after.bias)));
                gpu.launch("hear_shift", n, 256, args![
                    wide.ptr, parts as i32, n as i32, d as i32, base + s.w, s.reach as i32, left as i32, at(s.bias), w,
                    bias, i32::from(kind == Kind::Gemma), epsilon, i32::from(parts == 2), y.ptr,
                ])?;
                add(base, &s.out, None, &None, y.ptr)?;
            }
            mlp(base, &b.last)?;
            if let Some(last) = &b.norm {
                norm(gpu, base, last, x, Normed::floats(x), size, epsilon, rms)?;
            }
        }
        Ok(())
    }
}

/// A row of waves for each distance from `ahead` moments after to `back` before, for the encoders that know distances
/// so.
fn distances(kind: Kind, d: usize, back: usize, ahead: usize) -> Vec<f32> {
    let row = |distance: f64| -> Vec<f32> {
        let half = d / 2;
        let of = |i: usize| match kind {
            Kind::Gemma => (distance * (-(i as f64) * 10000f64.ln() / (half - 1) as f64).exp()).sin_cos(),
            _ => (distance * (-2.0 * i as f64 * 10000f64.ln() / d as f64).exp()).sin_cos(),
        };
        let mut row = vec![0.0; d];
        for i in 0..half {
            let (sin, cos) = of(i);
            let [a, b] = if kind == Kind::Gemma { [i, half + i] } else { [2 * i, 2 * i + 1] };
            (row[a], row[b]) = (sin as f32, cos as f32);
        }
        row
    };
    match kind {
        Kind::Conformer { .. } | Kind::Gemma => (0..=back + ahead).flat_map(|i| row(i as f64 - ahead as f64)).collect(),
        _ => Vec::new(),
    }
}

fn entry(p: &mut Packer, sizes: &Sizes) -> Result<Entry> {
    let &Sizes { kind, d, bands, channels: (first, last), .. } = sizes;
    let name = |i: usize| format!("a.conv1d.{i}");
    // Weights are [frequencies][moments] with LFM3
    let conv = |p: &mut Packer, i: usize, inputs: usize, outputs: usize, then: Joint| -> Result<Conv> {
        let n = 9 * inputs * outputs;
        let w = format!("{}.weight", name(i));
        let w = if kind == Kind::Lfm { p.turned(&w, n)? } else { p.vector(&w, n)? };
        Ok(Conv { w, bias: p.optional(&format!("{}.bias", name(i)), outputs)?, then })
    };
    let convs = if kind == Kind::Gemma {
        let norms = [p.norm("a.conv1d.0.norm", first)?, p.norm("a.conv1d.1.norm", last)?];
        let [a, b] = norms.map(Joint::Norm);
        vec![conv(p, 0, 1, first, a)?, conv(p, 1, first, last, b)?]
    } else {
        let two = [p.linear(&name(3), first, first)?, p.linear(&name(6), first, first)?];
        let [a, b] = two.map(Joint::Matrix);
        vec![conv(p, 0, 1, first, Joint::Nothing)?, conv(p, 2, 1, first, a)?, conv(p, 5, 1, first, b)?]
    };
    let inputs = bands / sizes.joined() * last;
    let out = if kind == Kind::Gemma { "a.input_projection" } else { "a.pre_encode.out" };
    ensure!(inputs % 32 == 0 && first % 32 == 0, "{first} and {last} channels for {bands} bands");
    Ok(Entry { convs, out: p.linear(out, inputs, d)? })
}

fn block(p: &mut Packer, sizes: &Sizes, l: usize) -> Result<Block> {
    let &Sizes { kind, d, heads, kv, hidden, .. } = sizes;
    let name = |s: &str| format!("a.blk.{l}.{s}");
    let weight = |s: &str| format!("a.blk.{l}.{s}.weight");
    let head = d / heads;
    let optional = |p: &mut Packer, s: &str, factor: f32| -> Result<Option<Norm>> {
        let own = weight(s);
        // without a bias, so a factor of its output is one of its weights
        p.has(&own).then(|| Ok(Norm { w: p.times(&own, d, factor)?, bias: None })).transpose()
    };
    // the first of two has the usual names, and the second ends in `_1`
    let mlp = |p: &mut Packer, end: &str| -> Result<Mlp> {
        let of = |s: &str| name(&format!("{s}{end}"));
        let after = optional(p, &format!("ffn_post_norm{end}"), 0.5)?;
        Ok(match kind {
            Kind::Lfm => Mlp {
                norm: p.norm(&name("ln2"), d)?,
                up: p.stack(&["ffn_gate", "ffn_up"].map(name), d, hidden)?,
                down: p.linear(&name("ffn_down"), hidden, d)?,
                half: None,
                after,
            },
            _ => Mlp {
                norm: p.norm(&of("ffn_norm"), d)?,
                up: p.linear(&of("ffn_up"), d, hidden)?,
                down: p.linear(&of("ffn_down"), hidden, d)?,
                half: after.is_none().then(|| p.even(d, 0.5).w),
                after,
            },
        })
    };
    ensure!(hidden % 32 == 0, "MLPs of {hidden} values");
    let twice = kind != Kind::Lfm;
    let first = twice.then(|| mlp(p, "")).transpose()?;
    let last = mlp(p, if twice { "_1" } else { "" })?;

    let qkv = ["attn_q", "attn_k", "attn_v"].map(name);
    let attention = p.has(&weight("attn_q")).then(|| {
        let pre = if p.has(&weight("attn_pre_norm")) { "attn_pre_norm" } else { "ln1" };
        let distances = ["linear_pos", "attn_k_rel"].map(name);
        let distances = distances.iter().find(|name| p.has(&format!("{name}.weight")));
        let both = |p: &mut Packer, names: [&str; 2], n: usize| -> Result<Option<[u64; 2]>> {
            let [a, b] = names.map(name);
            p.has(&a).then(|| Ok([p.vector(&a, n)?, p.vector(&b, n)?])).transpose()
        };
        Ok::<_, anyhow::Error>(Attention {
            norm: p.norm(&name(pre), d)?,
            qkv: if kv != heads { p.shared_heads(&qkv, d, heads, kv)? } else { p.stack(&qkv, d, d)? },
            norms: both(p, ["attn_q_norm.weight", "attn_k_norm.weight"], head)?,
            distances: distances.map(|name| p.linear(name, d, d)).transpose()?,
            biases: both(p, ["pos_bias_u", "pos_bias_v"], d)?,
            factors: p.optional(&weight("per_dim_scale"), head)?,
            out: p.linear(&name("attn_out"), d, d)?,
            after: optional(p, "attn_post_norm", 1.0)?,
        })
    });
    let attention = attention.transpose()?;
    // the names of its two norms are the other way round in Gemma's files
    let (before, after) = match kind {
        Kind::Gemma => ("conv_norm", Some("norm_conv")),
        Kind::Conformer { .. } => ("norm_conv", Some("conv_norm")),
        _ => ("ln1", None),
    };
    let shift = p.has(&weight("conv_dw")).then(|| {
        let parts = if kind == Kind::Lfm { 3 } else { 2 };
        let reach = p.len(&weight("conv_dw"))? / d;
        Ok::<_, anyhow::Error>(Shift {
            norm: p.norm(&name(before), d)?,
            into: p.linear(&name("conv_pw1"), d, parts * d)?,
            w: p.vector(&weight("conv_dw"), reach * d)?,
            bias: p.optional(&name("conv_dw.bias"), d)?,
            reach,
            after: after.map(|after| p.norm(&name(after), d)).transpose()?,
            out: p.linear(&name("conv_pw2"), d, d)?,
        })
    });
    let shift = shift.transpose()?;
    ensure!(attention.is_some() || shift.is_some(), "block {l} has neither attention nor a convolution");
    let norm = twice.then(|| p.norm(&name("ln2"), d)).transpose()?;
    Ok(Block { first, attention, shift, last, norm })
}
