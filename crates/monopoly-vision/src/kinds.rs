//! What sets the encoders of the families apart.

use anyhow::{Result, bail};
use monopoly_runtime::Filter;

use crate::Then;
use crate::film::{Filming, Frames, Pick};
use crate::reader::{Resize, Size};

pub(crate) struct Kind {
    pub size: Size,
    pub resize: Resize,
    /// The fewest and the most tokens of an image, if the file does not say.
    pub tokens: (usize, usize),
    /// Large images are cut.
    pub tiled: bool,
    /// Before each piece is a token that says which one it is.
    pub marked: bool,
    /// Patches along each side of a token.
    pub side: usize,
    /// The patches of a token are taken as a single one.
    pub fused: bool,
    /// The encoder takes values from -1 to 1 where the file's mean and deviation make them go from 0 to 1.
    pub signed: bool,
    pub grid: Grid,
    /// The grid is stretched as if the image were lying on its side, and its places then given to the patches in the
    /// order in which they come. For square images that is no difference.
    pub lying: bool,
    /// None: heads know the places only from the grid.
    pub turn: Option<Turn>,
    /// All but every so many layers and the last one have attention only within squares of the learned grid's size.
    pub whole: Option<usize>,
    /// The norms only divide by the root mean square, but for the last one.
    pub rms: bool,
    /// The last one does too.
    pub rms_last: bool,
    /// The last norms are only that too, and before them the patches of a token become their mean.
    pub pooled: bool,
    /// Scores are not divided by the root of a head's size, and values are by their root mean square.
    pub unit_values: bool,
    /// In the MLPs. Those with a gate have a SiLU, or a GELU with tanh if this is one.
    pub activation: Then,
    /// Between the matrices of `merge`.
    pub merging: Then,
    /// But not after the first one.
    pub plain_first: bool,
    /// The matrices that make a token's embedding from its patches.
    pub merge: &'static [&'static str],
    /// The first of them takes the first value of each patch, then the second one of each, and so on.
    pub interleaved: bool,
    /// How it takes videos, if the model has learned that.
    pub filming: Option<Filming>,
}

/// How the grid of learned places is stretched over the patches.
#[derive(Clone, Copy)]
pub(crate) enum Grid {
    /// From corner to corner.
    Corners = 0,
    /// From edge to edge.
    Edges = 1,
    /// The same, and it is smoothed where it gets smaller.
    Smooth = 2,
    /// It is a row of places for the columns and one for the rows of an image, whatever its size.
    Tables = 3,
}

/// How the rotary embedding turns the pairs of values of a head.
pub(crate) struct Turn {
    /// The first half of the pairs turns with the column of a patch, and not with its row.
    pub column_first: bool,
    /// What the first row and column count as.
    pub from: usize,
    pub pairs: Pairs,
    pub base: f32,
    /// The second half of the pairs has the frequencies between those of the first, and not the same.
    pub between: bool,
}

/// Where the two values of a pair are.
#[derive(Clone, Copy)]
pub(crate) enum Pairs {
    /// Half a head apart.
    Halves = 0,
    /// Next to each other.
    Neighbours = 1,
    /// A quarter of a head apart: each half of a head is for one coordinate.
    Quarters = 2,
}

const QWEN3: Kind = Kind {
    size: Size::Sides { even: true },
    resize: Resize::Smooth(Filter::Cubic),
    tokens: (8, 2116),
    tiled: false,
    marked: false,
    side: 2,
    fused: false,
    signed: false,
    grid: Grid::Corners,
    lying: false,
    turn: Some(Turn { column_first: false, from: 0, pairs: Pairs::Halves, base: 1e4, between: false }),
    whole: None,
    rms: false,
    rms_last: false,
    pooled: false,
    unit_values: false,
    activation: Then::GeluTanh,
    merging: Then::Gelu,
    plain_first: false,
    merge: &["mm.0", "mm.2"],
    interleaved: false,
    filming: Some(Filming { pick: Pick::Nearest, most: 768, pairs: true, frames: Frames::Together, pool: 1 }),
};

/// Meta's Perception Encoder.
const MUSE: Kind = Kind {
    size: Size::Shape,
    resize: Resize::Smooth(Filter::Lanczos),
    tokens: (1, 4096),
    tiled: false,
    marked: false,
    side: 2,
    fused: false,
    signed: false,
    grid: Grid::Edges,
    lying: false,
    turn: Some(Turn { column_first: true, from: 1, pairs: Pairs::Neighbours, base: 1e4, between: false }),
    whole: Some(4),
    rms: false,
    rms_last: false,
    pooled: false,
    unit_values: false,
    activation: Then::Gelu,
    merging: Then::Gelu,
    plain_first: false,
    merge: &["mm.0", "mm.1", "mm.2"],
    interleaved: true,
    filming: Some(Filming { pick: Pick::Before, most: 600, pairs: true, frames: Frames::Shape(256), pool: 2 }),
};

const MUSE_1: Kind = Kind {
    lying: true,
    filming: Some(Filming { pick: Pick::Before, most: 96, pairs: true, frames: Frames::Shape(144), pool: 1 }),
    ..MUSE
};

const INKLING: Kind = Kind {
    size: Size::Own,
    resize: Resize::Between,
    whole: None,
    merge: &["mm.1", "mm.2"],
    interleaved: false,
    filming: None,
    ..MUSE
};

/// SigLIP 2, in LFM2-VL and LFM2.5-VL.
const LFM2: Kind = Kind {
    resize: Resize::Smooth(Filter::Linear),
    tokens: (64, 256),
    tiled: true,
    marked: true,
    grid: Grid::Smooth,
    turn: None,
    merge: &["mm.1", "mm.2"],
    merging: Then::GeluTanh,
    filming: None,
    ..QWEN3
};

/// The same in d1-omni.
const D1_OMNI: Kind = Kind { marked: false, merging: Then::Gelu, ..LFM2 };

/// Convolutions and attention take turns.
const LFM3: Kind = Kind {
    tokens: (64, 2116),
    turn: Some(Turn { column_first: false, from: 0, pairs: Pairs::Halves, base: 1e6, between: false }),
    rms: true,
    activation: Then::Silu,
    ..QWEN3
};

/// Of all of Gemma 4 but the 12B.
const GEMMA: Kind = Kind {
    size: Size::Sides { even: false },
    tokens: (70, 280),
    side: 3,
    signed: true,
    grid: Grid::Tables,
    turn: Some(Turn { column_first: true, from: 0, pairs: Pairs::Quarters, base: 100.0, between: false }),
    rms: true,
    pooled: true,
    unit_values: true,
    merge: &["mm.input_projection"],
    filming: Some(Filming { pick: Pick::Steps, most: 32, pairs: false, frames: Frames::Filled(70), pool: 1 }),
    ..QWEN3
};

/// No blocks at all, only norms around the matrix and the places.
const GEMMA_12B: Kind = Kind { fused: true, signed: false, ..GEMMA };

/// Pixtral's, as Mistral has it since: a token for four patches, and no grid of places.
const PIXTRAL: Kind = Kind {
    size: Size::Edge,
    resize: Resize::Cubic,
    tokens: (1, 3025),
    turn: Some(Turn { column_first: false, from: 0, pairs: Pairs::Neighbours, base: 1e4, between: true }),
    rms: true,
    rms_last: true,
    activation: Then::Silu,
    merging: Then::GeluTanh,
    plain_first: true,
    merge: &["mm.patch_merger", "mm.1", "mm.2"],
    interleaved: true,
    filming: None,
    ..QWEN3
};

/// The encoder that a file calls by this name.
pub(crate) fn named(name: &str) -> Result<&'static Kind> {
    Ok(match name {
        "qwen3vl_merger" => &QWEN3,
        "muse-glimmer" => &MUSE_1,
        "muse-glimmer-1.5" => &MUSE,
        "inkling2v" => &INKLING,
        "lfm2" => &LFM2,
        "d1omni_v" => &D1_OMNI,
        "lfm3vl" => &LFM3,
        "gemma4v" => &GEMMA,
        "gemma4uv" => &GEMMA_12B,
        "pixtral" => &PIXTRAL,
        _ => bail!("no image encoder of type `{name}` is known"),
    })
}
