//! What sets the encoders of the families apart.

use anyhow::{Result, bail};
use monopoly_runtime::Filter;

use crate::Then;
use crate::reader::{Resize, Size};

pub(crate) struct Kind {
    pub size: Size,
    pub resize: Resize,
    /// The fewest and the most tokens of an image, if the file does not say.
    pub tokens: (usize, usize),
    /// Large images are cut.
    pub tiled: bool,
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
    /// In the MLPs, unless they are gated.
    pub activation: Then,
    /// Between the matrices of `merge`.
    pub merging: Then,
    /// The matrices that make a token's embedding from its patches.
    pub merge: &'static [&'static str],
    /// The first of them takes the first value of each patch, then the second one of each, and so on.
    pub interleaved: bool,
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
}

/// How the rotary embedding turns the pairs of values of a head.
pub(crate) struct Turn {
    /// The first half of the pairs turns with the column of a patch, and not with its row.
    pub column_first: bool,
    /// What the first row and column count as.
    pub from: usize,
    /// The values of a pair are next to each other, and not half a head apart.
    pub neighbours: bool,
    pub base: f32,
}

const QWEN3: Kind = Kind {
    size: Size::Sides,
    resize: Resize::Smooth(Filter::Cubic),
    tokens: (8, 2116),
    tiled: false,
    grid: Grid::Corners,
    lying: false,
    turn: Some(Turn { column_first: false, from: 0, neighbours: false, base: 1e4 }),
    whole: None,
    rms: false,
    activation: Then::GeluTanh,
    merging: Then::Gelu,
    merge: &["mm.0", "mm.2"],
    interleaved: false,
};

/// Meta's Perception Encoder.
const MUSE: Kind = Kind {
    size: Size::Shape,
    resize: Resize::Smooth(Filter::Lanczos),
    tokens: (1, 4096),
    tiled: false,
    grid: Grid::Edges,
    lying: false,
    turn: Some(Turn { column_first: true, from: 1, neighbours: true, base: 1e4 }),
    whole: Some(4),
    rms: false,
    activation: Then::Gelu,
    merging: Then::Gelu,
    merge: &["mm.0", "mm.1", "mm.2"],
    interleaved: true,
};

const MUSE_1: Kind = Kind { lying: true, ..MUSE };

const INKLING: Kind = Kind {
    size: Size::Own,
    resize: Resize::Between,
    whole: None,
    merge: &["mm.1", "mm.2"],
    interleaved: false,
    ..MUSE
};

/// SigLIP 2, in LFM2-VL and LFM2.5-VL.
const LFM2: Kind = Kind {
    resize: Resize::Smooth(Filter::Linear),
    tokens: (64, 256),
    tiled: true,
    grid: Grid::Smooth,
    turn: None,
    merge: &["mm.1", "mm.2"],
    merging: Then::GeluTanh,
    ..QWEN3
};

/// Convolutions and attention take turns.
const LFM3: Kind = Kind {
    tokens: (64, 2116),
    turn: Some(Turn { column_first: false, from: 0, neighbours: false, base: 1e6 }),
    rms: true,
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
        "lfm3vl" => &LFM3,
        _ => bail!("no image encoder of type `{name}` is known"),
    })
}
