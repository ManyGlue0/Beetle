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
    /// The grid of learned places is stretched from corner to corner, and not from edge to edge.
    pub corners: bool,
    pub turn: Turn,
    /// All but every so many layers and the last one have attention only within squares of the learned grid's size.
    pub whole: Option<usize>,
    /// In the MLPs.
    pub activation: Then,
    /// The matrices that make a token's embedding from its patches.
    pub merge: &'static [&'static str],
    /// The first of them takes the first value of each patch, then the second one of each, and so on.
    pub interleaved: bool,
}

/// How the rotary embedding turns the pairs of values of a head.
pub(crate) struct Turn {
    /// The first half of the pairs turns with the column of a patch, and not with its row.
    pub column_first: bool,
    /// What the first row and column count as.
    pub from: usize,
    /// The values of a pair are next to each other, and not half a head apart.
    pub neighbours: bool,
}

const QWEN3: Kind = Kind {
    size: Size::Sides,
    resize: Resize::Smooth(Filter::Cubic),
    tokens: (8, 2116),
    corners: true,
    turn: Turn { column_first: false, from: 0, neighbours: false },
    whole: None,
    activation: Then::GeluTanh,
    merge: &["mm.0", "mm.2"],
    interleaved: false,
};

/// Meta's Perception Encoder.
const MUSE: Kind = Kind {
    size: Size::Shape,
    resize: Resize::Smooth(Filter::Lanczos),
    tokens: (1, 4096),
    corners: false,
    turn: Turn { column_first: true, from: 1, neighbours: true },
    whole: Some(4),
    activation: Then::Gelu,
    merge: &["mm.0", "mm.1", "mm.2"],
    interleaved: true,
};

const INKLING: Kind = Kind {
    size: Size::Own,
    resize: Resize::Between,
    whole: None,
    merge: &["mm.1", "mm.2"],
    interleaved: false,
    ..MUSE
};

/// The encoder that a file calls by this name.
pub(crate) fn named(name: &str) -> Result<&'static Kind> {
    Ok(match name {
        "qwen3vl_merger" => &QWEN3,
        "muse-glimmer-1.5" => &MUSE,
        "inkling2v" => &INKLING,
        _ => bail!("no image encoder of type `{name}` is known"),
    })
}
