//! Which tensors hold a layer's experts, and how the store lays out one expert.

use anyhow::{Context, Result, ensure};
use monopoly_core::gguf::{Header, TensorInfo};

use crate::disk::PAGE;

/// Bytes of one expert: its gate, up and down matrices, each at the start of a page. One page more behind each leaves
/// room for a slice of a GGUF that does not start at one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub parts: [usize; 3],
}

impl Shape {
    /// Where the matrices start.
    pub fn starts(&self) -> [usize; 3] {
        let [gate, up, _] = self.parts.map(|n| n.next_multiple_of(PAGE) + PAGE);
        [0, gate, gate + up]
    }

    /// Bytes an expert takes in memory, and in a packed file.
    pub fn slot(&self) -> usize {
        self.parts.iter().map(|n| n.next_multiple_of(PAGE) + PAGE).sum()
    }

    /// Bytes from the start of an expert to the end of its last matrix.
    pub fn used(&self) -> usize {
        self.starts()[2] + self.parts[2]
    }
}

/// The experts of one layer.
#[derive(Clone, Debug)]
pub struct Layer {
    pub index: usize,
    pub experts: usize,
    /// Gate, up and down matrices of all of them.
    pub tensors: [TensorInfo; 3],
    pub shape: Shape,
}

/// The layers of a model that have experts, whose tensors are called `blk.<layer>.<name>`.
pub fn layers(model: &Header, names: [&str; 3]) -> Result<Vec<Layer>> {
    let index = |t: &TensorInfo| t.name.strip_prefix("blk.")?.strip_suffix(names[0])?.strip_suffix('.')?.parse().ok();
    let mut indices: Vec<usize> = model.tensors.iter().filter_map(index).collect();
    indices.sort_unstable();
    let layers = indices.into_iter().map(|il| layer(model, il, names)).collect::<Result<Vec<_>>>()?;
    let first = layers.first().context("the model has no experts")?;
    for l in &layers {
        let (n, most) = (l.experts, first.experts);
        ensure!(n == most, "layer {} has {n} experts, layer {} has {most}", l.index, first.index);
    }
    Ok(layers)
}

fn layer(model: &Header, index: usize, names: [&str; 3]) -> Result<Layer> {
    let mut found = Vec::new();
    for name in names {
        found.push(model.require(&format!("blk.{index}.{name}"))?.clone());
    }
    let tensors: [TensorInfo; 3] = found.try_into().expect("three names");
    let experts = tensors[0].dims.last().map_or(0, |&n| n as usize);
    ensure!(experts <= usize::from(u16::MAX), "layer {index} has {experts} experts");
    for t in &tensors {
        let whole = matches!(t.dims[..], [_, _, n] if n as usize == experts) && t.n_bytes % experts as u64 == 0;
        ensure!(whole, "{} should hold the matrices of {experts} experts, but has the shape {:?}", t.name, t.dims);
    }
    let shape = Shape { parts: [0, 1, 2].map(|i| tensors[i].n_bytes as usize / experts) };
    Ok(Layer { index, experts, tensors, shape })
}
