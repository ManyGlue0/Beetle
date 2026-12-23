//! Which tensors hold a layer's experts, and how the store lays out one expert.

use anyhow::{Context, Result, ensure};
use monopoly_core::gguf::{Header, TensorInfo};

use crate::disk::PAGE;

/// Bytes of one expert's matrices, usually gate, up and down, each at the start of a page. One page more behind each
/// leaves room for a slice of a GGUF that does not start at one. An expert of two matrices has a last one of 0 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub parts: [usize; 3],
}

impl Shape {
    /// Where the matrices start.
    pub fn starts(&self) -> [usize; 3] {
        let [first, second, _] = self.parts.map(|n| n.next_multiple_of(PAGE) + PAGE);
        [0, first, first + second]
    }

    /// Bytes an expert takes in memory, and in a packed file.
    pub fn slot(&self) -> usize {
        self.parts.iter().filter(|&&n| n > 0).map(|n| n.next_multiple_of(PAGE) + PAGE).sum()
    }

    /// Bytes from the start of an expert to the end of its last matrix.
    pub fn used(&self) -> usize {
        let ends = self.starts().into_iter().zip(self.parts).filter(|&(_, bytes)| bytes > 0);
        ends.map(|(start, bytes)| start + bytes).max().unwrap_or(0)
    }
}

/// The experts of one layer.
#[derive(Clone, Debug)]
pub struct Layer {
    pub index: usize,
    pub experts: usize,
    /// The matrices of all of them, two or three tensors.
    pub tensors: Vec<TensorInfo>,
    pub shape: Shape,
}

/// The layers of a model that have experts, whose two or three tensors are called `blk.<layer>.<name>`.
pub fn layers(model: &Header, names: &[&str]) -> Result<Vec<Layer>> {
    ensure!((2..=3).contains(&names.len()), "experts of {} matrices", names.len());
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

fn layer(model: &Header, index: usize, names: &[&str]) -> Result<Layer> {
    let tensor = |name| model.require(&format!("blk.{index}.{name}")).cloned();
    let tensors = names.iter().map(tensor).collect::<Result<Vec<_>>>()?;
    // some files have all the rows of a kind in one dimension
    let count = tensors.iter().filter(|t| t.dims.len() == 3).map(|t| t.dims[2]).next();
    let said = || model.u64(&format!("{}.expert_count", model.arch()?));
    let experts = count.map_or_else(said, Ok)? as usize;
    ensure!(experts <= usize::from(u16::MAX), "layer {index} has {experts} experts");
    for t in &tensors {
        let rows = t.n_rows() as u64;
        let whole = experts > 0 && rows % experts as u64 == 0 && t.dims.get(2).is_none_or(|&n| n as usize == experts);
        ensure!(whole, "{} should hold the matrices of {experts} experts, but has the shape {:?}", t.name, t.dims);
    }
    let shape = Shape { parts: [0, 1, 2].map(|i| tensors.get(i).map_or(0, |t| t.n_bytes as usize / experts)) };
    Ok(Layer { index, experts, tensors, shape })
}
