//! Files of LoRA adapters in llama.cpp's format: for some of a model's matrices W two small ones, A and B, with which
//! W x becomes W x + scale * B (A x).

use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::{Gguf, Header, TensorInfo, codecs};

/// An adapter's file, which fits a model.
pub struct Lora {
    /// Of the file, without its extension.
    pub name: String,
    pub pairs: Vec<Pair>,
    file: Gguf,
}

/// What it adds to one matrix.
#[derive(Clone, Debug)]
pub struct Pair {
    /// The matrix's name.
    pub target: String,
    /// The matrix has `n` rows of `k` values; A has `rank` rows of `k`, and B has `n` of `rank`.
    pub k: usize,
    pub n: usize,
    pub rank: usize,
    pub scale: f32,
}

impl Lora {
    pub fn open(path: &Path, model: &Header) -> Result<Self> {
        Self::check(path, model).with_context(|| format!("the adapter {}", path.display()))
    }

    fn check(path: &Path, model: &Header) -> Result<Self> {
        let file = Gguf::open(path)?;
        let kind = [file.str("general.type"), file.str("adapter.type")].map(|s| s.unwrap_or_default());
        ensure!(kind == ["adapter", "lora"], "this is not a LoRA adapter");
        let (made_for, arch) = (file.arch()?, model.arch()?);
        ensure!(made_for == arch, "it was made for a model of the architecture {made_for}, and this one is {arch}");
        let invoked = file.get("adapter.alora.invocation_tokens").is_some();
        ensure!(!invoked, "it is only for what follows certain words (aLoRA), which is not supported");
        // as in llama.cpp
        let alpha = file.f64("adapter.lora.alpha").unwrap_or(0.0) as f32;

        let mut pairs = Vec::new();
        for a in &file.tensors {
            let Some(target) = a.name.strip_suffix(".lora_a") else {
                ensure!(a.name.ends_with(".lora_b"), "{} is not part of an adapter", a.name);
                continue;
            };
            let (w, b) = (model.require(target)?, file.require(&format!("{target}.lora_b"))?);
            for t in [a, b] {
                ensure!(codecs::supported(t.ty.id()), "{}: no decoder for {}", t.name, t.ty);
            }
            let size = |t: &TensorInfo| (t.n_rows(), t.row_len());
            let ((rank, k), (n, rank_b)) = (size(a), size(b));
            ensure!((n, k) == size(w) && rank == rank_b && rank > 0, "{target}: its matrices do not fit the model's");
            let scale = if alpha > 0.0 { alpha / rank as f32 } else { 1.0 };
            pairs.push(Pair { target: target.to_string(), k, n, rank, scale });
        }
        ensure!(!pairs.is_empty(), "there is nothing in it");
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        Ok(Self { name, pairs, file })
    }

    /// The rows of A one after the other, and those of B.
    pub fn read(&self, pair: &Pair) -> Result<[Vec<f32>; 2]> {
        let values = |part: &str| {
            let t = self.file.require(&format!("{}.lora_{part}", pair.target))?;
            let mut out = Vec::with_capacity(t.n_elements() as usize);
            for row in self.file.data(t).chunks_exact(t.row_bytes()) {
                codecs::dequant_row_into(t.ty.id(), row, t.row_len(), &mut out);
            }
            anyhow::Ok(out)
        };
        Ok([values("a")?, values("b")?])
    }
}

/// B with its columns as rows.
pub fn columns(b: &[f32], rank: usize) -> Vec<f32> {
    (0..rank).flat_map(|r| b.iter().skip(r).step_by(rank).copied()).collect()
}
