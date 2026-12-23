//! The families there are. A new one needs its crate, and a line here.

use anyhow::{Context, Result};
use monopoly_core::{Gguf, Header};
use monopoly_runtime::{Engine, Family, Options};

pub const FAMILIES: &[&dyn Family] = &[
    &monopoly_qwen4::Qwen4,
    &monopoly_qwen35::Qwen35,
    &monopoly_glm::Glm,
    &monopoly_inkling::Inkling,
    &monopoly_muse::Muse,
    &monopoly_lfm::Lfm,
    &monopoly_mistral::Mistral,
    &monopoly_gemma::Gemma,
    &monopoly_deepseek::DeepSeek,
];

/// The family that runs a model.
pub fn of(model: &Header) -> Result<&'static dyn Family> {
    let architecture = model.arch()?;
    let known = || {
        let all: Vec<&str> = FAMILIES.iter().flat_map(|f| f.architectures()).copied().collect();
        format!("Monopoly does not run {architecture} models, only {}", all.join(", "))
    };
    FAMILIES.iter().copied().find(|f| f.architectures().contains(&architecture)).with_context(known)
}

/// Load a model with the family it belongs to.
pub fn load(
    model: Gguf,
    options: &Options,
    progress: &mut dyn FnMut(&str, usize, usize),
) -> Result<Box<dyn Engine>> {
    let family = of(&model)?;
    options.check(family)?;
    family.load(model, options, progress)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn every_architecture_has_one_family() {
        let all: Vec<&str> = FAMILIES.iter().flat_map(|f| f.architectures()).copied().collect();
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), all.len());
    }

    #[test]
    fn unknown_options_are_refused() {
        let glm = FAMILIES.iter().find(|f| f.name() == "GLM").unwrap();
        let ok = Options { streams: 1, ram: Some(1 << 30), draft: Some(1), ..Options::default() };
        ok.check(*glm).unwrap();
        let error = Options { cpu_layers: Some(3), ..ok }.check(*glm).unwrap_err();
        assert_eq!(error.to_string(), "GLM models have no --cpu-layers");
    }
}
