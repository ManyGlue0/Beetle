//! The family as the programs see it.

use std::sync::Arc;

use anyhow::{Result, ensure};
use monopoly_core::codecs::{F16, F32, IQ2_XXS, Q2_K, Q8_0};
use monopoly_core::{GgmlType, Gguf, Header, TensorInfo, Tokenizer, gib};
use monopoly_cuda::Gpu;
use monopoly_runtime::{ChatFormat, Family, Free, Plan};

use crate::chat::Chat;
use crate::config::{ARCHITECTURE, Config};
use crate::engine::SHARED;
use crate::weights::EXPERTS;
use crate::{Engine, Options};

/// The file beside a model with the experts that were used.
const PROFILE: &str = "hot-experts.txt";

pub struct DeepSeek;

impl Family for DeepSeek {
    fn name(&self) -> &str {
        "DeepSeek"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    /// The formats of the published 2-bit files, and no others.
    fn reads(&self, matrix: &TensorInfo) -> bool {
        match matrix.name.contains("_exps.") {
            true => [IQ2_XXS, Q2_K].contains(&matrix.ty.id()),
            false => matrix.ty == GgmlType::I32 || [F32, F16, Q8_0].contains(&matrix.ty.id()),
        }
    }

    fn options(&self) -> &[&str] {
        &["ram", "margin", "forget", "repeatable"]
    }

    fn streamed<'a>(&self, _: &'a Header) -> Option<Vec<&'a str>> {
        Some(EXPERTS.to_vec())
    }

    fn plan(&self, model: &Header, options: &monopoly_runtime::Options, free: Free) -> Result<Plan> {
        crate::engine::plan(model, &Config::from_gguf(model)?, &from(model, options)?, free, SHARED)
    }

    fn load(
        &self,
        model: Gguf,
        options: &monopoly_runtime::Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        let options = from(&model, options)?;
        Ok(Box::new(Engine::load(model, &options, progress)?))
    }

    fn chat(&self, _: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(tokenizer)?))
    }
}

/// The options in this family's terms.
fn from(model: &Header, options: &monopoly_runtime::Options) -> Result<Options> {
    ensure!(options.draft.is_none_or(|n| n == 0), "DeepSeek models have no layer for drafting");
    // experts are always added up in the same order, so only a margin makes what is in memory matter
    ensure!(!options.repeatable || options.margin.is_none(), "--margin makes answers depend on what is in memory");
    let normal = Options::default();
    Ok(Options {
        context: options.context,
        streams: options.streams,
        chunk: options.chunk.unwrap_or(normal.chunk),
        vram: options.vram,
        ram: options.ram,
        margin: options.margin.unwrap_or(normal.margin),
        profile: model.paths[0].parent().map(|folder| folder.join(PROFILE)),
        learn: !options.forget,
        ..normal
    })
}

impl monopoly_runtime::Engine for Engine {
    fn file(&self) -> &Gguf {
        self.model()
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        self.tokenizer()
    }

    fn chat(&self) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(self.chat()?))
    }

    fn gpu(&self) -> &Gpu {
        self.gpu()
    }

    fn drafts(&self) -> usize {
        0
    }

    fn summary(&self) -> String {
        let [vram, ram] = self.store().capacity().map(|(_, bytes)| gib(bytes));
        format!("{vram:.1} GiB of the experts in VRAM and {ram:.1} GiB in RAM")
    }

    fn report(&mut self) -> Option<String> {
        self.store.report()
    }

    fn reset(&mut self, stream: usize) -> Result<()> {
        self.reset(stream)
    }

    fn remember(&self) -> Result<()> {
        self.remember()
    }

    fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>> {
        self.reset(0)?;
        self.all_logits(tokens, steps)
    }

    fn last_logits(&self) -> Result<Vec<f32>> {
        self.logits(0)
    }
}
