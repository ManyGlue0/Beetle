//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{ChatFormat, Family, Free, ImageEncoder, Plan};
use monopoly_vision::Encoder;

use crate::chat::Chat;
use crate::config::{ARCHITECTURE, Config};
use crate::{Engine, Options};

pub struct Qwen35;

impl Family for Qwen35 {
    fn name(&self) -> &str {
        "Qwen3.5"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn options(&self) -> &[&str] {
        &["kv", "images", "no-record"]
    }

    fn plan(&self, model: &Header, options: &monopoly_runtime::Options, free: Free) -> Result<Plan> {
        crate::engine::plan(model, &Config::from_gguf(model)?, &from(options)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &monopoly_runtime::Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        Ok(Box::new(Engine::load(model, &from(options)?, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(model, tokenizer, None)?))
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        let (cfg, tokenizer) = (Config::from_gguf(model)?, Tokenizer::from_gguf(model)?);
        let gpu = crate::gpu(Limits::default())?;
        let vision = crate::engine::encoder(&gpu, encoder, &cfg, &tokenizer)?;
        Ok(Box::new(Encoder { vision, gpu }))
    }
}

/// The options in this family's terms.
fn from(options: &monopoly_runtime::Options) -> Result<Options> {
    Ok(Options {
        context: options.context,
        kv: options.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
        streams: options.streams,
        chunk: options.chunk,
        drafts: options.draft,
        images: options.images.clone(),
        vram: options.vram,
        record: !options.no_record,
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
        self.drafts()
    }

    fn summary(&self) -> String {
        let images = if self.images().is_some() { ", takes images" } else { "" };
        format!("{} KV cache{images}", self.state.kv)
    }

    fn reset(&mut self, stream: usize) -> Result<()> {
        self.reset(stream)
    }

    fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>> {
        self.reset(0)?;
        if !steps {
            return self.prefill_logits(tokens);
        }
        let mut all = Vec::new();
        for &token in tokens {
            self.step(0, token)?;
            all.extend(self.logits()?);
        }
        Ok(all)
    }

    fn last_logits(&self) -> Result<Vec<f32>> {
        self.logits()
    }
}
