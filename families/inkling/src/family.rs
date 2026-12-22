//! The family as the programs see it.

use std::sync::Arc;

use anyhow::{Result, ensure};
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_cuda::Gpu;
use monopoly_runtime::{ChatFormat, Family, Free, Plan};

use crate::chat::Chat;
use crate::config::ARCHITECTURES;
use crate::{Config, Engine, Options};

pub struct Inkling;

impl Family for Inkling {
    fn name(&self) -> &str {
        "Inkling"
    }

    fn architectures(&self) -> &[&str] {
        &ARCHITECTURES
    }

    fn options(&self) -> &[&str] {
        &["cpu-layers", "kv", "no-record"]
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
        let options = from(options)?;
        Ok(Box::new(Engine::load(model, &options, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(tokenizer)?))
    }
}

/// The options in this family's terms.
fn from(options: &monopoly_runtime::Options) -> Result<Options> {
    ensure!(options.draft.is_none_or(|n| n == 0), "Inkling has no drafter here yet");
    Ok(Options {
        context: options.context,
        kv: options.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
        streams: options.streams,
        chunk: options.chunk,
        vram: options.vram,
        cpu_layers: options.cpu_layers,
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
        Ok(Arc::new(Chat::new(self.tokenizer().clone())?))
    }

    fn gpu(&self) -> &Gpu {
        self.gpu()
    }

    fn drafts(&self) -> usize {
        0
    }

    fn summary(&self) -> String {
        let mut words = format!("{} KV cache", self.kv);
        if self.cpu_layers() > 0 {
            words += &format!(", the experts of {} layers in RAM", self.cpu_layers());
        }
        words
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
