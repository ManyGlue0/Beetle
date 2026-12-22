//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer, gib};
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{ChatFormat, Family, Free, ImageEncoder, ImageReader, Plan, Prepared};

use crate::chat::Chat;
use crate::vision::Vision;
use crate::weights::EXPERTS;
use crate::{ARCHITECTURE, Config, Engine, Options};

/// The file beside a model with the experts that were used, if they are read from the disk.
const PROFILE: &str = "hot-experts.txt";

pub struct Qwen4;

impl Family for Qwen4 {
    fn name(&self) -> &str {
        "Qwen4"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn options(&self) -> &[&str] {
        &["kv", "draft-window", "cpu-layers", "images", "no-record", "ram", "forget"]
    }

    fn streamed(&self) -> Option<[&str; 3]> {
        Some(EXPERTS)
    }

    fn plan(&self, model: &Header, options: &monopoly_runtime::Options, free: Free) -> Result<Plan> {
        crate::engine::plan(model, &Config::from_gguf(model)?, &from(model, options)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &monopoly_runtime::Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        let options = from(&model, options)?;
        Ok(Box::new(Engine::load(model, &options, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, _: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(tokenizer, None)?))
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        let gpu = crate::gpu(Limits::default())?;
        let vision = Vision::load(&gpu, encoder, &Config::from_gguf(model)?)?;
        Ok(Box::new(Encoder { vision, gpu }))
    }
}

/// The options in this family's terms.
fn from(model: &Header, options: &monopoly_runtime::Options) -> Result<Options> {
    Ok(Options {
        context: options.context,
        kv: options.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
        streams: options.streams,
        drafts: options.draft,
        draft_window: options.draft_window,
        chunk: options.chunk,
        cpu_layers: options.cpu_layers,
        images: options.images.clone(),
        vram: options.vram,
        record: !options.no_record,
        ram: options.ram,
        profile: model.paths[0].parent().map(|folder| folder.join(PROFILE)),
        learn: !options.forget,
        ..Options::default()
    })
}

struct Encoder {
    vision: Vision,
    gpu: Gpu,
}

impl ImageEncoder for Encoder {
    fn reader(&self) -> &dyn ImageReader {
        &self.vision.reader
    }

    fn encode(&self, image: &Prepared) -> Result<Vec<f32>> {
        self.vision.encode(&self.gpu, image)
    }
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
        let mut words = format!("{} KV cache", self.state.kv);
        if self.cpu_layers() > 0 {
            words += &format!(", the experts of {} layers in RAM", self.cpu_layers());
        }
        if let Some(disk) = &self.disk {
            let [vram, ram] = disk.store().capacity().map(|(_, bytes)| gib(bytes));
            words += &format!(", {vram:.1} GiB of the experts in VRAM and {ram:.1} GiB in RAM");
        }
        if self.images().is_some() {
            words += ", takes images";
        }
        words
    }

    fn report(&mut self) -> Option<String> {
        self.disk.as_ref()?.store().report()
    }

    fn remember(&self) -> Result<()> {
        self.remember()
    }

    fn reset(&mut self, stream: usize) -> Result<()> {
        self.reset(stream)
    }

    fn wait_ready(&mut self) -> Result<()> {
        Engine::wait_ready(self);
        Ok(())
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
