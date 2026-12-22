//! The family as the programs see it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Adapter, ChatFormat, Family, Free, ImageEncoder, ImageReader, Plan, Prepared};

use crate::chat::{Chat, image_token};
use crate::config::ARCHITECTURES;
use crate::draft::Size;
use crate::drafting::DRAFTS;
use crate::train::Trainer;
use crate::vision::Vision;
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
        &["cpu-layers", "drafter", "images", "kv", "lora", "no-record"]
    }

    fn plan(&self, model: &Header, options: &monopoly_runtime::Options, free: Free) -> Result<Plan> {
        crate::engine::plan(model, &Config::from_gguf(model)?, &from(options, model)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &monopoly_runtime::Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        let options = from(options, &model)?;
        Ok(Box::new(Engine::load(model, &options, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, _: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(tokenizer, None)?))
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        let gpu = crate::gpu(Limits::default())?;
        let vision = Vision::load(&gpu, encoder, image_token(&Tokenizer::from_gguf(model)?)?)?;
        Ok(Box::new(Encoder { vision, gpu }))
    }

    fn trainer(
        &self,
        model: Gguf,
        adapter: Adapter,
        longest: usize,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Trainer>> {
        Ok(Box::new(Trainer::load(model, adapter, longest, &mut |done, all| progress("layers", done, all))?))
    }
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

/// The options in this family's terms.
fn from(options: &monopoly_runtime::Options, model: &Header) -> Result<Options> {
    let drafter = match &options.drafter {
        None if options.draft != Some(0) => drafter_beside(&model.paths[0]),
        named => named.clone(),
    };
    Ok(Options {
        context: options.context,
        kv: options.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
        streams: options.streams,
        chunk: options.chunk,
        vram: options.vram,
        cpu_layers: options.cpu_layers,
        drafter,
        images: options.images.clone(),
        lora: options.lora.clone(),
        // one that is named is wanted, also where the experts of a layer make room for it
        draft: options.draft.or(options.drafter.as_ref().map(|_| DRAFTS)),
        record: !options.no_record,
    })
}

/// A model that guesses tokens for this one, in its folder or the one above, where it is if several quantizations share
/// it.
fn drafter_beside(model: &Path) -> Option<PathBuf> {
    let model = std::path::absolute(model).ok()?;
    let mut folders = model.ancestors().skip(1).take(2);
    folders.find_map(|folder| {
        let drafters = std::fs::read_dir(folder).ok()?.filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_string_lossy().to_lowercase();
            let dspark = name.starts_with("dspark") && name.ends_with(".gguf");
            let dflash2 = name.contains("dflash2") && path.is_dir();
            ((dspark || dflash2) && Size::of(&path).is_ok()).then_some((dspark, path))
        });
        // more guesses of a DFlash2 are right
        drafters.min().map(|(_, path)| path)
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
        Ok(Arc::new(Chat::new(self.tokenizer().clone(), self.images().cloned())?))
    }

    fn gpu(&self) -> &Gpu {
        self.gpu()
    }

    fn drafts(&self) -> usize {
        self.drafting.as_ref().map_or(0, |d| d.count)
    }

    fn summary(&self) -> String {
        let mut words = format!("{} KV cache", self.kv);
        if self.cpu_layers() > 0 {
            words += &format!(", the experts of {} layers in RAM", self.cpu_layers());
        }
        if let Some(d) = &self.drafting {
            words += &format!(", guesses by {}", d.drafter.name());
        }
        if let Some(name) = self.adapter() {
            words += &format!(", adapted by {name}");
        }
        if self.images().is_some() {
            words += ", takes images";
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
