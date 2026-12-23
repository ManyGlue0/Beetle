//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_engine::{Config as _, Network};
use monopoly_runtime::{ChatFormat, Family, Free, ImageEncoder, Plan};

use crate::Engine;
use crate::config::{ARCHITECTURE, Config};
use crate::pass::Model;

pub struct Qwen35;

impl Family for Qwen35 {
    fn name(&self) -> &str {
        "Qwen3.5"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn options(&self) -> &[&str] {
        &["cpu-layers", "forget", "images", "kv", "lora", "no-record", "ram"]
    }

    fn streamed<'a>(&self, model: &'a Header) -> Option<Vec<&'a str>> {
        monopoly_engine::expert_names(model)
    }

    fn plan(&self, model: &Header, options: &monopoly_runtime::Options, free: Free) -> Result<Plan> {
        monopoly_engine::plan::<Model>(model, &Config::from_gguf(model)?, &options.try_into()?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &monopoly_runtime::Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        Ok(Box::new(Engine::load(model, &options.try_into()?, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Model::chat(model, tokenizer, None)
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        monopoly_engine::image_encoder::<Model>(model, encoder)
    }
}
