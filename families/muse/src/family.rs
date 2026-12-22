//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_engine::{Config as _, Network, dflash};
use monopoly_runtime::{ChatFormat, Family, Free, ImageEncoder, Options, Plan};

use crate::Engine;
use crate::config::{ARCHITECTURE, Config};
use crate::model::Model;

pub struct Muse;

impl Family for Muse {
    fn name(&self) -> &str {
        "Muse Glimmer"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn options(&self) -> &[&str] {
        &["cpu-layers", "drafter", "images", "kv", "lora", "no-record"]
    }

    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan> {
        monopoly_engine::plan::<Model>(model, &Config::from_gguf(model)?, &from(options, model)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        let options = from(options, &model)?;
        Ok(Box::new(Engine::load(model, &options, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Model::chat(model, tokenizer, None)
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        monopoly_engine::image_encoder::<Model>(model, encoder)
    }
}

/// The options in the engine's terms, with the drafter beside the model unless one is named or none is wanted.
fn from(options: &Options, model: &Header) -> Result<monopoly_engine::Options> {
    let own: monopoly_engine::Options = options.try_into()?;
    if own.drafter.is_some() || own.drafts == Some(0) {
        return Ok(own);
    }
    let shape = Config::from_gguf(model)?.shape(own.kv);
    Ok(monopoly_engine::Options { drafter: dflash::beside(&model.paths[0], &shape), ..own })
}
