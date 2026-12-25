//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_engine::{Config as _, Network};
use beetle_runtime::{ChatFormat, Family, Free, ImageEncoder, Options, Plan};

use crate::config::{ARCHITECTURE, Config};
use crate::{Engine, drafter};
use crate::model::Model;

pub struct Gemma;

impl Family for Gemma {
    fn name(&self) -> &str {
        "Gemma"
    }

    fn architectures(&self) -> &[&str] {
        &[ARCHITECTURE]
    }

    fn drafter(&self, name: &str) -> bool {
        drafter::named(name)
    }

    fn options(&self) -> &[&str] {
        &["cpu-layers", "drafter", "forget", "images", "kv", "lora", "no-record", "ram"]
    }

    fn streamed<'a>(&self, model: &'a Header) -> Option<Vec<&'a str>> {
        beetle_engine::expert_names(model)
    }

    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan> {
        beetle_engine::plan::<Model>(model, &Config::from_gguf(model)?, &from(options, model)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn beetle_runtime::Engine>> {
        let options = from(options, &model)?;
        Ok(Box::new(Engine::load(model, &options, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Model::chat(model, tokenizer, None)
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        beetle_engine::image_encoder::<Model>(model, encoder)
    }
}

/// The options in the engine's terms, with the drafter beside the model unless one is named or none is wanted. Keys and
/// values are in 8 bits if nothing is said: 6 change what the small models write more than all other rounding together,
/// and most layers only keep the last few of them anyway.
fn from(options: &Options, model: &Header) -> Result<beetle_engine::Options> {
    let mut own: beetle_engine::Options = options.try_into()?;
    if options.kv.is_none() {
        own.kv = "q8".parse()?;
    }
    if own.drafter.is_some() || own.drafts == Some(0) {
        return Ok(own);
    }
    Ok(beetle_engine::Options { drafter: drafter::beside(&model.paths[0], model), ..own })
}
