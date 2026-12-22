//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_engine::{Config as _, Network};
use monopoly_runtime::{ChatFormat, Family, Free, ImageEncoder, Options, Plan};

use crate::Engine;
use crate::config::{ARCHITECTURES, Config};
use crate::model::Model;

pub struct Lfm;

impl Family for Lfm {
    fn name(&self) -> &str {
        "LFM"
    }

    fn architectures(&self) -> &[&str] {
        &ARCHITECTURES
    }

    fn options(&self) -> &[&str] {
        &["images", "kv", "lora", "no-record"]
    }

    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan> {
        monopoly_engine::plan::<Model>(model, &Config::from_gguf(model)?, &from(options)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        Ok(Box::new(Engine::load(model, &from(options)?, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Model::chat(model, tokenizer, None)
    }

    fn image_encoder(&self, model: &Header, encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        monopoly_engine::image_encoder::<Model>(model, encoder)
    }
}

/// The options in the engine's terms. Keys and values in 6 bits, the usual format, change what these small models write
/// more than all other rounding together, and in 8 bits they do not. They take little room.
fn from(options: &Options) -> Result<monopoly_engine::Options> {
    let own: monopoly_engine::Options = options.try_into()?;
    Ok(monopoly_engine::Options { kv: if options.kv.is_none() { "q8".parse()? } else { own.kv }, ..own })
}
