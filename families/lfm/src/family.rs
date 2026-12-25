//! The family as the programs see it.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_engine::{Config as _, Network, dflash};
use beetle_runtime::{ChatFormat, Family, Free, ImageEncoder, Options, Plan};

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

    fn drafter(&self, name: &str) -> bool {
        dflash::named(name)
    }

    fn options(&self) -> &[&str] {
        &["cpu-layers", "drafter", "forget", "images", "kv", "lora", "no-record", "ram"]
    }

    fn streamed<'a>(&self, model: &'a Header) -> Option<Vec<&'a str>> {
        beetle_engine::expert_names(model)
    }

    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan> {
        let cfg = Config::from_gguf(model)?;
        beetle_engine::plan::<Model>(model, &cfg, &from(options, model, &cfg)?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn beetle_runtime::Engine>> {
        let options = from(options, &model, &Config::from_gguf(&model)?)?;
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
/// values in 6 bits, the usual format, change what these small models write more than all other rounding together, and
/// in 8 bits they do not. They take little room. A model that reads a prompt as a whole keeps them for a moment only,
/// so there is no reason to round them.
fn from(options: &Options, model: &Header, cfg: &Config) -> Result<beetle_engine::Options> {
    let usual = if cfg.both_ways() { "f16" } else { "q8" };
    let own: beetle_engine::Options = options.try_into()?;
    let own = beetle_engine::Options { kv: if options.kv.is_none() { usual.parse()? } else { own.kv }, ..own };
    if cfg.both_ways() {
        return Ok(own);
    }
    let shape = cfg.shape(own.kv);
    Ok(dflash::beside(own, &model.paths[0], &shape))
}
