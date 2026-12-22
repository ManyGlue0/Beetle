//! The family as the programs see it.

use std::sync::Arc;

use anyhow::Result;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_engine::{Config as _, Network};
use monopoly_runtime::{ChatFormat, Family, Free, Options, Plan};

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
        &["kv", "no-record"]
    }

    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan> {
        monopoly_engine::plan::<Model>(model, &Config::from_gguf(model)?, &options.try_into()?, free)
    }

    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn monopoly_runtime::Engine>> {
        Ok(Box::new(Engine::load(model, &options.try_into()?, &mut |done, all| progress("layers", done, all))?))
    }

    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>> {
        Model::chat(model, tokenizer, None)
    }
}
