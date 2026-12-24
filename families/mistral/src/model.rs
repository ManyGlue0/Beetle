//! The model as the engine sees it, and the layer that drafts for it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use beetle_core::{Gguf, Header, Tokenizer};
use beetle_cuda::{Gpu, Limits};
use beetle_engine::{
    Chain, Config as _, Drafter, DrafterShape, Loader, Memory, Network, Options, Pass, SHORT, Trunk, room,
};
use beetle_runtime::ChatFormat;
use beetle_vision::Senses;

use crate::chat::{Chat, IMAGE_TOKEN};
use crate::config::Config;
use crate::weights::{Head, Weights};

const F32: usize = size_of::<f32>();
/// Most tokens to draft per pass, if nothing else is said.
const DRAFTS: usize = 3;
/// How long a pass takes without drafts, in units of what each draft adds.
const PASS: f32 = 3.0;
/// The same with what it takes to check a draft that is there.
const CHECK: f32 = 4.0;

pub struct Model {
    pub(crate) cfg: Config,
    pub(crate) weights: Weights,
}

impl Network for Model {
    type Config = Config;

    const IMAGE: &[&str] = &[IMAGE_TOKEN];

    fn gpu(limits: Limits) -> Result<Gpu> {
        crate::gpu(limits)
    }

    fn load(loader: &Loader, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Result<Self> {
        Ok(Self { cfg: cfg.clone(), weights: Weights::load(loader, cfg, progress)? })
    }

    fn trunk(&self) -> &Trunk {
        &self.weights.trunk
    }

    fn layer(&self, pass: &Pass<Self>, l: usize) -> Result<()> {
        self.through(pass, l)
    }

    /// A layer adds its output to the streams itself.
    fn after(&self, _: usize) -> beetle_engine::After<'_> {
        beetle_engine::After::Nothing
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, senses: Option<&Senses>) -> Result<Arc<dyn ChatFormat>> {
        Ok(Arc::new(Chat::new(model, tokenizer, senses.and_then(Senses::reader).cloned())?))
    }

    fn drafter_shape(model: &Header, cfg: &Config, options: &Options) -> Result<Option<DrafterShape>> {
        let vram = if let Some(path) = &options.drafter {
            let file = Header::read(path)?;
            fits(&file, cfg).with_context(|| path.display().to_string())?;
            weights(&file, cfg)
        } else if cfg.blocks.len() > cfg.n_layer {
            weights(model, cfg)
        } else {
            return Ok(None);
        };
        let mut memory = cfg.attention(options.kv);
        memory.push(Memory::Changing(cfg.n_embd * F32));
        Ok(Some(DrafterShape {
            vram,
            memory,
            most: SHORT - 1,
            usual: DRAFTS,
            pass: PASS,
            check: CHECK,
            ..DrafterShape::default()
        }))
    }

    fn drafter(loader: &Loader, cfg: &Config, options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        let logits = loader.gpu.alloc(cfg.n_vocab * F32)?;
        let head = match &options.drafter {
            Some(path) => {
                let file = Gguf::open(path)?;
                Head::load(&Loader::new(loader.gpu, &file), cfg).with_context(|| path.display().to_string())?
            }
            None => Head::load(loader, cfg)?,
        };
        Ok(Box::new(Chain { head, logits }))
    }
}

/// Bytes in VRAM of the layer that drafts. A file of its own has the embeddings and the output matrix too, but they are
/// the model's.
fn weights(file: &Header, cfg: &Config) -> usize {
    let start = format!("blk.{}.", cfg.n_layer);
    room(file.tensors.iter().filter(|t| t.name.starts_with(&start)))
}

/// Whether the drafting layer in a file is one for this model.
fn fits(file: &Header, model: &Config) -> Result<()> {
    let own = Config::from_gguf(file)?;
    ensure!(own.blocks.len() == own.n_layer + 1, "there is no layer for drafting in the file");
    let same = |c: &Config| (c.n_layer, c.n_embd, c.n_vocab, c.heads.queries, c.heads.size, c.latent, c.picked);
    ensure!(same(&own) == same(model), "it drafts for another model");
    ensure!(own.index_heads == model.index_heads, "it drafts for another model");
    let experts = |c: &Config| (c.experts.count, c.experts.used, c.experts.inner);
    ensure!(experts(&own) == experts(model), "it drafts for another model");
    Ok(())
}

/// The file with the drafting layer for the model in the file `path`, if there is one beside it.
pub fn beside(path: &Path, model: &Header) -> Option<PathBuf> {
    let model = Config::from_gguf(model).ok()?;
    if model.blocks.len() > model.n_layer {
        return None;
    }
    beetle_runtime::beside(path, |path, name| {
        let named = name.contains("mtp") && name.ends_with(".gguf");
        let fits = || Header::read(path).is_ok_and(|file| fits(&file, &model).is_ok());
        (named && fits()).then(|| name.to_owned())
    })
}
