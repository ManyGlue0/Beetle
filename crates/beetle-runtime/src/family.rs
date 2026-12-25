//! What a family of models implements, so that the programs can use any of them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, bail};
use beetle_core::{Gguf, Header, TensorInfo, Tokenizer, codecs};
use beetle_cuda::Gpu;

use crate::{Adapter, ChatFormat, Free, Model, Plan, Prepared, Readers, Trainer};

/// Models with the same structure, run by the same code.
pub trait Family: Sync {
    fn name(&self) -> &str;

    /// The values of `general.architecture` it runs.
    fn architectures(&self) -> &[&str];

    /// The options below that it knows, of those that not every family does.
    fn options(&self) -> &[&str];

    /// Whether it has kernels for this matrix of a model in the format it is in.
    fn reads(&self, matrix: &TensorInfo) -> bool {
        codecs::supported(matrix.ty.id())
    }

    /// Whether a file with this name, in lower case, has a model that guesses tokens for one of these, if that makes
    /// them write faster.
    fn drafter(&self, _name: &str) -> bool {
        false
    }

    /// What the names of a model's tensors with experts have after the number of the layer, if the family reads single
    /// experts from the disk: usually the gate, up and down matrices.
    fn streamed<'a>(&self, _model: &'a Header) -> Option<Vec<&'a str>> {
        None
    }

    /// What would go where with so much free memory. The options are ones it knows.
    fn plan(&self, model: &Header, options: &Options, free: Free) -> Result<Plan>;

    /// `progress` is called with what is being loaded, how much of it is done and how much there is. The options are
    /// ones it knows.
    fn load(
        &self,
        model: Gguf,
        options: &Options,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn Engine>>;

    /// How it writes conversations, without images.
    fn chat(&self, model: &Header, tokenizer: Arc<Tokenizer>) -> Result<Arc<dyn ChatFormat>>;

    /// The image encoder in a file alone, for a look at what it does.
    fn image_encoder(&self, _model: &Header, _encoder: &Path) -> Result<Box<dyn ImageEncoder>> {
        bail!("{} models take no images", self.name())
    }

    /// Load a model to train an adapter for it, on sequences of at most `longest` tokens.
    fn trainer(
        &self,
        _model: Gguf,
        _adapter: Adapter,
        _longest: usize,
        _progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Result<Box<dyn Trainer>> {
        bail!("Beetle does not train adapters for {} models yet", self.name())
    }
}

/// How to load a model. What is `None` is up to the family.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Tokens of context of each stream.
    pub context: Option<usize>,
    /// Sequences that can be written at the same time, at least 1.
    pub streams: usize,
    /// VRAM to use, in bytes.
    pub vram: Option<usize>,
    /// Tokens to guess ahead per pass.
    pub draft: Option<usize>,
    /// The file or folder of a separate model that guesses tokens.
    pub drafter: Option<PathBuf>,
    /// Tokens of a prompt to process at once.
    pub chunk: Option<usize>,

    // not every family knows the ones from here on

    /// How attention keeps what it has read.
    pub kv: Option<String>,
    /// Last tokens that the guesses look at.
    pub draft_window: Option<usize>,
    /// Tokens of a prompt that go through all layers before the next ones do.
    pub sweep: Option<usize>,
    /// Layers whose experts, or whole feed-forward blocks, stay in RAM, where the CPU computes them.
    pub cpu_layers: Option<usize>,
    /// RAM for experts, in bytes.
    pub ram: Option<usize>,
    /// How much lower the score of an expert in memory may be for it to replace one that is not.
    pub margin: Option<f32>,
    /// The file with the image encoder.
    pub images: Option<PathBuf>,
    /// The file of a LoRA adapter.
    pub lora: Option<PathBuf>,
    /// Do not keep which experts were used for the next time.
    pub forget: bool,
    /// Launch every kernel on its own instead of replaying a recorded step.
    pub no_record: bool,
    /// Compute everything in the same order every time, so that runs repeat to the bit.
    pub repeatable: bool,
}

impl Options {
    /// Refuse what was asked for and `family` does not know.
    pub fn check(&self, family: &dyn Family) -> Result<()> {
        let asked = [
            ("kv", self.kv.is_some()),
            ("draft-window", self.draft_window.is_some()),
            ("drafter", self.drafter.is_some()),
            ("sweep", self.sweep.is_some()),
            ("cpu-layers", self.cpu_layers.is_some()),
            ("ram", self.ram.is_some()),
            ("margin", self.margin.is_some()),
            ("images", self.images.is_some()),
            ("lora", self.lora.is_some()),
            ("forget", self.forget),
            ("no-record", self.no_record),
            ("repeatable", self.repeatable),
        ];
        match asked.iter().find(|(name, asked)| *asked && !family.options().contains(name)) {
            Some((name, _)) => bail!("{} models have no --{name}", family.name()),
            None => Ok(()),
        }
    }
}

/// A loaded model, with what the programs need besides writing tokens.
pub trait Engine: Model {
    fn file(&self) -> &Gguf;

    fn tokenizer(&self) -> &Arc<Tokenizer>;

    fn chat(&self) -> Result<Arc<dyn ChatFormat>>;

    fn gpu(&self) -> &Gpu;

    /// Most tokens guessed per pass.
    fn drafts(&self) -> usize;

    /// What was chosen for the options left open, and where the weights are, in a few words.
    fn summary(&self) -> String;

    /// What there is to say about the work since this was last asked, such as how much came from the disk.
    fn report(&mut self) -> Option<String> {
        None
    }

    /// Make a stream know nothing, so that the next prompt is read as a whole.
    fn reset(&mut self, stream: usize) -> Result<()>;

    /// Wait until nothing is loaded in the background any more, for measurements.
    fn wait_ready(&mut self) -> Result<()> {
        while self.warm()? {}
        Ok(())
    }

    /// Keep for the next time what this one has taught about the model.
    fn remember(&self) -> Result<()> {
        Ok(())
    }

    /// Read `tokens` as a new sequence of the first stream, one by one with `steps`, and return the logits after each.
    fn all_logits(&mut self, tokens: &[u32], steps: bool) -> Result<Vec<f32>>;

    /// The logits after the last token that the first stream has read, if the choice after it was greedy.
    fn last_logits(&self) -> Result<Vec<f32>>;
}

/// What a model sees and hears with, alone.
pub trait ImageEncoder {
    fn readers(&self) -> Readers<'_>;

    /// The embeddings of the tokens of an image or a part of a sound, one after the other.
    fn encode(&self, image: &Prepared) -> Result<Vec<f32>>;

    /// The codes and samples of speech from a model's outputs, for comparisons: the most likely codes, chosen in the
    /// order of the codebooks turned by one more for each frame.
    fn speak(&self, _outputs: &[f32]) -> Result<(Vec<u16>, Vec<f32>)> {
        bail!("there is no voice in this file")
    }
}
