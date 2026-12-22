//! What a family brings.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use monopoly_core::{Header, Tokenizer};
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{ChatFormat, ImageReader, ImageRows, Placed, Span};

use crate::draft::Drafter;
use crate::load::{Loader, Trunk};
use crate::pass::{After, Pass};
use crate::plan::Options;
use crate::state::State;

/// The numbers of a model, from the metadata of its file.
pub trait Config: Sized {
    fn from_gguf(model: &Header) -> Result<Self>;

    fn shape(&self, kv: KvFormats) -> Shape;

    /// What a layer needs between its kernels: values per token of each part. Lists of parts that are not in use at the
    /// same time share the room. `chunks` tells how many chunks of cells an attention over so many KV heads has.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>>;
}

/// What the engine has to know of a model.
pub struct Shape {
    pub vocab: usize,
    /// Values of the sums that go from layer to layer.
    pub width: usize,
    pub context: usize,
    /// What each layer remembers of a stream.
    pub layers: Vec<Vec<Memory>>,
    pub ropes: Vec<Rope>,
    /// The widest input of a product, and the widest output of one that is split along its input.
    pub widest: usize,
    pub parts: usize,
    /// What the names of tensors start with that only the drafter reads.
    pub drafting: Vec<String>,
}

impl Shape {
    /// The different windows of the layers, 0 for none.
    pub fn windows(&self) -> Vec<usize> {
        let window = |m: &Memory| if let Memory::Rows { window, .. } = *m { Some(window) } else { None };
        let mut windows: Vec<usize> = self.layers.iter().flatten().filter_map(window).collect();
        windows.sort();
        windows.dedup();
        windows
    }
}

/// Something a layer remembers of a stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Memory {
    /// So many bytes that change with every token, and cannot be taken back.
    Changing(usize),
    /// A row of so many bytes per position. With a window only the last so many positions matter, and there are rows for
    /// little more than those.
    Rows { bytes: usize, window: usize },
}

/// A table of rotations.
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    pub base: f32,
    pub n_rot: usize,
    /// For positions in images, how many pairs turn with each coordinate; zeros without.
    pub sections: [u32; 4],
    /// The values that turn together are neighbours, instead of half of `n_rot` apart.
    pub neighbours: bool,
}

/// A model that guesses tokens ahead, as the planner sees it.
#[derive(Default)]
pub struct DrafterShape {
    /// Bytes of its weights and of scratch of its own.
    pub vram: usize,
    /// What it remembers of a stream.
    pub memory: Vec<Memory>,
    /// Its rope tables, which go after the model's.
    pub ropes: Vec<Rope>,
    /// The layers of the model whose inputs it reads (`Scratch::taps`).
    pub taps: Vec<usize>,
    /// What it needs between its kernels in the scratch of the model's passes, like `Config::scratch`: these lists go
    /// after the model's.
    pub scratch: Vec<Vec<usize>>,
    /// Most drafts per pass it can make, and how many it should if nothing else is said.
    pub most: usize,
    pub usual: usize,
    /// The numbers of drafts to choose from, if not all up to that: each has passes of its own to record.
    pub counts: Vec<usize>,
    /// How long a pass takes without drafts, in units of what each draft adds.
    pub pass: f32,
}

/// A model on the GPU.
pub trait Network: Sized + 'static {
    type Config: Config;
    type Vision: Vision;

    /// The first GPU, with every kernel the family uses.
    fn gpu(limits: Limits) -> Result<Gpu>;

    /// `progress` is called with the number of layers loaded.
    fn load(loader: &Loader, cfg: &Self::Config, progress: &mut dyn FnMut(usize)) -> Result<Self>;

    fn trunk(&self) -> &Trunk;

    /// Take the tokens of a pass through layer `l`: from the sums in `b.h` to an output in `b.y`, which stays pending.
    fn layer(&self, pass: &Pass<Self>, l: usize) -> Result<()>;

    /// How the output of layer `l` is added to the sums.
    fn after(&self, _l: usize) -> After<'_> {
        After::Add
    }

    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, vision: Option<&Self::Vision>) -> Result<Arc<dyn ChatFormat>>;

    /// What can draft for a model with these options, if anything can.
    fn drafter_shape(_model: &Header, _cfg: &Self::Config, _options: &Options) -> Result<Option<DrafterShape>> {
        Ok(None)
    }

    /// The drafter of that shape.
    fn drafter(_loader: &Loader, _cfg: &Self::Config, _options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        bail!("this family has no drafters")
    }
}

/// The part of a model that turns images into rows of embeddings.
pub trait Vision: Sized {
    fn load(gpu: &Gpu, path: &Path, tokenizer: &Tokenizer, shape: &Shape) -> Result<Self>;

    /// About how much VRAM the file's encoder takes.
    fn vram_bytes(path: &Path) -> Result<usize>;

    fn reader(&self) -> &dyn ImageReader;

    /// The rows of the images that are not wholly within the first `known` tokens.
    fn encode_new(&self, gpu: &Gpu, images: &[Placed], known: usize) -> Result<Vec<ImageRows>>;

    /// Say where the images of a stream are, if the model's positions depend on it.
    fn place(_gpu: &Gpu, _state: &State, _stream: usize, _images: &[Span]) -> Result<()> {
        Ok(())
    }
}

/// For families without images.
pub enum NoVision {}

impl Vision for NoVision {
    fn load(_: &Gpu, _: &Path, _: &Tokenizer, _: &Shape) -> Result<Self> {
        bail!("this family takes no images")
    }

    fn vram_bytes(_: &Path) -> Result<usize> {
        bail!("this family takes no images")
    }

    fn reader(&self) -> &dyn ImageReader {
        match *self {}
    }

    fn encode_new(&self, _: &Gpu, _: &[Placed], _: usize) -> Result<Vec<ImageRows>> {
        match *self {}
    }
}
