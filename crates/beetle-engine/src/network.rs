//! What a family brings.

use std::sync::Arc;

use anyhow::{Result, bail};
use beetle_core::{Header, Tokenizer};
use beetle_cuda::kv::KvFormats;
use beetle_cuda::{Gpu, Limits};
use beetle_runtime::{ChatFormat, Reading, Span};
use beetle_vision::Senses;

use crate::draft::Drafter;
use crate::load::{Loader, Trunk};
use crate::pass::{After, Pass};
use crate::plan::Options;
use crate::speech::SpeechTokens;
use crate::state::State;

/// The numbers of a model, from the metadata of its file.
pub trait Config: Sized {
    fn from_gguf(model: &Header) -> Result<Self>;

    fn shape(&self, kv: KvFormats) -> Shape;

    /// What a layer needs between its kernels: values per token of each part. Lists of parts that are not in use at the
    /// same time share the room. `chunks` tells how many chunks of cells an attention over so many KV heads has.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>>;

    /// Bytes of room for each position of the context that the layers of a pass share, such as for scores
    /// (`State::by_position`).
    fn by_position(&self) -> usize {
        0
    }

    /// Whether the layers without a window attend to the tokens after each too. Such a model writes nothing. It reads a
    /// prompt as a whole, or not at all.
    fn both_ways(&self) -> bool {
        false
    }

    /// Whether what all questions of such a prompt are about does not read the questions.
    fn shared_apart(&self) -> bool {
        false
    }
}

/// What the engine has to know of a model.
pub struct Shape {
    pub vocab: usize,
    /// Values of the sums that go from layer to layer.
    pub width: usize,
    pub context: usize,
    /// What each layer remembers of a stream; nothing if it reads what another one does.
    pub layers: Vec<Vec<Memory>>,
    pub ropes: Vec<Rope>,
    /// The widest input of a product, and the widest output of one that is split along its input.
    pub widest: usize,
    pub parts: usize,
    /// What the names of tensors start with that only the drafter reads.
    pub drafting: Vec<String>,
}

impl Shape {
    /// Whether only the drafter reads this tensor.
    pub fn is_drafting(&self, tensor: &str) -> bool {
        self.drafting.iter().any(|start| tensor.starts_with(start))
    }

    /// The layers up to the last one that remembers something: only the last token of a prompt has to go on.
    pub fn remembering(&self) -> usize {
        self.layers.iter().rposition(|memories| !memories.is_empty()).map_or(self.layers.len(), |l| l + 1)
    }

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
    /// A row of so many bytes per position. With a window only the last so many positions matter, and there are rows
    /// for little more than those.
    Rows { bytes: usize, window: usize },
    /// The same for a layer that writes its rows only after it has read those of the last `reach` positions: there are
    /// far fewer.
    Last { bytes: usize, reach: usize },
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
    /// The tensor with a number for each pair, by which it turns slower.
    pub factors: Option<&'static str>,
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
    /// It needs them only in the scratch for one token.
    pub single: bool,
    /// Most drafts per pass it can make, and how many it should if nothing else is said.
    pub most: usize,
    pub usual: usize,
    /// The numbers of drafts to choose from, if not all up to that: each has passes of its own to record.
    pub counts: Vec<usize>,
    /// How long a pass takes without drafts, in units of what each draft adds.
    pub pass: f32,
    /// The same with only what it takes to check a draft that is there. 0: check all, for a drafter that does not tell
    /// how sure it is of each (`Engine::chance_at`).
    pub check: f32,
}

/// A model on the GPU.
pub trait Network: Sized + 'static {
    type Config: Config;

    /// The token that stands for a part of an image, if the family takes any: the first of these the model has.
    const IMAGE: &[&str] = &[];

    /// The same for a part of a sound.
    const SOUND: &[&str] = &[];

    /// How the family speaks, if it does.
    const SPEECH: Option<SpeechTokens> = None;

    /// The first GPU, with every kernel the family uses.
    fn gpu(limits: Limits) -> Result<Gpu> {
        crate::gpu(limits)
    }

    /// `progress` is called with the number of layers loaded.
    fn load(loader: &Loader, cfg: &Self::Config, progress: &mut dyn FnMut(usize)) -> Result<Self>;

    fn trunk(&self) -> &Trunk;

    /// Whether the tokens of an image all see each other in the layers with a window. An image is then never split,
    /// unless it is larger than a chunk.
    fn images_whole(&self) -> bool {
        false
    }

    /// Prepare what the layers need besides the sums, when the embeddings are in `b.h`.
    fn embedded(&self, _pass: &Pass<Self>) -> Result<()> {
        Ok(())
    }

    /// Token `row` of a pass goes on alone in another one, as the last layers remember nothing: copy what it needs
    /// besides the sums.
    fn goes_on(&self, _from: &Pass<Self>, _row: usize, _to: &Pass<Self>) -> Result<()> {
        Ok(())
    }

    /// Take the tokens of a pass through layer `l`: from the sums in `b.h` to an output in `b.y`, which stays pending.
    fn layer(&self, pass: &Pass<Self>, l: usize) -> Result<()>;

    /// How the output of layer `l` is added to the sums.
    fn after(&self, _l: usize) -> After<'_> {
        After::Add
    }

    /// The scores at the slots of a prompt that was read whole, from its normed output in `b.x`, if the model has a
    /// part of its own for that.
    fn scores(&self, _pass: &Pass<Self>, _reading: &Reading) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }

    /// `senses` has the encoders of images and sound, if they are loaded.
    fn chat(model: &Header, tokenizer: Arc<Tokenizer>, senses: Option<&Senses>) -> Result<Arc<dyn ChatFormat>>;

    /// Say where the images of a stream are, if the model's positions depend on it.
    fn place_images(_gpu: &Gpu, _state: &State, _stream: usize, _images: &[Span]) -> Result<()> {
        Ok(())
    }

    /// What can draft for a model with these options, if anything can.
    fn drafter_shape(_model: &Header, _cfg: &Self::Config, _options: &Options) -> Result<Option<DrafterShape>> {
        Ok(None)
    }

    /// The drafter of that shape.
    fn drafter(_loader: &Loader, _cfg: &Self::Config, _options: &Options) -> Result<Box<dyn Drafter<Self>>> {
        bail!("this family has no drafters")
    }
}
