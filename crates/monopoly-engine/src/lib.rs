//! The engine of models that fit on the GPU, whatever their layers are: it loads and plans, reads prompts in chunks,
//! writes for several streams at once, records what repeats, and checks drafts. A family describes its sizes (`Config`)
//! and takes tokens through a layer (`Network`); a model that guesses tokens ahead is a `Drafter`.

mod chain;
mod decide;
pub mod dflash;
mod draft;
mod engine;
mod experts;
mod load;
mod network;
mod offload;
mod pass;
mod plan;
mod speech;
mod state;
mod stream;

use anyhow::Result;
use monopoly_cuda::{Gpu, Limits};

pub use chain::{Chain, Head};
pub use dflash::DFlash;
pub use draft::{Drafter, PassRows};
pub use engine::{Engine, Short, Work, image_encoder};
pub use experts::{Experts, Mixture, Score};
pub use monopoly_cpu::Gating;
pub use load::{Embed, FeedForward, Loader, Soften, Trunk, check, room};
pub use network::{Config, DrafterShape, Memory, Network, Rope, Shape};
pub use offload::{Later, Offload, expert_names};
pub use pass::{After, Pass, Tokens};
pub use plan::{Options, plan};
pub use speech::SpeechTokens;
pub use state::{Kept, Rooms, Scratch, Slots, State};

/// Most streams, and the tokens a short pass has room for at least.
pub const SHORT: usize = 8;

/// The first GPU, with the kernels of the engine and of the image encoders.
pub fn gpu(limits: Limits) -> Result<Gpu> {
    Gpu::new(0, &[KERNELS, monopoly_vision::kernels()].concat(), limits)
}

/// The kernels a family with some of its own opens its `Gpu` with, besides those and the image encoders'.
pub fn kernels() -> &'static [&'static [&'static [u8]]] {
    KERNELS
}

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
