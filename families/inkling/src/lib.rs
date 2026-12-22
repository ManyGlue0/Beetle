//! The Inkling family (`inkling2`, `inkling2_loop`): a stack of layers whose middle runs several times per token,
//! joined by attention over the outputs of earlier blocks.

mod args;
pub mod chat;
pub mod chunk;
pub mod config;
pub mod decode;
mod draft;
mod drafting;
mod engine;
mod family;
mod format;
pub mod kv;
mod lora;
mod offload;
pub mod state;
mod stream;
mod train;
pub mod weights;

pub use config::{ARCHITECTURES, Config};
pub use engine::{Engine, Options};
pub use family::Inkling;
pub use weights::Weights;

/// The first GPU, with the kernels of this family and of the image encoder.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, &[KERNELS, monopoly_vision::kernels()].concat(), limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
