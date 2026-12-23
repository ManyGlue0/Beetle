//! Mistral 5 Nano: layers of DeltaNets and of attention to the positions an indexer picks, over a residual of three
//! streams, with experts, and a layer that drafts.

pub mod chat;
pub mod config;
mod family;
pub mod model;
mod pass;
mod weights;

pub use family::Mistral;
pub use monopoly_engine::Options;
pub use pass::Reader;

pub type Engine = monopoly_engine::Engine<model::Model>;

/// The first GPU, with the kernels of this family, the engine and the image encoders.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    let kernels = [KERNELS, monopoly_engine::kernels(), monopoly_vision::kernels()].concat();
    monopoly_cuda::Gpu::new(0, &kernels, limits)
}

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
