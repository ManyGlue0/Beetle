//! Mistral 5 Nano: layers of DeltaNets and of attention to the positions an indexer picks, over a residual of three
//! streams, with experts, and a layer that drafts.

pub mod chat;
pub mod config;
mod family;
pub mod model;
mod pass;
mod weights;

pub use family::Mistral;
pub use beetle_engine::Options;
pub use pass::Reader;

pub type Engine = beetle_engine::Engine<model::Model>;

/// The first GPU, with the kernels of this family, the engine and the image encoders.
pub fn gpu(limits: beetle_cuda::Limits) -> anyhow::Result<beetle_cuda::Gpu> {
    let kernels = [KERNELS, beetle_engine::kernels(), beetle_vision::kernels()].concat();
    beetle_cuda::Gpu::new(0, &kernels, limits)
}

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
