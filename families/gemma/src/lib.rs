//! Google's Gemma 4: E2B and E4B, 12B, 26B-A4B with experts, and 31B, with the drafters made for them.

mod calls;
pub mod chat;
pub mod config;
mod drafter;
mod family;
pub mod model;

pub use family::Gemma;
pub use monopoly_engine::Options;

pub type Engine = monopoly_engine::Engine<model::Model>;

/// The first GPU, with the kernels of this family, the engine and the image encoders.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    let kernels = [KERNELS, monopoly_engine::kernels(), monopoly_vision::kernels()].concat();
    monopoly_cuda::Gpu::new(0, &kernels, limits)
}

// KERNELS
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
