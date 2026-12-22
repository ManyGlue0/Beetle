//! The Muse Glimmer family (1.0 and 1.5): dense models with gated attention, most of it over the last tokens only.

pub mod chat;
pub mod config;
mod family;
pub mod model;

pub use family::Muse;
pub use monopoly_engine::Options;

pub type Engine = monopoly_engine::Engine<model::Model>;

/// The first GPU, with the kernels this family uses.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, monopoly_engine::kernels(), limits)
}
