//! The Qwen3.5 family (and Qwen3.6 to 3.8, which share its architecture): dense models that alternate gated DeltaNets
//! with gated attention.

pub mod chat;
pub mod config;
mod draft;
pub mod engine;
mod family;
pub mod pass;
pub mod state;
pub mod stream;
pub mod weights;

pub use engine::{Engine, Options};
pub use family::Qwen35;

/// The first GPU, with the kernels of this family and of the image encoder.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, &[KERNELS, monopoly_vision::kernels()].concat(), limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
