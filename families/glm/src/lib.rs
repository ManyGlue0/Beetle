//! The GLM family (`glm5-next`): linear attention and sparse latent attention layers over hyper-connection streams, a
//! mixture of experts that streams from the disk, and a layer that predicts the token after next.

pub mod chat;
pub mod config;
pub mod engine;
mod family;
pub mod ops;
pub mod pass;
pub mod state;
pub mod stream;
pub mod weights;

pub use engine::{Engine, Options};
pub use family::Glm;

/// The first GPU, with the kernels of this family.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, KERNELS, limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
