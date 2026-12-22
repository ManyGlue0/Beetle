//! The Qwen4 family (`qwen4exp`): Gated DeltaNet and sparse attention layers over hyper-connection streams, a mixture
//! of experts in every layer, and an n-gram memory.

pub mod chat;
pub mod config;
mod draft;
mod engine;
mod family;
pub mod kv;
mod offload;
mod pass;
mod plan;
mod state;
mod stream;
#[cfg(test)]
mod tests;
pub mod vision;
mod weights;

pub use config::{ARCHITECTURE, Config};
pub use engine::{Engine, Options};
pub use family::Qwen4;
pub use kv::{KvFormat, KvFormats};

/// The first GPU, with the kernels of this family.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, KERNELS, limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
