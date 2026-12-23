//! The Qwen4 family (`qwen4exp`): Gated DeltaNet and sparse attention layers over hyper-connection streams, a mixture
//! of experts in every layer, and an n-gram memory.

pub mod chat;
pub mod config;
mod disk;
mod draft;
mod engine;
mod family;
mod offload;
mod pass;
mod state;
mod stream;
#[cfg(test)]
mod tests;
mod weights;

pub use config::{ARCHITECTURE, Config};
pub use engine::{Engine, Options};
pub use family::Qwen4;
pub use beetle_cuda::kv::{KvFormat, KvFormats};

/// The first GPU, with the kernels of this family and of the image encoder.
pub fn gpu(limits: beetle_cuda::Limits) -> anyhow::Result<beetle_cuda::Gpu> {
    beetle_cuda::Gpu::new(0, &[KERNELS, beetle_vision::kernels()].concat(), limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
