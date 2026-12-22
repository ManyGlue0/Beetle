//! The Inkling family (`inkling2`, `inkling2_loop`): a stack of layers whose middle runs several times per token, joined by
//! attention over the outputs of earlier blocks.

pub mod config;
mod format;
pub mod weights;

pub use config::{ARCHITECTURES, Config};
pub use weights::Weights;

/// The first GPU, with the kernels of this family.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, KERNELS, limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
