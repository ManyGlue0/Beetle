//! The DeepSeek family (V4 Flash): attention over a short window and compressed older positions, hyper-connections, and a
//! mixture of experts that streams from the disk.

pub mod ops;

/// The first GPU, with the kernels of this family.
pub fn gpu(limits: monopoly_cuda::Limits) -> anyhow::Result<monopoly_cuda::Gpu> {
    monopoly_cuda::Gpu::new(0, KERNELS, limits)
}

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
