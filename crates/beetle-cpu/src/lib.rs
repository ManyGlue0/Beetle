//! Feed-forward blocks on the CPU, with experts or without. The weights are in RAM in the same formats and layouts as
//! on the GPU.

mod dense;
mod dot;
mod experts;
mod gating;
mod pool;

pub use dense::{Change, Dense, DenseExchange};
pub use dot::{Activations, Layout, Rows};
pub use experts::{Exchange, Experts, Layer, Projection};
pub use gating::Gating;
pub use pool::Pool;

/// Threads for a pool: one for every physical core, up to 16. More have nothing to do but wait for the RAM.
pub fn threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    (logical / 2).clamp(1, 16)
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}
