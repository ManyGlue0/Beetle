//! Feed-forward blocks on the CPU, with experts or without. The weights are in RAM in the same formats and layouts as
//! on the GPU.

mod dense;
mod dot;
mod experts;
mod pool;
mod ram;

pub use dense::{Change, Dense, DenseExchange};
pub use dot::{Activations, Layout, Rows};
pub use experts::{Exchange, Experts, Gating, Layer, Projection};
pub use pool::Pool;
pub use ram::free_ram;

/// Threads for a pool: one for every physical core, up to 16. More have nothing to do but wait for the RAM.
pub fn threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    (logical / 2).clamp(1, 16)
}
