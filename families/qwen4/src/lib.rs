//! The Qwen4 family (`qwen4exp`): Gated DeltaNet and sparse attention layers over hyper-connection streams, a mixture
//! of experts in every layer, and an n-gram memory.

pub mod chat;
pub mod config;
mod draft;
mod engine;
pub mod kv;
mod offload;
mod pass;
mod plan;
mod state;
mod stream;
#[cfg(test)]
mod tests;
mod weights;

pub use config::{ARCHITECTURE, Config};
pub use engine::{Engine, Options};
pub use kv::{KvFormat, KvFormats};

// KERNELS: the family's own kernels
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
