//! The Qwen3.5 family (and Qwen3.6 to 3.8, which share its architecture): dense models that alternate gated DeltaNets
//! with gated attention.

pub mod chat;
pub mod config;
mod family;
pub mod pass;
pub mod weights;

pub use family::Qwen35;
pub use beetle_engine::Options;

pub type Engine = beetle_engine::Engine<pass::Model>;
