//! Liquid AI's models, LFM2 to LFM3: most layers are short convolutions, the others attention.

pub mod chat;
pub mod config;
mod decisions;
mod family;
pub mod model;
mod speech;

pub use family::Lfm;
pub use beetle_engine::Options;

pub type Engine = beetle_engine::Engine<model::Model>;
