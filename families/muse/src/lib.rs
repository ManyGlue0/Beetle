//! The Muse Glimmer family (1.0 and 1.5): dense models with gated attention, most of it over the last tokens only.

pub mod chat;
pub mod config;
mod family;
mod first;
pub mod model;

pub use family::Muse;
pub use monopoly_engine::Options;

pub type Engine = monopoly_engine::Engine<model::Model>;
