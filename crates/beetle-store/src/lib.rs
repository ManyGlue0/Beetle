//! Experts kept in VRAM and RAM, and read from the SSD when a model needs them.

mod buffer;
pub mod disk;
mod layout;
mod pack;
mod profile;
mod store;

pub use buffer::{Buffered, Stacked};
pub use layout::{Layer, Shape, layers};
pub use pack::{Packed, find, pack, packed_path};
pub use profile::Profile;
pub use store::{Config, Fetch, Stats, Store};

/// A layer and one of its experts.
pub type Key = (u16, u16);
