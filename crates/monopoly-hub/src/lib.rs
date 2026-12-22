//! Short names for models, their downloads from Hugging Face, and finding them on this machine.

mod catalogue;
mod disk;
mod download;
mod hub;
mod local;

pub use catalogue::{CATALOGUE, Entry, Name, Quant, quants};
pub use disk::free_space;
pub use hub::{Hub, RemoteFile};
pub use local::{Local, default_folder, resolve, scan};
