//! What every model family needs besides the GPU: GGUF files, tokenizer, quantization formats,
//! conversations and sampling rules.

pub mod chat;
pub mod codec_tables;
pub mod codecs;
pub mod gguf;
pub mod lora;
pub mod python;
pub mod sampling;
mod ram;
mod tokenizer;
mod types;
mod writer;

pub use gguf::{Gguf, Header, SHARED, TensorInfo, Value, parts, split_name};
pub use lora::Lora;
pub use ram::{free_commit, free_ram, grow_commit};
pub use sampling::Sampling;
pub use tokenizer::Tokenizer;
pub use types::GgmlType;
pub use writer::Writer;

/// A number of bytes in GiB.
pub fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}
