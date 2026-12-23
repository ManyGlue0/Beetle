//! Training adapters: from the rows of a dataset to a file for `--lora`.
//!
//! The rows become conversations whatever their format is, those become tokens as the model's own chat format writes
//! them, and what the model would write itself is learned. The family's `Trainer` does the work on the GPU.

mod convert;
mod data;
mod examples;
mod format;
mod preview;
mod rows;
mod run;
mod template;

pub use convert::{Item, Skip, convert};
pub use data::Data;
pub use examples::{Example, Examples};
pub use format::{Format, Keys, Template};
pub use rows::files;
pub use run::{Training, train};

#[cfg(test)]
mod tests;
