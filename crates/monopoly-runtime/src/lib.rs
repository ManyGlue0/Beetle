//! What a family of models implements, and what everything that uses models is written against.

mod chat;
mod model;

pub use chat::{AnswerParser, ChatFormat, Markers};
pub use model::{Begun, Drafted, Model, Row};
