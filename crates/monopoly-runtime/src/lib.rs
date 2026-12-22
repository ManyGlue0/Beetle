//! What a family of models implements, and what everything that uses models is written against.

mod chat;
mod family;
pub mod function_tags;
mod image;
mod model;
mod plan;
mod tags;
mod train;

pub use chat::{AnswerParser, Block, ChatFormat, Markers};
pub use family::{Engine, Family, ImageEncoder, Options};
pub use image::{Image, ImageReader, ImageRows, Input, Placed, Prepared, Span};
pub use model::{Begun, Drafted, Model, Row};
pub use plan::{Footprint, Free, Place, Plan, Wishes};
pub use tags::{CallForm, ParameterTypes, TagParser, parameter_types, parse_value};
pub use train::{Adapter, Pair, Sequence, Trainer};
