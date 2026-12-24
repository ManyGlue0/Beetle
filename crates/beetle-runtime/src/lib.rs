//! What a family of models implements, and what everything that uses models is written against.

mod beside;
mod chat;
mod decide;
mod family;
pub mod function_tags;
pub mod python_calls;
mod image;
mod model;
mod pace;
mod plan;
mod rarity;
mod sound;
mod speech;
mod tags;
mod train;
mod video;

pub use beside::beside;
pub use chat::{AnswerParser, Block, ChatFormat, Markers};
pub use decide::{Asked, Decisions, Reading, Scores, Slot};
pub use family::{Engine, Family, ImageEncoder, Options};
pub use image::{Cut, Filter, Image, ImageReader, ImageRows, Input, Parts, Placed, Prepared, Readers, Span};
pub use model::{Begun, Drafted, Model, Row};
pub use pace::{Pace, worth_checking};
pub use plan::{Footprint, Free, Place, Plan, SPARE_RAM, Wishes};
pub use rarity::Rarity;
pub use sound::{Sound, SoundReader};
pub use speech::{
    Aloud, Answer, SPEECH_RATE, Speaker, Spoken, Tone, encode_speech, pcm16, speech_hash, wav_header,
};
pub use tags::{CallForm, ParameterTypes, TagParser, parameter_types, parse_value};
pub use train::{Adapter, Pair, Sequence, Trainer};
pub use video::Film;
