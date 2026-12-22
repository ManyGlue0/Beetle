//! Formats of the KV cache (`codec_sel.cuh`): rows of 128 channels, quantized in groups of 32 with an f16 scale each.

use std::fmt;
use std::str::FromStr;

use anyhow::{Error, Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F16 = 0,
    Q6 = 1,
    Q4 = 2,
    Q8 = 3,
    Q5 = 4,
}

impl KvFormat {
    /// Bytes of a row: one position of one KV head.
    pub fn row_bytes(self) -> usize {
        match self {
            Self::F16 => 256,
            Self::Q8 => 136,
            Self::Q6 => 104,
            Self::Q5 => 88,
            Self::Q4 => 72,
        }
    }
}

/// The formats of keys and values, written `q6`, or `q6:q5` when they differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFormats {
    pub keys: KvFormat,
    pub values: KvFormat,
}

impl KvFormats {
    pub const F16: Self = Self { keys: KvFormat::F16, values: KvFormat::F16 };

    /// Bytes per position and KV head.
    pub fn row_bytes(self) -> usize {
        self.keys.row_bytes() + self.values.row_bytes()
    }

    /// The number the kernels know the two by.
    pub fn code(self) -> i32 {
        self.keys as i32 | (self.values as i32) << 4
    }
}

impl Default for KvFormats {
    fn default() -> Self {
        Self { keys: KvFormat::Q6, values: KvFormat::Q6 }
    }
}

impl FromStr for KvFormat {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "f16" => Self::F16,
            "q8" => Self::Q8,
            "q6" => Self::Q6,
            "q5" => Self::Q5,
            "q4" => Self::Q4,
            _ => bail!("unknown KV cache format `{s}` (f16, q8, q6, q5 or q4)"),
        })
    }
}

impl FromStr for KvFormats {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let (keys, values) = s.split_once(':').unwrap_or((s, s));
        Ok(Self { keys: keys.parse()?, values: values.parse()? })
    }
}

impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q6 => "q6",
            Self::Q5 => "q5",
            Self::Q4 => "q4",
        })
    }
}

impl fmt::Display for KvFormats {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.keys == self.values { self.keys.fmt(f) } else { write!(f, "{}:{}", self.keys, self.values) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for s in ["f16", "q5", "q8:q4"] {
            assert_eq!(s.parse::<KvFormats>().unwrap().to_string(), s);
        }
        assert_eq!("Q6:q6".parse::<KvFormats>().unwrap(), KvFormats::default());
        assert!("q7".parse::<KvFormats>().is_err());
    }
}
