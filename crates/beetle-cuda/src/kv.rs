//! Formats of the attention layers' KV cache (`kernels/kv.cuh`): rows of a value per channel of a head,
//! quantized in groups of 32 with an f16 scale each.

use std::fmt;
use std::str::FromStr;

use anyhow::{Error, Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F16 = 0,
    Q8 = 1,
    Q6 = 2,
    Q4 = 3,
    Q5 = 4,
}

impl KvFormat {
    /// Bytes of a row: one position of one KV head of `size` values.
    pub fn row_bytes(self, size: usize) -> usize {
        let values = match self {
            Self::F16 => return 2 * size,
            Self::Q8 => size,
            Self::Q6 => size * 3 / 4,
            Self::Q5 => size * 5 / 8,
            Self::Q4 => size / 2,
        };
        (values + size / 16).next_multiple_of(8)
    }
}

/// The formats of keys and values, written `q6`, or `q8:q4` when they differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFormats {
    pub keys: KvFormat,
    pub values: KvFormat,
}

impl KvFormats {
    /// Bytes per position and KV head.
    pub fn row_bytes(self, size: usize) -> usize {
        self.keys.row_bytes(size) + self.values.row_bytes(size)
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
        for s in ["f16", "q6", "q5", "q8:q4"] {
            assert_eq!(s.parse::<KvFormats>().unwrap().to_string(), s);
        }
        assert_eq!("Q6:q6".parse::<KvFormats>().unwrap(), KvFormats::default());
        assert!("q7".parse::<KvFormats>().is_err());
    }
}
