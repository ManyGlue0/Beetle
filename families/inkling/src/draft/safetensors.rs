//! Reading safetensors files.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::Value;

/// Most bytes of a header.
const HEADER: u64 = 64 << 20;

pub struct Safetensors {
    path: PathBuf,
    file: File,
    pub tensors: HashMap<String, Tensor>,
}

pub struct Tensor {
    kind: String,
    pub shape: Vec<usize>,
    /// Its first byte in the file, and how many there are.
    at: u64,
    bytes: u64,
}

impl Tensor {
    fn parse(entry: &Value, start: u64, end: u64) -> Option<Self> {
        let numbers = |key: &str| entry[key].as_array()?.iter().map(Value::as_u64).collect::<Option<Vec<_>>>();
        let &[from, to] = &numbers("data_offsets")?[..] else { return None };
        let shape = numbers("shape")?.into_iter().map(|n| usize::try_from(n).ok()).collect::<Option<Vec<_>>>()?;
        let fits = from <= to && start.checked_add(to)? <= end;
        let kind = entry["dtype"].as_str()?.into();
        fits.then(|| Self { kind, shape, at: start + from, bytes: to - from })
    }
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self> {
        let name = || path.display().to_string();
        let mut file = File::open(path).with_context(name)?;
        let end = file.metadata()?.len();
        let mut length = [0; 8];
        file.read_exact(&mut length).with_context(name)?;
        let length = u64::from_le_bytes(length);
        ensure!(length <= HEADER && 8 + length <= end, "{}: not a safetensors file", name());
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header).with_context(name)?;
        let header: Value = serde_json::from_slice(&header).with_context(name)?;
        let mut tensors = HashMap::new();
        for (key, entry) in header.as_object().with_context(name)?.iter().filter(|(key, _)| *key != "__metadata__") {
            let tensor = Tensor::parse(entry, 8 + length, end);
            tensors.insert(key.clone(), tensor.with_context(|| format!("{}: bad entry of {key}", name()))?);
        }
        Ok(Self { path: path.into(), file, tensors })
    }

    /// The values of a BF16 tensor of that shape.
    pub fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
        let file = self.path.display();
        let t = self.tensors.get(name).with_context(|| format!("{file}: no tensor {name}"))?;
        ensure!(t.shape == shape, "{file}: {name} is {:?} where {shape:?} is expected", t.shape);
        let values: usize = shape.iter().product();
        ensure!(t.kind == "BF16" && t.bytes == 2 * values as u64, "{file}: {name} is not in BF16");
        let mut data = vec![0; 2 * values];
        self.file.seek(SeekFrom::Start(t.at))?;
        self.file.read_exact(&mut data).with_context(|| format!("{file}: {name}"))?;
        Ok(data.as_chunks::<2>().0.iter().map(|&b| bf16::from_le_bytes(b)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, header: &str, data: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("monopoly-{}-{name}.safetensors", std::process::id()));
        let bytes = [&(header.len() as u64).to_le_bytes(), header.as_bytes(), data].concat();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn tensors_are_read() {
        let header = r#"{"__metadata__":{"a":"b"},"x":{"dtype":"BF16","shape":[2,1],"data_offsets":[2,6]}}"#;
        let path = write("good", header, &[9, 9, 0x80, 0x3f, 0, 0xc0]);
        let mut file = Safetensors::open(&path).unwrap();
        assert_eq!(file.bf16("x", &[2, 1]).unwrap(), [bf16::ONE, bf16::from_f32(-2.0)]);
        assert!(file.bf16("x", &[1, 2]).is_err());
        assert!(file.bf16("y", &[2, 1]).is_err());
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_tensor_past_the_end_is_refused() {
        for range in ["[0,8]", "[4,2]", "[0,18446744073709551615]"] {
            let header = format!(r#"{{"x":{{"dtype":"BF16","shape":[2],"data_offsets":{range}}}}}"#);
            let path = write("bad", &header, &[0; 4]);
            assert!(Safetensors::open(&path).is_err(), "{range}");
            std::fs::remove_file(path).unwrap();
        }
    }
}
