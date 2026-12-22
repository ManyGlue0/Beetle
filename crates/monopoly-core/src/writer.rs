//! Writes GGUF files, as far as the engines need it: trained LoRA adapters, and small models to test them with.

use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::codecs::row_bytes;
use crate::{GgmlType, Value};

const ALIGN: usize = 32;

/// A GGUF file in memory.
#[derive(Default)]
pub struct Writer {
    kv: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

impl Writer {
    pub fn kv(&mut self, key: impl Into<String>, value: Value) {
        self.kv.push((key.into(), value));
    }

    /// `dims`: the length of a row first. `fmt`: a `ggml_type`.
    pub fn tensor(&mut self, name: impl Into<String>, dims: &[usize], fmt: u32, data: Vec<u8>) {
        self.tensors.push((name.into(), dims.to_vec(), fmt, data));
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut header = Vec::new();
        header.extend(b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend((self.tensors.len() as u64).to_le_bytes());
        header.extend((self.kv.len() as u64).to_le_bytes());
        for (key, value) in &self.kv {
            string(&mut header, key);
            header.extend(type_of(value).to_le_bytes());
            put(&mut header, value)?;
        }
        let mut offset = 0;
        for (name, dims, fmt, data) in &self.tensors {
            let ty = GgmlType::from_id(*fmt).with_context(|| format!("{name}: unknown format {fmt}"))?;
            let row = dims.first().context("a tensor without dimensions")?;
            let whole = row.is_multiple_of(ty.block().0 as usize);
            let bytes = row_bytes(*fmt, *row) * dims[1..].iter().product::<usize>();
            ensure!(whole && bytes == data.len(), "{name}: {} bytes for {dims:?} of {ty}", data.len());
            string(&mut header, name);
            header.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|&d| header.extend((d as u64).to_le_bytes()));
            header.extend(fmt.to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            offset += data.len().next_multiple_of(ALIGN);
        }
        let mut file = BufWriter::new(std::fs::File::create(path).with_context(|| path.display().to_string())?);
        let mut padded = |data: &[u8]| {
            file.write_all(data)?;
            file.write_all(&[0; ALIGN][..data.len().next_multiple_of(ALIGN) - data.len()])
        };
        padded(&header)?;
        self.tensors.iter().try_for_each(|(.., data)| padded(data))?;
        Ok(file.flush()?)
    }
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn type_of(value: &Value) -> u32 {
    match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Arr(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put(out: &mut Vec<u8>, value: &Value) -> Result<()> {
    match value {
        Value::U8(v) => out.push(*v),
        Value::I8(v) => out.extend(v.to_le_bytes()),
        Value::U16(v) => out.extend(v.to_le_bytes()),
        Value::I16(v) => out.extend(v.to_le_bytes()),
        Value::U32(v) => out.extend(v.to_le_bytes()),
        Value::I32(v) => out.extend(v.to_le_bytes()),
        Value::F32(v) => out.extend(v.to_le_bytes()),
        Value::Bool(v) => out.push(*v as u8),
        Value::Str(v) => string(out, v),
        Value::Arr(all) => {
            let ty = all.first().map_or(4, type_of);
            ensure!(all.iter().all(|v| type_of(v) == ty), "a list of different types");
            out.extend(ty.to_le_bytes());
            out.extend((all.len() as u64).to_le_bytes());
            all.iter().try_for_each(|v| put(out, v))?;
        }
        Value::U64(v) => out.extend(v.to_le_bytes()),
        Value::I64(v) => out.extend(v.to_le_bytes()),
        Value::F64(v) => out.extend(v.to_le_bytes()),
    }
    Ok(())
}
