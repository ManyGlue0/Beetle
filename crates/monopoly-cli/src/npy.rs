//! NumPy's array files, for comparing results with other programs.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use monopoly_cuda::{Plain, as_bytes};

/// Write little-endian values of the NumPy type `descr` ("<f4", "<i4").
pub fn write<T: Plain>(path: &Path, descr: &str, shape: &[usize], values: &[T]) -> Result<()> {
    assert_eq!(shape.iter().product::<usize>(), values.len());
    let shape: String = shape.iter().map(|n| format!("{n},")).collect();
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape}), }}");
    // the header with its newline ends on a multiple of 64 bytes
    header.push_str(&" ".repeat(64 - (10 + header.len() + 1) % 64));
    header.push('\n');
    let mut file = BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header.len() as u16).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    file.write_all(as_bytes(values))?;
    Ok(file.flush()?)
}
