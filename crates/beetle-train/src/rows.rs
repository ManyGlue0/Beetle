//! Reads the rows of datasets, which are JSON objects, from files.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::{Value, json};

use crate::format::Format;

const KINDS: [&str; 6] = ["json", "jsonl", "ndjson", "parquet", "txt", "md"];

fn kind(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// Whether a file of this name can hold rows.
pub fn has_rows(name: &Path) -> bool {
    let hidden = name.file_name().is_none_or(|name| {
        let name = name.to_string_lossy();
        name.starts_with('.') || name.eq_ignore_ascii_case("README.md")
    });
    !hidden && KINDS.contains(&kind(name).as_str())
}

/// The file itself, or all files with rows in a folder and the folders in it.
pub fn files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.into()]);
    }
    let (mut found, mut folders) = (Vec::new(), vec![path.to_owned()]);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).with_context(|| folder.display().to_string())? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                folders.extend(Some(path).filter(|_| !entry.file_name().to_string_lossy().starts_with('.')));
            } else if has_rows(&path) {
                found.push(path);
            }
        }
    }
    found.sort();
    if found.is_empty() {
        bail!("{} has no .json, .jsonl, .parquet, .txt or .md files", path.display());
    }
    Ok(found)
}

/// At most the first `most` rows of a file.
pub fn read(path: &Path, most: usize) -> Result<Vec<Value>> {
    let rows = match kind(path).as_str() {
        "parquet" => parquet(path, most),
        "txt" | "md" => std::fs::read_to_string(path).map(|text| vec![json!({ "text": text })]).map_err(Into::into),
        kind => std::fs::read_to_string(path).map_err(Into::into).and_then(|text| {
            let text = text.trim_start_matches('\u{feff}').trim();
            // one value, else one in every line
            let whole = if kind == "json" { serde_json::from_str(text).ok() } else { None };
            whole.map_or_else(|| lines(text, most), list)
        }),
    };
    let mut rows = rows.with_context(|| path.display().to_string())?;
    rows.truncate(most);
    Ok(rows)
}

/// The rows of a JSON document: a list, an object with a list of objects like `{"data": [...]}`, or a single row.
fn list(document: Value) -> Result<Vec<Value>> {
    if let Ok(Format::Turns { .. }) = Format::of(std::slice::from_ref(&document)) {
        return Ok(vec![document]);
    }
    match document {
        Value::Array(rows) => Ok(rows),
        Value::Object(mut fields) => {
            let rows = |v: &Value| v.as_array().filter(|rows| rows.first().is_some_and(Value::is_object)).map(Vec::len);
            let longest = fields.iter().filter_map(|(key, v)| Some((rows(v)?, key.clone()))).max_by_key(|(n, _)| *n);
            match longest.and_then(|(_, key)| fields.remove(&key)) {
                Some(Value::Array(rows)) => Ok(rows),
                _ => Ok(vec![Value::Object(fields)]),
            }
        }
        _ => bail!("neither a list nor an object"),
    }
}

fn lines(text: &str, most: usize) -> Result<Vec<Value>> {
    let lines = text.lines().enumerate().filter(|(_, line)| !line.trim().is_empty()).take(most);
    lines.map(|(i, line)| serde_json::from_str(line).with_context(|| format!("line {} is not JSON", i + 1))).collect()
}

fn parquet(path: &Path, most: usize) -> Result<Vec<Value>> {
    let reader = SerializedFileReader::new(std::fs::File::open(path)?)?;
    reader.get_row_iter(None)?.take(most).map(|row| Ok(row?.to_json_value())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn documents() {
        let rows = |text: &str| list(serde_json::from_str(text).unwrap()).unwrap();
        assert_eq!(rows(r#"[{"a": 1}, {"a": 2}]"#).len(), 2);
        assert_eq!(rows(r#"{"version": [1, 2, 3], "data": [{"a": 1}, {"a": 2}]}"#), [json!({"a": 1}), json!({"a": 2})]);
        for row in [
            json!({"prompt": "a", "answer": "b"}),
            json!({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}),
        ] {
            assert_eq!(rows(&row.to_string()), [row]);
        }
        assert_eq!(lines("{\"a\": 1}\n\n{\"a\": 2}\n{\"a\": 3}", 2).unwrap(), [json!({"a": 1}), json!({"a": 2})]);
        assert!(lines("{\"a\": 1}\n{", 9).unwrap_err().to_string().contains("line 2"));
    }

    #[test]
    fn names() {
        assert!(has_rows(Path::new("a/B.JSONL")) && has_rows(Path::new("train.parquet")));
        for other in ["a/README.md", ".x.json", "a.csv"] {
            assert!(!has_rows(Path::new(other)), "{other}");
        }
    }
}
