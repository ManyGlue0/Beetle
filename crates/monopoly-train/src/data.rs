//! Reads a dataset.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeSet, HashSet};
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use crate::convert::{Item, Skip, convert};
use crate::examples::{Example, Examples};
use crate::format::Format;
use crate::rows;

/// What there is to learn, and how it was found.
pub struct Data {
    pub format: Format,
    pub rows: usize,
    pub examples: Vec<Example>,
    /// Rows without examples, and why.
    pub skipped: Vec<(usize, Skip)>,
    /// How many examples were there twice.
    pub twice: usize,
    /// How many conversations have reasoning in their answers.
    pub reasoning: usize,
    /// Files that hold something else, and what.
    pub others: Vec<(PathBuf, String)>,
}

/// Files with the same columns.
struct Group {
    columns: BTreeSet<String>,
    files: Vec<PathBuf>,
    rows: Vec<Value>,
}

impl Data {
    /// At most `most` rows of the files.
    pub fn read(files: &[PathBuf], most: usize, examples: &Examples) -> Result<Self> {
        let (rows, format, others) = group(files, most)?;
        let (mut items, mut skipped) = (Vec::new(), Vec::new());
        for (i, row) in rows.iter().enumerate() {
            match convert(&format, row) {
                Ok(item) => items.push((i, item)),
                Err(why) => skipped.push((i, why)),
            }
        }
        let reasons = |item: &Item| match item {
            Item::Chat { messages, .. } => messages.iter().any(|m| !m.reasoning.is_empty()),
            Item::Text(_) => false,
        };
        let reasoning = items.iter().filter(|(_, item)| reasons(item)).count();
        let (mut examples, more) = examples.all(&items);
        skipped.extend(more);
        skipped.sort_by_key(|(row, _)| *row);
        // the same thing twice would only count twice
        let all = examples.len();
        let (mut seen, hash) = (HashSet::new(), RandomState::new());
        examples.retain(|example| seen.insert(hash.hash_one(&example.tokens)));
        let twice = all - examples.len();
        Ok(Self { format, rows: rows.len(), examples, skipped, twice, reasoning, others })
    }
}

/// The rows to learn from, their format, and the files that were left out. A repository may hold several things, such
/// as the data of a classifier beside that of a writer. Files whose columns differ are not mixed: conversations are
/// preferred to text, and of two of the same kind the one with more rows.
fn group(files: &[PathBuf], most: usize) -> Result<(Vec<Value>, Format, Vec<(PathBuf, String)>)> {
    let mut groups: Vec<Group> = Vec::new();
    for file in files {
        let rows = rows::read(file, most)?;
        let columns: BTreeSet<_> =
            rows.iter().take(50).filter_map(Value::as_object).flat_map(|row| row.keys().cloned()).collect();
        match groups.iter_mut().find(|group| group.columns == columns) {
            Some(group) => {
                group.files.push(file.clone());
                group.rows.extend(rows);
            }
            None => groups.push(Group { columns, files: vec![file.clone()], rows }),
        }
    }
    let groups = groups.into_iter().filter(|group| !group.rows.is_empty());
    let mut groups: Vec<_> = groups.map(|group| (Format::of(&group.rows), group)).collect();
    // the best last; of equal ones the first
    groups.reverse();
    groups.sort_by_key(|(format, group)| {
        let kind = match format {
            Err(_) => 0,
            Ok(Format::Text { .. }) => 1,
            Ok(_) => 2,
        };
        (kind, group.rows.len())
    });
    let (format, mut best) = groups.pop().context("there are no rows")?;
    let others = groups.into_iter().rev().flat_map(|(format, group)| {
        let what = format.map_or_else(|why| why, |format| format.to_string());
        group.files.into_iter().map(move |file| (file, what.clone()))
    });
    let others = others.collect();
    best.rows.truncate(most);
    Ok((best.rows, format.map_err(|why| anyhow!(why))?, others))
}

/// The name of a file without its folders.
pub fn name(file: &Path) -> String {
    file.file_name().unwrap_or(file.as_os_str()).to_string_lossy().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_files() {
        let folder = std::env::temp_dir().join(format!("monopoly-train-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("more")).unwrap();
        let write = |name: &str, text: &str| std::fs::write(folder.join(name), text).unwrap();
        write("README.md", "# About");
        write("labels.jsonl", "{\"label\": 1}\n{\"label\": 0}\n{\"label\": 0}\n{\"label\": 0}");
        write("notes.txt", "Some text.");
        write("a.jsonl", "{\"question\": \"1\", \"answer\": \"2\"}");
        write("more/b.json", "[{\"answer\": \"3\", \"question\": \"4\"}, {\"question\": \"5\", \"answer\": \"6\"}]");
        let files = rows::files(&folder).unwrap();
        assert_eq!(files.len(), 4);
        let (rows, format, others) = group(&files, usize::MAX).unwrap();
        assert_eq!(rows.iter().map(|row| row["answer"].as_str().unwrap()).collect::<Vec<_>>(), ["2", "3", "6"]);
        assert_eq!(format.to_string(), "requests in `question`, answers in `answer`");
        assert_eq!(others.iter().map(|(file, _)| name(file)).collect::<Vec<_>>(), ["notes.txt", "labels.jsonl"]);
        assert_eq!(group(&files, 1).unwrap().0.len(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
