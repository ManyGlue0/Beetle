//! Files that belong to a model: its image encoder, and models that guess tokens for it.

use std::path::{Path, PathBuf};

/// A file or a folder in the folder of a model or the one above, where such things are if several quantizations share
/// them. `wanted` gets its path and its name in lower case, and says how well it does: the least is taken.
pub fn beside<K: Ord>(model: &Path, wanted: impl Fn(&Path, &str) -> Option<K>) -> Option<PathBuf> {
    let model = std::path::absolute(model).ok()?;
    let mut folders = model.ancestors().skip(1).take(2);
    folders.find_map(|folder| {
        let found = std::fs::read_dir(folder).ok()?.filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_string_lossy().to_lowercase();
            Some((wanted(&path, &name)?, path))
        });
        found.min().map(|(_, path)| path)
    })
}
