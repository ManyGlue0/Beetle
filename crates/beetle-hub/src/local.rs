//! Models on this machine.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use beetle_core::{Header, SHARED, parts, split_name};

use crate::catalogue::{Entry, Name};

/// Folders in folders to look into: the models are in `<owner>/<repository>/<quantization>/`.
const DEPTH: usize = 4;

/// Where downloads go if nobody says otherwise.
pub fn default_folder() -> Result<PathBuf> {
    Ok(std::env::home_dir().context("no home folder; say where the models are with --models")?.join(".beetle/models"))
}

/// A model in a folder.
#[derive(Clone, Debug)]
pub struct Local {
    /// The file, or the first of several.
    pub path: PathBuf,
    /// All files together.
    pub size: u64,
    /// The file's name without `.gguf` and the number of its part.
    pub stem: String,
    pub arch: String,
}

impl Local {
    /// The shortest name for it: `model:quantization` if the catalogue has the model.
    pub fn name(&self) -> String {
        let of = |entry: Entry| entry.quant(&self.stem).map(|quant| format!("{}:{quant}", entry.name));
        Entry::all().find_map(of).unwrap_or_else(|| self.stem.clone())
    }
}

/// The models of the families that `known` knows in some folders.
pub fn scan(folders: &[PathBuf], known: &dyn Fn(&str) -> bool) -> Vec<Local> {
    let mut found = Vec::new();
    for folder in folders {
        walk(folder, DEPTH, known, &mut found);
    }
    found
}

fn walk(folder: &Path, depth: usize, known: &dyn Fn(&str) -> bool, found: &mut Vec<Local>) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    let mut paths: Vec<PathBuf> = entries.filter_map(|entry| Some(entry.ok()?.path())).collect();
    paths.sort();
    for path in &paths {
        if path.is_dir() {
            if depth > 0 && !path.ends_with(SHARED) {
                walk(path, depth - 1, known, found);
            }
        } else if let Some(model) = open(path, known) {
            found.push(model);
        }
    }
}

/// The model that starts with this file.
fn open(path: &Path, known: &dyn Fn(&str) -> bool) -> Option<Local> {
    let whole = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    // parts of models: encoders, heads that guess tokens, and voices
    if ["mmproj", "mtp-", "vocoder-", "tokenizer-"].iter().any(|start| whole.starts_with(start)) {
        return None;
    }
    let (stem, count) = split_name(whole).ok()?.unwrap_or((whole, 1));
    if count > 1 && !whole.ends_with(&format!("-00001-of-{count:05}")) {
        return None;
    }
    let size = parts(path).ok()?.iter().map(|part| Some(std::fs::metadata(part).ok()?.len())).sum::<Option<u64>>()?;
    let arch = Header::read_arch(path).ok().filter(|arch| known(arch))?;
    Some(Local { path: path.to_owned(), size, stem: stem.into(), arch })
}

/// The file of a model that is named by a path, by its folder, by the catalogue's name or by the file's name; None if
/// the name is all right but the model is not here.
pub fn resolve(text: &str, folders: &[PathBuf], known: &dyn Fn(&str) -> bool) -> Result<Option<PathBuf>> {
    let path = Path::new(text);
    if path.is_file() {
        return Ok(Some(path.to_owned()));
    }
    if path.is_dir() {
        let models = scan(&[path.to_owned()], known);
        let Some((first, others)) = models.split_first() else { bail!("there is no model in {text} that runs here") };
        if !others.is_empty() {
            let list: Vec<String> = models.iter().map(|m| format!("\n  {}", m.path.display())).collect();
            bail!("there are several models in {text}; name the file of one:{}", list.concat());
        }
        return Ok(Some(first.path.clone()));
    }
    ensure!(!text.to_ascii_lowercase().ends_with(".gguf"), "there is no file {text}");

    let models = scan(folders, known);
    if let Some(model) = models.iter().find(|m| m.stem.eq_ignore_ascii_case(text)) {
        return Ok(Some(model.path.clone()));
    }
    let name = Name::parse(text);
    let entry = name.entry()?;
    // someone's own repository can have files named like another's
    let owned = |model: &Local| match name.model.split_once('/') {
        Some((owner, repo)) => model.path.ancestors().any(|folder| folder.ends_with(Path::new(owner).join(repo))),
        None => true,
    };
    let mut quants: Vec<(&str, &Local)> = Vec::new();
    for model in models.iter().filter(|m| owned(m)) {
        if let Some(quant) = entry.quant(&model.stem).filter(|quant| name.wants(quant))
            && !quants.iter().any(|(other, _)| other.eq_ignore_ascii_case(quant))
        {
            quants.push((quant, model));
        }
    }
    let names: Vec<&str> = quants.iter().map(|&(quant, _)| quant).collect();
    let index = match (quants.len(), &name.quant, &entry.default) {
        (0, ..) => return Ok(None),
        (1, ..) => 0,
        (_, Some(_), _) => name.choose(&names)?,
        (_, None, default) => {
            let default = names.iter().position(|name| Some(*name) == default.as_deref());
            default.with_context(|| format!("say which one, as in {text}:{}; there are {}", names[0], names.join(", ")))?
        }
    };
    Ok(Some(quants[index].1.path.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF file with nothing but its architecture.
    fn gguf(path: &Path, arch: &str) {
        let mut data = b"GGUF\x03\0\0\0".to_vec();
        data.extend([0u64.to_le_bytes(), 1u64.to_le_bytes()].concat());
        for (i, text) in ["general.architecture", arch].iter().enumerate() {
            if i == 1 {
                data.extend(8u32.to_le_bytes());
            }
            data.extend((text.len() as u64).to_le_bytes());
            data.extend(text.as_bytes());
        }
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn finds_models() {
        let folder = std::env::temp_dir().join(format!("beetle-local-{}", std::process::id()));
        let (unsloth, own) = (folder.join("unsloth/Qwen4-35B-A3B-GGUF"), folder.join("me/Qwen4-35B-A3B-GGUF"));
        let shared = folder.join("some/one");
        for path in [
            unsloth.join("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
            unsloth.join("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
            unsloth.join("UD-Q3/Qwen4-35B-A3B-UD-Q3-00001-of-00002.gguf"), // one part is missing
            unsloth.join("mmproj-BF16.gguf"),
            own.join("Qwen4-35B-A3B-Q8_0.gguf"),
            own.join("Tuned.gguf"),
            shared.join("Shared-00001-of-00002.gguf"),
            shared.join("ngram/Table.gguf"), // its other part
        ] {
            gguf(&path, "a");
        }
        gguf(&folder.join("Other.gguf"), "b");
        let folders = [folder.clone()];
        let known = |arch: &str| arch == "a";
        let names: Vec<String> = scan(&folders, &known).iter().map(Local::name).collect();
        assert_eq!(names, ["qwen4-35b:Q8_0", "Tuned", "Shared", "qwen4-35b:UD-IQ4_XS"]);

        let find = |text: &str| resolve(text, &folders, &known).map(|path| path.map(|p| {
            p.file_name().unwrap().to_string_lossy().into_owned()
        }));
        let default = Some("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf".to_owned());
        assert_eq!(find("qwen4-35b").unwrap(), default);
        assert_eq!(find("Qwen4-35B:iq4_xs").unwrap(), default);
        assert_eq!(find("unsloth/Qwen4-35B-A3B-GGUF").unwrap(), default);
        assert_eq!(find(unsloth.to_str().unwrap()).unwrap(), default);
        assert_eq!(find("me/Qwen4-35B-A3B-GGUF").unwrap().unwrap(), "Qwen4-35B-A3B-Q8_0.gguf");
        assert_eq!(find("tuned").unwrap().unwrap(), "Tuned.gguf");
        assert_eq!(find("qwen4-35b:Q6").unwrap(), None);
        assert_eq!(find("glm-5.3-flash").unwrap(), None);
        for wrong in ["other", "nothing.gguf", own.to_str().unwrap()] {
            assert!(find(wrong).is_err(), "{wrong}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
