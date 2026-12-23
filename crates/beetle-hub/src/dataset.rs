//! Datasets on Hugging Face: which of their files to train on.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::hub::{Hub, RemoteFile, Repo};

/// Where the hub keeps its own conversion of a dataset: CONFIG/SPLIT/0000.parquet and so on.
const CONVERTED: &str = "refs/convert/parquet";
/// Before the name of a split of which only the beginning was converted.
const PARTIAL: &str = "partial-";

/// One split of a dataset.
#[derive(Debug)]
pub struct Dataset {
    /// `owner/name`.
    pub id: String,
    pub config: Option<String>,
    pub split: Option<String>,
    /// All that there are; none if the hub has not converted the dataset.
    pub configs: Vec<String>,
    /// Those of `config`.
    pub splits: Vec<String>,
    /// Whether the hub converted only the beginning.
    pub partial: bool,
    pub license: Option<String>,
    /// Whether its authors want their terms accepted first.
    pub gated: bool,
    /// No answer from the hub: these are the files of an earlier time.
    pub offline: bool,
    pub files: Vec<RemoteFile>,
    /// Where the files belong on this machine.
    pub folder: PathBuf,
    converted: bool,
}

/// What a text names if it can be a dataset: `owner/name`, or its page.
pub fn dataset_id(text: &str) -> Option<String> {
    let text = text.trim().trim_end_matches('/');
    let page = ["https://huggingface.co/datasets/", "huggingface.co/datasets/", "hf://datasets/", "datasets/"]
        .iter()
        .find_map(|start| text.strip_prefix(start));
    let mut parts = page.unwrap_or(text).split('/');
    let (owner, name) = (parts.next()?, parts.next()?);
    // the address of a page may go on, as in .../viewer/default/train
    let plain = |part: &str| {
        part.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            && part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    let whole = page.is_some() || parts.next().is_none();
    (whole && plain(owner) && plain(name)).then(|| format!("{owner}/{name}"))
}

impl Dataset {
    /// Look a dataset up and choose what to train on. `folder` is the one of all datasets.
    pub fn find(hub: &Hub, id: &str, config: Option<&str>, split: Option<&str>, folder: &Path) -> Result<Self> {
        let folder = folder.join(id.replace('/', "__"));
        let info = match hub.dataset(id) {
            Ok(info) => info.with_context(|| {
                format!("{id} does not exist, or needs the token of an account that may read it (HF_TOKEN)")
            })?,
            Err(error) => {
                let there = files_in(&folder)?;
                if there.is_empty() {
                    return Err(error);
                }
                let mut found = Self::choose(id, true, there, config, split)?;
                (found.offline, found.folder) = (true, folder);
                return Ok(found);
            }
        };
        let converted = hub.files_if_any(Repo { dataset: true, name: id, revision: CONVERTED })?.unwrap_or_default();
        let converted: Vec<_> = converted.into_iter().filter(|f| place(&f.path).is_some()).collect();
        let mut found = if converted.is_empty() {
            Self::choose(id, false, hub.files(Repo { dataset: true, name: id, revision: "main" })?, config, split)?
        } else {
            Self::choose(id, true, converted, config, split)?
        };
        found.license = match &info["cardData"]["license"] {
            Value::String(license) => Some(license.clone()),
            Value::Array(all) => Some(all.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")),
            _ => None,
        };
        found.gated = matches!(&info["gated"], Value::String(_) | Value::Bool(true));
        found.folder = folder;
        Ok(found)
    }

    pub fn repo(&self) -> Repo<'_> {
        Repo { dataset: true, name: &self.id, revision: if self.converted { CONVERTED } else { "main" } }
    }

    fn choose(
        id: &str,
        converted: bool,
        mut files: Vec<RemoteFile>,
        config: Option<&str>,
        split: Option<&str>,
    ) -> Result<Self> {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let mut found = Self {
            id: id.into(),
            config: config.map(Into::into),
            split: split.map(Into::into),
            configs: Vec::new(),
            splits: Vec::new(),
            partial: false,
            license: None,
            gated: false,
            offline: false,
            files: Vec::new(),
            folder: PathBuf::new(),
            converted,
        };
        if converted {
            let places = || files.iter().filter_map(|f| place(&f.path));
            found.configs = places().map(|p| p.0.to_owned()).collect();
            found.configs.dedup();
            let config = pick(&found.configs, config, "default", "subset").with_context(|| id.to_owned())?;
            found.splits = places().filter(|p| p.0 == config).map(|p| p.1.to_owned()).collect();
            found.splits.sort();
            found.splits.dedup();
            let split = pick(&found.splits, split, "train", "split").with_context(|| id.to_owned())?;
            found.partial = places().any(|p| p == (&config, &split, true));
            files.retain(|f| place(&f.path).is_some_and(|p| (p.0, p.1) == (&config, &split)));
            (found.config, found.split) = (Some(config), Some(split));
        } else {
            files.retain(|f| is_data(&f.path));
            ensure!(!files.is_empty(), "{id} has no parquet, JSONL or JSON files, and the hub has not converted it");
            let names = files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>().join(", ");
            let mut only = |part: &str| {
                let has = |f: &RemoteFile| f.path.to_lowercase().contains(&part.to_lowercase());
                let any = files.iter().any(has);
                if any {
                    files.retain(has);
                }
                any
            };
            for (wanted, what) in [(config, "subset"), (split, "split")] {
                if let Some(wanted) = wanted {
                    ensure!(only(wanted), "{id} has no {what} {wanted}; its files are {names}");
                }
            }
            if split.is_none() && only("train") {
                found.split = Some("train".into());
            }
        }
        found.files = files;
        Ok(found)
    }
}

/// The configuration and split of a converted file, and whether it is only the beginning.
fn place(path: &str) -> Option<(&str, &str, bool)> {
    let mut parts = path.split('/');
    let (config, split, file) = (parts.next()?, parts.next()?, parts.next()?);
    let whole = split.strip_prefix(PARTIAL);
    (parts.next().is_none() && file.ends_with(".parquet")).then_some((config, whole.unwrap_or(split), whole.is_some()))
}

fn is_data(path: &str) -> bool {
    let path = path.to_lowercase();
    let name = path.rsplit('/').next().unwrap_or_default();
    [".parquet", ".jsonl", ".json"].iter().any(|end| name.ends_with(end))
        && !["dataset_info.json", "dataset_infos.json", "state.json", "config.json"].contains(&name)
}

fn pick(names: &[String], wanted: Option<&str>, usual: &str, what: &str) -> Result<String> {
    let has = |name: &str| names.iter().find(|n| *n == name);
    if let Some(wanted) = wanted {
        return match has(wanted) {
            Some(name) => Ok(name.clone()),
            None => bail!("there is no {what} {wanted}, but {}", names.join(", ")),
        };
    }
    // some datasets have a train_sft, for this, beside a train_gen or a train_prefs
    let train = || names.iter().filter(|n| usual == "train" && n.contains("train"));
    let name = has(usual).or_else(|| train().find(|n| n.contains("sft"))).or_else(|| train().next());
    name.or(names.first()).cloned().with_context(|| format!("there is no {what}"))
}

/// The converted files in a folder of an earlier download.
fn files_in(folder: &Path) -> Result<Vec<RemoteFile>> {
    let mut files = Vec::new();
    let list = |folder: &Path| -> Result<Vec<PathBuf>> {
        if !folder.is_dir() {
            return Ok(Vec::new());
        }
        std::fs::read_dir(folder)?.map(|entry| Ok(entry?.path())).collect()
    };
    for config in list(folder)? {
        for split in list(&config)? {
            for file in list(&split)? {
                let inside = file.strip_prefix(folder)?.to_string_lossy().replace('\\', "/");
                if place(&inside).is_some() {
                    files.push(RemoteFile { path: inside, size: file.metadata()?.len(), sha256: None });
                }
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choose(converted: bool, files: &[&str], config: Option<&str>, split: Option<&str>) -> Result<Dataset> {
        let files = files.iter().map(|&f| RemoteFile { path: f.into(), size: 1, sha256: None }).collect();
        Dataset::choose("some/one", converted, files, config, split)
    }

    fn paths(dataset: &Dataset) -> Vec<&str> {
        dataset.files.iter().map(|f| f.path.as_str()).collect()
    }

    #[test]
    fn ids() {
        for text in ["some/one", "https://huggingface.co/datasets/some/one/viewer/default", "datasets/some/one/"] {
            assert_eq!(dataset_id(text).as_deref(), Some("some/one"), "{text}");
        }
        for text in ["data.jsonl", "../one", "./one", "C:\\data\\x.json", "a/b/c.jsonl", "some/one two"] {
            assert_eq!(dataset_id(text), None, "{text}");
        }
    }

    #[test]
    fn converted() {
        let files = ["b/train/0001.parquet", "b/train/0000.parquet", "b/test/0000.parquet", "a/dev/0.parquet"];
        let found = choose(true, &files, Some("b"), None).unwrap();
        assert_eq!(paths(&found), ["b/train/0000.parquet", "b/train/0001.parquet"]);
        assert_eq!((found.configs.join(" "), found.splits.join(" ")), ("a b".into(), "test train".into()));
        // without a default and a train split, the first
        assert_eq!(paths(&choose(true, &files, None, None).unwrap()), ["a/dev/0.parquet"]);
        assert!(choose(true, &files, None, Some("train")).is_err() && choose(true, &files, Some("c"), None).is_err());

        let files = ["a/x/0.parquet", "default/train_gen/0.parquet", "default/partial-train_sft/0.parquet"];
        let found = choose(true, &files, None, None).unwrap();
        assert_eq!((found.split.as_deref(), found.partial), (Some("train_sft"), true));
        assert_eq!(paths(&found), ["default/partial-train_sft/0.parquet"]);
    }

    #[test]
    fn own_files() {
        let files = ["README.md", "dataset_info.json", "chat/train.jsonl", "chat/test.jsonl", "code/Train.json"];
        assert_eq!(paths(&choose(false, &files, None, None).unwrap()), ["chat/train.jsonl", "code/Train.json"]);
        assert_eq!(paths(&choose(false, &files, Some("chat"), None).unwrap()), ["chat/train.jsonl"]);
        assert_eq!(paths(&choose(false, &files, None, Some("test")).unwrap()), ["chat/test.jsonl"]);
        assert_eq!(paths(&choose(false, &["a.json", "b.json"], None, None).unwrap()), ["a.json", "b.json"]);
        assert!(choose(false, &files, Some("nothing"), None).is_err());
        assert!(choose(false, &["README.md"], None, None).is_err());
    }
}
