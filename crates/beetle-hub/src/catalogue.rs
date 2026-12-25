//! The models with a short name, and how the files of a repository are told apart.

use anyhow::{Context, Result, bail, ensure};
use beetle_core::{SHARED, split_name};

use crate::RemoteFile;

/// A model that can be downloaded by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    /// `owner/name` on Hugging Face.
    pub repo: String,
    /// What the names of the model's files start with. What follows is the quantization.
    pub prefix: String,
    /// The quantization to take unless a larger one fits in VRAM too.
    pub default: Option<String>,
    /// The file with the image encoder.
    pub encoder: Option<String>,
    /// The file with a model that guesses tokens for it, and its repository.
    pub drafter: Option<String>,
    pub drafter_repo: String,
}

/// A line of the catalogue, as in `Entry`; "" for what there is not.
pub struct Line {
    name: &'static str,
    repo: &'static str,
    prefix: &'static str,
    default: &'static str,
    encoder: &'static str,
    drafter: &'static str,
    /// "" for the model's own.
    drafter_repo: &'static str,
}

const fn line(name: &'static str, repo: &'static str, prefix: &'static str, default: &'static str) -> Line {
    Line { name, repo, prefix, default, encoder: "", drafter: "", drafter_repo: "" }
}

pub const CATALOGUE: &[Line] = &[
    Line {
        encoder: "mmproj-BF16.gguf",
        ..line("qwen4-35b", "unsloth/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-", "UD-IQ4_XS")
    },
    Line {
        encoder: "mmproj-BF16.gguf",
        ..line("qwen3.8-27b", "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-BF16.gguf",
        ..line("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
        drafter: "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        ..line("muse-glimmer-1.5", "unsloth/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-Muse-Glimmer-30B-BF16.gguf",
        drafter: "dflash-kquant.gguf",
        ..line("muse-glimmer", "unsloth/Muse-Glimmer-30B-GGUF", "Muse-Glimmer-30B-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        drafter: "mtp-gemma-4-E2B-it.gguf",
        ..line("gemma-4-e2b", "unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        drafter: "mtp-gemma-4-E4B-it.gguf",
        ..line("gemma-4-e4b", "unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        drafter: "mtp-gemma-4-12b-it.gguf",
        ..line("gemma-4-12b", "unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        drafter: "mtp-gemma-4-26B-A4B-it.gguf",
        ..line("gemma-4-26b", "unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        drafter: "mtp-gemma-4-31B-it.gguf",
        ..line("gemma-4-31b", "unsloth/gemma-4-31B-it-GGUF", "gemma-4-31B-it-", "UD-Q4_K_XL")
    },
    Line {
        encoder: "mmproj-F16.gguf",
        ..line(
            "mistral-5-nano",
            "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
            "NemoChonk-Nano-95B-A7B-Preview-",
            "UD-IQ3_XXS",
        )
    },
    Line {
        drafter: "LFM3-1.7B-DFlash2-Q8_0.gguf",
        drafter_repo: "LiquidAI/LFM3-1.7B-DFlash2-GGUF",
        ..line("lfm3-1.7b", "LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-", "Q8_0")
    },
    Line {
        encoder: "mmproj-LFM3-VL-2B-F16.gguf",
        drafter: "LFM3-VL-2B-DFlash2-Q8_0.gguf",
        drafter_repo: "LiquidAI/LFM3-VL-2B-DFlash2-GGUF",
        ..line("lfm3-vl-2b", "LiquidAI/LFM3-VL-2B-GGUF", "LFM3-VL-2B-", "Q8_0")
    },
    Line {
        encoder: "mmproj-LFM3-Omni-2B-F16.gguf",
        ..line("lfm3-omni-2b", "LiquidAI/LFM3-Omni-2B-GGUF", "LFM3-Omni-2B-", "Q8_0")
    },
    Line {
        encoder: "mmproj-LFM3-Audio-2B-F16.gguf",
        ..line("lfm3-audio-2b", "LiquidAI/LFM3-Audio-2B-GGUF", "LFM3-Audio-2B-", "Q8_0")
    },
    line("lfm2.5-1.2b", "unsloth/LFM2.5-1.2B-Instruct-GGUF", "LFM2.5-1.2B-Instruct-", "Q8_0"),
    line("lfm2.5-8b", "unsloth/LFM2.5-8B-A1B-GGUF", "LFM2.5-8B-A1B-", "UD-Q4_K_XL"),
    line("lfm2.5-24b", "unsloth/LFM2.5-24B-A2B-GGUF", "LFM2.5-24B-A2B-", "UD-Q4_K_XL"),
    Line {
        encoder: "mmproj-LFM2.5-VL-3B-F16.gguf",
        ..line("lfm2.5-vl-3b", "LiquidAI/LFM2.5-VL-3B-GGUF", "LFM2.5-VL-3B-", "Q8_0")
    },
    Line {
        encoder: "mmproj-LFM2.5-Audio-1.5B-F16.gguf",
        ..line("lfm2.5-audio-1.5b", "LiquidAI/LFM2.5-Audio-1.5B-GGUF", "LFM2.5-Audio-1.5B-", "Q8_0")
    },
    line("lfm2-1.2b", "LiquidAI/LFM2-1.2B-GGUF", "LFM2-1.2B-", "Q8_0"),
    Line { encoder: "mmproj-d1-2B-F16.gguf", ..line("d1-2b", "LiquidAI/d1-2B-GGUF", "d1-2B-", "Q8_0") },
    Line { encoder: "mmproj-d1-3B-F16.gguf", ..line("d1-3b", "LiquidAI/d1-3B-GGUF", "d1-3B-", "Q8_0") },
    Line {
        encoder: "mmproj-d1-Omni-2B-F16.gguf",
        ..line("d1-omni-2b", "LiquidAI/d1-Omni-2B-GGUF", "d1-Omni-2B-", "Q8_0")
    },
    Line {
        encoder: "mmproj-d1-omni-600M-F16.gguf",
        ..line("d1-omni-600m", "LiquidAI/d1-omni-600M-GGUF", "d1-omni-600M-", "Q8_0")
    },
    line("glm-5.3-flash", "unsloth/GLM-5.3-Flash-GGUF", "GLM-5.3-Flash-", "UD-IQ2_XXS"),
    Line {
        encoder: "mmproj-F32.gguf",
        drafter: "dspark-Inkling-2-Mini-Q8_0.gguf",
        ..line("inkling-2-mini", "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-", "UD-Q4_K_XL")
    },
    line(
        "deepseek-v4-flash",
        "antirez/deepseek-v4-gguf",
        "DeepSeek-V4-Flash-",
        "IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731",
    ),
];

impl Entry {
    pub fn all() -> impl Iterator<Item = Entry> {
        let some = |file: &str| (!file.is_empty()).then(|| file.to_owned());
        CATALOGUE.iter().map(move |line| Entry {
            name: line.name.into(),
            repo: line.repo.into(),
            prefix: line.prefix.into(),
            default: some(line.default),
            encoder: some(line.encoder),
            drafter: some(line.drafter),
            drafter_repo: if line.drafter_repo.is_empty() { line.repo } else { line.drafter_repo }.into(),
        })
    }

    /// The quantization a file has if it belongs to this model, from its name without `.gguf` and the part's number.
    pub fn quant<'a>(&self, stem: &'a str) -> Option<&'a str> {
        let (start, quant) = stem.split_at_checked(self.prefix.len())?;
        (start.eq_ignore_ascii_case(&self.prefix) && !quant.is_empty()).then_some(quant)
    }
}

/// `qwen4-35b`, `qwen4-35b:UD-Q4_K_XL` or `owner/repository:quantization`.
#[derive(Clone, Debug, PartialEq)]
pub struct Name {
    pub model: String,
    pub quant: Option<String>,
}

impl Name {
    pub fn parse(text: &str) -> Self {
        match text.split_once(':') {
            Some((model, quant)) => Self { model: model.into(), quant: Some(quant.into()) },
            None => Self { model: text.into(), quant: None },
        }
    }

    /// The catalogue's entry, or one for a repository that is named itself.
    pub fn entry(&self) -> Result<Entry> {
        if let Some(entry) = Entry::all().find(|e| e.name.eq_ignore_ascii_case(&self.model)) {
            return Ok(entry);
        }
        let known: Vec<String> = Entry::all().map(|e| e.name).collect();
        let Some((owner, repo)) = self.model.split_once('/') else {
            bail!("there is no model `{}` in the catalogue, which has {}", self.model, known.join(", "));
        };
        let plain = |s: &str| {
            let known = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
            !s.is_empty() && !s.starts_with('.') && s.chars().all(known)
        };
        ensure!(plain(owner) && plain(repo), "`{}` is not a repository, owner/name", self.model);
        let base = repo.len().checked_sub(5).filter(|&at| repo.is_char_boundary(at));
        let base = base.filter(|&at| repo[at..].eq_ignore_ascii_case("-gguf")).map_or(repo, |at| &repo[..at]);
        Ok(Entry {
            name: self.model.clone(),
            repo: self.model.clone(),
            prefix: format!("{base}-"),
            default: None,
            encoder: None,
            drafter: None,
            drafter_repo: self.model.clone(),
        })
    }

    /// Whether `quant` is what this name asks for: `IQ4_XS` means `UD-IQ4_XS` too.
    pub fn wants(&self, quant: &str) -> bool {
        self.quant.as_ref().is_none_or(|want| {
            let (quant, want) = (quant.to_ascii_lowercase(), want.to_ascii_lowercase());
            quant == want || quant.strip_suffix(&want).is_some_and(|start| start.ends_with('-'))
        })
    }

    /// The index of the quantization that is asked for: the one of just that name before those that end with it.
    pub fn choose(&self, quants: &[&str]) -> Result<usize> {
        let want = self.quant.as_deref().unwrap_or_default();
        if let Some(i) = quants.iter().position(|q| q.eq_ignore_ascii_case(want)) {
            return Ok(i);
        }
        let mut found = (0..quants.len()).filter(|&i| self.wants(quants[i]));
        let first = found.next().with_context(|| format!("no {want}; there are {}", quants.join(", ")))?;
        let rest: Vec<&str> = found.map(|i| quants[i]).collect();
        ensure!(rest.is_empty(), "`{want}` can be {} or {}", quants[first], rest.join(", "));
        Ok(first)
    }
}

/// A quantization in a repository, with all its files in order.
#[derive(Clone, Debug)]
pub struct Quant {
    pub name: String,
    pub files: Vec<RemoteFile>,
}

impl Quant {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// The complete quantizations of a model among a repository's files, the smallest first. If all of them share their
/// last part, they have the smallest version of that.
pub fn quants(entry: &Entry, files: &[RemoteFile]) -> Vec<Quant> {
    let mut found: Vec<(String, usize, Quant)> = Vec::new();
    for file in files {
        let Some(path) = file.path.strip_suffix(".gguf") else { continue };
        let Ok(split) = split_name(path) else { continue };
        let (base, parts) = split.unwrap_or((path, 1));
        if base.rsplit('/').nth(1) == Some(SHARED) {
            continue;
        }
        let Some(name) = entry.quant(base.rsplit('/').next().unwrap_or(base)) else { continue };
        match found.iter_mut().find(|(b, n, _)| b == base && *n == parts) {
            Some((.., quant)) => quant.files.push(file.clone()),
            None => found.push((base.into(), parts, Quant { name: name.into(), files: vec![file.clone()] })),
        }
    }
    for (base, parts, quant) in &mut found {
        let last = format!("{base}-{parts:05}-of-{parts:05}.gguf");
        if quant.files.len() + 1 == *parts && quant.files.iter().all(|f| f.path != last) {
            let folder = format!("{}{SHARED}/", &base[..base.rfind('/').map_or(0, |at| at + 1)]);
            let shared = files.iter().filter(|f| f.path.starts_with(&folder) && f.path.ends_with(".gguf"));
            quant.files.extend(shared.min_by_key(|f| f.size).cloned());
        }
    }
    let complete = found.into_iter().filter(|(_, parts, quant)| quant.files.len() == *parts);
    let mut quants: Vec<Quant> = complete.map(|(.., quant)| quant).collect();
    for quant in &mut quants {
        quant.files.sort_by_key(|f| (f.path.contains(&format!("{SHARED}/")), f.path.clone()));
    }
    quants.sort_by_key(Quant::size);
    quants
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64) -> RemoteFile {
        RemoteFile { path: path.into(), size, sha256: None }
    }

    #[test]
    fn names() {
        let name = Name::parse("Qwen4-35B:iq4_xs");
        let entry = name.entry().unwrap();
        assert_eq!(entry.repo, "unsloth/Qwen4-35B-A3B-GGUF");
        assert!(name.wants("UD-IQ4_XS") && !name.wants("UD-IQ4_XS_L") && !name.wants("XIQ4_XS"));
        assert_eq!(name.choose(&["UD-IQ4_XS", "IQ4_XS"]).unwrap(), 1);
        assert_eq!(name.choose(&["Q8_0", "UD-IQ4_XS"]).unwrap(), 1);
        assert!(name.choose(&["A-IQ4_XS", "B-IQ4_XS"]).is_err());
        assert!(name.choose(&["Q8_0"]).is_err());

        let own = Name::parse("someone/Some-Model-GGUF").entry().unwrap();
        assert_eq!((own.repo.as_str(), own.prefix.as_str()), ("someone/Some-Model-GGUF", "Some-Model-"));
        for bad in ["qwen5", "a/b/c", "../x", "a/..", "a/b?c", "/b"] {
            assert!(Name::parse(bad).entry().is_err(), "{bad}");
        }
    }

    #[test]
    fn quantizations() {
        let entry = Name::parse("qwen4-35b").entry().unwrap();
        let files = [
            file("UD-Q4/Qwen4-35B-A3B-UD-Q4-00002-of-00002.gguf", 30),
            file("UD-Q4/Qwen4-35B-A3B-UD-Q4-00001-of-00002.gguf", 1),
            file("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 50), // the other part is missing
            file("Qwen4-35B-A3B-UD-Q2.gguf", 20),
            file("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2),
            file("mmproj-BF16.gguf", 1),
            file("README.md", 1),
        ];
        let quants = quants(&entry, &files);
        let got: Vec<_> = quants.iter().map(|q| (q.name.as_str(), q.size(), q.files.len())).collect();
        assert_eq!(got, [("UD-Q2", 20, 1), ("UD-Q4", 31, 2)]);
        assert!(quants[1].files[0].path.contains("00001-of"));

        let entry = Name::parse("some/One-GGUF").entry().unwrap();
        let files = [
            file("ngram/One-ngram-BF16.gguf", 40),
            file("ngram/One-ngram-Q8_0.gguf", 20),
            file("One-IQ3-00001-of-00002.gguf", 2),
            file("One-IQ2-00002-of-00002.gguf", 1), // the first part is missing
        ];
        let quants = super::quants(&entry, &files);
        let got: Vec<_> = quants.iter().map(|q| (q.name.as_str(), q.size(), q.files[1].path.as_str())).collect();
        assert_eq!(got, [("IQ3", 22, "ngram/One-ngram-Q8_0.gguf")]);
    }
}
