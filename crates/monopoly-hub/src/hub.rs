//! What Hugging Face has.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::Header;
use serde_json::Value;
use ureq::http::Response;
use ureq::{Agent, Body};

use crate::catalogue::Quant;

const HOST: &str = "https://huggingface.co";

/// A file of a repository.
#[derive(Clone, Debug)]
pub struct RemoteFile {
    /// With the folders in the repository, which are safe to use as folders here.
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// A repository, as it is at some time.
#[derive(Clone, Copy, Debug)]
pub struct Repo<'a> {
    pub dataset: bool,
    /// `owner/name`.
    pub name: &'a str,
    pub revision: &'a str,
}

impl<'a> Repo<'a> {
    pub fn model(name: &'a str) -> Self {
        Self { dataset: false, name, revision: "main" }
    }
}

impl std::fmt::Display for Repo<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

/// Hugging Face. The user's token is sent only if the hub refuses a request without one, and never to the servers it
/// redirects to for the files' content.
pub struct Hub {
    agent: Agent,
    host: String,
    token: OnceLock<Option<String>>,
}

impl Default for Hub {
    fn default() -> Self {
        Self::at(HOST)
    }
}

impl Hub {
    /// Another server with the same interface.
    pub fn at(host: &str) -> Self {
        Self::patient(host, Duration::from_secs(30))
    }

    /// `silence`: how long a connection may bring nothing before it is given up.
    pub(crate) fn patient(host: &str, silence: Duration) -> Self {
        let config = Agent::config_builder()
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(silence))
            .build();
        Self { agent: config.into(), host: host.trim_end_matches('/').into(), token: OnceLock::new() }
    }

    /// GET without following redirects, with the token if the hub itself asks for one.
    pub(crate) fn get(&self, url: &str, range: Option<&str>) -> Result<Response<Body>> {
        let get = |token: Option<&str>| {
            let mut request = self.agent.get(url).header("Accept-Encoding", "identity");
            if let Some(range) = range {
                request = request.header("Range", range);
            }
            if let Some(token) = token {
                request = request.header("Authorization", format!("Bearer {token}"));
            }
            request.call().context("no answer")
        };
        let ours = url.strip_prefix(&self.host).is_some_and(|rest| rest.starts_with('/'));
        let token = self.token.get().filter(|_| ours).and_then(Option::as_deref);
        let answer = get(token)?;
        if ours && token.is_none() && matches!(answer.status().as_u16(), 401 | 403) {
            if let Some(token) = self.token.get_or_init(user_token) {
                return get(Some(token));
            }
        }
        Ok(answer)
    }

    /// All files of a repository, in all its folders.
    pub fn files(&self, repo: Repo) -> Result<Vec<RemoteFile>> {
        self.files_if_any(repo)?
            .with_context(|| format!("{repo} does not exist, or needs the token of an account (HF_TOKEN)"))
    }

    /// None without the repository or the revision, or without access to it.
    pub(crate) fn files_if_any(&self, repo: Repo) -> Result<Option<Vec<RemoteFile>>> {
        let mut files = Vec::new();
        let kind = if repo.dataset { "datasets" } else { "models" };
        let revision = escape(repo.revision).replace('/', "%2F");
        let start = format!("{}/api/{kind}/{repo}/tree/{revision}?recursive=true&expand=false", self.host);
        let mut url = Some(start);
        while let Some(page) = url {
            let page = retry(|| {
                let answer = self.get(&page, None)?;
                match answer.status().as_u16() {
                    200 => {}
                    401 | 403 | 404 => return Ok(None),
                    status => bail!("HTTP status {status}"),
                }
                let next = answer.headers().get("link").and_then(|v| v.to_str().ok()).and_then(next_page);
                let text = answer.into_body().with_config().limit(64 << 20).read_to_string()?;
                Ok(Some((next, serde_json::from_str::<Value>(&text)?)))
            })
            .with_context(|| format!("listing the files of {repo}"))?;
            let Some((next, list)) = page else { return Ok(None) };
            for entry in list.as_array().context("the list of files is not a list")? {
                let path = entry["path"].as_str().unwrap_or_default();
                if entry["type"] != "file" || !is_safe(path) {
                    continue;
                }
                let lfs = &entry["lfs"];
                files.push(RemoteFile {
                    path: path.into(),
                    size: lfs["size"].as_u64().or(entry["size"].as_u64()).context("a file without a size")?,
                    sha256: lfs["oid"].as_str().map(Into::into),
                });
            }
            // the next page has to be on the same server
            url = next.filter(|next| next.strip_prefix(&self.host).is_some_and(|rest| rest.starts_with('/')));
        }
        Ok(Some(files))
    }

    /// What the hub knows about a dataset; None if it does not exist, or not for this account.
    pub(crate) fn dataset(&self, id: &str) -> Result<Option<Value>> {
        let answer = self.get(&format!("{}/api/datasets/{id}", self.host), None)?;
        match answer.status().as_u16() {
            200 => {
                let text = answer.into_body().with_config().limit(64 << 20).read_to_string()?;
                Ok(Some(serde_json::from_str(&text)?))
            }
            401 | 403 | 404 => Ok(None),
            status => bail!("looking up {id}: HTTP status {status}"),
        }
    }

    /// Where a file's content is: the hub redirects to a server that expects no token.
    pub(crate) fn locate(&self, repo: Repo, path: &str) -> Result<String> {
        let kind = if repo.dataset { "datasets/" } else { "" };
        let revision = escape(repo.revision).replace('/', "%2F");
        let mut url = format!("{}/{kind}{repo}/resolve/{revision}/{}", self.host, escape(path));
        for _ in 0..8 {
            let answer = retry(|| {
                let answer = self.get(&url, Some("bytes=0-0"))?;
                let status = answer.status().as_u16();
                ensure!(status < 500 && status != 429, "HTTP status {status}");
                Ok(answer)
            })?;
            match answer.status().as_u16() {
                200 | 206 => return Ok(url),
                301 | 302 | 303 | 307 | 308 => {
                    let to = answer.headers().get("location").and_then(|v| v.to_str().ok());
                    let to = to.context("a redirect to nowhere")?;
                    url = if to.starts_with('/') { format!("{}{to}", self.host) } else { to.into() };
                    ensure!(url.starts_with("https://") || url.starts_with(&self.host), "a redirect to {url}");
                }
                401 | 403 => bail!("no access; it may need the token of an account (HF_TOKEN)"),
                status => bail!("HTTP status {status}"),
            }
        }
        bail!("too many redirects")
    }

    /// The metadata of a model, and what tensors it has, without downloading it.
    pub fn header(&self, repo: Repo, quant: &Quant) -> Result<Header> {
        let paths: Vec<_> = quant.files.iter().map(|f| PathBuf::from(&f.path)).collect();
        let open = |i: usize| {
            let file = &quant.files[i];
            let answer = self.get(&self.locate(repo, &file.path)?, None)?;
            ensure!(answer.status() == 200, "HTTP status {}", answer.status());
            let reader = answer.into_body().into_with_config().limit(1 << 30).reader();
            Ok((reader, file.size))
        };
        // only what the connection did can be better the next time
        let broke = |e: &anyhow::Error| e.chain().any(|e| e.is::<std::io::Error>() || e.is::<ureq::Error>());
        retry(|| match Header::read_from(paths.clone(), open) {
            Err(e) if broke(&e) => Err(e),
            result => Ok(result),
        })?
    }
}

/// Run `f` again after a while if it fails: connections to the hub break off now and then.
pub(crate) fn retry<T>(mut f: impl FnMut() -> Result<T>) -> Result<T> {
    let mut pause = Duration::from_secs(1);
    loop {
        match f() {
            Err(_) if pause < Duration::from_secs(30) => {
                std::thread::sleep(pause);
                pause *= 2;
            }
            result => return result,
        }
    }
}

/// HF_TOKEN, else what the `hf` program saved.
fn user_token() -> Option<String> {
    let clean = |token: String| Some(token.trim().to_owned()).filter(|t| !t.is_empty());
    if let Some(token) = std::env::var("HF_TOKEN").ok().and_then(clean) {
        return Some(token);
    }
    let home = match std::env::var_os("HF_HOME") {
        Some(home) => PathBuf::from(home),
        None => std::env::home_dir()?.join(".cache/huggingface"),
    };
    std::fs::read_to_string(home.join("token")).ok().and_then(clean)
}

/// `<https://...>; rel="next"` in a Link header.
fn next_page(links: &str) -> Option<String> {
    let link = links.split(',').find(|link| link.contains("rel=\"next\""))?;
    Some(link[link.find('<')? + 1..link.find('>')?].to_owned())
}

fn escape(path: &str) -> String {
    path.bytes().fold(String::new(), |mut out, byte| {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => out.push(byte as char),
            _ => out += &format!("%{byte:02X}"),
        }
        out
    })
}

/// Whether a path stays in the folder it is put in, on every system.
fn is_safe(path: &str) -> bool {
    let plain = |part: &str| {
        !part.trim_end_matches(['.', ' ']).is_empty()
            && !part.ends_with(['.', ' '])
            && !part.contains(['\\', ':', '*', '?', '"', '<', '>', '|'])
            && !part.contains(char::is_control)
    };
    path.split('/').all(plain) && Path::new(path).is_relative()
}

/// Read as much as fits, less only at the end.
pub(crate) fn fill(r: &mut impl Read, mut out: &mut [u8]) -> std::io::Result<usize> {
    let all = out.len();
    while !out.is_empty() {
        match r.read(out)? {
            0 => break,
            n => out = &mut out[n..],
        }
    }
    Ok(all - out.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_and_links() {
        assert!(is_safe("UD-IQ4_XS/a-00001-of-00002.gguf") && is_safe(".gitattributes") && is_safe("a b.txt"));
        for bad in ["", "../a", "a/../b", "/a", "a//b", "C:/a", "a\\b", "a/.", "nul:", "a./b", "a\n"] {
            assert!(!is_safe(bad), "{bad:?}");
        }
        assert_eq!(escape("a b/c+d.gguf"), "a%20b/c%2Bd.gguf");
        assert_eq!(next_page("<https://x/a?cursor=1>; rel=\"next\"").as_deref(), Some("https://x/a?cursor=1"));
        assert_eq!(next_page("<https://x/a>; rel=\"prev\""), None);
    }
}
