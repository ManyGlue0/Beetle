//! Large files over many connections at the same time, going on where an earlier download stopped.
//!
//! A file is fetched in chunks, written in place into `<name>.part`. `<name>.chunks` beside it notes which are there.
//! When all are, and the file's SHA-256 is right, it gets its name.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};

use crate::disk::{set_sparse, write_at};
use crate::hub::{Hub, RemoteFile, Repo, fill};

const CHUNK: u64 = 8 << 20;
const CONNECTIONS: usize = 16;
/// Times in a row that a chunk's connection may break off without having brought anything.
const ATTEMPTS: u32 = 8;

/// `path` with something after its whole name.
fn beside(path: &Path, extension: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(extension);
    name.into()
}

/// Which chunks of a file are there.
struct Chunks {
    path: PathBuf,
    /// What the file is; the notes about another one are worth nothing.
    of: String,
    done: Vec<bool>,
}

impl Chunks {
    fn open(target: &Path, file: &RemoteFile) -> Self {
        let path = beside(target, ".chunks");
        let of = format!("{} {CHUNK} {}", file.size, file.sha256.as_deref().unwrap_or("-"));
        let count = file.size.div_ceil(CHUNK) as usize;
        let notes = std::fs::read_to_string(&path).unwrap_or_default();
        let noted = notes.split_once('\n').filter(|(head, done)| *head == of && done.len() == count);
        let part = std::fs::metadata(beside(target, ".part")).is_ok_and(|part| part.len() == file.size);
        let done = match noted.filter(|_| part) {
            Some((_, done)) => done.bytes().map(|c| c == b'1').collect(),
            None => vec![false; count],
        };
        Self { path, of, done }
    }

    fn save(&self) -> Result<()> {
        let done: String = self.done.iter().map(|&done| if done { '1' } else { '0' }).collect();
        let new = beside(&self.path, ".new");
        std::fs::write(&new, format!("{}\n{done}", self.of))?;
        Ok(std::fs::rename(&new, &self.path)?)
    }
}

/// Where a chunk is, and how long.
fn range(chunk: usize, size: u64) -> (u64, u64) {
    let start = chunk as u64 * CHUNK;
    (start, CHUNK.min(size - start))
}

impl Hub {
    /// Download files of a repository into `folder`, those that are there already excepted. `done` counts the bytes
    /// that are there, up to the sum of the sizes; what then remains is to check the last file.
    pub fn download(&self, repo: Repo, files: &[RemoteFile], folder: &Path, done: &AtomicU64) -> Result<()> {
        std::thread::scope(|scope| {
            let mut checks = Vec::new();
            for file in files {
                let target = folder.join(&file.path);
                if std::fs::metadata(&target).is_ok_and(|there| there.len() == file.size) {
                    done.fetch_add(file.size, Relaxed);
                    continue;
                }
                ensure!(!target.exists(), "{} is there, but is not the file of {repo}", target.display());
                self.fetch(repo, file, &target, done).with_context(|| {
                    format!("downloading {} stopped; the same command goes on from there", file.path)
                })?;
                checks.push(scope.spawn(move || finish(file, &target)));
            }
            checks.into_iter().try_for_each(|check| check.join().map_err(|_| anyhow!("checking a file panicked"))?)
        })
    }

    fn fetch(&self, repo: Repo, file: &RemoteFile, target: &Path, done: &AtomicU64) -> Result<()> {
        std::fs::create_dir_all(target.parent().context("a file without a folder")?)?;
        let chunks = Chunks::open(target, file);
        let part = OpenOptions::new().write(true).create(true).truncate(false).open(beside(target, ".part"))?;
        set_sparse(&part);
        part.set_len(file.size)?;
        let missing: Vec<usize> = (0..chunks.done.len()).filter(|&i| !chunks.done[i]).collect();
        let to_fetch: u64 = missing.iter().map(|&i| range(i, file.size).1).sum();
        done.fetch_add(file.size - to_fetch, Relaxed);
        if missing.is_empty() {
            return Ok(());
        }
        let source = Source { hub: self, repo, file, url: RwLock::new(self.locate(repo, &file.path)?) };
        let (next, chunks, failed) = (AtomicUsize::new(0), Mutex::new(chunks), Mutex::new(None));
        std::thread::scope(|scope| {
            for _ in 0..CONNECTIONS.min(missing.len()) {
                scope.spawn(|| {
                    let mut buffer = vec![0; 1 << 20];
                    while failed.lock().unwrap().is_none()
                        && let Some(&chunk) = missing.get(next.fetch_add(1, Relaxed))
                    {
                        let result = source.chunk(chunk, &part, &mut buffer, done).and_then(|()| {
                            let mut chunks = chunks.lock().unwrap();
                            chunks.done[chunk] = true;
                            chunks.save()
                        });
                        if let Err(error) = result {
                            failed.lock().unwrap().get_or_insert(error);
                        }
                    }
                });
            }
        });
        if let Some(error) = failed.into_inner().unwrap() {
            return Err(error);
        }
        Ok(part.sync_all()?)
    }
}

struct Source<'a> {
    hub: &'a Hub,
    repo: Repo<'a>,
    file: &'a RemoteFile,
    /// Where the content is now: such addresses expire.
    url: RwLock<String>,
}

impl Source<'_> {
    fn chunk(&self, chunk: usize, part: &File, buffer: &mut [u8], done: &AtomicU64) -> Result<()> {
        let (start, len) = range(chunk, self.file.size);
        let (mut got, mut attempt) = (0, 0);
        loop {
            let before = got;
            let result = self.piece(start, len, part, buffer, &mut got);
            done.fetch_add(got - before, Relaxed);
            match result {
                Ok(()) => return Ok(()),
                Err(_) if got > before => attempt = 0,
                Err(error) if attempt == ATTEMPTS => return Err(error),
                Err(_) => attempt += 1,
            }
            std::thread::sleep(Duration::from_millis(250 << attempt.min(6)));
        }
    }

    /// Read on in a chunk, `got` bytes of which are there, to its end or until the connection breaks off.
    fn piece(&self, start: u64, len: u64, part: &File, buffer: &mut [u8], got: &mut u64) -> Result<()> {
        let url = self.url.read().unwrap().clone();
        let range = format!("bytes={}-{}", start + *got, start + len - 1);
        let answer = self.hub.get(&url, Some(&range))?;
        match answer.status().as_u16() {
            206 => {}
            200 if start + *got == 0 && len == self.file.size => {}
            401 | 403 | 410 => {
                let mut current = self.url.write().unwrap();
                if *current == url {
                    *current = self.hub.locate(self.repo, &self.file.path)?;
                }
                bail!("the address of the content expired");
            }
            status => bail!("HTTP status {status}"),
        }
        let mut body = answer.into_body().into_reader();
        while *got < len {
            let want = buffer.len().min((len - *got) as usize);
            let n = body.read(&mut buffer[..want])?;
            ensure!(n > 0, "the connection broke off");
            write_at(part, &buffer[..n], start + *got)?;
            *got += n as u64;
        }
        Ok(())
    }
}

/// Check a file that is there as a whole, and give it its name.
fn finish(file: &RemoteFile, target: &Path) -> Result<()> {
    let (part, chunks) = (beside(target, ".part"), beside(target, ".chunks"));
    if let Some(expected) = &file.sha256 {
        let mut content = File::open(&part)?;
        let (mut hash, mut buffer) = (Sha256::new(), vec![0; 4 << 20]);
        loop {
            match fill(&mut content, &mut buffer)? {
                0 => break,
                n => hash.update(&buffer[..n]),
            }
        }
        let hash: String = hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
        if !hash.eq_ignore_ascii_case(expected) {
            std::fs::remove_file(&chunks)?;
            bail!("{} arrived damaged; the same command downloads it again", file.path);
        }
    }
    std::fs::rename(&part, target)?;
    // the notes alone do no harm
    let _ = std::fs::remove_file(chunks);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use super::*;

    /// A hub with one file, which sends no more than `limit` bytes per connection. While `broken`, it refuses ranges
    /// past the first chunk.
    fn serve(content: Arc<Vec<u8>>, limit: usize, broken: Arc<AtomicBool>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let host = format!("http://{}", listener.local_addr().unwrap());
        let sha: String = Sha256::digest(&*content).iter().map(|b| format!("{b:02x}")).collect();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (content, sha, broken) = (content.clone(), sha.clone(), broken.clone());
                std::thread::spawn(move || {
                    let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map_while(Result::ok);
                    let request = lines.next().unwrap_or_default();
                    let head: Vec<String> = lines.take_while(|l| !l.is_empty()).collect();
                    let range = |l: &String| l.to_lowercase().strip_prefix("range: bytes=").map(String::from);
                    let range = head.iter().find_map(range);
                    let mut stream = stream;
                    let mut answer = |status: &str, headers: &str, body: &[u8], len: usize| {
                        let end = format!("Content-Length: {len}\r\nConnection: close\r\n\r\n");
                        let head = format!("HTTP/1.1 {status}\r\n{headers}{end}");
                        let _ = stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(body));
                    };
                    if request.contains("/api/models/") {
                        let list = format!(
                            r#"[{{"type":"directory","path":"q"}},{{"type":"file","path":"../x","size":1}},
                            {{"type":"file","path":"q/a.gguf","size":3,"lfs":{{"size":{},"oid":"{sha}"}}}}]"#,
                            content.len()
                        );
                        answer("200 OK", "", list.as_bytes(), list.len());
                    } else if request.contains("/resolve/") {
                        answer("302 Found", "Location: /content\r\n", b"", 0);
                    } else {
                        let range = range.unwrap();
                        let (a, b) = range.split_once('-').unwrap();
                        let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
                        if broken.load(Relaxed) && a >= CHUNK as usize {
                            return answer("404 Not Found", "", b"", 0);
                        }
                        let body = &content[a..=b];
                        answer("206 Partial Content", "", &body[..body.len().min(limit)], body.len());
                    }
                });
            }
        });
        host
    }

    #[test]
    fn silence_is_given_up() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let host = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut silent = Vec::new();
            for mut stream in listener.incoming().flatten() {
                BufReader::new(&stream).lines().map_while(Result::ok).take_while(|l| !l.is_empty()).for_each(drop);
                // the first connection stays open without the rest
                let len = if silent.is_empty() { 100 } else { 2 };
                let answer = format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n[]");
                stream.write_all(answer.as_bytes()).unwrap();
                if silent.is_empty() {
                    silent.push(stream);
                }
            }
        });
        let hub = Hub::patient(&host, Duration::from_millis(200));
        assert!(hub.files(Repo::model("some/one")).unwrap().is_empty());
    }

    #[test]
    fn breaks_off_and_goes_on() {
        let content: Vec<u8> = (0..CHUNK as usize * 2 + 12345).map(|i| (i * i >> 7) as u8).collect();
        let (content, broken) = (Arc::new(content), Arc::new(AtomicBool::new(true)));
        let hub = Hub::at(&serve(content.clone(), 3 << 20, broken.clone()));
        let files = hub.files(Repo::model("some/one")).unwrap();
        assert_eq!(files.len(), 1); // the one outside of the folder is left out
        let folder = std::env::temp_dir().join(format!("monopoly-hub-{}", std::process::id()));
        let target = folder.join("q/a.gguf");

        // only the first chunk arrives
        let repo = Repo::model("some/one");
        let url = RwLock::new(hub.locate(repo, "q/a.gguf").unwrap());
        let first = Source { hub: &hub, repo, file: &files[0], url };
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        let part = File::create(beside(&target, ".part")).unwrap();
        part.set_len(files[0].size).unwrap();
        let mut buffer = vec![0; 1 << 20];
        first.chunk(0, &part, &mut buffer, &AtomicU64::new(0)).unwrap();
        assert!(first.piece(CHUNK, 10, &part, &mut buffer, &mut 0).is_err());
        let mut chunks = Chunks::open(&target, &files[0]);
        chunks.done[0] = true;
        chunks.save().unwrap();
        assert_eq!(Chunks::open(&target, &files[0]).done, [true, false, false]);

        // the rest does later
        broken.store(false, Relaxed);
        let done = AtomicU64::new(0);
        hub.download(repo, &files, &folder, &done).unwrap();
        assert_eq!(done.into_inner(), files[0].size);
        assert!(std::fs::read(&target).unwrap() == *content);
        assert!(!beside(&target, ".part").exists() && !beside(&target, ".chunks").exists());

        // a file with other content than the hub says does not get its name
        std::fs::remove_file(&target).unwrap();
        let wrong = [RemoteFile { sha256: Some("00".into()), ..files[0].clone() }];
        assert!(hub.download(repo, &wrong, &folder, &AtomicU64::new(0)).is_err());
        assert!(!target.exists());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
