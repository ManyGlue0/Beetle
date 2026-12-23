//! Videos in prompts. The FFmpeg programs read them, as no library here can: they have to be installed.
//!
//! The file goes in through a pipe and only pipes may be opened, so that a playlist or the like that a client sends
//! as a video cannot name files of this machine or others in its network.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};

use crate::{Image, Sound};

const MISSING: &str = "videos need the programs ffmpeg and ffprobe, which are not installed (Windows: `winget install \
                       Gyan.FFmpeg`, Ubuntu: `sudo apt install ffmpeg`, and then a new terminal)";
/// Most of what a program says about its errors that is kept.
const SAID: u64 = 4096;

/// A video file.
pub struct Film {
    file: Arc<[u8]>,
    /// Frames a second.
    pub rate: f64,
    pub frames: usize,
    /// When the first frame is shown, in seconds of the sound.
    start: f64,
    /// FFmpeg knows `-fps_mode`, which took the place of `-vsync`.
    modern: bool,
}

impl Film {
    /// What a file says of its video.
    pub fn open(file: Arc<[u8]>) -> Result<Self> {
        let what = "stream=avg_frame_rate,r_frame_rate,nb_frames,nb_read_packets,start_time";
        // in some formats only counting tells how many frames there are
        let mut args = vec!["-v", "error", "-show_program_version", "-count_packets", "-select_streams", "v:0"];
        args.extend(["-show_entries", what, "-of", "default=noprint_wrappers=1"]);
        let mut probe = Program::start("ffprobe", &args, &file, &[])?;
        let mut facts = String::new();
        probe.out.read_to_string(&mut facts).context("reading what ffprobe says")?;
        let fact = |key: &str| facts.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix('='));
        let count = |key: &str| fact(key).and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0);
        let Some(frames) = count("nb_frames").or(count("nb_read_packets")) else {
            bail!("reading a video file: {}", probe.failure());
        };
        // a video whose frames do not come at the same pace can say that it has many more a second than it has
        let rate = ["avg_frame_rate", "r_frame_rate"].into_iter().find_map(|key| ratio(fact(key)?));
        let start = fact("start_time").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let modern = fact("version").is_none_or(is_modern);
        Ok(Self { rate: rate.context("a video without a frame rate")?, frames, start, modern, file })
    }

    pub fn seconds(&self) -> f64 {
        self.frames as f64 / self.rate
    }

    /// Give `see` the frames with these ascending numbers, one after the other, as they are shown. Where a file has
    /// fewer frames than it says, the last one comes again. `stored`: pixels that are not square stay as they are.
    pub fn show(&self, numbers: &[usize], stored: bool, see: &mut dyn FnMut(Image) -> Result<()>) -> Result<()> {
        ensure!(numbers.is_sorted_by(|a, b| a < b) && !numbers.is_empty(), "frames out of order");
        let picked: Vec<String> = numbers.iter().map(|n| format!("eq(n,{n})")).collect();
        // the colors come first, as `scale` would make them a little different
        let mut filter = format!("select='{}',format=rgb24", picked.join("+"));
        if !stored {
            filter += ",scale='round(iw*clip(sar,0.1,10))':ih";
        }
        let (count, mode) = (numbers.len().to_string(), if self.modern { "-fps_mode" } else { "-vsync" });
        let args = ["-map", "0:v:0", "-vf", &filter, mode, "passthrough", "-frames:v", &count];
        let mut program = self.play(&[&args[..], &["-f", "image2pipe", "-c:v", "ppm"]].concat())?;
        let mut last = None;
        for _ in numbers {
            let next = picture(&mut program.out).context("reading the frames of a video")?;
            let Some(image) = next.or_else(|| last.take()) else {
                bail!("reading the frames of a video: {}", program.failure());
            };
            last = Some(image.clone());
            see(image)?;
        }
        Ok(())
    }

    /// Its sound from the first frame to the end of the last one, if it has any.
    pub fn sound(&self) -> Result<Option<Sound>> {
        let rate = Sound::RATE.to_string();
        let mut program = self.play(&["-map", "0:a:0", "-ac", "1", "-ar", &rate, "-f", "f32le"])?;
        let at = |seconds: f64| (seconds * Sound::RATE as f64).round_ties_even().max(0.0) as usize;
        let (first, n) = (at(self.start), at(self.seconds()));
        let mut bytes = Vec::new();
        let most = (first + n) * size_of::<f32>();
        program.out.by_ref().take(most as u64).read_to_end(&mut bytes).context("reading the sound of a video")?;
        let samples = bytes.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
        let samples: Vec<f32> = samples.skip(first).collect();
        Ok(Some(Sound { samples }).filter(|sound| !sound.samples.is_empty()))
    }

    fn play(&self, args: &[&str]) -> Result<Program> {
        Program::start("ffmpeg", &["-nostdin", "-v", "error"], &self.file, args)
    }
}

/// A number such as 30000/1001, if it is above zero.
fn ratio(s: &str) -> Option<f64> {
    let (a, b) = s.split_once('/').unwrap_or((s, "1"));
    let v = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
    (v.is_finite() && v > 0.0).then_some(v)
}

/// Whether FFmpeg is 5.1 or later: "4.4.2-0ubuntu0.22.04.1", "n6.1", or "N-112233-g…" for one between versions.
fn is_modern(version: &str) -> bool {
    let mut numbers = version.trim_start_matches('n').split(|c: char| !c.is_ascii_digit()).map(str::parse::<u32>);
    match (numbers.next(), numbers.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => (major, minor) >= (5, 1),
        (Some(Ok(major)), _) => major > 5,
        _ => true,
    }
}

/// The next image of a row of PPM files, unless that was the last.
fn picture(from: &mut impl BufRead) -> Result<Option<Image>> {
    if from.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut word = || -> Result<String> {
        let mut word = Vec::new();
        for byte in from.by_ref().take(16).bytes() {
            match byte? {
                b if b.is_ascii_whitespace() => break,
                b => word.push(b),
            }
        }
        Ok(String::from_utf8(word)?)
    };
    ensure!(word()? == "P6", "not a frame");
    let [width, height, most] = [word()?, word()?, word()?].map(|v| v.parse::<usize>().unwrap_or(0));
    ensure!(width > 0 && height > 0 && most == 255, "a frame of {width} x {height}");
    Image::check_size(width, height)?;
    let mut rgb = vec![0; 3 * width * height];
    from.read_exact(&mut rgb).context("a frame that ends early")?;
    Ok(Some(Image { width, height, rgb }))
}

/// One of the FFmpeg programs at work. It ends with this.
struct Program {
    child: Child,
    out: BufReader<ChildStdout>,
    /// Gives it the file.
    feeder: Option<JoinHandle<()>>,
    /// Reads what it says about errors.
    listener: Option<JoinHandle<String>>,
}

impl Program {
    fn start(name: &str, before: &[&str], file: &Arc<[u8]>, after: &[&str]) -> Result<Self> {
        let mut command = Command::new(name);
        command.args(before).args(["-protocol_whitelist", "cache,pipe"]);
        // `cache:` lets it go back in what came through the pipe, which many files need
        command.args(["-read_ahead_limit", "-1", "-i", "cache:pipe:0"]).args(after);
        if !after.is_empty() {
            command.arg("pipe:1");
        }
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = match command.spawn() {
            Err(e) if e.kind() == ErrorKind::NotFound => bail!(MISSING),
            child => child.with_context(|| format!("starting {name}"))?,
        };
        let (mut to, file) = (child.stdin.take().context("no pipe")?, file.clone());
        // it stops reading when it has what it needs
        let feeder = std::thread::spawn(move || drop(to.write_all(&file)));
        let mut errors = child.stderr.take().context("no pipe")?;
        let listener = std::thread::spawn(move || {
            let mut said = Vec::new();
            let _ = errors.by_ref().take(SAID).read_to_end(&mut said);
            // it must not wait for somebody to read the rest
            let _ = std::io::copy(&mut errors, &mut std::io::sink());
            String::from_utf8_lossy(&said).into_owned()
        });
        let out = BufReader::with_capacity(1 << 20, child.stdout.take().context("no pipe")?);
        Ok(Self { child, out, feeder: Some(feeder), listener: Some(listener) })
    }

    /// Why it gave nothing.
    fn failure(mut self) -> String {
        let _ = self.child.wait();
        let said = self.listener.take().and_then(|listener| listener.join().ok()).unwrap_or_default();
        // its last word, without where in the program it comes from
        let line = said.lines().rfind(|line| !line.trim().is_empty() && !line.contains("Inner protocol"));
        let line = line.map(|line| line.rsplit("] ").next().unwrap_or(line));
        let line = line.map(|line| line.trim_start_matches("cache:pipe:0: ").trim());
        line.unwrap_or("there is no video in it").to_owned()
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.feeder.take().map(JoinHandle::join);
        self.listener.take().map(JoinHandle::join);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!([ratio("30/1"), ratio("0/0"), ratio("12.5"), ratio("N/A")], [Some(30.0), None, Some(12.5), None]);
        let versions = ["7.1-full_build", "5.1", "n6.1", "N-112233-gabc", "5.0.3", "4.4.2-0ubuntu0.22.04.1"];
        assert_eq!(versions.map(is_modern), [true, true, true, true, false, false]);
    }

    #[test]
    fn pictures() {
        let mut row = &b"P6\n2 1\n255\nabcdefP6\n1 1\n255\nghiP6\n9 9\n255\nshort"[..];
        assert_eq!(picture(&mut row).unwrap().unwrap(), Image { width: 2, height: 1, rgb: b"abcdef".to_vec() });
        assert_eq!(picture(&mut row).unwrap().unwrap().rgb, b"ghi");
        assert!(picture(&mut row).is_err() && picture(&mut &b""[..]).unwrap().is_none());
        assert!(picture(&mut &b"P6\n900000 900000\n255\n"[..]).is_err() && picture(&mut &b"GIF"[..]).is_err());
    }

    /// Ten gray frames a second, each one brighter than the one before, with pixels twice as wide as high.
    fn y4m(frames: usize) -> Arc<[u8]> {
        let mut file = b"YUV4MPEG2 W16 H16 F10:1 Ip A2:1 Cmono\n".to_vec();
        for i in 0..frames {
            file.extend(b"FRAME\n");
            file.resize(file.len() + 16 * 16, 10 * i as u8);
        }
        file.into()
    }

    #[test]
    fn films() {
        if Command::new("ffprobe").arg("-version").output().is_err() {
            eprintln!("skipped, as FFmpeg is not installed");
            return;
        }
        let film = Film::open(y4m(20)).unwrap();
        assert_eq!((film.rate, film.frames, film.seconds()), (10.0, 20, 2.0));
        let seen = |film: &Film, numbers: &[usize]| -> Result<Vec<usize>> {
            let mut seen = Vec::new();
            film.show(numbers, false, &mut |image| {
                assert_eq!((image.width, image.height), (32, 16));
                seen.push((f64::from(image.rgb[0]) / 10.0).round() as usize);
                Ok(())
            })?;
            Ok(seen)
        };
        assert_eq!(seen(&film, &[0, 3, 4, 19]).unwrap(), [0, 3, 4, 19]);
        assert_eq!(seen(&film, &[18, 19, 20, 30]).unwrap(), [18, 19, 19, 19]);
        assert!(seen(&film, &[3, 2]).is_err() && film.sound().unwrap().is_none());
        film.show(&[7], true, &mut |image| Ok(assert_eq!((image.width, image.rgb[0]), (16, 70)))).unwrap();
        let stopped = film.show(&[0, 1, 2], false, &mut |_| bail!("enough"));
        assert_eq!(stopped.unwrap_err().to_string(), "enough");

        let e = Film::open(b"not a video"[..].into()).err().unwrap().to_string();
        assert!(e.starts_with("reading a video file: "), "{e}");
        // a list of other files, which it must not open
        let other = std::env::temp_dir().join(format!("monopoly-film-{}.y4m", std::process::id()));
        std::fs::write(&other, y4m(3)).unwrap();
        let list = format!("ffconcat version 1.0\nfile 'file:{}'\n", other.display().to_string().replace('\\', "/"));
        let opened = Film::open(list.into_bytes().into()).and_then(|film| seen(&film, &[0]));
        std::fs::remove_file(&other).unwrap();
        assert!(opened.is_err());
    }
}
