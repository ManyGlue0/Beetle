//! Speech from the terminal: `say`, and what plays it.

use std::io::{ErrorKind, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use monopoly_core::Sampling;
use monopoly_runtime::{Aloud, ChatFormat, Engine, Input, SPEECH_RATE, Speaker, Tone, pcm16, wav_header};

use crate::generate::generate;

const MISSING: &str = "to play speech FFmpeg has to be installed, with ffplay on the PATH: `winget install \
                       Gyan.FFmpeg` on Windows, `sudo apt install ffmpeg` on Ubuntu; `say` can also write a file (-o)";

/// How a model is to sound.
#[derive(Args, Clone, Debug)]
pub struct VoiceArgs {
    /// The language to speak, such as en, en-gb, de or ja
    #[arg(long)]
    pub lang: Option<String>,
    /// How much the voice varies; 0 always takes the most likely sound
    #[arg(long)]
    pub voice_temperature: Option<f32>,
}

impl VoiceArgs {
    pub fn tone(&self, tone: Tone, seed: u64) -> Tone {
        Tone { temperature: self.voice_temperature.unwrap_or(tone.temperature), seed, ..tone }
    }
}

/// How the model of `format` speaks.
pub fn speaker(format: &dyn ChatFormat) -> Result<&dyn Speaker> {
    format.speaker().context("this model cannot speak")
}

/// Plays speech while it is made. It ends when all has been heard, or at once when it is dropped before that.
pub struct Player {
    child: Child,
    samples: Option<Sender<Vec<u8>>>,
    feeder: Option<JoinHandle<()>>,
}

impl Player {
    pub fn start() -> Result<Self> {
        let rate = SPEECH_RATE.to_string();
        let mut command = Command::new("ffplay");
        command.args(["-nodisp", "-autoexit", "-loglevel", "error", "-probesize", "32", "-fflags", "nobuffer"]);
        command.args(["-f", "s16le", "-ar", &rate, "-ch_layout", "mono", "-i", "pipe:0"]);
        command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null());
        let mut child = match command.spawn() {
            Err(e) if e.kind() == ErrorKind::NotFound => bail!(MISSING),
            child => child.context("starting ffplay")?,
        };
        let mut to = child.stdin.take().context("no pipe")?;
        let (samples, given) = channel::<Vec<u8>>();
        // the model must not wait for the sound
        let feeder = std::thread::spawn(move || {
            let _ = given.into_iter().try_for_each(|bytes| to.write_all(&bytes));
        });
        Ok(Self { child, samples: Some(samples), feeder: Some(feeder) })
    }

    pub fn play(&self, samples: &[f32]) {
        if let (Some(to), false) = (&self.samples, samples.is_empty()) {
            let _ = to.send(pcm16(samples));
        }
    }

    /// Wait until everything has been heard, or `stop` says to stop.
    pub fn finish(mut self, stop: impl Fn() -> bool) -> Result<()> {
        self.samples = None;
        while self.child.try_wait()?.is_none() && !stop() {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Ok(())
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.samples = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.feeder.take().map(JoinHandle::join);
    }
}

pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let file = [wav_header(Some(samples.len())), pcm16(samples)].concat();
    std::fs::write(path, file).with_context(|| path.display().to_string())
}

/// Read `text` aloud, to a file or to the loudspeakers.
pub fn say(
    engine: &mut dyn Engine,
    text: &str,
    voice: Option<&str>,
    args: &VoiceArgs,
    seed: u64,
    output: Option<&Path>,
) -> Result<()> {
    let (format, tokenizer) = (engine.chat()?, engine.tokenizer().clone());
    let speaker = speaker(&*format)?;
    ensure!(!text.trim().is_empty(), "there is no text to read");
    let prompt = speaker.say(text.trim(), voice, args.lang.as_deref())?;
    let prompt = Input::read(&prompt, &tokenizer, format.readers())?;
    let aloud = Aloud::Only(args.tone(speaker.tones()[0], seed));
    let player = if output.is_none() { Some(Player::start()?) } else { None };
    let (mut samples, mut ended) = (Vec::new(), false);
    let done = generate(engine, &prompt, &Sampling::GREEDY, Some(aloud), usize::MAX, &mut |_, said| {
        if let Some(player) = &player {
            player.play(&said.samples);
        }
        samples.extend_from_slice(&said.samples);
        ended = said.ended;
        Ok(!ended)
    })?;
    if let Some(path) = output {
        write_wav(path, &samples)?;
        println!("{}", path.display());
    }
    let (heard, took) = (samples.len() as f64 / f64::from(SPEECH_RATE), done.reading + done.writing);
    let why = if ended { "" } else { "; the context is full" };
    eprintln!("{heard:.1} s of speech in {took:.1} s, {:.1} times as fast as it is spoken{why}", heard / took);
    player.map_or(Ok(()), |player| player.finish(|| false))
}
