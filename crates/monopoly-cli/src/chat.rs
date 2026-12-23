//! `chat`: a conversation in the terminal.

use std::io::{IsTerminal, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, ensure};
use monopoly_core::chat::{Effort, Event, Media, MediaFile, Message, Role};
use monopoly_core::{Sampling, Tokenizer};
use monopoly_runtime::{
    Aloud, Answer, ChatFormat, Engine, Film, Image, ImageReader, Input, SPEECH_RATE, Sound, Tone,
};

use crate::generate::generate;
use crate::speech::{Player, write_wav};

const HELP: &str = "/new starts another conversation, /exit leaves, Ctrl+C stops an answer. End a line with \\ to go \
                    on in the next one.";
const IMAGE_HELP: &str = "/image FILE shows the model an image with your next message.";
const VIDEO_HELP: &str = "/video FILE shows the model a video with your next message.";
const SOUND_HELP: &str = "/audio FILE plays the model a sound with your next message.";
const SPEECH_HELP: &str = "/save FILE writes the last answer as it was spoken to a WAV file.";

static ANSWERING: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

pub struct Chat<'a> {
    pub model: &'a mut dyn Engine,
    pub format: &'a dyn ChatFormat,
    pub tokenizer: &'a Tokenizer,
    pub system: Option<Message>,
    pub effort: Effort,
    pub sampling: Sampling,
    /// The conversation as the model read and wrote it.
    pub read: Input,
    /// The images, sounds and videos for the next message.
    pub media: Vec<MediaFile>,
    /// The last answer was stopped in a part that has to be closed.
    pub open: bool,
    /// How answers are spoken, if they are, and what the last one sounded like.
    pub tone: Option<Tone>,
    pub said: Vec<f32>,
}

impl Chat<'_> {
    pub fn run(mut self) -> Result<()> {
        ctrlc::set_handler(|| {
            if ANSWERING.load(Ordering::SeqCst) {
                STOP.store(true, Ordering::SeqCst);
            } else {
                println!();
                std::process::exit(0);
            }
        })?;
        self.help();
        while let Some(text) = self.next_message()? {
            match text.trim() {
                "" => {}
                "/exit" | "/quit" => break,
                "/new" => self.read = Input::default(),
                command if command.starts_with("/image ") => self.add(&command["/image ".len()..], Media::Image),
                command if command.starts_with("/audio ") => self.add(&command["/audio ".len()..], Media::Sound),
                command if command.starts_with("/video ") => self.add(&command["/video ".len()..], Media::Video),
                command if command.starts_with("/save ") => self.save(command["/save ".len()..].trim()),
                command if command.starts_with('/') && !command.contains(char::is_whitespace) => self.help(),
                text => self.answer(text)?,
            }
        }
        Ok(())
    }

    /// The next message, or nothing at the end of the input. The model goes on loading while the user types.
    fn next_message(&mut self) -> Result<Option<String>> {
        let reader = std::thread::spawn(read_message);
        while !reader.is_finished() && self.model.warm()? {}
        reader.join().expect("reading a line does not panic")
    }

    fn help(&self) {
        eprintln!("{HELP}");
        if self.format.images().is_some() {
            eprintln!("{IMAGE_HELP}");
        }
        if self.format.images().is_some_and(ImageReader::films) {
            eprintln!("{VIDEO_HELP}");
        }
        if self.format.sounds().is_some() {
            eprintln!("{SOUND_HELP}");
        }
        if self.tone.is_some() {
            eprintln!("{SPEECH_HELP}");
        }
    }

    fn save(&self, path: &str) {
        if self.said.is_empty() {
            eprintln!("Nothing has been said yet. Start with --voice to hear the answers.");
        } else if let Err(e) = write_wav(Path::new(path.trim_matches('"')), &self.said) {
            eprintln!("{e:#}");
        }
    }

    /// Take a file that is shown or played to the model with the next message.
    fn add(&mut self, path: &str, kind: Media) {
        let path = path.trim().trim_matches('"');
        let readers = self.format.readers();
        let missing = match kind {
            Media::Sound if readers.sounds.is_none() => Some("play sounds to a model that can hear them"),
            Media::Image | Media::Video if readers.images.is_none() => Some("show the model images or videos"),
            _ => None,
        };
        if let Some(what) = missing {
            eprintln!("Start with --images to {what}.");
            return;
        }
        let read = || -> Result<Arc<[u8]>> {
            let file: Arc<[u8]> = std::fs::read(path)?.into();
            // so that one that is no such file is noticed now
            match kind {
                Media::Image => drop(Image::decode(&file)?),
                Media::Sound => drop(Sound::decode(&file)?),
                Media::Speech => unreachable!("answers are not read from files"),
                Media::Video => {
                    ensure!(readers.images.is_some_and(ImageReader::films), "this model does not take videos");
                    drop(Film::open(file.clone())?);
                }
            }
            Ok(file)
        };
        match read() {
            Ok(data) => self.media.push(MediaFile { at: 0, kind, data }),
            Err(e) => eprintln!("{path}: {e:#}"),
        }
    }

    fn answer(&mut self, text: &str) -> Result<()> {
        // earlier answers stay as the model wrote them, so only what is new has to be read
        let user = Message { media: std::mem::take(&mut self.media), ..Message::new(Role::User, text) };
        let next = if self.read.is_empty() {
            let messages: Vec<Message> = self.system.iter().cloned().chain([user]).collect();
            self.format.prompt(&messages, &[], self.effort)?
        } else {
            self.format.next_turn(&[user], self.effort, self.open)
        };
        let mut next = next;
        if let (Some(_), Some(speaker)) = (self.tone, self.format.speaker()) {
            speaker.open(&mut next);
        }
        let next = Input::read(&next, self.tokenizer, self.format.readers())?;
        let left = self.model.context().saturating_sub(self.read.len());
        if next.len() >= left {
            let needed = next.len();
            eprintln!("This needs {needed} tokens and the context has {left} left. /new starts another conversation.");
            return Ok(());
        }

        STOP.store(false, Ordering::SeqCst);
        ANSWERING.store(true, Ordering::SeqCst);
        self.read.extend(next);
        let result = self.write_answer();
        ANSWERING.store(false, Ordering::SeqCst);
        result
    }

    fn write_answer(&mut self) -> Result<()> {
        let mut parser = self.format.parser(&[], self.effort, false);
        let mut printer = Printer::new();
        let mut ended = false;
        let mut sampling = self.sampling.clone();
        let player = self.tone.map(|_| Player::start()).transpose()?;
        let aloud = self.tone.map(Aloud::WithText);
        self.said.clear();
        let done = loop {
            let (mut answer, mut opened) = (Answer::default(), false);
            let said = &mut self.said;
            let done = generate(self.model, &self.read, &sampling, aloud, usize::MAX, &mut |token, spoken| {
                if STOP.load(Ordering::SeqCst) {
                    return Ok(false);
                }
                if !spoken.codes.is_empty() {
                    player.iter().for_each(|player| player.play(&spoken.samples));
                    said.extend(&spoken.samples);
                    answer.speak(token, &spoken.codes);
                    return Ok(true);
                }
                for event in parser.push(token) {
                    ended |= event == Event::End;
                    printer.print(event)?;
                }
                // the next turn starts with the end of this one
                if !ended {
                    answer.write(token);
                }
                opened = self.effort == Effort::Off && parser.thinking();
                Ok(!ended && !opened)
            })?;
            self.read.extend(answer.input());
            let markers = self.format.markers();
            let close = markers.closing(false);
            if !opened || self.read.len() + close.len() >= self.model.context() {
                break done;
            }
            // models that open their reasoning themselves may do so in spite of the prompt: close it at once, for good
            for &token in &close {
                for event in parser.push(token) {
                    printer.print(event)?;
                }
            }
            self.read.extend(close.into());
            sampling.ban = markers.think;
        };
        self.open = parser.open();
        for event in parser.finish() {
            printer.print(event)?;
        }
        printer.end()?;
        let (used, context) = (self.read.len(), self.model.context());
        let speed = done.speed();
        let digits = if speed < 10.0 { 1 } else { 0 };
        let why = match () {
            () if ended => "",
            () if used >= context => "; the context is full, /new starts another conversation",
            () => "; stopped",
        };
        let heard = match self.said.len() as f64 / f64::from(SPEECH_RATE) {
            0.0 => String::new(),
            seconds => format!(", {seconds:.1} s of speech"),
        };
        eprintln!("[{} tokens, {speed:.digits$} tok/s, {used} of {context} used{heard}{why}]\n", done.tokens);
        if let Some(player) = player {
            player.finish(|| STOP.load(Ordering::SeqCst))?;
        }
        self.model.remember()
    }
}

/// The next message, or nothing at the end of the input.
fn read_message() -> Result<Option<String>> {
    let mut text = String::new();
    loop {
        eprint!("{}", if text.is_empty() { "> " } else { "  " });
        std::io::stderr().flush()?;
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let line = line.trim_end_matches(['\r', '\n']);
        match line.strip_suffix('\\') {
            Some(line) => text += &format!("{line}\n"),
            None => return Ok(Some(text + line)),
        }
    }
}

/// Writes answers, with the reasoning dimmed where the terminal can.
struct Printer {
    color: bool,
    reasoning: bool,
}

impl Printer {
    fn new() -> Self {
        Self { color: std::io::stdout().is_terminal(), reasoning: false }
    }

    fn print(&mut self, event: Event) -> Result<()> {
        match event {
            Event::Reasoning(text) => {
                if self.color && !self.reasoning {
                    print!("\x1b[2m");
                }
                self.reasoning = true;
                print!("{text}");
            }
            Event::Text(text) => {
                self.leave_reasoning();
                print!("{text}");
            }
            // it was offered no tools
            Event::Call(call) => print!("[calls {}]", call.name),
            Event::BadCall(text) => print!("[calls {text}]"),
            Event::End => {}
        }
        Ok(std::io::stdout().flush()?)
    }

    fn leave_reasoning(&mut self) {
        if std::mem::take(&mut self.reasoning) {
            print!("{}\n\n", if self.color { "\x1b[0m" } else { "" });
        }
    }

    fn end(&mut self) -> Result<()> {
        if std::mem::take(&mut self.reasoning) && self.color {
            print!("\x1b[0m");
        }
        println!();
        Ok(std::io::stdout().flush()?)
    }
}
