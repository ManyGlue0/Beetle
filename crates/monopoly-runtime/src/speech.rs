//! Speech: what a model says aloud. It is written frame by frame between or after the tokens of an answer, and stays in
//! the conversation as the codes of those frames.

use std::io::{ErrorKind, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::chat::Prompt;

use crate::image::{Input, Parts, Placed, Prepared};

/// Samples of speech per second.
pub const SPEECH_RATE: u32 = 24000;

/// How the codes of speech are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    pub temperature: f32,
    /// Only so many of the best codes can be chosen; 0: all.
    pub top_k: u32,
    /// What codes of the last `window` frames are made less likely by; 1: nothing.
    pub penalty: f32,
    pub window: u32,
    pub seed: u64,
}

/// How an answer is spoken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aloud {
    /// Nothing but speech, right from the start.
    Only(Tone),
    /// Text and its speech in turns.
    WithText(Tone),
}

impl Aloud {
    pub fn tone(&self) -> &Tone {
        let (Self::Only(tone) | Self::WithText(tone)) = self;
        tone
    }
}

/// Speech that is new.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spoken {
    pub samples: Vec<f32>,
    /// The codes of its frames, one frame after the other.
    pub codes: Vec<u16>,
    /// The model has said everything.
    pub ended: bool,
}

/// How a model is asked to speak.
pub trait Speaker: Send + Sync {
    fn voices(&self) -> &[&str];

    /// The languages it can speak on demand; none if it only knows one.
    fn languages(&self) -> &[&str];

    /// What makes it read a text aloud.
    fn say(&self, text: &str, voice: Option<&str>, language: Option<&str>) -> Result<Prompt>;

    /// What the system message of a conversation has to say, given what it says already.
    fn system(&self, voice: Option<&str>, language: Option<&str>, text: &str) -> Result<String>;

    /// What comes after the prompt for an answer that is spoken and written.
    fn open(&self, prompt: &mut Prompt);

    /// How it sounds best when it reads aloud, and in a conversation.
    fn tones(&self) -> [Tone; 2];
}

/// The hash of speech with these codes after others that have the hash `before`; 0 for none.
pub fn speech_hash(before: u64, codes: &[u16]) -> u64 {
    // FNV-1a
    codes.iter().fold(before ^ 0xCBF2_9CE4_8422_2325, |hash, &code| {
        (hash ^ u64::from(code)).wrapping_mul(0x100_0000_01B3)
    }) ^ 0xCBF2_9CE4_8422_2325
}

/// An answer as the model wrote it, with the speech in it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    tokens: Vec<u32>,
    /// Where speech is: the number of tokens before it and its codes. A frame counts as a token.
    speech: Vec<(usize, Vec<u16>)>,
    /// Codes of a frame.
    codebooks: usize,
}

impl Answer {
    pub fn is_spoken(&self) -> bool {
        !self.speech.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn write(&mut self, token: u32) {
        self.tokens.push(token);
    }

    /// Add a frame, for which the model has written `token`.
    pub fn speak(&mut self, token: u32, codes: &[u16]) {
        let at = self.tokens.len();
        self.codebooks = codes.len();
        self.tokens.push(token);
        match self.speech.last_mut() {
            Some((first, all)) if *first + all.len() / codes.len() == at => all.extend(codes),
            _ => self.speech.push((at, codes.to_vec())),
        }
    }

    pub fn input(&self) -> Input {
        let placed = |(first, codes): &(usize, Vec<u16>)| {
            Placed { first: *first, image: Arc::new(prepared(codes, self.codebooks)) }
        };
        Input { tokens: self.tokens.clone(), images: self.speech.iter().map(placed).collect() }
    }

    /// The answer as a file in a message (`Media::Speech`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let numbers = [self.codebooks, self.tokens.len()].map(|n| n as u32);
        let mut bytes: Vec<u8> = numbers.iter().chain(&self.tokens).flat_map(|n| n.to_le_bytes()).collect();
        for (first, codes) in &self.speech {
            bytes.extend([*first as u32, codes.len() as u32].iter().flat_map(|n| n.to_le_bytes()));
            bytes.extend(codes.iter().flat_map(|c| c.to_le_bytes()));
        }
        bytes
    }

    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self> {
        fn cut<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
            bytes.split_off(..n).context("speech that is cut off")
        }
        let number = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("four bytes"));
        let (codebooks, n) = (number(cut(&mut bytes, 4)?) as usize, number(cut(&mut bytes, 4)?) as usize);
        let tokens: Vec<u32> = cut(&mut bytes, n.saturating_mul(4))?.chunks_exact(4).map(number).collect();
        let mut speech = Vec::new();
        let mut end = 0;
        while !bytes.is_empty() {
            let (first, codes) = (number(cut(&mut bytes, 4)?) as usize, number(cut(&mut bytes, 4)?) as usize);
            let codes = cut(&mut bytes, codes * 2)?.chunks_exact(2);
            let codes: Vec<u16> = codes.map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let whole = codebooks > 0 && !codes.is_empty() && codes.len().is_multiple_of(codebooks);
            ensure!(whole && first >= end, "speech with parts of frames");
            end = first + codes.len() / codebooks;
            speech.push((first, codes));
        }
        ensure!(end <= tokens.len(), "speech after the end of an answer");
        Ok(Self { tokens, speech, codebooks })
    }

    /// As what takes the place of one token in a prompt.
    pub(crate) fn parts(self) -> Parts {
        let mut done = 0;
        let mut parts = Vec::with_capacity(self.speech.len());
        for (first, codes) in &self.speech {
            parts.push((self.tokens[done..*first].to_vec(), prepared(codes, self.codebooks)));
            done = first + codes.len() / self.codebooks;
        }
        Parts { parts, after: self.tokens[done..].to_vec() }
    }
}

fn prepared(codes: &[u16], codebooks: usize) -> Prepared {
    Prepared {
        columns: codes.len() / codebooks,
        rows: 1,
        sound: true,
        codes: codes.to_vec(),
        hash: speech_hash(0, codes),
        ..Prepared::default()
    }
}

/// Sound as a WAV file with 16 bits per sample. Without a length it is for a stream whose end is not known.
pub fn wav_header(samples: Option<usize>) -> Vec<u8> {
    let bytes = samples.map_or(u32::MAX - 36, |n| (n * 2).min(u32::MAX as usize - 36) as u32);
    let mut out = Vec::with_capacity(44);
    out.extend(b"RIFF");
    out.extend((bytes + 36).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    // plain numbers, one channel
    out.extend([1u16, 1].iter().flat_map(|n| n.to_le_bytes()));
    out.extend([SPEECH_RATE, SPEECH_RATE * 2].iter().flat_map(|n| n.to_le_bytes()));
    out.extend([2u16, 16].iter().flat_map(|n| n.to_le_bytes()));
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    out
}

/// Samples as numbers of 16 bits.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// Speech as a file of another kind, which FFmpeg makes: mp3, opus, aac or flac.
pub fn encode_speech(samples: &[f32], kind: &str) -> Result<Vec<u8>> {
    // the names of the containers
    let container = match kind {
        "opus" => "ogg",
        "aac" => "adts",
        other => other,
    };
    let codec: &[&str] = match kind {
        "opus" => &["-c:a", "libopus"],
        "mp3" => &["-b:a", "96k"],
        _ => &[],
    };
    let rate = SPEECH_RATE.to_string();
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-v", "error", "-f", "s16le", "-ar", &rate, "-ac", "1", "-i", "pipe:0"]);
    command.args(codec).args(["-f", container, "pipe:1"]);
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match command.spawn() {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            bail!("for speech as {kind} FFmpeg has to be installed on the machine of the model; wav needs nothing")
        }
        child => child.context("starting ffmpeg")?,
    };
    let (mut to, bytes) = (child.stdin.take().context("no pipe")?, pcm16(samples));
    let feeder = std::thread::spawn(move || drop(to.write_all(&bytes)));
    let done = child.wait_with_output()?;
    let _ = feeder.join();
    let said = String::from_utf8_lossy(&done.stderr);
    ensure!(done.status.success(), "ffmpeg: {}", said.lines().last().unwrap_or("it failed"));
    Ok(done.stdout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sound;

    #[test]
    fn answers() {
        let mut answer = Answer::default();
        answer.write(5);
        for i in 0..3 {
            answer.speak(9, &[i, 7]);
        }
        answer.write(6);
        answer.speak(9, &[8, 8]);
        assert_eq!((answer.len(), answer.speech.len()), (6, 2));
        let input = answer.input();
        assert_eq!(input.tokens, [5, 9, 9, 9, 6, 9]);
        let spans: Vec<_> = input.spans().map(|s| (s.first, s.end(), s.hash)).collect();
        // the hash grows with the frames
        let hash = speech_hash(speech_hash(0, &[0, 7]), &[1, 7, 2, 7]);
        assert_eq!(spans, [(1, 4, hash), (5, 6, speech_hash(0, &[8, 8]))]);

        let bytes = answer.to_bytes();
        assert_eq!(Answer::from_bytes(&bytes).unwrap(), answer);
        assert!((0..bytes.len()).all(|n| Answer::from_bytes(&bytes[..n]).is_err() || n == 8 + 24 || n == 8 + 24 + 20));
        let parts = answer.parts();
        assert_eq!((parts.parts.len(), parts.parts[1].0.as_slice(), parts.after.len()), (2, &[6][..], 0));
    }

    #[test]
    fn files() {
        let samples = [0.0, 0.5, -1.0, 2.0];
        let file = [wav_header(Some(4)), pcm16(&samples)].concat();
        assert_eq!((file.len(), &file[4..8]), (52, &44u32.to_le_bytes()[..]));
        assert!(Sound::decode(&file).is_ok());
    }
}
