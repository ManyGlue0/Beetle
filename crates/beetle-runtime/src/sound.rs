//! Sound in prompts.

use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash as _, Hasher as _};

use anyhow::{Context, Result, ensure};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::probe::Hint;

use crate::Prepared;

/// Longest sound that is taken, in seconds.
const LONGEST: usize = 3 * 3600;

/// A recording: one channel, `Sound::RATE` samples a second, from -1 to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    pub samples: Vec<f32>,
}

impl Sound {
    /// What all encoders take.
    pub const RATE: usize = 16000;

    /// Decode a WAV, MP3, FLAC, Ogg Vorbis or AAC file. Several channels become their mean.
    pub fn decode(file: &[u8]) -> Result<Self> {
        let source = MediaSourceStream::new(Box::new(std::io::Cursor::new(file.to_vec())), Default::default());
        // without the silence that MP3 and others add at the ends
        let options = FormatOptions { enable_gapless: true, ..Default::default() };
        let probed = symphonia::default::get_probe()
            .format(&Hint::new(), source, &options, &Default::default())
            .context("reading a sound file; WAV, MP3, FLAC, Ogg Vorbis and AAC are known")?;
        let mut file = probed.format;
        let track = file.default_track().context("a sound file without a track")?;
        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &Default::default())
            .context("a sound file in a format that is not known")?;
        let (id, mut rate, mut samples) = (track.id, 0, Vec::new());
        loop {
            let packet = match file.next_packet() {
                Ok(packet) => packet,
                // the end of the file, which some formats only notice so
                Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(Error::ResetRequired) => break,
                Err(e) => return Err(e).context("reading a sound file"),
            };
            if packet.track_id() != id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(decoded) => decoded,
                // a damaged packet, such as the first of a file that was cut out of a stream
                Err(Error::DecodeError(_)) => continue,
                Err(e) => return Err(e).context("decoding a sound file"),
            };
            let spec = *decoded.spec();
            ensure!(rate == 0 || rate == spec.rate, "a sound file that changes its sample rate");
            rate = spec.rate;
            let channels = spec.channels.count().max(1);
            let mut values = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            values.copy_interleaved_ref(decoded);
            let mean = |frame: &[f32]| frame.iter().sum::<f32>() / channels as f32;
            samples.extend(values.samples().chunks_exact(channels).map(mean));
            ensure!(samples.len() / rate as usize <= LONGEST, "a sound of more than {} hours", LONGEST / 3600);
        }
        ensure!(!samples.is_empty(), "an empty sound file");
        Ok(Self { samples: resampled(samples, rate as usize, Self::RATE) })
    }

    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / Self::RATE as f64
    }

    /// A number that differs for different sounds.
    pub fn hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.samples.len().hash(&mut hasher);
        self.samples.iter().for_each(|v| v.to_bits().hash(&mut hasher));
        hasher.finish()
    }
}

/// The part of a model's sound encoder that needs no GPU.
pub trait SoundReader: Send + Sync {
    /// The token that stands for a sound in a prompt.
    fn placeholder(&self) -> u32;

    /// What stands for a sound in a prompt: its parts, one after the other.
    fn parts(&self, sound: &Sound) -> Vec<Prepared>;
}

/// Samples at another rate, without the frequencies that it cannot have: a sinc under a Kaiser window, which reaches
/// over 32 samples of the lower rate to each side.
fn resampled(samples: Vec<f32>, from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return samples;
    }
    const REACH: f64 = 32.0;
    const BETA: f64 = 9.0;
    let common = gcd(from, to);
    // output i is at i * step / phases among the samples
    let (step, phases) = (from / common, to / common);
    // a little below half of the lower rate, where the window's slope ends
    let cutoff = 0.94 * (to as f64 / from as f64).min(1.0);
    let reach = REACH / cutoff;
    let window = |x: f64| if x.abs() < 1.0 { bessel(BETA * (1.0 - x * x).sqrt()) / bessel(BETA) } else { 0.0 };
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
    let half = reach.ceil() as isize;
    let weights: Vec<Vec<f32>> = (0..phases)
        .map(|phase| {
            let at = phase as f64 / phases as f64;
            let taps = (-half..=half + 1).map(|k| k as f64 - at);
            let taps: Vec<f64> = taps.map(|x| sinc(x * cutoff) * window(x / reach)).collect();
            let sum: f64 = taps.iter().sum();
            taps.iter().map(|v| (v / sum) as f32).collect()
        })
        .collect();
    let n = (samples.len() * phases).div_ceil(step);
    let value = |i: usize| {
        let (at, weights) = ((i * step / phases) as isize, &weights[i * step % phases]);
        let first = at - half;
        let skip = (-first).max(0) as usize;
        let taken = samples.get((first + skip as isize) as usize..).unwrap_or(&[]);
        weights.iter().skip(skip).zip(taken).map(|(w, v)| w * v).sum()
    };
    (0..n).map(value).collect()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The modified Bessel function of the first kind and order 0.
fn bessel(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut file = b"RIFF".to_vec();
        file.extend((36 + bytes.len() as u32).to_le_bytes());
        file.extend(b"WAVEfmt \x10\0\0\0\x01\0");
        file.extend(channels.to_le_bytes());
        file.extend(rate.to_le_bytes());
        file.extend((rate * 2 * u32::from(channels)).to_le_bytes());
        file.extend((2 * channels).to_le_bytes());
        file.extend(b"\x10\0data");
        file.extend((bytes.len() as u32).to_le_bytes());
        file.extend(bytes);
        file
    }

    #[test]
    fn files() {
        let sound = Sound::decode(&wav(16000, 2, &[16384, 0, -32768, -32768, 100, -100])).unwrap();
        assert_eq!(sound.samples, [0.25, -1.0, 0.0]);
        assert!(Sound::decode(b"not a sound").is_err() && Sound::decode(b"").is_err());
        assert!(Sound::decode(&wav(16000, 1, &[])).is_err());
        assert_ne!(sound.hash(), Sound { samples: vec![0.25, -1.0, 0.5] }.hash());
    }

    #[test]
    fn rates() {
        let tone = |rate: usize, hz: f64, n: usize| -> Vec<f32> {
            (0..n).map(|i| (2.0 * PI * hz * i as f64 / rate as f64).sin() as f32).collect()
        };
        for rate in [8000, 11025, 24000, 44100, 48000] {
            // a tone that both rates have stays, and one that the lower rate cannot have goes
            let heard = resampled(tone(rate, 440.0, rate), rate, 16000);
            assert_eq!(heard.len(), 16000);
            let want = tone(16000, 440.0, 16000);
            let most = (200..15800).map(|i| (heard[i] - want[i]).abs()).fold(0.0, f32::max);
            assert!(most < 1e-3, "{rate}: {most}");
            if rate > 20000 {
                let gone = resampled(tone(rate, 9500.0, rate), rate, 16000);
                let most = gone[200..15800].iter().fold(0.0, |m: f32, v| m.max(v.abs()));
                assert!(most < 1e-3, "{rate}: {most} is left");
            }
        }
    }
}
