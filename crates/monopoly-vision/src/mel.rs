//! Spectrograms: how strong each band of frequencies is in short pieces of a sound.

use std::f64::consts::PI;

type Complex = [f64; 2];

/// How the bands are spread over the frequencies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Scale {
    /// As in Slaney's Auditory Toolbox: even up to 1000 Hz, and each band weighs the same.
    Slaney,
    /// As in the Hidden Markov Model Toolkit, and each band has 1 in its middle.
    Htk,
}

/// What makes a row of bands from some samples.
#[derive(Clone, Debug)]
pub(crate) struct Mel {
    window: Vec<f64>,
    /// The roots of unity for the Fourier transform.
    roots: Vec<Complex>,
    /// The first frequency of each band, and the weights of those from there on.
    bands: Vec<(usize, Vec<f64>)>,
    /// Bands add up magnitudes, not energies.
    magnitudes: bool,
}

/// A Hann window of `n` values that starts again after them (`periodic`), or ends with the last.
pub(crate) fn hann(n: usize, periodic: bool) -> Vec<f64> {
    let length = if periodic { n } else { n - 1 } as f64;
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / length).cos()).collect()
}

impl Mel {
    /// The window has as many values as the transform takes.
    pub fn new(window: Vec<f64>, rate: usize, bands: usize, scale: Scale, magnitudes: bool) -> Self {
        let n = window.len();
        let roots = (0..n).map(|i| (-2.0 * PI * i as f64 / n as f64).sin_cos()).map(|(s, c)| [c, s]).collect();
        let (lin, log) = (3.0 / 200.0, 6.4f64.ln() / 27.0);
        let to_mel = |hz: f64| match scale {
            Scale::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
            Scale::Slaney if hz < 1000.0 => hz * lin,
            Scale::Slaney => 15.0 + (hz / 1000.0).ln() / log,
        };
        let to_hz = |mel: f64| match scale {
            Scale::Htk => 700.0 * (10f64.powf(mel / 2595.0) - 1.0),
            Scale::Slaney if mel < 15.0 => mel / lin,
            Scale::Slaney => 1000.0 * ((mel - 15.0) * log).exp(),
        };
        let top = to_mel(rate as f64 / 2.0);
        let edge = |i: usize| to_hz(top * i as f64 / (bands + 1) as f64);
        let step = rate as f64 / n as f64;
        let band = |m: usize| {
            let [low, middle, high] = [edge(m), edge(m + 1), edge(m + 2)];
            let factor = if scale == Scale::Slaney { 2.0 / (high - low) } else { 1.0 };
            let weight = |k: usize| {
                let hz = k as f64 * step;
                factor * ((hz - low) / (middle - low)).min((high - hz) / (high - middle)).max(0.0)
            };
            let first = (low / step).ceil() as usize;
            (first, (first..=((high / step) as usize).min(n / 2)).map(weight).collect())
        };
        Self { window, roots, bands: (0..bands).map(band).collect(), magnitudes }
    }

    /// The bands of `frames` pieces of the samples, each `hop` after the one before and as long as the window; what
    /// is past the end is silence. `change` is what is taken of a band's strength.
    pub fn rows(&self, samples: &[f32], hop: usize, frames: usize, change: impl Fn(f64) -> f32 + Sync) -> Vec<f32> {
        let bands = self.bands.len();
        let mut out = vec![0f32; frames * bands];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let part = frames.div_ceil(threads).max(64);
        std::thread::scope(|scope| {
            for (i, out) in out.chunks_mut(part * bands).enumerate() {
                let change = &change;
                scope.spawn(move || {
                    for (j, row) in out.chunks_exact_mut(bands).enumerate() {
                        let samples = samples.get((i * part + j) * hop..).unwrap_or(&[]);
                        self.row(samples, row, change);
                    }
                });
            }
        });
        out
    }

    fn row(&self, samples: &[f32], out: &mut [f32], change: impl Fn(f64) -> f32) {
        let n = self.window.len();
        let mut values = vec![[0.0; 2]; n];
        for ((value, w), &v) in values.iter_mut().zip(&self.window).zip(samples) {
            value[0] = w * f64::from(v);
        }
        let mut spectrum = vec![[0.0; 2]; n];
        transform(&values, 1, &mut spectrum, &self.roots);
        let strength = |[re, im]: Complex| {
            let energy = re * re + im * im;
            if self.magnitudes { energy.sqrt() } else { energy }
        };
        let strengths: Vec<f64> = spectrum[..=n / 2].iter().map(|&v| strength(v)).collect();
        for (out, (first, weights)) in out.iter_mut().zip(&self.bands) {
            let of_band = strengths.iter().skip(*first).zip(weights);
            *out = change(of_band.map(|(v, w)| v * w).sum());
        }
    }
}

/// The Fourier transform of every `step`th value: those of its parts, one for each remainder by the smallest prime
/// factor, put together.
fn transform(values: &[Complex], step: usize, out: &mut [Complex], roots: &[Complex]) {
    let n = out.len();
    if n == 1 {
        out[0] = values[0];
        return;
    }
    let parts = (2..).find(|p| n.is_multiple_of(*p)).expect("n divides itself");
    let m = n / parts;
    for (r, out) in out.chunks_exact_mut(m).enumerate() {
        transform(&values[r * step..], step * parts, out, roots);
    }
    let times = |a: Complex, b: Complex| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let mut from = vec![[0.0; 2]; parts];
    for k in 0..m {
        for (r, v) in from.iter_mut().enumerate() {
            *v = out[r * m + k];
        }
        for q in 0..parts {
            let at = k + q * m;
            out[at] = from.iter().enumerate().fold([0.0; 2], |sum, (r, &v)| {
                let v = times(v, roots[r * at * step % roots.len()]);
                [sum[0] + v[0], sum[1] + v[1]]
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms() {
        for n in [400, 512, 15] {
            let values: Vec<Complex> = (0..n).map(|i| [((i * i) % 17) as f64 - 8.0, 0.0]).collect();
            let roots: Vec<Complex> =
                (0..n).map(|i| (-2.0 * PI * i as f64 / n as f64).sin_cos()).map(|(s, c)| [c, s]).collect();
            let mut out = vec![[0.0; 2]; n];
            transform(&values, 1, &mut out, &roots);
            for (k, got) in out.iter().enumerate().step_by(7) {
                let want = values.iter().enumerate().fold([0.0; 2], |sum: Complex, (i, v)| {
                    let root = roots[i * k % n];
                    [sum[0] + v[0] * root[0], sum[1] + v[0] * root[1]]
                });
                assert!((got[0] - want[0]).abs() + (got[1] - want[1]).abs() < 1e-8, "{n}, {k}: {got:?}, {want:?}");
            }
        }
    }

    #[test]
    fn bands() {
        let tone: Vec<f32> = (0..16000).map(|i| (2.0 * PI * 1000.0 * i as f64 / 16000.0).sin() as f32).collect();
        for (scale, n) in [(Scale::Slaney, 400), (Scale::Htk, 512)] {
            let mel = Mel::new(hann(n, true), 16000, 128, scale, false);
            let rows = mel.rows(&tone, 160, 90, |v| v as f32);
            let strongest = |row: &[f32]| (0..128).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
            // the band whose middle is next to 1000 Hz
            let want = if scale == Scale::Slaney { 42 } else { 44 };
            let got: Vec<usize> = rows.chunks(128).map(strongest).collect();
            assert!(got.iter().all(|&b| usize::abs_diff(b, want) <= 2), "{scale:?}: {got:?}");
        }
        // past the end there is silence
        let mel = Mel::new(hann(400, false), 16000, 80, Scale::Slaney, true);
        assert!(mel.rows(&tone[..400], 160, 4, |v| v as f32)[3 * 80..].iter().all(|&v| v == 0.0));
    }
}
