//! What a feed-forward block does between its products: a function of the hidden values, which are then rounded to q8.

/// What a block does with g = gate(x) and u = up(x), before the result is quantized to q8 for down.
#[derive(Clone, Copy, Debug)]
pub enum Gating {
    /// silu(g) * u, with a scale for every 32 values.
    Silu,
    /// The same with gelu(g), as tanh approximates it.
    Gelu,
    /// sigmoid(g) * soft(g, `gate`) * soft(u, `up`) with soft(v, m) = m * tanh(v / m), with a scale for every 16
    /// values.
    Soft { gate: f32, up: f32 },
    /// max(soft(u, `limit`), 0)^2, without a gate, with a scale for every 32 values.
    Square { limit: f32 },
}

impl Gating {
    /// Whether it reads a gate.
    pub fn is_gated(self) -> bool {
        !matches!(self, Self::Square { .. })
    }

    /// Values with a scale of their own, at most 32.
    pub(crate) fn group(self) -> usize {
        match self {
            Self::Silu | Self::Gelu | Self::Square { .. } => 32,
            Self::Soft { .. } => 16,
        }
    }

    /// The hidden values from `g`, which is only read if there is a gate, and `u`, where they are written.
    pub(crate) fn hidden(self, g: &[f32], u: &mut [f32]) {
        assert!(!self.is_gated() || g.len() == u.len());
        #[cfg(target_arch = "x86_64")]
        if crate::has_avx2() {
            // SAFETY: the CPU has the instructions
            return unsafe { avx2::hidden(self, g, u) };
        }
        hidden(self, g, u);
    }

    /// Write a group of hidden values as q8, rounded like the GPU does it, and return their scale.
    pub(crate) fn quantize(self, values: &[f32], out: &mut [i8]) -> f32 {
        assert_eq!(values.len(), out.len());
        #[cfg(target_arch = "x86_64")]
        if crate::has_avx2() {
            // SAFETY: the CPU has the instructions
            return unsafe { avx2::quantize(self, values, out) };
        }
        quantize(self, values, out)
    }
}

/// The same code, compiled for AVX2.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Gating;

    #[target_feature(enable = "avx2,fma")]
    pub fn hidden(gating: Gating, g: &[f32], u: &mut [f32]) {
        super::hidden(gating, g, u);
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn quantize(gating: Gating, values: &[f32], out: &mut [i8]) -> f32 {
        super::quantize(gating, values, out)
    }
}

#[inline(always)]
fn hidden(gating: Gating, g: &[f32], u: &mut [f32]) {
    let both = u.iter_mut().zip(g);
    match gating {
        Gating::Silu => both.for_each(|(u, g)| *u *= g / (2.0 + exp_m1(-g))),
        Gating::Gelu => {
            both.for_each(|(u, g)| *u *= 0.5 * g * (1.0 + tanh(0.797_884_6 * g * (1.0 + 0.044715 * g * g))));
        }
        Gating::Soft { gate, up } => {
            both.for_each(|(u, g)| *u = gate * tanh(g / gate) / (2.0 + exp_m1(-g)) * (up * tanh(*u / up)));
        }
        Gating::Square { limit } => u.iter_mut().for_each(|u| {
            let v = limit * tanh(*u / limit);
            let v = if v > 0.0 { v } else { 0.0 };
            *u = v * v;
        }),
    }
}

#[inline(always)]
fn quantize(gating: Gating, values: &[f32], out: &mut [i8]) -> f32 {
    // the largest of every eighth value, and then of those
    let larger = |a: f32, b: f32| if a > b { a } else { b };
    let mut most = [0f32; 8];
    for eight in values.chunks_exact(8) {
        most.iter_mut().zip(eight).for_each(|(m, v)| *m = larger(v.abs(), *m));
    }
    let rest = values.chunks_exact(8).remainder();
    let most = most.iter().chain(rest).fold(0f32, |m, v| larger(v.abs(), m));
    let scale = most / 127.0;
    if scale == 0.0 {
        out.fill(0);
        return scale;
    }
    // SAFETY: no value is larger than the one that becomes 127, and none of them is NaN
    let whole = |v: f32| unsafe { v.to_int_unchecked::<i32>() as i8 };
    let to = out.iter_mut().zip(values);
    match gating {
        Gating::Silu | Gating::Gelu | Gating::Square { .. } => to.for_each(|(q, v)| *q = whole((v / scale).round())),
        Gating::Soft { .. } => to.for_each(|(q, v)| *q = whole((v * (127.0 / most)).round_ties_even())),
    }
    scale
}

/// e^x - 1, precise also near 0, without a call or a branch so that a loop of it takes eight values at a time.
#[inline(always)]
fn exp_m1(x: f32) -> f32 {
    /// Adding it leaves a number near 0 rounded in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 87.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let terms = 1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0));
    let p = r + r * r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * terms)));
    let power = f32::from_bits(shifted.to_bits().wrapping_add(127) << 23);
    power * p + (power - 1.0)
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let e = exp_m1(2.0 * x.clamp(-20.0, 20.0));
    e / (e + 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_without_calls() {
        for i in -4000..4000 {
            let x = i as f32 * 0.011;
            for x in [x, x * 1e-4] {
                let [near, exact] = [exp_m1(x), x.exp_m1()];
                assert!((near - exact).abs() <= 4e-7 * exact.abs(), "e^{x} - 1: {near}, not {exact}");
                let [near, exact] = [tanh(x), x.tanh()];
                assert!((near - exact).abs() <= 4e-7 * exact.abs(), "tanh {x}: {near}, not {exact}");
            }
        }
        assert_eq!([exp_m1(0.0), tanh(0.0), tanh(1e9), tanh(-1e9)], [0.0, 0.0, 1.0, -1.0]);
    }

    #[test]
    fn rounded_to_q8() {
        let values: Vec<f32> = (0..32).map(|i| (i * 37 % 64) as f32 - 31.5).collect();
        for (gating, round) in
            [(Gating::Silu, f32::round as fn(f32) -> f32), (Gating::Soft { gate: 1.0, up: 1.0 }, f32::round_ties_even)]
        {
            let values = &values[..gating.group()];
            let most = values.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (mut got, mut plain) = (vec![0i8; values.len()], vec![0i8; values.len()]);
            assert_eq!(gating.quantize(values, &mut got), most / 127.0);
            assert_eq!(quantize(gating, values, &mut plain), most / 127.0);
            let right = |(q, v): (&i8, &f32)| f32::from(*q) == round(v * (127.0 / most));
            assert!(got.iter().zip(values).all(right) && got == plain, "{gating:?}: {got:?}");
            assert_eq!(gating.quantize(&vec![0.0; values.len()], &mut got), 0.0);
            assert!(got.iter().all(|&q| q == 0));
        }
    }
}
