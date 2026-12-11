//! The band filter bank as a model (shader-backdrop band_filters.py, itself the mirror of EasyEffects'
//! shader_bands.cpp): one Butterworth bandpass per band, -3 dB at +-1/2 semitone around 27.5 * 2^(b/12) Hz, order
//! per octave from the host's config. From it: each band's group delay (to line the bands up with what is heard) and
//! its exact leak onto neighbouring notes (for the note cleanup).
use std::f64::consts::PI;

pub const FS_DEFAULT: f64 = 48000.0;
/// Butterworth order per octave (10 octaves, octave 0 = A0..G#1)
pub const DEFAULT_ORDERS: [u8; 10] = [2, 2, 2, 3, 3, 4, 4, 4, 4, 4];
/// semitones of leak modelled each side
pub const LEAK_K: usize = 12;

#[derive(Clone, Copy)]
struct C {
    re: f64,
    im: f64,
}
impl C {
    fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    fn div(self, o: C) -> C {
        let d = o.re * o.re + o.im * o.im;
        C::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
    fn scale(self, k: f64) -> C {
        C::new(self.re * k, self.im * k)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn sqrt(self) -> C {
        let r = self.abs();
        C::new(((r + self.re) / 2.0).max(0.0).sqrt(), ((r - self.re) / 2.0).max(0.0).sqrt().copysign(if self.im == 0.0 { 1.0 } else { self.im }))
    }
    fn cis(a: f64) -> C {
        C::new(a.cos(), a.sin())
    }
}

pub fn centre_hz(b: usize) -> f64 {
    27.5 * 2f64.powf(b as f64 / 12.0)
}

pub fn band_order(b: usize, orders: &[u8; 10]) -> usize {
    orders[(b / 12).min(9)] as usize
}

/// biquads [b0, b1, b2, 1, a1, a2] for band b, or None above Nyquist.
pub fn design(b: usize, order: usize, fs: f64) -> Option<Vec<[f64; 6]>> {
    let r = 2f64.powf(1.0 / 12.0);
    let f0 = centre_hz(b);
    let (flo, fhi) = (f0 / r.sqrt(), f0 * r.sqrt());
    if fhi >= 0.49 * fs {
        return None;
    }
    let wlo = 2.0 * fs * (PI * flo / fs).tan(); // prewarped analog edges
    let whi = 2.0 * fs * (PI * fhi / fs).tan();
    let w0 = (wlo * whi).sqrt();
    let bw = whi - wlo;
    let mut sos: Vec<[f64; 6]> = Vec::new();
    for k in 0..order {
        // the lowpass prototype's poles (left half plane) -> bandpass: s^2 - p bw s + w0^2 = 0, keep Im > 0
        let p = C::cis(PI * (2 * k + order + 1) as f64 / (2 * order) as f64).scale(bw);
        let disc = p.mul(p).sub(C::new(4.0 * w0 * w0, 0.0)).sqrt();
        for s in [p.add(disc).scale(0.5), p.sub(disc).scale(0.5)] {
            if s.im <= 0.0 {
                continue;
            }
            let z = C::new(2.0 * fs, 0.0).add(s).div(C::new(2.0 * fs, 0.0).sub(s)); // bilinear
            sos.push([1.0, 0.0, -1.0, 1.0, -2.0 * z.re, z.abs() * z.abs()]);
        }
    }
    sos.truncate(order);
    // 0 dB at the band centre
    let h = response(&sos, f0, fs).abs();
    for c in sos[0].iter_mut().take(3) {
        *c /= h;
    }
    Some(sos)
}

fn response(sos: &[[f64; 6]], f: f64, fs: f64) -> C {
    let zc = C::cis(-2.0 * PI * f / fs);
    let zc2 = zc.mul(zc);
    let mut h = C::new(1.0, 0.0);
    for s in sos {
        let num = C::new(s[0], 0.0).add(zc.scale(s[1])).add(zc2.scale(s[2]));
        let den = C::new(s[3], 0.0).add(zc.scale(s[4])).add(zc2.scale(s[5]));
        h = h.mul(num.div(den));
    }
    h
}

/// power response at f
pub fn response_pow(sos: &[[f64; 6]], f: f64, fs: f64) -> f64 {
    let a = response(sos, f, fs).abs();
    a * a
}

/// group delay at f, seconds (from the phase slope)
pub fn group_delay_s(sos: &[[f64; 6]], f: f64, fs: f64) -> f64 {
    let df = 0.01;
    let ph = |ff: f64| {
        let h = response(sos, ff, fs);
        h.im.atan2(h.re)
    };
    let d = ph(f + df) - ph(f - df);
    let dphi = d.sin().atan2(d.cos());
    -dphi / (2.0 * PI * 2.0 * df)
}

/// per band: how much later its value for a heard moment is published, seconds.
pub fn delays_s(n_bands: usize, orders: &[u8; 10], fs: f64) -> Vec<f64> {
    (0..n_bands).map(|b| design(b, band_order(b, orders), fs).map(|d| group_delay_s(&d, centre_hz(b), fs)).unwrap_or(0.0)).collect()
}

/// [b][j + LEAK_K] = the power band b passes for a tone at note b + j (j = -LEAK_K..LEAK_K).
pub fn leak_matrix(n_bands: usize, orders: &[u8; 10], fs: f64) -> Vec<[f64; 2 * LEAK_K + 1]> {
    (0..n_bands)
        .map(|b| {
            let mut m = [0.0; 2 * LEAK_K + 1];
            if let Some(d) = design(b, band_order(b, orders), fs) {
                for (j, v) in m.iter_mut().enumerate() {
                    *v = response_pow(&d, 27.5 * 2f64.powf((b as f64 + j as f64 - LEAK_K as f64) / 12.0), fs);
                }
            }
            m
        })
        .collect()
}
