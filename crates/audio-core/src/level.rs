//! The level scale every row in this crate uses: 0..1 = -60..0 dB (the desktop tap's norm_db). The phone host
//! converts JDSP's linear band values with `to_norm_db` (ShaderEditor's own Java clock used -90..0 dB; not here).

pub const FLOOR_DB: f64 = -60.0;

/// level 0..1 -> linear magnitude.
pub fn to_linear(x: f64) -> f64 {
    10f64.powf(3.0 * (x - 1.0))
}

/// linear magnitude -> level 0..1 (with the tap's 1e-9 guard, so a round trip is a no-op).
pub fn to_norm_db(m: f64) -> f64 {
    let db = 20.0 * (m + 1e-9).log10();
    ((db - FLOOR_DB) / (0.0 - FLOOR_DB)).clamp(0.0, 1.0)
}

pub fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
