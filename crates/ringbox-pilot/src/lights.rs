//! The show lighting: the star's colour PULSES on the music's hits; shipP carries its own lights in a contrasting colour.
use crate::model::V3;

pub const PULSE_TAU: f64 = 0.25;
pub const SHIP_RANGE: f64 = 0.6;
const PALETTE: [V3; 3] = [[1.0, 0.25, 0.85], [0.25, 0.85, 1.0], [1.0, 0.80, 0.25]];

#[derive(Clone, Copy, Debug, Default)]
pub struct LightOut {
    pub pulse: f64,
    pub ship: f64,
    pub star_col: V3,
    pub ship_col: V3,
    pub ship_p: V3,
}

#[derive(Default)]
pub struct Lights {
    fired: Vec<(f64, f64)>,
    idx: usize,
}

/// the ship lights' colour for a star mode (0 white/blue, 1 orange, 2 red, 3+ skins)
pub fn ship_col(star_mode: i64) -> V3 {
    match star_mode { 0 => [1.0, 0.62, 0.22], 1 => [0.30, 0.85, 1.0], 2 => [0.30, 1.0, 0.78], _ => [0.40, 0.90, 1.0] }
}

impl Lights {
    pub fn update(&mut self, now: f64, fired: &[(f64, f64)], ship: Option<V3>, star_mode: i64) -> LightOut {
        for f in fired {
            self.fired.push(*f);
            self.idx += 1;
        }
        self.fired.retain(|(t, _)| now - t < 6.0 * PULSE_TAU);
        let mut p: f64 = 0.0;
        for (t, w) in &self.fired {
            let wn = (w / 0.25).clamp(0.35, 1.0);
            p += wn * (-(now - t).max(0.0) / PULSE_TAU).exp();
        }
        LightOut {
            pulse: p.min(1.0),
            ship: if ship.is_some() { 1.0 } else { 0.0 },
            star_col: PALETTE[self.idx % PALETTE.len()],
            ship_col: ship_col(star_mode),
            ship_p: ship.unwrap_or([0.0; 3]),
        }
    }
}
