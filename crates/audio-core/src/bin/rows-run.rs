//! parity helper: `rows-run <rows.f32> <rate_hz>` -- the light split (no accents: drums row off) + held tones on raw
//! LE f32 rows (108 per row). Per row: bass max, tonal max, sum of tonal, sum of onset, sum of resid, held, pitch.
use audio_core::{held::HeldTone, rows::LightSplit, N_BANDS};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).expect("read rows");
    let rate: f64 = a[2].parse().expect("rate");
    let (mut split, mut held) = (LightSplit::new(), HeldTone::new());
    let mut row = [0f32; N_BANDS];
    let mut out = String::new();
    for (k, chunk) in raw.chunks_exact(N_BANDS * 4).enumerate() {
        for (b, v) in chunk.chunks_exact(4).enumerate() {
            row[b] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
        }
        let t = k as f64 / rate;
        let o = split.step(&row, t, [None; 3]);
        let s = |r: &[f32; N_BANDS]| r.iter().map(|v| *v as f64).sum::<f64>();
        let (h, p) = held.update(&o.tonal, t);
        out.push_str(&format!("{:.9e} {:.9e} {:.9e} {:.9e} {:.9e} {:.9e} {:.9e}\n", o.stem_bass, o.stem_tonal, s(&o.tonal), s(&o.onset), s(&o.resid), h, p));
    }
    print!("{out}");
}
