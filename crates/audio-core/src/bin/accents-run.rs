//! scoring helper: `accents-run <rows.f32> <rate_hz>` -- rows = raw little-endian f32, 108 per row, oldest first.
//! Prints one line per accent: `<drum> <time s> <flux> <strength>`.
use audio_core::accents::{AccentStream, ACCENTS};
use audio_core::N_BANDS;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("usage: accents-run <rows.f32> <rate_hz>");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).expect("read rows");
    let rate: f64 = a[2].parse().expect("rate");
    let mut streams: Vec<AccentStream> = ACCENTS.iter().map(|p| AccentStream::new(*p, rate)).collect();
    let mut row = [0f32; N_BANDS];
    for (k, chunk) in raw.chunks_exact(N_BANDS * 4).enumerate() {
        for (b, v) in chunk.chunks_exact(4).enumerate() {
            row[b] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
        }
        for s in streams.iter_mut() {
            if let Some(x) = s.feed(&row, k as f64 / rate) {
                println!("{:?} {:.6} {:.6} {:.4}", x.drum, x.t, x.flux, x.strength);
            }
        }
    }
}
