//! parity helper: `dp-run <odf.f64> <period>` -- raw LE f64 onset function; prints the beat rows, one per line.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).expect("read odf");
    let odf: Vec<f64> = raw.chunks_exact(8).map(|v| f64::from_le_bytes(v.try_into().unwrap())).collect();
    for b in audio_core::beat::dp_beat_track(&odf, a[2].parse().expect("period")) {
        println!("{b}");
    }
}
