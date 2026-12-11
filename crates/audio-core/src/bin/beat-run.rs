//! parity / scoring helper: `beat-run <rows.f32> <rate_hz> [script]` -- rows = raw LE f32, 108 per row.
//! script = comma list of `<row>:onset:<strength>:<ago_s>`, `<row>:ref:<phase>:<tbeat>`, `<row>:unref` applied before
//! that row's update. Runs the Java original's order of steps (parity); BEAT_FIXED=1 = the fixed order the core uses. Prints per row: `count tbeat conf last_odf` (17 significant digits).
use audio_core::beat::BeatTracker;
use audio_core::N_BANDS;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: beat-run <rows.f32> <rate_hz> [script]");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).expect("read rows");
    let rate: f64 = a[2].parse().expect("rate");
    let script: Vec<Vec<String>> = a.get(3).map(|s| s.split(',').filter(|x| !x.is_empty()).map(|e| e.split(':').map(String::from).collect()).collect()).unwrap_or_default();
    let mut bt = if std::env::var("BEAT_FIXED").is_ok() { BeatTracker::new() } else { BeatTracker::java_order() };
    let mut row = [0f32; N_BANDS];
    let mut out = String::new();
    for (k, chunk) in raw.chunks_exact(N_BANDS * 4).enumerate() {
        for (b, v) in chunk.chunks_exact(4).enumerate() {
            row[b] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
        }
        for e in script.iter().filter(|e| e[0].parse::<usize>().unwrap() == k) {
            match e[1].as_str() {
                "onset" => bt.add_onset(e[2].parse().unwrap(), e[3].parse().unwrap()),
                "ref" => bt.set_reference(e[2].parse().unwrap(), e[3].parse().unwrap()),
                "unref" => bt.clear_reference(),
                x => panic!("script verb {x}"),
            }
        }
        let t = k as f64 / rate;
        bt.update(&row, t, t);
        out.push_str(&format!("{:.17e} {:.17e} {:.17e} {:.17e}\n", bt.count(), bt.tbeat(), bt.conf(), bt.last_odf()));
    }
    print!("{out}");
}
