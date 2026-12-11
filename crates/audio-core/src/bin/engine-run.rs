//! `engine-run <rows.f32> <delay_s> [idle_s]` -- the whole engine on raw LE f32 rows (108 per row, 60 rows/s), with
//! made-up meta features (rms = the loudest band, onset = 0), then `idle_s` seconds without audio. Prints a summary
//! and the time per row. `engine-run --layout` prints the block layout as JSON.
use audio_core::engine::{Config, Engine, SongFrame};
use audio_core::N_BANDS;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--layout") {
        print!("{}", audio_core::block::layout_json());
        return;
    }
    let raw = std::fs::read(&a[1]).expect("read rows");
    let delay: f64 = a[2].parse().expect("delay");
    let idle_s: f64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let mut e = Engine::new(Config { delay_s: delay, ..Config::default() });
    let mut row = [0f32; N_BANDS];
    let (mut n, mut kicks, mut held, mut notes, mut prev_kick) = (0u64, 0u64, 0u64, 0.0f64, 0.0f32);
    let mut bytes = Vec::new();
    let t0 = std::time::Instant::now();
    let mut k = 0i64;
    for chunk in raw.chunks_exact(N_BANDS * 4) {
        for (b, v) in chunk.chunks_exact(4).enumerate() {
            row[b] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
        }
        let mut meta = [0f32; 11];
        meta[0] = row.iter().copied().fold(0.0, f32::max);
        let now_ns = 100_000_000_000 + k * 1_000_000_000 / 60;
        k += 1;
        if e.push_row(k as f64 / 60.0, &row, meta, now_ns, &SongFrame::default()) {
            n += 1;
            let kick = e.block.get("u_kick")[0];
            kicks += (kick >= 0.3 && prev_kick < 0.3) as u64;
            prev_kick = kick;
            held += (e.block.get("u_held")[0] > 0.5) as u64;
            notes += e.block.rows[6].iter().filter(|v| **v > 0.05).count() as f64;
            e.block.to_bytes(&mut bytes);
        }
    }
    let per_row = t0.elapsed().as_secs_f64() / k.max(1) as f64;
    let b = &e.block;
    println!("rows in {k}, blocks out {n} (drawn lag {} rows = {:.3} s), block {} bytes, {:.1} us per row = {:.2} % of a core at 60/s", e.drawn_lag_rows(), b.get("delay_s")[0], bytes.len(), per_row * 1e6, per_row * 60.0 * 100.0);
    println!("end: bpm {:.1} conf {:.2} count {:.2} source {} | kick rises {:.2}/s | held {:.1} % | clean notes lit {:.1} per row | chord id {} | music score {:.2}", b.get("u_beat_bpm")[0], b.get("u_beat_conf")[0], b.beat_count, b.get("beat_source")[0], kicks as f64 / (n.max(1) as f64 / 60.0), 100.0 * held as f64 / n.max(1) as f64, notes / n.max(1) as f64, b.get("chord_id")[0], b.get("music_score")[0]);
    let (mut last, mut jump) = (b.beat_count, 0.0f64);
    let mut synth_at = None;
    for j in 0..(idle_s * 60.0) as i64 {
        e.idle(100_000_000_000 + (k + j) * 1_000_000_000 / 60, &SongFrame::default());
        let c = e.block.beat_count;
        jump = jump.max((c - last).abs());
        last = c;
        if synth_at.is_none() && e.block.get("mode")[0] > 0.5 {
            synth_at = Some(j as f64 / 60.0);
        }
    }
    if idle_s > 0.0 {
        println!("idle {idle_s} s: synthetic song from {:?} s, largest beat-count step per row {:.4}, end bpm {:.1} kick {:.2}", synth_at, jump, e.block.get("u_beat_bpm")[0], e.block.get("u_kick")[0]);
    }
}
