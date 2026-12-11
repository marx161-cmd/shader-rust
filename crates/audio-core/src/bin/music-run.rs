//! parity helper: `music-run <inputs.f32>` -- per row 108 bands + 108 tonal + 11 scalars
//! (t, rms, sub, bass, centroid, onset, kick, mid, high, beat_conf, beat_count; t < 0 = an idle step at -t).
use audio_core::music::{MusicIn, MusicState};
const W: usize = 108 * 2 + 11;
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).expect("read");
    let v: Vec<f64> = raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut ms = MusicState::new(108);
    let mut out = String::new();
    for r in v.chunks_exact(W) {
        let bands: Vec<f32> = r[..108].iter().map(|x| *x as f32).collect();
        let tonal: Vec<f32> = r[108..216].iter().map(|x| *x as f32).collect();
        let s = &r[216..];
        let vals: Vec<f64> = if s[0] < 0.0 {
            match ms.idle(-s[0], None) {
                None => vec![-9.0],
                Some(u) => {
                    let m = u.ms;
                    let mut v = vec![u.beat_count, ms.music_score, 1.0, m.source];
                    v.extend(m.cur.iter().chain(m.sec.iter()));
                    v.extend([m.change, m.change_age, m.bar_phase]);
                    v
                }
            }
        } else {
            let o = ms.update(&MusicIn { t: s[0], rms: s[1], sub: s[2], bass: s[3], centroid: s[4], onset: s[5], bands: &bands, tonal: &tonal, drums: [s[6], s[7], s[8]], beat_conf: s[9], beat_count: s[10] });
            let m = o.ms;
            let mut v = vec![o.beat_count, o.music_score, if o.gate_mode == audio_core::music::Mode::Synth { 1.0 } else { 0.0 }, m.source];
            v.extend(m.cur.iter().chain(m.sec.iter()));
            v.extend([m.change, m.change_age, m.bar_phase]);
            v
        };
        out.push_str(&vals.iter().map(|x| format!("{x:.12e}")).collect::<Vec<_>>().join(" "));
        out.push('\n');
    }
    print!("{out}");
}
