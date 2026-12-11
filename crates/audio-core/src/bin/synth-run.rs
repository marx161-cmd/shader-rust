//! parity helper: reads lines `<count> <origin> <seed>` on stdin; prints the synthetic set, one line each.
use std::io::BufRead;
fn main() {
    let mut out = String::new();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() != 3 {
            continue;
        }
        let u = audio_core::synth::uniforms_at(p[0].parse().unwrap(), p[1].parse().unwrap(), p[2].parse().unwrap());
        let m = u.ms;
        let mut v = vec![u.beat_count, u.beat_phase, u.beat_bpm, u.kick, u.drum_mid, u.drum_high, m.source];
        v.extend(m.cur.iter().chain(m.sec.iter()).chain(m.next.iter()));
        v.extend([m.change, m.change_age, m.next_in, m.drop_in, m.bar_phase, m.repeat, m.song_pos]);
        out.push_str(&v.iter().map(|x| format!("{x:.15e}")).collect::<Vec<_>>().join(" "));
        out.push_str(&format!(" {}:{}{}\n", u.section.0, audio_core::synth::SEC_NAMES[u.section.1 as usize], u.section.2));
    }
    print!("{out}");
}
