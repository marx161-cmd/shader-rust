//! parity helper: `song-run <tracks.db> <key> <pos> [<pos> ...]` -- what the song layer gives for a now-playing key
//! at each heard position (in order; the section-change counter runs across them). One line per position:
//! ref (count tbeat bpb | none) ; hits (age strength x3, -1 = none) ; levels bass tonal (-1 = none) ; the Ms set.
//! First line: the analysis path (or `none`), pack yes/no, identity ok yes/no.
use song_core::{index, song_id_of, CachedState, Song};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let db = index::open(&a[1]).expect("db");
    let Some(path) = index::lookup(&db, &a[2]) else {
        println!("none");
        return;
    };
    let song = Song::load(&path).expect("load");
    let ident = song.pack.as_ref().is_some_and(|p| path.contains("/features_v2/") && index::src_of(&db, &path).is_some_and(|src| song_id_of(&src) == p.song_id));
    println!("{path}\t{}\t{}", song.pack.is_some(), ident);
    let mut cs = CachedState::default();
    for (k, p) in a[3..].iter().enumerate() {
        let pos: f64 = p.parse().unwrap();
        let mut v: Vec<f64> = match song.beat_ref(pos) {
            Some(r) => vec![r.count, r.tbeat, r.bpb as f64],
            None => vec![-9.0, -9.0, -9.0],
        };
        match song.drum_hits(pos) {
            Some(h) => h.iter().for_each(|x| v.extend(x.map(|(a, s)| [a, s]).unwrap_or([-1.0, -1.0]))),
            None => v.extend([-1.0; 6]),
        }
        v.extend([song.stem_level(0, pos).unwrap_or(-1.0), song.stem_level(1, pos).unwrap_or(-1.0)]);
        if (0.0..=song.duration).contains(&pos) {
            let m = cs.cached(&song, pos, 1000.0 + k as f64);
            v.push(m.source);
            v.extend(m.cur.iter().chain(m.sec.iter()).chain(m.next.iter()));
            v.extend([m.change, m.change_age, m.next_in, m.drop_in, m.bar_phase, m.repeat, m.song_pos]);
        }
        println!("{}", v.iter().map(|x| format!("{x:.12e}")).collect::<Vec<_>>().join(" "));
    }
}
