//! SOURCES: every anchor point of the playing song, named `<subject>.<property>` (subjects = the song-input names
//! file's closed list; properties from its vocabulary where one exists: level share pitch notes tension novelty
//! repeat phase in on quality fit tempo; events take a verb-like word: hit note leap phrase start change).
//! Kinds: level (0..1), event (a stream of moments with a strength), value (a number in its own unit), flag (0/1).
//! Every source also has `<name>.salience` (rule: `salience_rule()` below, computed once per song from the pack).
use song_core::full::{Curve, PackData, AXES6, AXES8, DRUMS, NOTE_STEMS, STEMS};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Level,
    Event,
    Value,
    Flag,
}

impl Kind {
    pub fn word(self) -> &'static str {
        match self {
            Kind::Level => "level",
            Kind::Event => "event",
            Kind::Value => "value",
            Kind::Flag => "flag",
        }
    }
}

/// how a raw value becomes the 0..1 a route works with
#[derive(Clone, Copy, Debug)]
pub enum Norm {
    Unit,
    Div(f64),
    Lin(f64, f64),
    /// 100 Hz .. 8 kHz on a log scale
    LogHz,
    /// seconds until something: 0 far away -> 1 when it arrives, over this many seconds
    Approach(f64),
    /// MIDI pitch over this song's range of that stem (filled per song)
    Pitch,
}

#[derive(Clone, Debug)]
pub struct Def {
    pub name: String,
    pub subject: &'static str,
    pub prop: &'static str,
    pub kind: Kind,
    pub unit: String,
    pub range: String,
    pub sentence: String,
    pub norm: Norm,
    /// the live chain (no pack) gives an estimate of it
    pub live: bool,
    /// salience comparison group (sources of one group are compared with each other); "" = alone
    pub group: &'static str,
}

pub const SUBJECTS: [&str; 18] = ["kick", "snare", "tom", "hat", "cymbal", "drums", "bass", "guitar", "piano", "vocals", "other", "mix", "beat", "bar", "section", "chord", "drop", "build"];

fn drum_word(d: &str) -> &'static str {
    match d {
        "kick" => "kick drum",
        "snare" => "snare drum",
        "tom" => "tom",
        "hat" => "hi-hat",
        _ => "cymbal",
    }
}

fn stem_word(s: &str) -> &'static str {
    match s {
        "drums" => "drum stem (all drums together)",
        "bass" => "bass",
        "guitar" => "guitar",
        "piano" => "piano / keys",
        "vocals" => "vocal stem",
        _ => "other-instruments stem",
    }
}

fn st(s: &str) -> &'static str {
    // the static subject word
    SUBJECTS.iter().find(|x| **x == s).copied().unwrap_or("mix")
}

#[allow(clippy::too_many_arguments)]
fn def(subject: &str, prop: &'static str, kind: Kind, unit: &str, range: &str, sentence: String, norm: Norm, live: bool, group: &'static str) -> Def {
    Def { name: format!("{subject}.{prop}"), subject: st(subject), prop, kind, unit: unit.into(), range: range.into(), sentence, norm, live, group }
}

/// THE list, in describe order. 100 sources.
pub fn catalogue() -> Vec<Def> {
    use Kind::*;
    let mut v = Vec::new();
    for d in DRUMS {
        let w = drum_word(d);
        let live = matches!(d, "kick" | "snare" | "hat");
        v.push(def(d, "hit", Event, "strength 0..1", "0..1", format!("fires on every analysed {w} hit; strength = how hard it was hit"), Norm::Unit, live, "drum.hit"));
        v.push(def(d, "rate", Value, "hits per beat", "0..4", format!("how many {w} hits fall on each beat around now (4 beats wide); route input = rate / 4"), Norm::Div(4.0), false, "drum.rate"));
        v.push(def(d, "regularity", Level, "0..1", "0..1", format!("how evenly spaced the {w} hits of the last 8 beats are (1 = steady pattern, 0 = irregular or fewer than 4 hits)"), Norm::Unit, false, "drum.regularity"));
    }
    for s in STEMS {
        let w = stem_word(s);
        let extra = if s == "other" { " (the other-instruments stem = everything that is not drums, bass, guitar, piano or vocals)" } else { "" };
        v.push(def(s, "level", Level, "level 0..1 = (LUFS + 40) / 40", "0..1", format!("how loud the {w} is right now (400 ms window){extra}"), Norm::Unit, false, "stem.level"));
        v.push(def(s, "share", Level, "share 0..1", "0..1", format!("the {w}'s share of the total power of the six stems right now"), Norm::Unit, false, "stem.share"));
        if s == "drums" {
            continue;
        }
        v.push(def(s, "note", Event, "strength 0..1", "0..1", format!("fires at the start of every {w} note (notes starting together count once)"), Norm::Unit, false, "stem.note"));
        v.push(def(s, "pitch", Value, "MIDI note (60 = middle C), -1 = silent", "this song's range", format!("pitch of the strongest {w} note sounding now; route input = position inside this song's {w} range"), Norm::Pitch, false, "stem.pitch"));
        v.push(def(s, "motion", Value, "semitones", "-24..24", format!("the step from the previous {w} note to the latest one (+ up, - down); route input maps -12..+12 to 0..1"), Norm::Lin(-12.0, 12.0), false, "stem.motion"));
        v.push(def(s, "leap", Event, "strength = leap / 12", "0..1", format!("fires on a {w} note that jumps 5 or more semitones away from the previous note"), Norm::Unit, false, "stem.leap"));
        v.push(def(s, "notes", Value, "notes sounding", "0..8", format!("how many {w} notes sound at once right now; route input = count / 4"), Norm::Div(4.0), false, "stem.notes"));
        v.push(def(s, "phrase", Event, "strength 0..1", "0..1", format!("fires when the {w} starts again after at least 1 s without a note (a phrase start)"), Norm::Unit, false, "stem.phrase"));
    }
    v.push(def("mix", "level", Level, "level 0..1 = (LUFS + 40) / 40", "0..1", "how loud the whole mix is right now (400 ms window)".into(), Norm::Unit, true, ""));
    v.push(def("mix", "level_fast", Level, "level 0..1 = (LUFS + 40) / 40", "0..1", "the whole mix's punch: loudness over 10 ms, jumps on every hit".into(), Norm::Unit, false, ""));
    v.push(def("mix", "level_slow", Level, "level 0..1 = (LUFS + 40) / 40", "0..1", "the whole mix's loudness over 3 s (slow swells)".into(), Norm::Unit, false, ""));
    let rel = [
        "song-relative energy (0 = this song's calmest stretch, 1 = its most intense)",
        "song-relative low-end weight (how much bass and kick carry the sound)",
        "song-relative density of note and drum onsets (how busy it is)",
        "song-relative brightness (dark 0 .. bright 1)",
        "song-relative strength of the steady beat",
        "song-relative presence of a singing voice",
    ];
    for (k, a) in AXES6.iter().enumerate() {
        v.push(def("mix", a, Level, "0..1 (relative to this song)", "0..1", rel[k].into(), Norm::Unit, false, ""));
    }
    let raw: [(&str, &str, &str, Norm); 6] = [
        ("LUFS", "-60..0", "absolute loudness of the mix in LUFS (comparable across songs); route input = (LUFS + 40) / 40", Norm::Lin(-40.0, 0.0)),
        ("share 0..1", "0..1", "absolute low-end weight (share of power below ~150 Hz)", Norm::Unit),
        ("onsets per second", "0..30", "absolute onset density in onsets per second; route input = rate / 24", Norm::Div(24.0)),
        ("Hz", "100..8000", "absolute brightness (spectral centre in Hz); route input = log position 100 Hz .. 8 kHz", Norm::LogHz),
        ("0..1", "0..1", "absolute steadiness of the beat (0..1)", Norm::Unit),
        ("share 0..1", "0..1", "absolute voice share (0..1)", Norm::Unit),
    ];
    const RAW_PROPS: [&str; 6] = ["energy_raw", "weight_raw", "density_raw", "brightness_raw", "pulse_raw", "voice_raw"];
    for (k, (u, r, s, n)) in raw.into_iter().enumerate() {
        v.push(def("mix", RAW_PROPS[k], Value, u, r, s.into(), n, false, ""));
    }
    v.push(def("beat", "hit", Event, "strength 0..1", "0..1", "fires on every beat of the song's beat grid; strength = how clear the beat is".into(), Norm::Unit, true, ""));
    v.push(def("beat", "tempo", Value, "BPM", "40..220", "the tempo around now (median of the 9 nearest beat intervals); route input = (BPM - 60) / 120".into(), Norm::Lin(60.0, 180.0), true, ""));
    v.push(def("beat", "phase", Level, "0..1", "0..1", "progress through the current beat (0 on the beat, rising to 1 just before the next)".into(), Norm::Unit, true, ""));
    v.push(def("bar", "start", Event, "strength 0..1", "0..1", "fires on the first beat of every bar (the downbeat); strength = how clear the downbeat is".into(), Norm::Unit, true, ""));
    v.push(def("bar", "phase", Level, "0..1", "0..1", "progress through the current bar".into(), Norm::Unit, true, ""));
    v.push(def("bar", "tension", Level, "0..1", "0..1", "tension of the current bar (0 relaxed .. 1 very tense: loudness rising, drum rolls, brightening, bass dropping out)".into(), Norm::Unit, false, ""));
    v.push(def("bar", "novelty", Level, "0..1", "0..1", "how new the current bar sounds against the bars before it (0 = a repeat, 1 = something new)".into(), Norm::Unit, false, ""));
    v.push(def("section", "change", Event, "strength 1", "1", "fires when a new section (verse, chorus, bridge ...) begins".into(), Norm::Unit, false, ""));
    v.push(def("section", "phase", Level, "0..1", "0..1", "progress through the current section".into(), Norm::Unit, false, ""));
    v.push(def("section", "in", Value, "seconds", "0..600", "seconds until the next section begins; route input rises from 0 to 1 over the last 16 s before it".into(), Norm::Approach(16.0), false, ""));
    v.push(def("section", "repeat", Flag, "0/1", "0|1", "1 while the current section repeats an earlier one (a second chorus), 0 for a first occurrence".into(), Norm::Unit, false, ""));
    for a in AXES8 {
        v.push(def("section", a, Level, "0..1 (relative to this song)", "0..1", format!("the current section's {a} score against the rest of this song"), Norm::Unit, false, ""));
    }
    v.push(def("chord", "change", Event, "strength 1", "1", "fires when the chord changes".into(), Norm::Unit, false, ""));
    v.push(def("chord", "root", Value, "pitch class 0..11 (C = 0), -1 = no chord", "-1..11", "root of the current chord; route input = root / 11".into(), Norm::Div(11.0), false, ""));
    v.push(def("chord", "quality", Flag, "0 major / 1 minor", "0|1", "1 while the current chord is minor, 0 while major".into(), Norm::Unit, false, ""));
    v.push(def("chord", "fit", Level, "0..1", "0..1", "how well the music fits the current chord".into(), Norm::Unit, false, ""));
    v.push(def("drop", "hit", Event, "strength 0.5..1", "0.5..1", "fires at each drop or entry (the music landing hard after a build or a break); bigger jump = stronger".into(), Norm::Unit, false, ""));
    v.push(def("drop", "in", Value, "seconds", "0..600", "seconds until the next drop or entry; route input rises from 0 to 1 over the last 8 s before it".into(), Norm::Approach(8.0), false, ""));
    v.push(def("build", "start", Event, "strength 0..1", "0..1", "fires when a build-up begins; strength = how sure the analysis is".into(), Norm::Unit, false, ""));
    v.push(def("build", "on", Flag, "0/1", "0|1", "1 while a build-up runs (the stretch that rises into a drop)".into(), Norm::Unit, false, ""));
    v.push(def("build", "phase", Level, "0..1", "0..1", "progress through the current build-up (0 at its start, 1 when it lands)".into(), Norm::Unit, false, ""));
    v
}

pub fn salience_rule() -> &'static str {
    "salience (v1, computed once per song from the pack, 10 values per second): activity a(t) = the source's route input \
     (0..1); for an event source = sum of strength x exp(-|t - t_hit| / 0.5 s). SELF = 0.5 + 0.5 x (a - median) / (p90 - median) \
     over this song, clamped 0..1 (0.5 = its usual, 1 = at its loud end). OTHERS = mean SELF of the other sources with the \
     same property in its group (drum hits vs drum hits, stem levels vs stem levels; mix / beat / bar / section / chord / \
     drop / build have no group: 0.5). salience = clamp(0.6 x SELF + 0.4 x clamp(0.5 + SELF - OTHERS)) and 0 while the \
     source is silent (a below 2 % of its song maximum). Live (no pack): 0.5 for every live source."
}

// ------------------------------------------------------------------------------------------------ evaluation
enum Sig {
    Events(Vec<(f64, f64)>),
    /// a frame curve, mapped: true = LUFS -> level
    Curve(Curve, bool),
    /// stem share: the six momentary LUFS curves
    Share(usize),
    /// piecewise constant from t[i]; before t[0] none; NaN = none
    Steps(Vec<f64>, Vec<f64>),
    /// progress inside spans, 0 outside (known)
    Ramp(Vec<(f64, f64)>),
    /// 1 inside spans, 0 outside
    Inside(Vec<(f64, f64)>),
    /// seconds until the next time in the list
    Countdown(Vec<f64>),
    Missing,
}

pub const SAL_RATE: f64 = 10.0;

pub struct PackSources {
    pub pack: Arc<PackData>,
    pub defs: Arc<Vec<Def>>,
    sig: Vec<Sig>,
    /// per NOTE stem: this song's pitch range (p5, p95)
    pitch_range: [(f64, f64); 5],
    /// salience per source at SAL_RATE, quantised to 0..255
    sal: Vec<Vec<u8>>,
    pub duration: f64,
}

fn upper(a: &[f64], x: f64) -> usize {
    a.partition_point(|v| *v <= x)
}

fn pct(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = q * (s.len() - 1) as f64;
    let k = x.floor() as usize;
    let k1 = (k + 1).min(s.len() - 1);
    s[k] + (x - k as f64) * (s[k1] - s[k])
}

fn lufs_level(l: f64) -> f64 {
    if !l.is_finite() {
        return 0.0;
    }
    ((l + 40.0) / 40.0).clamp(0.0, 1.0)
}

struct Onset {
    t: f64,
    pitch: f64,
    strength: f64,
    phrase: bool,
}

/// notes starting within 30 ms are one onset (the strongest note's pitch); phrase = 1 s or more since every earlier
/// note ended
fn onsets(notes: &[song_core::full::Note]) -> Vec<Onset> {
    let mut out: Vec<Onset> = Vec::new();
    let mut max_off = f64::NEG_INFINITY;
    let mut i = 0;
    while i < notes.len() {
        let t0 = notes[i].t_on;
        let mut j = i;
        let (mut best, mut bs) = (notes[i].pitch, -1.0);
        let mut smax: f64 = 0.0;
        while j < notes.len() && notes[j].t_on - t0 < 0.03 {
            if notes[j].strength > bs {
                bs = notes[j].strength;
                best = notes[j].pitch;
            }
            smax = smax.max(notes[j].strength);
            j += 1;
        }
        out.push(Onset { t: t0, pitch: best, strength: smax, phrase: t0 - max_off >= 1.0 });
        for n in &notes[i..j] {
            max_off = max_off.max(n.t_off);
        }
        i = j;
    }
    out
}

/// (times, pitch of the strongest sounding note or -1, count sounding) at every note boundary
fn sounding(notes: &[song_core::full::Note]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut bounds: Vec<(f64, u8, usize)> = Vec::with_capacity(notes.len() * 2);
    for (k, n) in notes.iter().enumerate() {
        bounds.push((n.t_off, 0, k));
        bounds.push((n.t_on, 1, k));
    }
    bounds.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut active: Vec<usize> = Vec::new();
    let (mut ts, mut ps, mut cs) = (Vec::new(), Vec::new(), Vec::new());
    let mut i = 0;
    while i < bounds.len() {
        let t = bounds[i].0;
        while i < bounds.len() && bounds[i].0 == t {
            let (_, on, k) = bounds[i];
            if on == 1 {
                if notes[k].t_off > t {
                    active.push(k);
                }
            } else {
                active.retain(|x| *x != k);
            }
            i += 1;
        }
        let mut best: Option<usize> = None;
        for &k in &active {
            if best.is_none_or(|b| notes[k].strength > notes[b].strength || (notes[k].strength == notes[b].strength && k < b)) {
                best = Some(k);
            }
        }
        ts.push(t);
        ps.push(best.map(|b| notes[b].pitch).unwrap_or(-1.0));
        cs.push(active.len() as f64);
    }
    (ts, ps, cs)
}

impl PackSources {
    pub fn build(pack: Arc<PackData>, defs: Arc<Vec<Def>>) -> PackSources {
        let p = &pack;
        let dur = if p.duration > 0.0 { p.duration } else { p.beats.last().copied().unwrap_or(0.0) };
        let bt = |x: f64| p.beat_time(x);
        let nb = p.beats.len();
        let mut pitch_range = [(40.0, 80.0); 5];
        let mut sig: Vec<Sig> = Vec::with_capacity(defs.len());
        let ons: Vec<Vec<Onset>> = p.notes.iter().map(|n| onsets(n)).collect();
        for (si, o) in ons.iter().enumerate() {
            let ps: Vec<f64> = o.iter().map(|x| x.pitch).collect();
            if ps.len() >= 2 {
                let (lo, hi) = (pct(&ps, 0.05), pct(&ps, 0.95));
                pitch_range[si] = (lo, hi.max(lo + 2.0));
            }
        }
        let snd: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = p.notes.iter().map(|n| sounding(n)).collect();
        // smoothed tempo per beat (names-file smoothed_tempo)
        let tempo_steps = || {
            let iv: Vec<f64> = p.beats.windows(2).map(|w| w[1] - w[0]).collect();
            let mut v = Vec::with_capacity(nb);
            for j in 0..nb {
                if iv.is_empty() {
                    v.push(f64::NAN);
                    continue;
                }
                let n = iv.len();
                let jj = j.min(n - 1) as i64;
                let (mut lo, mut hi) = (jj - 4, jj + 4);
                if lo < 0 {
                    lo = 0;
                    hi = (8).min(n as i64 - 1);
                }
                if hi > n as i64 - 1 {
                    hi = n as i64 - 1;
                    lo = (hi - 8).max(0);
                }
                let m = pct(&iv[lo as usize..=hi as usize], 0.5);
                v.push(if m > 0.0 { 60.0 / m } else { f64::NAN });
            }
            Sig::Steps(p.beats.clone(), v)
        };
        let spans = |starts: &[f64], ends: &[f64]| -> Vec<(f64, f64)> { starts.iter().zip(ends).map(|(a, b)| (*a, *b)).collect() };
        for d in defs.iter() {
            let s = match (d.subject, d.prop) {
                (subj, prop) if DRUMS.contains(&subj) => {
                    let k = DRUMS.iter().position(|x| *x == subj).unwrap();
                    let hits = &p.drums[k];
                    if !p.has_drums {
                        Sig::Missing
                    } else {
                        match prop {
                            "hit" => Sig::Events(hits.iter().map(|h| (h.t, h.strength)).collect()),
                            "rate" => {
                                let ht: Vec<f64> = hits.iter().map(|h| h.t).collect();
                                let v = (0..nb).map(|j| {
                                    let (a, b) = (bt(j as f64 - 2.0), bt(j as f64 + 2.0));
                                    (upper(&ht, b - 1e-9) - upper(&ht, a - 1e-9)) as f64 / 4.0
                                });
                                Sig::Steps(p.beats.clone(), v.collect())
                            }
                            _ => {
                                let ht: Vec<f64> = hits.iter().map(|h| h.t).collect();
                                let v = (0..nb).map(|j| {
                                    let (a, b) = (bt(j as f64 - 8.0), p.beats[j]);
                                    let w = &ht[upper(&ht, a - 1e-9)..upper(&ht, b)];
                                    if w.len() < 4 {
                                        return 0.0;
                                    }
                                    let iv: Vec<f64> = w.windows(2).map(|x| x[1] - x[0]).collect();
                                    let m = iv.iter().sum::<f64>() / iv.len() as f64;
                                    let sd = (iv.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / iv.len() as f64).sqrt();
                                    if m <= 0.0 { 0.0 } else { (1.0 - sd / m).clamp(0.0, 1.0) }
                                });
                                Sig::Steps(p.beats.clone(), v.collect())
                            }
                        }
                    }
                }
                (subj, prop) if STEMS.contains(&subj) && (prop == "level" || prop == "share") => {
                    let k = STEMS.iter().position(|x| *x == subj).unwrap();
                    if !p.has_stems {
                        Sig::Missing
                    } else if prop == "level" {
                        Sig::Curve(p.stem_lufs[k].clone(), true)
                    } else {
                        Sig::Share(k)
                    }
                }
                (subj, prop) if NOTE_STEMS.contains(&subj) => {
                    let k = NOTE_STEMS.iter().position(|x| *x == subj).unwrap();
                    if !p.has_notes[k] {
                        Sig::Missing
                    } else {
                        let o = &ons[k];
                        match prop {
                            "note" => Sig::Events(o.iter().map(|x| (x.t, x.strength)).collect()),
                            "phrase" => Sig::Events(o.iter().filter(|x| x.phrase).map(|x| (x.t, x.strength)).collect()),
                            "leap" => Sig::Events(o.windows(2).filter(|w| (w[1].pitch - w[0].pitch).abs() >= 5.0).map(|w| (w[1].t, ((w[1].pitch - w[0].pitch).abs() / 12.0).min(1.0))).collect()),
                            "motion" => Sig::Steps(o.iter().skip(1).map(|x| x.t).collect(), o.windows(2).map(|w| (w[1].pitch - w[0].pitch).clamp(-24.0, 24.0)).collect()),
                            "pitch" => Sig::Steps(snd[k].0.clone(), snd[k].1.clone()),
                            _ => Sig::Steps(snd[k].0.clone(), snd[k].2.clone()),
                        }
                    }
                }
                ("mix", "level") => Sig::Curve(p.mix_lufs[0].clone(), true),
                ("mix", "level_fast") => Sig::Curve(p.mix_lufs[1].clone(), true),
                ("mix", "level_slow") => Sig::Curve(p.mix_lufs[2].clone(), true),
                ("mix", prop) => {
                    let base = prop.trim_end_matches("_raw");
                    let k = AXES6.iter().position(|x| *x == base).unwrap_or(0);
                    let c = if prop.ends_with("_raw") { p.raw[k].clone() } else { p.rel[k].clone() };
                    if c.v.is_empty() { Sig::Missing } else { Sig::Curve(c, false) }
                }
                ("beat", "hit") => Sig::Events(p.beats.iter().zip(&p.beat_strength).map(|(t, s)| (*t, s.clamp(0.0, 1.0))).collect()),
                ("beat", "tempo") => tempo_steps(),
                ("beat", _) => Sig::Ramp(p.beats.windows(2).map(|w| (w[0], w[1])).collect()),
                ("bar", "start") => Sig::Events(p.downbeats.iter().zip(&p.downbeat_strength).map(|(t, s)| (*t, s.clamp(0.0, 1.0))).collect()),
                ("bar", "phase") => {
                    let db = &p.downbeats;
                    let mut sp: Vec<(f64, f64)> = db.windows(2).map(|w| (w[0], w[1])).collect();
                    if let Some(l) = db.last() {
                        let len = sp.last().map(|x| x.1 - x.0).unwrap_or(2.0);
                        sp.push((*l, l + len));
                    }
                    Sig::Ramp(sp)
                }
                ("bar", "tension") => Sig::Steps(p.downbeats.clone(), p.bar_tension.iter().map(|x| (x / 4.0).clamp(0.0, 1.0)).collect()),
                ("bar", _) => Sig::Steps(p.downbeats.clone(), p.bar_novelty.iter().map(|x| x.clamp(0.0, 1.0)).collect()),
                ("section", prop) => {
                    let se = &p.sections;
                    let st: Vec<f64> = se.iter().map(|s| s.start_s).collect();
                    let en: Vec<f64> = se.iter().map(|s| s.end_s).collect();
                    if se.is_empty() {
                        Sig::Missing
                    } else {
                        match prop {
                            "change" => Sig::Events(st.iter().filter(|t| **t > 0.5).map(|t| (*t, 1.0)).collect()),
                            "phase" => Sig::Ramp(spans(&st, &en)),
                            "in" => Sig::Countdown(st.iter().copied().filter(|t| *t > 0.5).collect()),
                            "repeat" => Sig::Steps(st.clone(), se.iter().map(|s| if s.occurrence > 0.0 { 1.0 } else { 0.0 }).collect()),
                            ax => {
                                let k = AXES8.iter().position(|x| *x == ax).unwrap_or(0);
                                Sig::Steps(st.clone(), se.iter().map(|s| s.score[k].clamp(0.0, 1.0)).collect())
                            }
                        }
                    }
                }
                ("chord", prop) => {
                    let c = &p.chords;
                    if c.is_empty() {
                        Sig::Missing
                    } else {
                        match prop {
                            "change" => {
                                let mut ev = Vec::new();
                                for w in c.windows(2) {
                                    if (w[1].root != w[0].root || w[1].quality != w[0].quality) && w[1].start > 0.5 {
                                        ev.push((w[1].start, 1.0));
                                    }
                                }
                                Sig::Events(ev)
                            }
                            "root" => Sig::Steps(c.iter().map(|x| x.start).collect(), c.iter().map(|x| if x.root < 0.0 { f64::NAN } else { x.root }).collect()),
                            "quality" => Sig::Steps(c.iter().map(|x| x.start).collect(), c.iter().map(|x| if x.root < 0.0 { f64::NAN } else { x.quality.clamp(0.0, 1.0) }).collect()),
                            _ => Sig::Steps(p.beats.clone(), p.chord_fit.iter().map(|x| x.clamp(0.0, 1.0)).collect()),
                        }
                    }
                }
                ("drop", "hit") => Sig::Events(p.drops.iter().map(|d| (d.t, 0.5 + 0.5 * (d.strength_lu / 12.0).clamp(0.0, 1.0))).collect()),
                ("drop", _) => Sig::Countdown(p.drops.iter().map(|d| d.t).collect()),
                ("build", "start") => Sig::Events(p.builds.iter().map(|b| (b.t, b.score.clamp(0.0, 1.0))).collect()),
                ("build", "on") => Sig::Inside(p.builds.iter().map(|b| (b.t, b.until)).collect()),
                ("build", _) => Sig::Ramp(p.builds.iter().map(|b| (b.t, b.until)).collect()),
                _ => Sig::Missing,
            };
            sig.push(s);
        }
        let mut ps = PackSources { pack: pack.clone(), defs: defs.clone(), sig, pitch_range, sal: Vec::new(), duration: dur };
        ps.sal = ps.compute_salience();
        ps
    }

    pub fn known(&self, i: usize) -> bool {
        !matches!(self.sig[i], Sig::Missing)
    }

    pub fn events(&self, i: usize) -> &[(f64, f64)] {
        match &self.sig[i] {
            Sig::Events(v) => v,
            _ => &[],
        }
    }

    /// the raw value in the source's own unit at song time t; None = nothing there now (silent / outside)
    pub fn value(&self, i: usize, t: f64) -> Option<f64> {
        if t < 0.0 || t > self.duration + 0.5 {
            return None;
        }
        let p = &self.pack;
        match &self.sig[i] {
            Sig::Missing => None,
            Sig::Events(v) => {
                // as a value: the strength of the latest hit (used only by `describe`)
                let k = v.partition_point(|x| x.0 <= t);
                (k > 0).then(|| v[k - 1].1)
            }
            Sig::Curve(c, lufs) => c.at(t).map(|x| if *lufs { lufs_level(x) } else { x }),
            Sig::Share(k) => {
                let mut pw = [0.0; 6];
                for (j, c) in p.stem_lufs.iter().enumerate() {
                    let l = c.at(t)?;
                    let l = if l.is_finite() && l >= -95.0 { l } else { -95.0 };
                    pw[j] = 10f64.powf(l / 10.0);
                }
                let s: f64 = pw.iter().sum();
                Some(if s > 0.0 { pw[*k] / s } else { 0.0 })
            }
            Sig::Steps(ts, vs) => {
                let k = upper(ts, t);
                if k == 0 {
                    return None;
                }
                let x = vs[k - 1];
                x.is_finite().then_some(x)
            }
            Sig::Ramp(sp) => {
                let k = sp.partition_point(|x| x.0 <= t);
                if k > 0 && t < sp[k - 1].1 {
                    let (a, b) = sp[k - 1];
                    Some(((t - a) / (b - a).max(1e-6)).clamp(0.0, 1.0))
                } else {
                    Some(0.0)
                }
            }
            Sig::Inside(sp) => {
                let k = sp.partition_point(|x| x.0 <= t);
                Some(if k > 0 && t < sp[k - 1].1 { 1.0 } else { 0.0 })
            }
            Sig::Countdown(ts) => {
                let k = upper(ts, t);
                ts.get(k).map(|x| x - t)
            }
        }
    }

    /// the 0..1 route input at t (None = nothing there now). Events have none (they are moments).
    pub fn norm(&self, i: usize, t: f64) -> Option<f64> {
        if matches!(self.sig[i], Sig::Events(_)) {
            return None;
        }
        let v = self.value(i, t)?;
        Some(self.norm_of(i, v))
    }

    pub fn norm_of(&self, i: usize, v: f64) -> f64 {
        let d = &self.defs[i];
        let x = match d.norm {
            Norm::Unit => v,
            Norm::Div(k) => v / k,
            Norm::Lin(lo, hi) => (v - lo) / (hi - lo),
            Norm::LogHz => (v.max(1.0) / 100.0).log2() / 80f64.log2(),
            Norm::Approach(s) => 1.0 - v / s,
            Norm::Pitch => {
                if v < 0.0 {
                    return 0.0;
                }
                let k = NOTE_STEMS.iter().position(|x| *x == d.subject).unwrap_or(0);
                let (lo, hi) = self.pitch_range[k];
                (v - lo) / (hi - lo)
            }
        };
        if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn pitch_range(&self, subject: &str) -> Option<(f64, f64)> {
        NOTE_STEMS.iter().position(|x| *x == subject).map(|k| self.pitch_range[k])
    }

    pub fn salience(&self, i: usize, t: f64) -> f64 {
        let s = &self.sal[i];
        if s.is_empty() || t < 0.0 {
            return 0.0;
        }
        let x = t * SAL_RATE;
        let k = (x.floor() as usize).min(s.len() - 1);
        let k1 = (k + 1).min(s.len() - 1);
        let f = (x - k as f64).clamp(0.0, 1.0);
        (s[k] as f64 + f * (s[k1] as f64 - s[k] as f64)) / 255.0
    }

    /// activity curves -> salience (rule: salience_rule())
    fn compute_salience(&self) -> Vec<Vec<u8>> {
        let n = ((self.duration * SAL_RATE).ceil() as usize + 1).max(1);
        let r = (-1.0 / (SAL_RATE * 0.5f64)).exp();
        let act: Vec<Option<Vec<f64>>> = (0..self.defs.len())
            .map(|i| {
                if !self.known(i) {
                    return None;
                }
                Some(match &self.sig[i] {
                    Sig::Events(ev) => {
                        let mut x = vec![0.0; n];
                        for (t, s) in ev {
                            let k = (t * SAL_RATE).round();
                            if k >= 0.0 && (k as usize) < n {
                                x[k as usize] += s;
                            }
                        }
                        let mut f = x.clone();
                        for k in 1..n {
                            f[k] += f[k - 1] * r;
                        }
                        let mut b = x.clone();
                        for k in (0..n.saturating_sub(1)).rev() {
                            b[k] += b[k + 1] * r;
                        }
                        (0..n).map(|k| f[k] + b[k] - x[k]).collect()
                    }
                    _ => (0..n).map(|k| self.norm(i, k as f64 / SAL_RATE).unwrap_or(0.0)).collect(),
                })
            })
            .collect();
        let selfs: Vec<Option<(Vec<f64>, Vec<bool>)>> = act
            .iter()
            .map(|a| {
                a.as_ref().map(|a| {
                    let med = pct(a, 0.5);
                    let p90 = pct(a, 0.9);
                    let mx = a.iter().cloned().fold(0.0, f64::max);
                    let sp = (p90 - med).max(0.02);
                    let s = a.iter().map(|x| (0.5 + 0.5 * (x - med) / sp).clamp(0.0, 1.0)).collect();
                    let silent = a.iter().map(|x| *x <= 0.0 || *x < 0.02 * mx).collect();
                    (s, silent)
                })
            })
            .collect();
        (0..self.defs.len())
            .map(|i| {
                let Some((s, silent)) = &selfs[i] else { return Vec::new() };
                let g = self.defs[i].group;
                let others: Vec<usize> = if g.is_empty() { vec![] } else { (0..self.defs.len()).filter(|j| *j != i && self.defs[*j].group == g && selfs[*j].is_some()).collect() };
                (0..n)
                    .map(|k| {
                        if silent[k] {
                            return 0u8;
                        }
                        let om = if others.is_empty() { 0.5 } else { others.iter().map(|j| selfs[*j].as_ref().unwrap().0[k]).sum::<f64>() / others.len() as f64 };
                        let v = (0.6 * s[k] + 0.4 * (0.5 + s[k] - om).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        (v * 255.0).round() as u8
                    })
                    .collect()
            })
            .collect()
    }
}
