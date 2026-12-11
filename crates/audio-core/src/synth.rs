//! Synthetic motion clock (shader-backdrop synth_clock.py v2, 2026-10-13): what drives the picture when nothing
//! plays. A synthetic SONG: cycles of 256 beats, each a FORM of sections (calm / groove / build / break / drop) with
//! their own drum patterns, stable section values, a tempo arc and drops the shaders can see coming.
//! Stateless: everything is a pure function of (count, origin, seed); the caller (music.rs) owns the one clock.
use crate::beat::modp;

pub const CYCLE: f64 = 256.0;
/// hit decay per BEAT
pub const PULSE_RATE: f64 = 5.0;
pub const GLIDE_BEATS: f64 = 16.0;
pub const BREAK_GLIDE: f64 = 8.0;
pub const DENSITY_RAVE: f64 = 0.80;
pub const GHOST: f64 = 0.50;
pub const FILL_EVERY: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Sec {
    Calm = 0,
    Groove = 1,
    Build = 2,
    Break = 3,
    Drop = 4,
}
use Sec::*;
pub const SEC_NAMES: [&str; 5] = ["calm", "groove", "build", "break", "drop"];

// section base values: energy, weight, density, brightness, pulse, voice, tension, impact
const BASE: [[f64; 8]; 5] = [
    [0.20, 0.25, 0.15, 0.55, 1.0, 0.0, 0.10, 0.00],
    [0.62, 0.45, 0.45, 0.50, 1.0, 0.0, 0.30, 0.20],
    [0.50, 0.45, 0.45, 0.55, 1.0, 0.0, 0.40, 0.10], // build: ramps to BUILD_END
    [0.28, 0.20, 0.20, 0.70, 1.0, 0.0, 0.55, 0.00],
    [0.95, 0.55, 0.70, 0.65, 1.0, 0.0, 0.45, 0.85],
];
const BUILD_END: [f64; 8] = [0.90, 0.60, 0.90, 0.75, 1.0, 0.0, 1.00, 0.30];

/// (type, beats, own drop bpm or 0)
type S = (Sec, f64, f64);
struct Form {
    name: &'static str,
    lo: f64,
    hi: f64,
    /// drop bpm = base + this, or absolute when >= 100
    dr: f64,
    secs: &'static [S],
}
const fn s(t: Sec, n: f64) -> S {
    (t, n, 0.0)
}
const FORMS: [Form; 5] = [
    Form { name: "intro", lo: 112.0, hi: 120.0, dr: 10.0, secs: &[s(Calm, 32.0), s(Groove, 32.0), s(Build, 16.0), s(Drop, 48.0), s(Break, 16.0), s(Groove, 32.0), s(Build, 16.0), s(Drop, 48.0), s(Calm, 16.0)] },
    Form { name: "club", lo: 118.0, hi: 128.0, dr: 6.0, secs: &[s(Groove, 32.0), s(Build, 16.0), s(Drop, 32.0), s(Break, 16.0), s(Groove, 32.0), s(Build, 16.0), s(Drop, 48.0), s(Break, 16.0), s(Groove, 32.0), s(Calm, 16.0)] },
    Form { name: "slowburn", lo: 96.0, hi: 110.0, dr: 22.0, secs: &[s(Calm, 32.0), s(Groove, 48.0), s(Build, 32.0), s(Drop, 64.0), s(Break, 32.0), s(Groove, 48.0)] },
    Form { name: "stutter", lo: 124.0, hi: 136.0, dr: 4.0, secs: &[s(Groove, 16.0), s(Break, 8.0), s(Groove, 16.0), s(Build, 8.0), s(Drop, 32.0), s(Groove, 24.0), s(Break, 16.0), s(Build, 8.0), s(Drop, 32.0), s(Break, 8.0), s(Build, 8.0), s(Drop, 48.0), s(Calm, 32.0)] },
    Form { name: "rave", lo: 140.0, hi: 146.0, dr: 148.0, secs: &[s(Groove, 32.0), s(Build, 16.0), s(Drop, 48.0), s(Break, 16.0), s(Groove, 32.0), s(Build, 16.0), (Drop, 32.0, 164.0), s(Break, 16.0), s(Groove, 32.0), s(Calm, 16.0)] },
];

/// one voice = layers of (length in beats, hits (beat, amp)), beats from the section start
type Layer = (f64, &'static [(f64, f64)]);
struct Pattern {
    kick: &'static [Layer],
    mid: &'static [Layer],
    high: &'static [Layer],
}
const G: f64 = GHOST;
const CALM_P: [Pattern; 2] = [
    Pattern { kick: &[(8.0, &[(0.0, 0.75)])], mid: &[], high: &[(1.0, &[(0.5, 0.30)])] },
    Pattern { kick: &[(8.0, &[(0.0, 0.75), (5.5, G)])], mid: &[(8.0, &[(4.0, 0.45)])], high: &[(2.0, &[(1.0, 0.30)])] },
];
const GROOVE_P: [Pattern; 5] = [
    Pattern { kick: &[(4.0, &[(0.0, 0.95), (1.0, G), (2.0, G), (3.0, G)])], mid: &[(2.0, &[(1.0, 0.80)])], high: &[(1.0, &[(0.5, 0.50)])] },
    Pattern { kick: &[(4.0, &[(0.0, 1.00)]), (3.0, &[(0.0, G)])], mid: &[(8.0, &[(4.0, 0.85)])], high: &[(1.0, &[(0.0, 0.40)]), (7.0, &[(0.0, 0.70)])] },
    Pattern { kick: &[(4.0, &[(0.0, 1.00), (1.5, 0.55), (2.75, G)])], mid: &[(4.0, &[(1.0, 0.85), (3.0, 0.85), (3.5, 0.40)])], high: &[(0.5, &[(0.0, 0.35)])] },
    Pattern { kick: &[(4.0, &[(0.0, 1.00), (2.5, G)])], mid: &[(4.0, &[(2.0, 1.00)])], high: &[(1.0, &[(0.0, 0.40), (0.5, 0.30)])] },
    Pattern { kick: &[(7.0, &[(0.0, 1.00), (2.0, G), (4.0, 0.80), (5.5, G)])], mid: &[(7.0, &[(1.0, 0.70), (3.0, 0.70), (6.0, 0.90)])], high: &[(0.5, &[(0.0, 0.30)])] },
];
const BREAK_P: [Pattern; 2] = [
    Pattern { kick: &[], mid: &[(16.0, &[(0.0, 0.60)])], high: &[(2.0, &[(1.0, 0.25)])] },
    Pattern { kick: &[(16.0, &[(0.0, 0.80)])], mid: &[], high: &[(1.0, &[(0.5, 0.20)])] },
];
const DROP_P: [Pattern; 3] = [
    Pattern { kick: &[(4.0, &[(0.0, 1.00), (1.0, G), (2.0, 0.80), (3.0, G)])], mid: &[(2.0, &[(1.0, 1.00)])], high: &[(0.25, &[(0.0, 0.45)])] },
    Pattern { kick: &[(4.0, &[(0.0, 1.00), (1.0, G), (2.0, G), (3.0, G)]), (6.0, &[(3.5, 0.80)])], mid: &[(2.0, &[(1.0, 1.00)])], high: &[(0.5, &[(0.0, 0.50)])] },
    Pattern { kick: &[(2.0, &[(0.0, 1.00), (0.75, 0.55), (1.5, G)])], mid: &[(2.0, &[(1.0, 1.00), (1.75, 0.50)])], high: &[(0.25, &[(0.0, 0.40)])] },
];
fn patterns(t: Sec) -> &'static [Pattern] {
    match t {
        Calm => &CALM_P,
        Groove => &GROOVE_P,
        Build => &[],
        Break => &BREAK_P,
        Drop => &DROP_P,
    }
}

/// deterministic hash of ints -> [0, 1)
fn h(vals: &[i64]) -> f64 {
    let mut x: u32 = 2166136261;
    for v in vals {
        x = (x ^ (*v as u32)).wrapping_mul(16777619);
    }
    x ^= x >> 13;
    x = x.wrapping_mul(0x5BD1E995);
    x ^= x >> 15;
    x as f64 / 4294967296.0
}

#[derive(Clone, Copy, Debug)]
struct Section {
    typ: Sec,
    start: f64,
    len: f64,
    var: usize,
    tgt: f64,
}

struct Cycle {
    form: usize,
    base: f64,
    drop: f64,
    secs: Vec<Section>,
}

fn cycle(seed: i64, c: i64) -> Cycle {
    // every synthetic song opens with the intro
    let fi = if c == 0 { 0 } else { 1 + (h(&[seed, c, 1]) * (FORMS.len() - 1) as f64) as usize };
    let f = &FORMS[fi];
    let base = f.lo + (f.hi - f.lo) * h(&[seed, c, 2]);
    let drop = if f.dr >= 100.0 { f.dr } else { base + f.dr };
    let dbpm: Vec<Option<f64>> = f.secs.iter().map(|s| (s.0 == Drop).then(|| if s.2 > 0.0 { s.2 } else { drop })).collect();
    let mut out: Vec<Section> = Vec::with_capacity(f.secs.len());
    let mut start = 0.0;
    for (i, sec) in f.secs.iter().enumerate() {
        let var = (h(&[seed, c, 100 + i as i64]) * patterns(sec.0).len().max(1) as f64) as usize;
        // a drop plays at its own bpm, a build runs up to the NEXT drop's, a break glides down from the section
        // before it, the rest = base
        let tgt = match sec.0 {
            Drop => dbpm[i].unwrap(),
            Build => dbpm[i + 1..].iter().flatten().next().copied().unwrap_or(drop),
            Break if !out.is_empty() => {
                let p = out[out.len() - 1];
                if matches!(p.typ, Drop | Build) {
                    p.tgt
                } else {
                    base
                }
            }
            _ => base,
        };
        out.push(Section { typ: sec.0, start, len: sec.1, var, tgt });
        start += sec.1;
    }
    Cycle { form: fi, base, drop, secs: out }
}

fn locate(pos: f64, seed: i64) -> (i64, f64, Cycle, usize) {
    let c = (pos / CYCLE).floor() as i64;
    let pc = pos - c as f64 * CYCLE;
    let cy = cycle(seed, c);
    let i = cy.secs.iter().position(|s| pc < s.start + s.len).unwrap_or(cy.secs.len() - 1);
    (c, pc, cy, i)
}

fn sstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn bpm_in(pc: f64, base: f64, s: &Section) -> f64 {
    let into = pc - s.start;
    match s.typ {
        Build => base + (s.tgt - base) * (into / s.len),
        Drop => s.tgt,
        Break => s.tgt + (base - s.tgt) * sstep((into / BREAK_GLIDE).min(1.0)),
        _ => base,
    }
}

fn bpm_located(c: i64, pc: f64, cy: &Cycle, i: usize, seed: i64) -> f64 {
    let mut bpm = bpm_in(pc, cy.base, &cy.secs[i]);
    if c > 0 && pc < GLIDE_BEATS {
        // glide in from the previous cycle's base
        let prev = cycle(seed, c - 1).base;
        bpm = prev + (bpm - prev) * sstep(pc / GLIDE_BEATS);
    }
    bpm
}

/// tempo at `pos` beats into the synthetic song (the rate the caller advances the count at).
pub fn bpm_at(pos: f64, seed: i64) -> f64 {
    let (c, pc, cy, i) = locate(pos, seed);
    bpm_located(c, pc, &cy, i, seed)
}

fn voice(layers: &[Layer], into: f64) -> f64 {
    let mut v = 0.0;
    for (length, hits) in layers {
        let ph = modp(into, *length);
        let mut best: Option<(f64, f64)> = None;
        for (hb, a) in hits.iter() {
            let d = modp(ph - hb, *length);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, *a));
            }
        }
        if let Some((d, a)) = best {
            v += a * (-PULSE_RATE * d).exp();
        }
    }
    v
}

/// BUILD roll: quarter notes, then 8ths, then 16ths; the last beat is a silent gap. Only the bar starts are accents.
fn roll(into: f64, n: f64, amp0: f64, amp1: f64, accent: bool) -> f64 {
    let u = into / n;
    if into >= n - 1.0 {
        return 0.0;
    }
    let step = if u < 0.5 { 1.0 } else if u < 0.75 { 0.5 } else { 0.25 };
    let bar_hit = accent && modp(into, 4.0) < step;
    let amp = if bar_hit || !accent { amp0 + (amp1 - amp0) * u } else { GHOST * (0.8 + 0.2 * u) };
    amp * (-PULSE_RATE * modp(into, step)).exp()
}

fn base(typ: Sec, u: f64, rave: bool) -> [f64; 8] {
    let mut b = BASE[typ as usize];
    if typ == Build {
        for k in 0..8 {
            b[k] += (BUILD_END[k] - b[k]) * u;
        }
    }
    if typ == Drop && rave {
        b[2] = DENSITY_RAVE;
    }
    b
}

fn clip(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

/// the `u_ms_*` set (axes: energy, weight, density, brightness, pulse, voice, tension, impact; -1 = unknown).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ms {
    /// 0 live, 1 known song (cache or synthetic): the look-ahead can be trusted
    pub source: f64,
    pub cur: [f64; 8],
    pub sec: [f64; 8],
    pub next: [f64; 8],
    pub change: f64,
    pub change_age: f64,
    pub next_in: f64,
    pub drop_in: f64,
    pub bar_phase: f64,
    pub repeat: f64,
    pub song_pos: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SynthOut {
    pub beat_count: f64,
    pub beat_phase: f64,
    pub beat_bpm: f64,
    pub kick: f64,
    pub drum_mid: f64,
    pub drum_high: f64,
    pub ms: Ms,
    /// (form, section type, pattern variant) for a readout
    pub section: (&'static str, Sec, usize),
}

/// pure function -> the full synthetic set.
pub fn uniforms_at(count: f64, origin: f64, seed: i64) -> SynthOut {
    let pos = (count - origin).max(0.0);
    let (c, pc, cy, i) = locate(pos, seed);
    let s = cy.secs[i];
    let into = pc - s.start;
    let u = into / s.len;
    let rave = FORMS[cy.form].name == "rave";
    let bpm = bpm_located(c, pc, &cy, i, seed);
    let spb = 60.0 / bpm;

    let (mut kick, mid, high);
    if s.typ == Build {
        kick = roll(into, s.len, 0.70, 1.00, true);
        mid = roll(into, s.len, 0.40, 1.00, false);
        high = roll(into, s.len, 0.20, 0.60, false);
    } else {
        let pat = &patterns(s.typ)[s.var];
        kick = voice(pat.kick, into);
        let mut m = voice(pat.mid, into);
        high = voice(pat.high, into);
        if matches!(s.typ, Groove | Drop) && modp(into, FILL_EVERY) >= FILL_EVERY - 1.0 {
            m = m.max((0.55 + 0.45 * modp(into, 1.0)) * (-PULSE_RATE * modp(into, 0.25)).exp());
        }
        mid = m;
    }
    if s.typ == Drop {
        kick = kick.max((-0.8 * into).exp()); // the drop hit itself
    }

    let sec = base(s.typ, if s.typ == Build { 0.5 } else { 0.0 }, rave).map(clip);
    let mut cur = base(s.typ, u, rave);
    cur[0] += 0.06 * (2.0 * std::f64::consts::PI * pos / 8.0).sin();
    cur[1] += 0.10 * (std::f64::consts::PI * modp(pos / 4.0, 1.0)).sin() - 0.05;
    cur[2] += 0.12 * kick;
    cur[3] += 0.08 * (2.0 * std::f64::consts::PI * pos / 5.0).sin();
    if s.typ == Drop {
        cur[7] = (cur[7] * 0.7).max((-into / 4.0).exp()); // impact boom at the drop
    }
    let cur = cur.map(clip);

    // look-ahead: next_in in BEATS, drop_in in SECONDS
    let next_cy = cycle(seed, c + 1);
    let (ntyp, ns, nxt_rave) = if i + 1 < cy.secs.len() { (cy.secs[i + 1].typ, cy.secs[i + 1].start, rave) } else { (next_cy.secs[0].typ, CYCLE, FORMS[next_cy.form].name == "rave") };
    let next = base(ntyp, if ntyp == Build { 0.5 } else { 0.0 }, nxt_rave).map(clip);
    let drop_beats = cy.secs[i + 1..].iter().find(|x| x.typ == Drop).map(|x| x.start - pc).or_else(|| next_cy.secs.iter().find(|x| x.typ == Drop).map(|x| CYCLE + x.start - pc));
    let _ = cy.drop;

    SynthOut {
        beat_count: count,
        beat_phase: modp(count, 1.0),
        beat_bpm: bpm,
        kick: clip(kick),
        drum_mid: clip(mid),
        drum_high: clip(high),
        ms: Ms {
            source: 1.0,
            cur,
            sec,
            next,
            change: (c * 32 + i as i64) as f64,
            change_age: into * spb,
            next_in: ns - pc,
            drop_in: drop_beats.map(|d| d * spb).unwrap_or(-1.0),
            bar_phase: modp(into, 4.0) / 4.0,
            repeat: (s.typ as usize * 8 + s.var) as f64,
            song_pos: pos * spb,
        },
        section: (FORMS[cy.form].name, s.typ, s.var),
    }
}
