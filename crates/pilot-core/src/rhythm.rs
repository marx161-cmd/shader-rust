//! pilot/rhythm.py: per-song hits (drum-row files, v2 kick/snare, ACCENTS = summed stems), project_live and the
//! driver's grid_hits. Where the phone and desktop rhythm.py differ (the drums dir, the phone's v2-dir pack lookup, the
//! desktop's derived loud_stems fallback for ACCENTS) a RhythmCfg says which. Live accents: live.rs.
use crate::npz::Npz;
use std::path::Path;

/// per-host rhythm.py differences.
#[derive(Clone, Debug, Default)]
pub struct RhythmCfg {
    /// rhythm.DRUMS_DIR: the drum-row files (<stem>.drums.npz)
    pub drums_dir: String,
    /// phone: a song npz that does not exist is looked up in this v2 pack dir (resolve_pack); desktop: None
    pub v2_dir: Option<String>,
    /// desktop: ACCENTS falls back to <derived>/<song_id>/loud_stems.npz for a pack without stemloud curves; phone: None
    pub derived_dir: Option<String>,
}

pub const THR: f64 = 0.08;
pub const GAP_S: f64 = 0.28;
pub const BASE_S: f64 = 1.0;
const W_RANGE: [f32; 3] = [1.0, 0.8, 0.5];
const W_FULL: f32 = 0.25;
pub const MAX_RATE: f64 = 3.0;
const V2_W_KICK: f32 = 1.0;
const V2_W_SNARE: f32 = 0.9;
const V2_ACT_FULL: f32 = 0.8;
const V2_ACT_FLOOR: f32 = 0.3;
const STEMS6: [&str; 6] = ["drums", "bass", "other", "vocals", "guitar", "piano"];
const NORM_LO_DB: f64 = -60.0;

pub fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "/data/data/com.termux/files/home".into())
}

pub fn expanduser(p: &str) -> String {
    if p == "~" {
        home()
    } else if let Some(r) = p.strip_prefix("~/") {
        format!("{}/{}", home(), r)
    } else {
        p.to_string()
    }
}

pub fn basename(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

pub fn exists(p: &str) -> bool {
    Path::new(p).exists()
}

/// rhythm.drums_path_for: <drums_dir>/<basename minus its last 4 characters>.drums.npz
pub fn drums_path_for(cfg: &RhythmCfg, features_npz: &str) -> String {
    let b: Vec<char> = basename(features_npz).chars().collect();
    let stem: String = if b.len() >= 4 { b[..b.len() - 4].iter().collect() } else { String::new() };
    format!("{}/{}.drums.npz", cfg.drums_dir, stem)
}

pub fn norm_db(db: f64) -> f64 {
    ((db - NORM_LO_DB) / -NORM_LO_DB).max(0.0).min(1.0)
}

/// numpy's pairwise sum for a short f64 array (n <= 128: 8 accumulators).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += *x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

/// the shaders' rule on one 60 Hz level track -> [(t s, strength)].
pub fn hits_of(level: &[f64]) -> Vec<(f64, f64)> {
    let a = (-(1.0 / 60.0) / BASE_S).exp();
    let mut base = level[0];
    let mut ex = vec![0.0; level.len()];
    for (i, v) in level.iter().enumerate() {
        base = a * base + (1.0 - a) * v;
        ex[i] = v - base;
    }
    let (mut last, mut out) = (-9.0, Vec::new());
    for i in 0..level.len() {
        if ex[i] > THR && i as f64 / 60.0 - last > GAP_S {
            let m = ex[i..(i + 4).min(ex.len())].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            out.push((i as f64 / 60.0, m));
            last = i as f64 / 60.0;
        }
    }
    out
}

/// a song's hits: t (f64, sorted), w (f32).
pub struct Hits {
    pub t: Vec<f64>,
    pub w: Vec<f32>,
    pub rate_per_s: f64,
}

impl Hits {
    pub fn between(&self, t0: f64, t1: f64) -> (Vec<f64>, Vec<f32>) {
        let i = crate::clock::searchsorted(&self.t, t0, false);
        let j = crate::clock::searchsorted(&self.t, t1, false);
        if j <= i {
            return (vec![], vec![]);
        }
        (self.t[i..j].to_vec(), self.w[i..j].to_vec())
    }
}

/// Python's json.loads accepts the bare NaN / Infinity / -Infinity tokens (a pack's meta_json has them): parse with
/// those (outside strings) read as null.
pub fn py_json(b: &[u8]) -> Option<serde_json::Value> {
    if let Ok(v) = serde_json::from_slice(b) {
        return Some(v);
    }
    let t = std::str::from_utf8(b).ok()?;
    let mut o = String::with_capacity(t.len());
    let (mut in_str, mut esc) = (false, false);
    let mut i = 0;
    let by = t.as_bytes();
    while i < by.len() {
        let c = by[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
        } else if c == b'"' {
            in_str = true;
        } else {
            let rest = &t[i..];
            let tok = ["-Infinity", "Infinity", "NaN"].iter().find(|k| rest.starts_with(**k));
            if let Some(k) = tok {
                o.push_str("null");
                i += k.len();
                continue;
            }
        }
        let ch = rest_char(t, i);
        o.push(ch);
        i += ch.len_utf8();
    }
    serde_json::from_str(&o).ok()
}

fn rest_char(t: &str, i: usize) -> char {
    t[i..].chars().next().unwrap()
}

fn duration_of(z: &Npz) -> Option<f64> {
    if z.has("duration_s") {
        return z.f64("duration_s").ok().and_then(|v| v.first().copied());
    }
    if z.has("meta_json") {
        let m = z.get("meta_json").ok()?;
        let j: serde_json::Value = py_json(m.bytes())?;
        return j.get("duration_s")?.as_f64();
    }
    None
}

/// drum-row file (SongHits, ranges (0,)).
pub fn song_hits_row(path: &str) -> Result<Hits, String> {
    let z = Npz::open(path).map_err(|e| e.to_string())?;
    let h = z.f64("hits").map_err(|e| e.to_string())?;
    let dur = z.f64("duration_s").map_err(|e| e.to_string())?[0];
    let d = dur.max(1e-9);
    let mut rows: Vec<(f32, f32, f32)> = h.chunks_exact(3).map(|c| (c[0] as f32, c[1] as f32, c[2] as f32))
        .filter(|r| r.1 as i64 == 0).collect();
    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let t: Vec<f64> = rows.iter().map(|r| r.0 as f64).collect();
    let w: Vec<f32> = rows.iter().map(|r| W_RANGE[r.1 as i64 as usize] * (r.2 / W_FULL).max(0.3).min(1.0)).collect();
    Ok(Hits { rate_per_s: t.len() as f64 / d, t, w })
}

/// v2_hits: kick/snare (k, 3) -> NMS at V2_GAP_S.
fn v2_hits(kick: &[f64], snare: &[f64]) -> Hits {
    let mut all: Vec<(f64, f32, i8)> = vec![];
    for (arr, base, kd) in [(kick, V2_W_KICK, 0i8), (snare, V2_W_SNARE, 1i8)] {
        for c in arr.chunks_exact(3) {
            let (t, act) = (c[0] as f32, c[1] as f32);
            if !(t.is_finite() && t >= 0.0) {
                continue;
            }
            let w = base * (act / V2_ACT_FULL).max(V2_ACT_FLOOR).min(1.0);
            all.push((t as f64, w, kd));
        }
    }
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (&all[a], &all[b]);
        (-x.1).partial_cmp(&-y.1).unwrap().then(x.0.partial_cmp(&y.0).unwrap()).then(x.2.cmp(&y.2))
    });
    let mut kept: Vec<usize> = vec![];
    let mut taken: Vec<f64> = vec![];
    for i in order {
        if taken.iter().any(|tk| (tk - all[i].0).abs() < GAP_S) {
            continue;
        }
        kept.push(i);
        taken.push(all[i].0);
    }
    kept.sort_by(|&a, &b| all[a].0.partial_cmp(&all[b].0).unwrap().then(all[a].2.cmp(&all[b].2)));
    Hits { t: kept.iter().map(|&i| all[i].0).collect(), w: kept.iter().map(|&i| all[i].1).collect(), rate_per_s: 0.0 }
}

fn resolve_pack(cfg: &RhythmCfg, npz: &str) -> String {
    if let Some(d) = cfg.v2_dir.as_ref() {
        if !npz.is_empty() && !exists(npz) {
            let c = format!("{}/{}", d, basename(npz));
            if exists(&c) {
                return c;
            }
        }
    }
    npz.to_string()
}

/// PILOT_RHYTHM=v2: (hits | None, source, why).
pub fn load_song_hits_v2(cfg: &RhythmCfg, npz: &str) -> (Option<Hits>, &'static str, String) {
    let mut why;
    let p = resolve_pack(cfg, npz);
    let r: Result<(Option<Hits>, String), String> = (|| {
        if p.is_empty() || !exists(&p) {
            return Ok((None, "no features file".to_string()));
        }
        let z = Npz::open(&p).map_err(|e| e.to_string())?;
        if !z.has("drum_kick") && !z.has("drum_snare") {
            return Ok((None, "not a v2 pack (no drum_kick / drum_snare)".to_string()));
        }
        let k = if z.has("drum_kick") { z.f64("drum_kick").map_err(|e| e.to_string())? } else { vec![] };
        let s = if z.has("drum_snare") { z.f64("drum_snare").map_err(|e| e.to_string())? } else { vec![] };
        let dur = duration_of(&z).ok_or("no duration")?;
        let mut h = v2_hits(&k, &s);
        h.rate_per_s = h.t.len() as f64 / dur.max(1e-9);
        if h.t.is_empty() {
            return Ok((None, "v2 pack without kick / snare hits".to_string()));
        }
        if h.rate_per_s > MAX_RATE {
            return Ok((None, format!("v2 hits refused: drum hit rate {:.2}/s exceeds {MAX_RATE:.1}/s: not the drums rule", h.rate_per_s)));
        }
        let why = format!("{} hits {:.2}/s", h.t.len(), h.rate_per_s);
        Ok((Some(h), why))
    })();
    match r {
        Ok((Some(h), w)) => return (Some(h), "v2", w),
        Ok((None, w)) => why = w,
        Err(e) => why = format!("v2 pack unreadable: {e}"),
    }
    let dp = drums_path_for(cfg, npz);
    if exists(&dp) {
        match song_hits_row(&dp) {
            Ok(h) => {
                let w = format!("{why}; drum row {} hits {:.2}/s", h.t.len(), h.rate_per_s);
                return (Some(h), "row", w);
            }
            Err(e) => why = format!("{why}; drums file unreadable: {e}"),
        }
    } else {
        why = format!("{why}; no drums file");
    }
    (None, "grid", why)
}

fn power_sum_norm(curves: &[Vec<f64>]) -> Vec<f64> {
    let n = curves.iter().map(|c| c.len()).min().unwrap_or(0);
    let mut p = vec![0.0f64; n];
    for c in curves {
        for i in 0..n {
            p[i] += 10f64.powf(c[i] / 10.0);
        }
    }
    p.iter().map(|x| norm_db(10.0 * x.max(1e-30).log10())).collect()
}

/// the summed-stem accent curve (60 Hz, 0..1).
fn accent_level(z: &Npz) -> Result<Option<Vec<f64>>, String> {
    let names: Vec<String> = STEMS6.iter().map(|s| format!("stemloud60_{s}_punch_db")).filter(|k| z.has(k)).collect();
    if names.is_empty() {
        return Ok(None);
    }
    let curves: Vec<Vec<f64>> = names.iter().map(|k| z.f64(k)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
    Ok(Some(power_sum_norm(&curves)))
}

/// desktop: the same curve from the analysis farm's per-song loud_stems.npz.
fn accent_level_derived(dir: &str, song_id: Option<&str>) -> Result<Option<Vec<f64>>, String> {
    let sid = match song_id { Some(s) if !s.is_empty() => s, _ => return Ok(None) };
    let p = format!("{dir}/{sid}/loud_stems.npz");
    if !exists(&p) {
        return Ok(None);
    }
    let q = Npz::open(&p).map_err(|e| e.to_string())?;
    let names: Vec<String> = STEMS6.iter().map(|s| format!("{s}_60_punch_db")).filter(|k| q.has(k)).collect();
    if names.is_empty() {
        return Ok(None);
    }
    let curves: Vec<Vec<f64>> = names.iter().map(|k| q.f64(k)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
    Ok(Some(power_sum_norm(&curves)))
}

/// the meta_json dict of a pack, when it has one.
fn meta_of(z: &Npz) -> Option<serde_json::Value> {
    if !z.has("meta_json") {
        return None;
    }
    let m = z.get("meta_json").ok()?;
    py_json(m.bytes())
}

/// PILOT_RHYTHM=accents: (hits | None, 'accents' | 'live', why). Never fails.
pub fn load_song_hits_accents(cfg: &RhythmCfg, npz: &str) -> (Option<Hits>, &'static str, String) {
    let p = resolve_pack(cfg, npz);
    if p.is_empty() || !exists(&p) {
        return (None, "live", "no pack".into());
    }
    let r: Result<(Hits, bool), String> = (|| {
        let z = Npz::open(&p).map_err(|e| e.to_string())?;
        let lvl = accent_level(&z)?;
        if let Some(dd) = cfg.derived_dir.as_ref() {
            // desktop SongHitsAccents: duration = duration_s | meta duration_s | len(curve) / 60; no curves in the
            // pack -> the derived loud_stems of the meta's song_id
            let meta = meta_of(&z);
            let mut dur = if z.has("duration_s") {
                z.f64("duration_s").map_err(|e| e.to_string())?.first().copied().unwrap_or(0.0)
            } else if let Some(m) = meta.as_ref() {
                m.get("duration_s").and_then(|x| x.as_f64()).ok_or("KeyError('duration_s')")?
            } else {
                lvl.as_ref().map(|l| l.len() as f64 / 60.0).unwrap_or(0.0)
            };
            let mut derived = false;
            let lvl = match lvl {
                Some(l) => l,
                None => {
                    derived = true;
                    let sid = meta.as_ref().and_then(|m| m.get("song_id")).and_then(|x| x.as_str());
                    let l = accent_level_derived(dd, sid)?;
                    if let Some(l) = l.as_ref() {
                        if dur == 0.0 {
                            dur = l.len() as f64 / 60.0;
                        }
                    }
                    l.ok_or("ValueError('no stemloud60_*_punch_db curves (pack or derived)')")?
                }
            };
            let h = hits_of(&lvl);
            let t: Vec<f64> = h.iter().map(|x| x.0).collect();
            let w: Vec<f32> = h.iter().map(|x| x.1 as f32).collect();
            return Ok((Hits { rate_per_s: t.len() as f64 / dur.max(1e-9), t, w }, derived));
        }
        let dur = match duration_of(&z) {
            Some(d) => d,
            None => lvl.as_ref().map(|l| l.len() as f64 / 60.0).unwrap_or(0.0),
        };
        let lvl = lvl.ok_or("ValueError('no stemloud60_*_punch_db curves')")?;
        let h = hits_of(&lvl);
        let t: Vec<f64> = h.iter().map(|x| x.0).collect();
        let w: Vec<f32> = h.iter().map(|x| x.1 as f32).collect();
        Ok((Hits { rate_per_s: t.len() as f64 / dur.max(1e-9), t, w }, false))
    })();
    match r {
        Ok((h, _)) if h.t.is_empty() => (None, "live", "pack has no accents".into()),
        Ok((h, derived)) => {
            let flag = if h.rate_per_s > MAX_RATE { " (ABOVE 3/s: filter too loose?)" } else { "" };
            let org = if derived { " from derived" } else { "" };
            let why = format!("{} accents {:.2}/s{flag}{org}", h.t.len(), h.rate_per_s);
            (Some(h), "accents", why)
        }
        Err(e) => (None, "live", format!("pack unreadable: {e}")),
    }
}

pub fn env_rhythm() -> Option<String> {
    std::env::var("PILOT_RHYTHM").ok()
}

/// 'v2' | 'row' | None (unset)
pub fn rhythm_mode() -> Option<&'static str> {
    env_rhythm().map(|v| if v.trim().to_lowercase() == "v2" { "v2" } else { "row" })
}

pub fn accents_mode() -> bool {
    env_rhythm().map(|v| v.trim().to_lowercase() == "accents").unwrap_or(false)
}

/// repeat the last `bars` bars of live accents forward (relative to the plan start).
pub fn project_live(recent: &[(f64, f64)], beat_s: f64, t_from: f64, h: f64) -> (Vec<f64>, Vec<f32>) {
    let p = 2.0 * 4.0 * beat_s.max(1e-3);
    let mut out: Vec<(f64, f32)> = vec![];
    for &(ago, w) in recent {
        if ago > p {
            continue;
        }
        let mut k = 1.0;
        loop {
            let t = -ago + k * p - t_from;
            if t >= h {
                break;
            }
            if t >= 0.0 {
                out.push((t, w as f32));
            }
            k += 1.0;
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    (out.iter().map(|x| x.0).collect(), out.iter().map(|x| x.1).collect())
}

pub const GRID_W: f32 = 0.5;
pub const GRID_W_DOWN: f32 = 0.7;

/// the beat grid as a hit list (quarter notes after the plan start).
pub fn grid_hits(b0: f64, beat_s: f64, h: f64) -> (Vec<f64>, Vec<f32>) {
    let n0 = b0.floor() as i64 + 1;
    let (mut ts, mut ws) = (vec![], vec![]);
    let mut n = n0;
    loop {
        let t = (n as f64 - b0) * beat_s;
        if t > h {
            break;
        }
        if t > 1e-9 {
            ts.push(t);
            ws.push(if n.rem_euclid(4) == 0 { GRID_W_DOWN } else { GRID_W });
        }
        n += 1;
    }
    (ts, ws)
}
