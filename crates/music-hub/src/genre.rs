//! GENRE TAPS (2026-11-25, operator: "the genres are what decides if it is even allowed to happen. If that faucet
//! even gets turned on"). The routes say HOW MUCH; a list of genre styles per slot says WHETHER the slot is open in
//! the music playing right now.
//!
//! THE READING: per song a side file `<genre dir>/<pack stem>.gnr` (written on comrade by tools/genre_export.py from
//! the Essentia genre_discogs400 run, derived/<id>/genre.npz): per time step (hop ~0.992 s, patch 2.048 s, pack
//! seconds) the strongest K = 12 of the 400 Discogs styles with their score (probability x255). Style names:
//! `<genre dir>/labels.json` {"classes": [...]} ("Genre---Style", e.g. "Rock---Death Metal").
//! At song time t: every stored score of the steps whose centre lies within SMOOTH_HALF_S of t, weighted by a triangle
//! (1 at t, 0 at +-SMOOTH_HALF_S), summed per style -> SHARES: share_i = score_i / sum of every stored score there, so
//! the shares of everything the tagger hears add up to 1.
//! OPENING of a slot = (sum of the shares of the styles on its list) x gain, at most 1. Even weights; NOT the average
//! over the list (lists are long; an average would always be near 0).
//!
//! Side file format v1 (little-endian; writer tools/genre_export.py):
//!    0 "GNR1" | 4 u16 version | 6 u16 K | 8 u32 n | 12 f32 hop_s | 16 f32 patch_s | 20 f32 offset_s |
//!   24 u16 n_labels | 26 u16 flags (bit 0 = body zlib) | 28 u32 body bytes | 32 body: u16 index[n*K], u8 score[n*K]
//!   step k covers pack seconds [offset_s + k*hop_s, offset_s + k*hop_s + patch_s]; its centre = + patch_s / 2.
use std::collections::HashMap;

/// half-width of the triangle the reading is smoothed with (s): steps within +-1.5 s count (~2.5 s effective)
pub const SMOOTH_HALF_S: f64 = 1.5;
/// a tapped trigger's firing weaker than this (after the opening) is held back (not announced, does not fire)
pub const MIN_STRENGTH: f64 = 0.05;
pub const GAIN_MAX: f64 = 10.0;
pub const WORDS: usize = 7; // 7 x 64 bits >= 400 styles

/// a set of style indices
pub type Mask = [u64; WORDS];

pub fn mask_has(m: &Mask, i: usize) -> bool {
    i < WORDS * 64 && m[i / 64] >> (i % 64) & 1 == 1
}

fn mask_set(m: &mut Mask, i: usize) {
    if i < WORDS * 64 {
        m[i / 64] |= 1 << (i % 64);
    }
}

pub fn mask_count(m: &Mask) -> usize {
    m.iter().map(|w| w.count_ones() as usize).sum()
}

/// lowercase, every run of other characters -> one '_' ("Folk, World, & Country" -> "folk_world_country")
pub fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            if gap && !out.is_empty() {
                out.push('_');
            }
            gap = false;
            out.push(c.to_ascii_lowercase());
        } else {
            gap = true;
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------ labels
pub struct Labels {
    pub names: Vec<String>,
    /// per style: its source name without "genre." ("rock_death_metal")
    pub slugs: Vec<String>,
    /// (family name "Rock", slug "rock", member indices)
    pub families: Vec<(String, String, Vec<u16>)>,
    by_name: HashMap<String, usize>,
    by_lower: HashMap<String, usize>,
    by_slug: HashMap<String, usize>,
}

/// one entry of a tap list: a style, or a whole family written "Family---*"
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Style(usize),
    Family(usize),
}

impl Labels {
    pub fn from_names(names: Vec<String>) -> Labels {
        let mut families: Vec<(String, String, Vec<u16>)> = Vec::new();
        for (i, n) in names.iter().enumerate() {
            let fam = n.split("---").next().unwrap_or(n).to_string();
            match families.iter_mut().find(|f| f.0 == fam) {
                Some(f) => f.2.push(i as u16),
                None => families.push((fam.clone(), slugify(&fam), vec![i as u16])),
            }
        }
        let slugs: Vec<String> = names.iter().map(|n| slugify(n)).collect();
        Labels {
            by_name: names.iter().enumerate().map(|(i, n)| (n.clone(), i)).collect(),
            by_lower: names.iter().enumerate().map(|(i, n)| (n.to_lowercase(), i)).collect(),
            by_slug: slugs.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect(),
            names,
            slugs,
            families,
        }
    }

    pub fn load(path: &str) -> Result<Labels, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let v: serde_json::Value = serde_json::from_slice(&b).map_err(|e| format!("{path}: not JSON: {e}"))?;
        let names: Vec<String> = v["classes"].as_array().ok_or_else(|| format!("{path}: no \"classes\" list"))?.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
        if names.is_empty() || names.len() > WORDS * 64 {
            return Err(format!("{path}: {} style names (want 1..{})", names.len(), WORDS * 64));
        }
        Ok(Labels::from_names(names))
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// the canonical word of an entry (what lists store and show)
    pub fn word(&self, e: &Entry) -> String {
        match e {
            Entry::Style(i) => self.names[*i].clone(),
            Entry::Family(f) => format!("{}---*", self.families[*f].0),
        }
    }

    pub fn family_of(&self, word: &str) -> Option<usize> {
        let w = word.trim();
        self.families.iter().position(|f| f.0 == w || f.0.to_lowercase() == w.to_lowercase() || f.1 == w || format!("genre.{}", f.1) == w)
    }

    /// a list word -> entry. Exact names (as in labels.json); also accepted: any letter case, the source slug
    /// (`rock_death_metal` / `genre.rock_death_metal`), and a whole family as `Rock---*` (or `genre.rock`).
    pub fn find(&self, word: &str) -> Result<Entry, String> {
        let w = word.trim();
        if let Some(i) = self.by_name.get(w).or_else(|| self.by_lower.get(&w.to_lowercase())) {
            return Ok(Entry::Style(*i));
        }
        let sl = w.strip_prefix("genre.").unwrap_or(w);
        if let Some(i) = self.by_slug.get(sl) {
            return Ok(Entry::Style(*i));
        }
        if let Some(fam) = w.strip_suffix("---*").or_else(|| w.strip_suffix("---")) {
            if let Some(f) = self.family_of(fam) {
                return Ok(Entry::Family(f));
            }
        }
        if w.starts_with("genre.") {
            if let Some(f) = self.family_of(w) {
                return Ok(Entry::Family(f));
            }
        }
        Err(self.teach(w))
    }

    /// the teaching message for a word that is no style
    pub fn teach(&self, w: &str) -> String {
        if let Some(f) = self.family_of(w) {
            let (name, _, members) = &self.families[f];
            let ex: Vec<&str> = members.iter().take(4).map(|i| self.names[*i as usize].as_str()).collect();
            return format!("'{w}' is a genre family, not a style: write '{name}---*' for all {} of its styles, or name styles one by one, e.g. {}.", members.len(), ex.join(" | "));
        }
        let dym = self.suggest(w);
        format!(
            "'{w}' is not a genre style. {}Styles are written exactly as in the label list, 'Genre---Style' (e.g. Rock---Death Metal), a whole family as 'Rock---*'; `mhub genre styles <word>` lists the matching ones (families: {}).",
            if dym.is_empty() { String::new() } else { format!("Did you mean {}? ", dym.join(" or ")) },
            self.families.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(", ")
        )
    }

    /// up to 3 close style names: same style part under another family, contained words, then edit distance
    pub fn suggest(&self, w: &str) -> Vec<String> {
        let lw = w.to_lowercase();
        let part = lw.rsplit("---").next().unwrap_or(&lw).trim().to_string();
        let mut out: Vec<String> = Vec::new();
        let push = |s: &String, out: &mut Vec<String>| {
            if out.len() < 3 && !out.contains(s) {
                out.push(s.clone());
            }
        };
        for n in &self.names {
            if n.to_lowercase().rsplit("---").next() == Some(part.as_str()) {
                push(n, &mut out);
            }
        }
        if part.len() >= 3 {
            for n in &self.names {
                let ln = n.to_lowercase();
                if ln.contains(&part) || ln.rsplit("---").next().is_some_and(|p| p.len() >= 3 && part.contains(p)) {
                    push(n, &mut out);
                }
            }
        }
        let mut d: Vec<(usize, &String)> = self.names.iter().map(|n| (crate::hub::lev(&lw, &n.to_lowercase()).min(crate::hub::lev(&part, &n.to_lowercase().rsplit("---").next().unwrap_or("").to_string())), n)).collect();
        d.sort_by_key(|x| x.0);
        let lim = (part.len() / 3).max(2);
        for (k, n) in d {
            if k <= lim {
                push(n, &mut out);
            }
        }
        out
    }

    pub fn mask(&self, entries: &[Entry]) -> Mask {
        let mut m = [0u64; WORDS];
        for e in entries {
            match e {
                Entry::Style(i) => mask_set(&mut m, *i),
                Entry::Family(f) => {
                    for i in &self.families[*f].2 {
                        mask_set(&mut m, *i as usize);
                    }
                }
            }
        }
        m
    }
}

// ------------------------------------------------------------------------------------------------ reading
#[derive(Debug)]
pub struct Reading {
    pub path: String,
    pub hop: f64,
    pub patch: f64,
    pub offset: f64,
    pub k: usize,
    pub n: usize,
    pub n_labels: usize,
    idx: Vec<u16>,
    sc: Vec<u8>,
}

impl Reading {
    pub fn parse(path: &str, b: &[u8]) -> Result<Reading, String> {
        if b.len() < 32 || &b[0..4] != b"GNR1" {
            return Err(format!("{path}: not a genre side file (no GNR1 header)"));
        }
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as f64;
        let (ver, k, n) = (u16_at(4), u16_at(6), u32_at(8));
        let (hop, patch, offset) = (f32_at(12), f32_at(16), f32_at(20));
        let (n_labels, flags, blen) = (u16_at(24), u16_at(26), u32_at(28));
        if ver != 1 {
            return Err(format!("{path}: side file version {ver}, this hub reads version 1"));
        }
        if k == 0 || k > 64 || n == 0 || !(hop > 0.05 && hop < 60.0) || !patch.is_finite() || !offset.is_finite() || b.len() < 32 + blen {
            return Err(format!("{path}: damaged header (K {k}, n {n}, hop {hop}, body {blen} of {} bytes)", b.len().saturating_sub(32)));
        }
        let raw = &b[32..32 + blen];
        let body = if flags & 1 == 1 { miniz_oxide::inflate::decompress_to_vec_zlib(raw).map_err(|e| format!("{path}: body does not inflate: {e:?}"))? } else { raw.to_vec() };
        if body.len() != n * k * 3 {
            return Err(format!("{path}: body is {} bytes, header says {} steps x {k} styles x 3", body.len(), n));
        }
        let idx: Vec<u16> = body[..n * k * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        if idx.iter().any(|i| *i as usize >= n_labels) {
            return Err(format!("{path}: a style index is beyond its {n_labels} labels"));
        }
        let sc = body[n * k * 2..].to_vec();
        Ok(Reading { path: path.into(), hop, patch, offset, k, n, n_labels, idx, sc })
    }

    pub fn load(path: &str) -> Result<Reading, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Reading::parse(path, &b)
    }

    /// (step, weight) pairs of the smoothing triangle at t (at least one step: t is held inside the song)
    fn window(&self, t: f64, mut f: impl FnMut(usize, f64)) {
        let x = ((t - self.offset - self.patch / 2.0) / self.hop).clamp(0.0, (self.n - 1) as f64);
        let h = (SMOOTH_HALF_S / self.hop).max(0.5);
        let k0 = (x - h).ceil().max(0.0) as usize;
        let k1 = ((x + h).floor() as usize).min(self.n - 1);
        let mut any = false;
        for k in k0..=k1 {
            let w = 1.0 - (k as f64 - x).abs() / h;
            if w > 0.0 {
                f(k, w);
                any = true;
            }
        }
        if !any {
            f(x.round() as usize, 1.0);
        }
    }

    /// the share of the styles in `m` at t (0..1); None when the tagger stored nothing there
    pub fn fraction(&self, m: &Mask, t: f64) -> Option<f64> {
        let (mut num, mut den) = (0.0, 0.0);
        self.window(t, |k, w| {
            for j in k * self.k..(k + 1) * self.k {
                let s = self.sc[j] as f64 * w;
                den += s;
                if mask_has(m, self.idx[j] as usize) {
                    num += s;
                }
            }
        });
        (den > 0.0).then(|| (num / den).clamp(0.0, 1.0))
    }

    /// every style's share at t, strongest first (only styles with a share > 0); empty when nothing is stored
    pub fn shares(&self, t: f64) -> Vec<(usize, f64)> {
        // a few steps x K styles: a small list beats a map (this runs every frame for hub_genre)
        let mut acc: Vec<(usize, f64)> = Vec::with_capacity(4 * self.k);
        let mut den = 0.0;
        self.window(t, |k, w| {
            for j in k * self.k..(k + 1) * self.k {
                let s = self.sc[j] as f64 * w;
                den += s;
                let i = self.idx[j] as usize;
                match acc.iter_mut().find(|x| x.0 == i) {
                    Some(x) => x.1 += s,
                    None => acc.push((i, s)),
                }
            }
        });
        if den <= 0.0 {
            return Vec::new();
        }
        let mut v: Vec<(usize, f64)> = acc.into_iter().filter(|x| x.1 > 0.0).map(|(i, s)| (i, s / den)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    pub fn duration(&self) -> f64 {
        self.offset + (self.n - 1) as f64 * self.hop + self.patch
    }
}

/// writes a side file (uncompressed; tests and tools). rows: per step up to K (style, score) pairs, strongest first
pub fn encode(rows: &[Vec<(u16, u8)>], k: usize, hop: f32, patch: f32, offset: f32, n_labels: u16) -> Vec<u8> {
    let mut idx = Vec::new();
    let mut sc = Vec::new();
    for r in rows {
        for j in 0..k {
            let (i, s) = r.get(j).copied().unwrap_or((0, 0));
            idx.extend_from_slice(&i.to_le_bytes());
            sc.push(s);
        }
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"GNR1");
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&(k as u16).to_le_bytes());
    b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    b.extend_from_slice(&hop.to_le_bytes());
    b.extend_from_slice(&patch.to_le_bytes());
    b.extend_from_slice(&offset.to_le_bytes());
    b.extend_from_slice(&n_labels.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    b.extend_from_slice(&((idx.len() + sc.len()) as u32).to_le_bytes());
    b.extend_from_slice(&idx);
    b.extend_from_slice(&sc);
    b
}

/// where a pack's side file and the label list live: `genre_dir` if given, else `<pack dir>/../genre_v1`
pub fn genre_dir_for(pack: &str, genre_dir: Option<&str>) -> String {
    if let Some(d) = genre_dir {
        return d.to_string();
    }
    let p = std::path::Path::new(pack);
    let parent = p.parent().and_then(|d| d.parent()).map(|d| d.to_string_lossy().into_owned()).unwrap_or_else(|| ".".into());
    format!("{parent}/genre_v1")
}

pub fn side_path(pack: &str, genre_dir: Option<&str>) -> String {
    let stem = std::path::Path::new(pack).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    format!("{}/{stem}.gnr", genre_dir_for(pack, genre_dir))
}

// ------------------------------------------------------------------------------------------------ HUB_GENRE lines
/// one `// HUB_GENRE <slot> [gain <x>] [: style | style ...]` line, split (names not yet checked)
#[derive(Clone, Debug, PartialEq)]
pub struct GenreLine {
    pub slot: String,
    pub gain: Option<f64>,
    pub styles: Vec<String>,
}

pub fn parse_line(body: &str) -> Result<GenreLine, String> {
    let (head, tail) = match body.split_once(':') {
        Some((h, t)) => (h.trim(), Some(t)),
        None => (body.trim(), None),
    };
    let toks: Vec<&str> = head.split_whitespace().collect();
    let Some(slot) = toks.first() else { return Err("a HUB_GENRE line is '// HUB_GENRE <slot> [gain <x>] : Style---A | Style---B ...'".into()) };
    let mut gain = None;
    let mut i = 1;
    while i < toks.len() {
        match toks[i] {
            "gain" => {
                let v: f64 = toks.get(i + 1).and_then(|x| x.parse().ok()).ok_or_else(|| format!("HUB_GENRE {slot}: 'gain' needs a number 0..{GAIN_MAX}"))?;
                if !v.is_finite() || !(0.0..=GAIN_MAX).contains(&v) {
                    return Err(format!("HUB_GENRE {slot}: gain must be 0..{GAIN_MAX}, got {v}"));
                }
                gain = Some(v);
                i += 2;
            }
            w => return Err(format!("HUB_GENRE {slot}: unknown word '{w}' before the ':' (only 'gain <x>' goes there; the styles follow the ':', separated by '|')")),
        }
    }
    let styles: Vec<String> = tail.map(|t| t.split('|').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default();
    if styles.is_empty() && gain.is_none() {
        return Err(format!("HUB_GENRE {slot}: no styles after the ':' (and no gain)"));
    }
    Ok(GenreLine { slot: slot.to_string(), gain, styles })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels() -> Labels {
        Labels::from_names(["Rock---Death Metal", "Rock---Thrash", "Electronic---Gabber", "Folk, World, & Country---Polka", "Pop---Ballad"].iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn names_and_teaching() {
        let l = labels();
        assert_eq!(l.find("Rock---Thrash"), Ok(Entry::Style(1)));
        assert_eq!(l.find("rock---thrash"), Ok(Entry::Style(1)));
        assert_eq!(l.find("genre.folk_world_country_polka"), Ok(Entry::Style(3)));
        assert_eq!(l.find("Rock---*"), Ok(Entry::Family(0)));
        assert_eq!(l.find("genre.rock"), Ok(Entry::Family(0)));
        assert_eq!(mask_count(&l.mask(&[Entry::Family(0), Entry::Style(1), Entry::Style(4)])), 3);
        let e = l.find("Thrash").unwrap_err();
        assert!(e.contains("Did you mean Rock---Thrash"), "{e}");
        let e = l.find("Rock---Deth Metal").unwrap_err();
        assert!(e.contains("Rock---Death Metal"), "{e}");
        let e = l.find("Rock").unwrap_err();
        assert!(e.contains("Rock---*"), "{e}");
        assert_eq!(slugify("Folk, World, & Country---Polka"), "folk_world_country_polka");
    }

    #[test]
    fn line_parse() {
        let g = parse_line("wall_dash : Rock---Death Metal | Rock---Thrash |  Electronic---Gabber ").unwrap();
        assert_eq!(g.slot, "wall_dash");
        assert_eq!(g.styles.len(), 3);
        assert_eq!(g.styles[2], "Electronic---Gabber");
        let g = parse_line("braid gain 1.5").unwrap();
        assert_eq!((g.gain, g.styles.len()), (Some(1.5), 0));
        let g = parse_line("braid gain 2 : Folk, World, & Country---Polka").unwrap();
        assert_eq!(g.styles, vec!["Folk, World, & Country---Polka".to_string()]);
        assert!(parse_line("braid").is_err());
        assert!(parse_line("braid gain 99 : Pop---Ballad").is_err());
        assert!(parse_line("braid loud : Pop---Ballad").is_err());
    }

    /// shares add up to 1; opening = sum of the listed shares; the triangle smooths across steps
    #[test]
    fn shares_and_opening() {
        // steps 0..9 every 1 s: style 0 (200) + style 1 (50); steps 10..19: style 2 (100) + style 1 (100)
        let rows: Vec<Vec<(u16, u8)>> = (0..20).map(|k| if k < 10 { vec![(0, 200), (1, 50)] } else { vec![(2, 100), (1, 100)] }).collect();
        let b = encode(&rows, 12, 1.0, 2.0, 0.0, 5);
        let r = Reading::parse("t.gnr", &b).unwrap();
        let t = 5.0 + 1.0; // centre of step 5 = 5 + patch/2
        let s = r.shares(t);
        assert!((s.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(s[0].0, 0);
        assert!((s[0].1 - 0.8).abs() < 1e-9 && (s[1].1 - 0.2).abs() < 1e-9);
        let l = labels();
        let m0 = l.mask(&[Entry::Style(0)]);
        assert!((r.fraction(&m0, t).unwrap() - 0.8).abs() < 1e-9);
        let both = l.mask(&[Entry::Style(0), Entry::Style(1)]);
        assert!((r.fraction(&both, t).unwrap() - 1.0).abs() < 1e-9);
        assert!((r.fraction(&l.mask(&[Entry::Style(4)]), t).unwrap()).abs() < 1e-9);
        // late in the song: style 2 half, style 1 half
        assert!((r.fraction(&l.mask(&[Entry::Style(2)]), 16.0).unwrap() - 0.5).abs() < 1e-9);
        // at the seam the triangle blends: strictly between the two plateaus, and continuous
        let a = r.fraction(&m0, 10.4).unwrap();
        let b2 = r.fraction(&m0, 10.6).unwrap();
        assert!(a > 0.0 && a < 0.8 && b2 < a && (a - b2) < 0.15, "{a} {b2}");
        // outside the song: held at the ends
        assert!((r.fraction(&m0, -50.0).unwrap() - 0.8).abs() < 1e-9);
        assert!(r.fraction(&m0, 500.0).unwrap().abs() < 1e-9);
        // nothing stored -> no reading there
        let z = Reading::parse("z.gnr", &encode(&[vec![(0, 0)]], 12, 1.0, 2.0, 0.0, 5)).unwrap();
        assert!(z.fraction(&m0, 0.0).is_none() && z.shares(0.0).is_empty());
    }

    #[test]
    fn damaged_and_paths() {
        assert!(Reading::parse("x", b"GNR1").is_err());
        let mut b = encode(&[vec![(9, 10)]], 12, 1.0, 2.0, 0.0, 5);
        assert!(Reading::parse("x", &b).unwrap_err().contains("beyond"));
        b.truncate(40);
        assert!(Reading::parse("x", &b).is_err());
        assert!(Reading::load("/nonexistent/x.gnr").is_err());
        assert_eq!(side_path("/a/b/features_v2/Song X.1.npz", None), "/a/b/genre_v1/Song X.1.gnr");
        assert_eq!(side_path("/a/b/features_v2/S.npz", Some("/g")), "/g/S.gnr");
    }
}
