//! SLOTS: what a shader lets itself be driven by, declared in its own source as one comment line each:
//!   // HUB_SLOT <name> : trigger [lead <s>] [gap <s>] [combine strongest|sum] : <one plain sentence>
//!   // HUB_SLOT <name> : level <lo>..<hi> [smooth <s>] [rest <v>] [combine sum|strongest] : <one plain sentence>
//! and optionally the shader's shipped patch (what `mhub reset` returns to), one route per line, same words as
//! `mhub route add`:
//!   // HUB_ROUTE <from> <to> [amount|auto] [threshold <x>] [curve <x>] [invert] [decay <s>] [when <source> above|below <x>]
//! and its GENRE TAPS (genre.rs; several lines per slot add up; style names exactly as in the label list, '|' between):
//!   // HUB_GENRE <slot> [gain <x>] : Rock---Death Metal | Rock---Thrash | Electronic---Gabber
//! The feed name is the shader's `#define FEED <name>` (ShaderEditor SIM FEED).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Combine {
    Strongest,
    Sum,
}

impl Combine {
    pub fn word(self) -> &'static str {
        match self {
            Combine::Strongest => "strongest",
            Combine::Sum => "sum",
        }
    }
}

#[derive(Clone, Debug)]
pub enum SlotKind {
    Level { lo: f64, hi: f64 },
    Trigger,
}

#[derive(Clone, Debug)]
pub struct Slot {
    pub name: String,
    pub kind: SlotKind,
    pub sentence: String,
    /// trigger: announce a firing this many seconds ahead
    pub lead: f64,
    /// trigger: at least this many seconds between firings (the first one wins)
    pub gap: f64,
    /// level: one-pole smoothing time constant (s), 0 = none
    pub smooth: f64,
    /// level: the value while no route has anything to say (no song known, every route gated)
    pub rest: f64,
    pub combine: Combine,
}

impl Slot {
    pub fn is_trigger(&self) -> bool {
        matches!(self.kind, SlotKind::Trigger)
    }
    pub fn range(&self) -> (f64, f64) {
        match self.kind {
            SlotKind::Level { lo, hi } => (lo, hi),
            SlotKind::Trigger => (0.0, 1.0),
        }
    }
    pub fn uniform(&self) -> String {
        format!("hub_{}", self.name)
    }
    /// the properties as written in the HUB_SLOT line's middle part
    pub fn spec(&self) -> String {
        match self.kind {
            SlotKind::Trigger => format!("trigger lead {} gap {} combine {}", fmt(self.lead), fmt(self.gap), self.combine.word()),
            SlotKind::Level { lo, hi } => format!("level {}..{} smooth {} rest {} combine {}", fmt(lo), fmt(hi), fmt(self.smooth), fmt(self.rest), self.combine.word()),
        }
    }
}

pub fn fmt(x: f64) -> String {
    let s = format!("{:.3}", x);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

#[derive(Clone, Debug, Default)]
pub struct ShaderInfo {
    pub path: String,
    pub feed: Option<String>,
    pub slots: Vec<Slot>,
    /// the HUB_ROUTE lines (words after HUB_ROUTE), checked when they are applied
    pub default_routes: Vec<String>,
    /// the HUB_GENRE lines (line number, words after HUB_GENRE), checked against the label list by the hub
    pub genre_lines: Vec<(usize, String)>,
    /// problems with the HUB_ SLOT lines (shown in describe; the bad line is skipped)
    pub warnings: Vec<String>,
}

pub const MAX_SLOTS: usize = 32;
/// "hub_" + name must fit ShaderEditor's 31-byte record name
pub const MAX_NAME: usize = 27;

fn valid_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= MAX_NAME && n.chars().next().is_some_and(|c| c.is_ascii_lowercase() || c == '_') && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// ShaderEditor's rule: ^#define[ \t]+FEED[ \t]+([A-Za-z0-9_.-]+)[ \t]*$ (first match)
pub fn feed_name(src: &str) -> Option<String> {
    for line in src.lines() {
        let l = line.trim_end_matches('\r');
        let Some(rest) = l.strip_prefix("#define") else { continue };
        if !rest.starts_with([' ', '\t']) {
            continue;
        }
        let rest = rest.trim_start_matches([' ', '\t']);
        let Some(rest) = rest.strip_prefix("FEED") else { continue };
        if !rest.starts_with([' ', '\t']) {
            continue;
        }
        let name = rest.trim_matches([' ', '\t']);
        if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-') {
            return Some(name.to_string());
        }
    }
    None
}

fn comment_body<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let l = line.trim().strip_prefix("//")?.trim_start();
    let rest = l.strip_prefix(tag)?;
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    Some(rest.trim())
}

fn parse_num(tok: Option<&&str>, what: &str, lo: f64, hi: f64) -> Result<f64, String> {
    let t = tok.ok_or_else(|| format!("'{what}' needs a number after it"))?;
    let v: f64 = t.parse().map_err(|_| format!("'{what}' needs a number, got '{t}'"))?;
    if !v.is_finite() || v < lo || v > hi {
        return Err(format!("'{what}' must be between {} and {}, got {t}", fmt(lo), fmt(hi)));
    }
    Ok(v)
}

pub fn parse_slot(body: &str) -> Result<Slot, String> {
    let parts: Vec<&str> = body.splitn(3, ':').map(str::trim).collect();
    if parts.len() < 3 {
        return Err("a HUB_SLOT line is '// HUB_SLOT <name> : trigger|level <lo>..<hi> [properties] : <sentence>'".into());
    }
    let name = parts[0];
    if !valid_name(name) {
        return Err(format!("slot name '{name}' must be lowercase letters, digits and _ (at most {MAX_NAME} characters)"));
    }
    let toks: Vec<&str> = parts[1].split_whitespace().collect();
    let mut slot = Slot { name: name.into(), kind: SlotKind::Trigger, sentence: parts[2].into(), lead: 1.0, gap: 0.0, smooth: 0.0, rest: 0.0, combine: Combine::Strongest };
    let mut i = 1;
    match toks.first().copied() {
        Some("trigger") => {}
        Some("level") => {
            let (lo, hi) = match toks.get(1).and_then(|r| r.split_once("..")) {
                Some((a, b)) => {
                    i = 2;
                    (a.parse::<f64>().map_err(|_| format!("slot {name}: range '{}' is not <lo>..<hi>", toks[1]))?, b.parse::<f64>().map_err(|_| format!("slot {name}: range '{}' is not <lo>..<hi>", toks[1]))?)
                }
                None => (0.0, 1.0),
            };
            if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                return Err(format!("slot {name}: the range must be <lo>..<hi> with hi > lo"));
            }
            slot.kind = SlotKind::Level { lo, hi };
            slot.rest = lo;
            slot.combine = Combine::Sum;
        }
        other => return Err(format!("slot {name}: kind must be 'trigger' or 'level <lo>..<hi>', got '{}'", other.unwrap_or(""))),
    }
    while i < toks.len() {
        let key = toks[i];
        let val = toks.get(i + 1);
        match (key, &slot.kind) {
            ("lead", SlotKind::Trigger) => slot.lead = parse_num(val, "lead", 0.0, 10.0)?,
            ("gap", SlotKind::Trigger) => slot.gap = parse_num(val, "gap", 0.0, 10.0)?,
            ("smooth", SlotKind::Level { .. }) => slot.smooth = parse_num(val, "smooth", 0.0, 10.0)?,
            ("rest", SlotKind::Level { lo, hi }) => slot.rest = parse_num(val, "rest", *lo, *hi)?,
            ("combine", _) => {
                slot.combine = match val.copied() {
                    Some("strongest") => Combine::Strongest,
                    Some("sum") => Combine::Sum,
                    _ => return Err(format!("slot {name}: combine must be 'strongest' or 'sum'")),
                }
            }
            _ => {
                let fits = if slot.is_trigger() { "lead, gap, combine" } else { "smooth, rest, combine" };
                return Err(format!("slot {name}: unknown property '{key}' for this kind (it takes: {fits})"));
            }
        }
        i += 2;
    }
    if slot.sentence.is_empty() {
        return Err(format!("slot {name}: the sentence after the second ':' is missing"));
    }
    Ok(slot)
}

pub fn parse(path: &str, src: &str) -> ShaderInfo {
    let mut info = ShaderInfo { path: path.into(), feed: feed_name(src), ..Default::default() };
    for (n, line) in src.lines().enumerate() {
        if let Some(body) = comment_body(line, "HUB_SLOT") {
            match parse_slot(body) {
                Ok(s) if info.slots.iter().any(|x| x.name == s.name) => info.warnings.push(format!("line {}: slot '{}' is declared twice; the first one counts", n + 1, s.name)),
                Ok(_) if info.slots.len() >= MAX_SLOTS => info.warnings.push(format!("line {}: more than {MAX_SLOTS} slots; skipped", n + 1)),
                Ok(s) => info.slots.push(s),
                Err(e) => info.warnings.push(format!("line {}: {e}; this slot is skipped", n + 1)),
            }
        } else if let Some(body) = comment_body(line, "HUB_ROUTE") {
            info.default_routes.push(body.to_string());
        } else if let Some(body) = comment_body(line, "HUB_GENRE") {
            info.genre_lines.push((n + 1, body.to_string()));
        }
    }
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_parse() {
        let src = "#version 300 es\n#define FEED hub_test\n// HUB_SLOT wall_dash : trigger lead 1.2 gap 0.25 : each flock slams the far wall: on the event\n\
                   // HUB_SLOT braid : level 0..1 smooth 0.2 : how far the trail winds\n// HUB_SLOT Bad : level : x\n// HUB_ROUTE kick.hit -> wall_dash 1.0\n";
        let i = parse("x.glsl", src);
        assert_eq!(i.feed.as_deref(), Some("hub_test"));
        assert_eq!(i.slots.len(), 2);
        assert!(i.slots[0].is_trigger());
        assert_eq!(i.slots[0].lead, 1.2);
        assert_eq!(i.slots[0].sentence, "each flock slams the far wall: on the event");
        assert_eq!(i.slots[1].range(), (0.0, 1.0));
        assert_eq!(i.slots[1].combine, Combine::Sum);
        assert_eq!(i.warnings.len(), 1);
        assert_eq!(i.default_routes, vec!["kick.hit -> wall_dash 1.0".to_string()]);
        assert!(parse_slot("x : level 2..1 : s").is_err());
        assert!(parse_slot("x : trigger smooth 1 : s").is_err());
        assert_eq!(feed_name("#define FEEDX a\n#define FEED  my-feed.1 \n"), Some("my-feed.1".into()));
    }
}
