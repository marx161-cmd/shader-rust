//! ROUTES: "this source drives this slot, this much". Parsed from the words of `mhub route add` / `route set` and of
//! a shader's HUB_ROUTE lines; checked against the source list and the slots by the hub (hub.rs), which owns the
//! teaching error messages. Stored in the patch file as JSON.
use crate::slots::fmt;
use serde_json::{json, Value};

pub const AMOUNT_MAX: f64 = 2.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Amount {
    Fixed(f64),
    Auto,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    Above,
    Below,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Cond {
    pub src: String,
    pub op: Op,
    pub value: f64,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Route {
    pub id: String,
    pub from: String,
    pub to: String,
    pub amount: Amount,
    /// level input: below it = 0, above it rescaled to 0..1; event: weaker hits are ignored; level/value/flag into a
    /// trigger: fires each time the input rises through it
    pub threshold: Option<f64>,
    /// input ^ curve (after invert / threshold)
    pub curve: f64,
    pub invert: bool,
    /// an event into a level slot: the pulse decays with this time constant (s)
    pub decay: f64,
    pub when: Option<Cond>,
}

impl Route {
    pub fn new(id: &str, from: &str, to: &str) -> Route {
        Route { id: id.into(), from: from.into(), to: to.into(), amount: Amount::Fixed(1.0), threshold: None, curve: 1.0, invert: false, decay: 0.3, when: None }
    }

    pub fn amount_word(&self) -> String {
        match self.amount {
            Amount::Auto => "auto".into(),
            Amount::Fixed(a) => fmt(a),
        }
    }

    /// the options as words (the same words `route add` takes)
    pub fn options(&self) -> String {
        let mut s = Vec::new();
        if let Some(t) = self.threshold {
            s.push(format!("threshold {}", fmt(t)));
        }
        if self.curve != 1.0 {
            s.push(format!("curve {}", fmt(self.curve)));
        }
        if self.invert {
            s.push("invert".into());
        }
        if self.decay != 0.3 {
            s.push(format!("decay {}", fmt(self.decay)));
        }
        if let Some(c) = &self.when {
            s.push(format!("when {} {} {}", c.src, if c.op == Op::Above { "above" } else { "below" }, fmt(c.value)));
        }
        s.join(" ")
    }

    /// the route as one line of route-add words
    pub fn words(&self) -> String {
        let o = self.options();
        format!("{} {} {}{}{}", self.from, self.to, self.amount_word(), if o.is_empty() { "" } else { " " }, o)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id, "from": self.from, "to": self.to,
            "amount": match self.amount { Amount::Auto => json!("auto"), Amount::Fixed(a) => json!(a) },
            "threshold": self.threshold, "curve": self.curve, "invert": self.invert, "decay": self.decay,
            "when": self.when.as_ref().map(|c| json!({"source": c.src, "op": if c.op == Op::Above {"above"} else {"below"}, "value": c.value})),
        })
    }

    pub fn from_json(v: &Value) -> Option<Route> {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        let mut r = Route::new(&s("id")?, &s("from")?, &s("to")?);
        r.amount = match v.get("amount") {
            Some(Value::String(a)) if a == "auto" => Amount::Auto,
            Some(x) => Amount::Fixed(x.as_f64()?.clamp(-AMOUNT_MAX, AMOUNT_MAX)),
            None => Amount::Fixed(1.0),
        };
        r.threshold = v.get("threshold").and_then(Value::as_f64);
        r.curve = v.get("curve").and_then(Value::as_f64).unwrap_or(1.0);
        r.invert = v.get("invert").and_then(Value::as_bool).unwrap_or(false);
        r.decay = v.get("decay").and_then(Value::as_f64).unwrap_or(0.3);
        r.when = v.get("when").filter(|w| !w.is_null()).and_then(|w| Some(Cond { src: w.get("source")?.as_str()?.to_string(), op: if w.get("op")?.as_str()? == "below" { Op::Below } else { Op::Above }, value: w.get("value")?.as_f64()? }));
        Some(r)
    }
}

/// option words after from / to / amount. `allow_clear` (route set): `when none`, `threshold none`, `invert off`.
/// Returns a list of plain-words problems on failure; clamps are reported in `notes`.
pub fn apply_options(r: &mut Route, toks: &[&str], allow_clear: bool, notes: &mut Vec<String>) -> Result<(), String> {
    let num = |i: usize, what: &str| -> Result<f64, String> {
        let t = toks.get(i).ok_or_else(|| format!("'{what}' needs a number after it"))?;
        let v: f64 = t.parse().map_err(|_| format!("'{what}' needs a number, got '{t}'"))?;
        if !v.is_finite() {
            return Err(format!("'{what}' needs a finite number"));
        }
        Ok(v)
    };
    let mut i = 0;
    while i < toks.len() {
        match toks[i] {
            "amount" => {
                match toks.get(i + 1).copied() {
                    Some("auto") => r.amount = Amount::Auto,
                    _ => {
                        let a = num(i + 1, "amount")?;
                        r.amount = Amount::Fixed(clamp_note(a, -AMOUNT_MAX, AMOUNT_MAX, "amount", notes));
                    }
                }
                i += 2;
            }
            "threshold" => {
                if allow_clear && toks.get(i + 1) == Some(&"none") {
                    r.threshold = None;
                } else {
                    r.threshold = Some(clamp_note(num(i + 1, "threshold")?, 0.0, 1.0, "threshold", notes));
                }
                i += 2;
            }
            "curve" => {
                r.curve = clamp_note(num(i + 1, "curve")?, 0.25, 4.0, "curve", notes);
                i += 2;
            }
            "decay" => {
                r.decay = clamp_note(num(i + 1, "decay")?, 0.02, 5.0, "decay", notes);
                i += 2;
            }
            "invert" => {
                match toks.get(i + 1).copied() {
                    Some("off") | Some("no") | Some("false") => {
                        r.invert = false;
                        i += 2;
                    }
                    Some("on") | Some("yes") | Some("true") => {
                        r.invert = true;
                        i += 2;
                    }
                    _ => {
                        r.invert = true;
                        i += 1;
                    }
                }
            }
            "when" => {
                if toks.get(i + 1) == Some(&"none") || toks.get(i + 1) == Some(&"always") {
                    if !allow_clear && toks.get(i + 1) == Some(&"none") {
                        return Err("'when none' only makes sense in 'route set' (a new route has no condition)".into());
                    }
                    r.when = None;
                    i += 2;
                    continue;
                }
                let src = toks.get(i + 1).ok_or("'when' needs: when <source> above|below <number>, e.g. when vocals.share above 0.3")?;
                let op = match toks.get(i + 2).copied() {
                    Some("above") | Some(">") | Some(">=") | Some("over") => Op::Above,
                    Some("below") | Some("<") | Some("<=") | Some("under") => Op::Below,
                    other => return Err(format!("'when {src}' needs 'above' or 'below' next, got '{}' (e.g. when {src} above 0.3)", other.unwrap_or(""))),
                };
                let v = num(i + 3, "when ... above/below")?;
                r.when = Some(Cond { src: src.to_string(), op, value: v });
                i += 4;
            }
            other => {
                return Err(format!("'{other}' is not a route option. Options: amount <0..{}|auto>, threshold <0..1>, curve <0.25..4>, invert, decay <s>, when <source> above|below <number>", fmt(AMOUNT_MAX)));
            }
        }
    }
    Ok(())
}

fn clamp_note(v: f64, lo: f64, hi: f64, what: &str, notes: &mut Vec<String>) -> f64 {
    let c = v.clamp(lo, hi);
    if c != v {
        notes.push(format!("{what} {} was clamped to {}", fmt(v), fmt(c)));
    }
    c
}

/// shape of a 0..1 input: invert, threshold (below = 0, above rescaled), curve
pub fn shape(r: &Route, x: f64) -> f64 {
    let mut x = x.clamp(0.0, 1.0);
    if r.invert {
        x = 1.0 - x;
    }
    if let Some(th) = r.threshold {
        x = if x < th { 0.0 } else if th >= 1.0 { 1.0 } else { (x - th) / (1.0 - th) };
    }
    if r.curve != 1.0 {
        x = x.powf(r.curve);
    }
    x
}

/// shape of an event strength: weaker than the threshold = ignored (None); invert; curve
pub fn shape_event(r: &Route, s: f64) -> Option<f64> {
    let mut s = s.clamp(0.0, 1.0);
    if r.threshold.is_some_and(|th| s < th) {
        return None;
    }
    if r.invert {
        s = 1.0 - s;
    }
    if r.curve != 1.0 {
        s = s.powf(r.curve);
    }
    Some(s)
}

/// a condition holds? (value in the condition source's own unit)
pub fn cond_holds(c: &Cond, v: Option<f64>) -> bool {
    match v {
        None => false,
        Some(v) => match c.op {
            Op::Above => v > c.value,
            Op::Below => v < c.value,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_and_shapes() {
        let mut r = Route::new("r1", "vocals.level", "braid");
        let mut notes = Vec::new();
        apply_options(&mut r, &["threshold", "0.5", "curve", "2", "when", "vocals.share", "above", "0.3", "amount", "9"], false, &mut notes).unwrap();
        assert_eq!(r.threshold, Some(0.5));
        assert_eq!(r.amount, Amount::Fixed(2.0));
        assert_eq!(notes.len(), 1);
        assert_eq!(r.when.as_ref().unwrap().op, Op::Above);
        // threshold 0.5, curve 2: 0.75 -> (0.5)^2
        assert!((shape(&r, 0.75) - 0.25).abs() < 1e-12);
        assert_eq!(shape(&r, 0.4), 0.0);
        r.invert = true;
        assert!((shape(&r, 0.0) - 1.0).abs() < 1e-12);
        assert_eq!(shape_event(&Route { threshold: Some(0.6), ..Route::new("a", "b", "c") }, 0.5), None);
        assert!(apply_options(&mut r, &["bogus"], false, &mut notes).is_err());
        assert!(apply_options(&mut r, &["when", "x", "sideways", "1"], false, &mut notes).is_err());
        assert!(cond_holds(&Cond { src: "x".into(), op: Op::Below, value: 0.3 }, Some(0.2)));
        assert!(!cond_holds(&Cond { src: "x".into(), op: Op::Below, value: 0.3 }, None));
        let back = Route::from_json(&r.to_json()).unwrap();
        assert_eq!(back, r);
    }
}
