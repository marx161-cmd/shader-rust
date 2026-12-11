//! Python's float formatting, exactly: repr(x), f"{x:.2f}", f"{x:+.1e}", f"{x:3.0f}", f"{x:g}", "%.0e" % x.
//! Rust's {:.N} / {:e} digits are correctly rounded like CPython's; only the layout differs (exponent "e-05", "+").

/// shortest round-trip digits and decimal exponent: x = 0.d1d2d3... * 10^(exp+1) style -> (digits, exp10 of first digit)
fn shortest(x: f64) -> (String, i32) {
    let s = format!("{:e}", x.abs()); // "1.2345e-5" / "1e16"
    let (m, e) = s.split_once('e').unwrap();
    let digits: String = m.chars().filter(|c| *c != '.').collect();
    (digits, e.parse().unwrap())
}

/// repr(float) / str(float)
pub fn repr_f(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let sign = if x < 0.0 { "-" } else { "" };
    let (d, e) = shortest(x);
    let n = d.len() as i32;
    let body = if (-4..16).contains(&e) {
        if e >= n - 1 {
            // integral: digits then zeros, ".0"
            format!("{}{}.0", d, "0".repeat((e - (n - 1)) as usize))
        } else if e >= 0 {
            let (a, b) = d.split_at((e + 1) as usize);
            format!("{a}.{b}")
        } else {
            format!("0.{}{}", "0".repeat((-e - 1) as usize), d)
        }
    } else {
        let m = if n > 1 { format!("{}.{}", &d[..1], &d[1..]) } else { d.clone() };
        format!("{m}e{}{:02}", if e < 0 { "-" } else { "+" }, e.abs())
    };
    format!("{sign}{body}")
}

/// repr(str): CPython quoting (single quotes unless the text has ' and no ")
pub fn repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

fn fix_exp(s: &str) -> String {
    // Rust "1.5e-3" -> Python "1.5e-03", "1.5e3" -> "1.5e+03"
    let (m, e) = s.split_once('e').unwrap();
    let ev: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if ev < 0 { "-" } else { "+" }, ev.abs())
}

/// f"{x:<spec>}" for a float, spec = [+][width][.prec](f|e|g|%) (the forms sim.py / brain.py use)
pub fn fmt(x: f64, spec: &str) -> String {
    let mut sp = spec;
    let plus = sp.starts_with('+');
    if plus { sp = &sp[1..]; }
    let ty = sp.chars().last().filter(|c| c.is_ascii_alphabetic() || *c == '%');
    if ty.is_some() { sp = &sp[..sp.len() - 1]; }
    let (w, p) = match sp.split_once('.') {
        Some((a, b)) => (a.parse::<usize>().unwrap_or(0), Some(b.parse::<usize>().unwrap())),
        None => (sp.parse::<usize>().unwrap_or(0), None),
    };
    let body = if x.is_nan() {
        "nan".to_string()
    } else if x.is_infinite() {
        if x > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        match ty {
            Some('f') => format!("{:.*}", p.unwrap_or(6), x),
            Some('%') => format!("{:.*}%", p.unwrap_or(6), x * 100.0),
            Some('e') => fix_exp(&format!("{:.*e}", p.unwrap_or(6), x)),
            Some('g') => fmt_g(x, p.unwrap_or(6)),
            None => if p.is_some() { fmt_g(x, p.unwrap()) } else { repr_f(x) },
            Some(c) => panic!("format spec '{c}' not supported"),
        }
    };
    let body = if plus && !body.starts_with('-') { format!("+{body}") } else { body };
    if body.len() < w { format!("{}{}", " ".repeat(w - body.len()), body) } else { body }
}

/// "%g"-style: precision p significant digits, trailing zeros stripped, exponent form when exp < -4 or >= p
pub fn fmt_g(x: f64, p: usize) -> String {
    if x == 0.0 { return if x.is_sign_negative() { "-0".into() } else { "0".into() }; }
    let p = p.max(1);
    let es = format!("{:.*e}", p - 1, x);
    let (m, e) = es.split_once('e').unwrap();
    let ev: i32 = e.parse().unwrap();
    if ev < -4 || ev >= p as i32 {
        let m = strip0(m);
        format!("{m}e{}{:02}", if ev < 0 { "-" } else { "+" }, ev.abs())
    } else {
        strip0(&format!("{:.*}", (p as i32 - 1 - ev).max(0) as usize, x))
    }
}

fn strip0(s: &str) -> String {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
}

/// f"{i:3d}" style for ints: [+][width]
pub fn fmt_i(i: i64, spec: &str) -> String {
    let plus = spec.starts_with('+');
    let w: usize = spec.trim_start_matches('+').trim_end_matches('d').parse().unwrap_or(0);
    let b = if plus && i >= 0 { format!("+{i}") } else { i.to_string() };
    if b.len() < w { format!("{}{}", " ".repeat(w - b.len()), b) } else { b }
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn reprs() {
        assert_eq!(repr_f(0.1), "0.1");
        assert_eq!(repr_f(1e-5), "1e-05");
        assert_eq!(repr_f(1e16), "1e+16");
        assert_eq!(repr_f(123.0), "123.0");
        assert_eq!(repr_f(1.5e-3), "0.0015");
        assert_eq!(repr_f(-2.5e20), "-2.5e+20");
        assert_eq!(repr_f(1234567890123456.0), "1234567890123456.0");
        assert_eq!(fmt(0.00123, ".1e"), "1.2e-03");
        assert_eq!(fmt(5.0, "+.2f"), "+5.00");
        assert_eq!(fmt(2.0, "3.0f"), "  2");
        assert_eq!(fmt(0.5, ".0f"), "0");
        assert_eq!(fmt(1.5, ".0f"), "2");
        assert_eq!(fmt(0.0001234, "g"), "0.0001234");
        assert_eq!(fmt(123456789.0, "g"), "1.23457e+08");
    }
}
