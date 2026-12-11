#![allow(dead_code)] // shared copy of beatmaps-sync-pixel/src/pyjson.rs; not every helper is used here
//! Python-compatible JSON: a value model that keeps int vs float and key order like Python's json module,
//! a parser equivalent to json.loads (NaN / Infinity accepted), and json.dumps output byte for byte
//! (float repr, separators, ensure_ascii). Also Python's round(x, n) and str()/repr of floats.

#[derive(Clone, Debug, PartialEq)]
pub enum PyVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<PyVal>),
    Dict(Vec<(String, PyVal)>),
}

impl PyVal {
    pub fn get(&self, key: &str) -> Option<&PyVal> {
        match self {
            PyVal::Dict(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    /// d[key]: KeyError / TypeError as Err.
    pub fn idx(&self, key: &str) -> Result<&PyVal, String> {
        match self {
            PyVal::Dict(_) => self.get(key).ok_or_else(|| format!("KeyError: '{key}'")),
            _ => Err(format!("TypeError: not a dict (looking up '{key}')")),
        }
    }
    pub fn is_dict(&self) -> bool {
        matches!(self, PyVal::Dict(_))
    }
    /// Python float(x).
    pub fn to_float(&self) -> Result<f64, String> {
        match self {
            PyVal::Float(f) => Ok(*f),
            PyVal::Int(i) => Ok(*i as f64),
            PyVal::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            PyVal::Str(s) => py_float_from_str(s).ok_or_else(|| format!("ValueError: could not convert string to float: {s:?}")),
            _ => Err("TypeError: float() argument must be a string or a real number".into()),
        }
    }
    /// Python int(x).
    pub fn to_int(&self) -> Result<i64, String> {
        match self {
            PyVal::Int(i) => Ok(*i),
            PyVal::Bool(b) => Ok(*b as i64),
            PyVal::Float(f) => {
                if f.is_finite() {
                    Ok(f.trunc() as i64)
                } else {
                    Err("ValueError: cannot convert float NaN/infinity to integer".into())
                }
            }
            PyVal::Str(s) => s.trim().parse::<i64>().map_err(|_| format!("ValueError: invalid literal for int(): {s:?}")),
            _ => Err("TypeError: int() argument must be a string or a real number".into()),
        }
    }
    pub fn as_list(&self) -> Result<&Vec<PyVal>, String> {
        match self {
            PyVal::List(l) => Ok(l),
            _ => Err("TypeError: not a list".into()),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            PyVal::Str(s) => Some(s),
            _ => None,
        }
    }
    /// Python truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            PyVal::Null => false,
            PyVal::Bool(b) => *b,
            PyVal::Int(i) => *i != 0,
            PyVal::Float(f) => *f != 0.0,
            PyVal::Str(s) => !s.is_empty(),
            PyVal::List(l) => !l.is_empty(),
            PyVal::Dict(d) => !d.is_empty(),
        }
    }
}

pub fn py_float_from_str(s: &str) -> Option<f64> {
    let t = s.trim().replace('_', "");
    match t.to_ascii_lowercase().as_str() {
        "nan" | "+nan" | "-nan" => return Some(f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => return Some(f64::INFINITY),
        "-inf" | "-infinity" => return Some(f64::NEG_INFINITY),
        _ => {}
    }
    t.parse::<f64>().ok()
}

/// Python round(x, n) for a float (correctly rounded, ties to even on the exact binary value).
pub fn round_f(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    // Rust's fixed-precision formatting is exact and rounds ties to even, like Python's dtoa mode 3.
    format!("{:.*}", n, x).parse::<f64>().unwrap_or(x)
}

/// Python round(v, n) on a JSON value (int stays int).
pub fn round_val(v: &PyVal, n: usize) -> Result<PyVal, String> {
    match v {
        PyVal::Float(f) => Ok(PyVal::Float(round_f(*f, n))),
        PyVal::Int(i) => Ok(PyVal::Int(*i)),
        PyVal::Bool(b) => Ok(PyVal::Int(*b as i64)),
        _ => Err("TypeError: type doesn't define __round__".into()),
    }
}

/// Python repr(float).
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e = format!("{:e}", x); // shortest round-trip digits, e.g. "-1.2345e-5"
    let (neg, body) = match e.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, e.as_str()),
    };
    let (mant, exp) = body.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let ee = decpt - 1;
        out.push('e');
        out.push(if ee < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", ee.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(decpt as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// json.dumps float encoding.
fn json_float(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x > 0.0 { "Infinity".into() } else { "-Infinity".into() }
    } else {
        float_repr(x)
    }
}

pub fn encode_str(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) > 0x7e => {
                let cp = c as u32;
                if cp > 0xffff {
                    let v = cp - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 | (v >> 10), 0xdc00 | (v & 0x3ff)));
                } else {
                    out.push_str(&format!("\\u{:04x}", cp));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// json.dumps(v, separators=(item_sep, key_sep), ensure_ascii=ensure_ascii).
pub fn dumps(v: &PyVal, item_sep: &str, key_sep: &str, ensure_ascii: bool) -> String {
    let mut out = String::new();
    dump_into(v, item_sep, key_sep, ensure_ascii, &mut out);
    out
}

/// json.dumps(v, separators=(",", ":"), ensure_ascii=False)
pub fn dumps_compact(v: &PyVal) -> String {
    dumps(v, ",", ":", false)
}

/// json.dumps(v) with the defaults: (", ", ": "), ensure_ascii=True
pub fn dumps_default(v: &PyVal) -> String {
    dumps(v, ", ", ": ", true)
}

pub fn dump_into(v: &PyVal, is: &str, ks: &str, ea: bool, out: &mut String) {
    match v {
        PyVal::Null => out.push_str("null"),
        PyVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        PyVal::Int(i) => out.push_str(&i.to_string()),
        PyVal::Float(f) => out.push_str(&json_float(*f)),
        PyVal::Str(s) => encode_str(s, ea, out),
        PyVal::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(is);
                }
                dump_into(x, is, ks, ea, out);
            }
            out.push(']');
        }
        PyVal::Dict(d) => {
            out.push('{');
            for (i, (k, x)) in d.iter().enumerate() {
                if i > 0 {
                    out.push_str(is);
                }
                encode_str(k, ea, out);
                out.push_str(ks);
                dump_into(x, is, ks, ea, out);
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------- parser (json.loads)

pub fn loads(s: &str) -> Result<PyVal, String> {
    let b = s.as_bytes();
    let mut p = Parser { b, i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != b.len() {
        return Err(format!("JSONDecodeError: Extra data at char {}", p.i));
    }
    Ok(v)
}

pub fn loads_bytes(b: &[u8]) -> Result<PyVal, String> {
    // json.loads(bytes) detects the encoding; the files here are UTF-8 (with or without BOM).
    let b = b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(b);
    let s = std::str::from_utf8(b).map_err(|e| format!("UnicodeDecodeError: {e}"))?;
    loads(s)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn err<T>(&self, m: &str) -> Result<T, String> {
        Err(format!("JSONDecodeError: {m} at char {}", self.i))
    }
    fn lit(&mut self, s: &str) -> bool {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Result<PyVal, String> {
        if self.i >= self.b.len() {
            return self.err("Expecting value");
        }
        let c = self.b[self.i];
        match c {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(PyVal::Str(self.string()?)),
            b'n' if self.lit("null") => Ok(PyVal::Null),
            b't' if self.lit("true") => Ok(PyVal::Bool(true)),
            b'f' if self.lit("false") => Ok(PyVal::Bool(false)),
            b'N' if self.lit("NaN") => Ok(PyVal::Float(f64::NAN)),
            b'I' if self.lit("Infinity") => Ok(PyVal::Float(f64::INFINITY)),
            b'-' if self.b[self.i..].starts_with(b"-Infinity") => {
                self.i += 9;
                Ok(PyVal::Float(f64::NEG_INFINITY))
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.err("Expecting value"),
        }
    }
    fn number(&mut self) -> Result<PyVal, String> {
        let st = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        let ds = self.i;
        if self.i < self.b.len() && self.b[self.i] == b'0' {
            self.i += 1;
        } else {
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i == ds {
            return self.err("Expecting value");
        }
        let mut is_float = false;
        if self.i + 1 < self.b.len() && self.b[self.i] == b'.' && self.b[self.i + 1].is_ascii_digit() {
            is_float = true;
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.b.len() && (self.b[self.i] == b'e' || self.b[self.i] == b'E') {
            let save = self.i;
            self.i += 1;
            if self.i < self.b.len() && (self.b[self.i] == b'+' || self.b[self.i] == b'-') {
                self.i += 1;
            }
            let es = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == es {
                self.i = save;
            } else {
                is_float = true;
            }
        }
        let txt = std::str::from_utf8(&self.b[st..self.i]).unwrap();
        if is_float {
            Ok(PyVal::Float(txt.parse::<f64>().map_err(|e| e.to_string())?))
        } else {
            match txt.parse::<i64>() {
                Ok(i) => Ok(PyVal::Int(i)),
                // beyond i64 Python keeps an exact int; we keep the nearest float (not seen in these files)
                Err(_) => Ok(PyVal::Float(txt.parse::<f64>().map_err(|e| e.to_string())?)),
            }
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return self.err("Invalid \\uXXXX escape");
        }
        let h = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        let v = u32::from_str_radix(h, 16).or_else(|_| self.err("Invalid \\uXXXX escape"))?;
        self.i += 4;
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            let st = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.b[st..self.i]).map_err(|e| e.to_string())?);
            if self.i >= self.b.len() {
                return self.err("Unterminated string");
            }
            if self.b[self.i] == b'"' {
                self.i += 1;
                return Ok(out);
            }
            self.i += 1; // backslash
            if self.i >= self.b.len() {
                return self.err("Unterminated string");
            }
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{8}'),
                b'f' => out.push('\u{c}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let mut cp = self.hex4()?;
                    if (0xd800..0xdc00).contains(&cp) && self.b[self.i..].starts_with(b"\\u") {
                        let save = self.i;
                        self.i += 2;
                        let lo = self.hex4()?;
                        if (0xdc00..0xe000).contains(&lo) {
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        } else {
                            self.i = save;
                        }
                    }
                    // a lone surrogate cannot live in a Rust String (Python keeps it): U+FFFD
                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                }
                _ => return self.err("Invalid \\escape"),
            }
        }
    }
    fn array(&mut self) -> Result<PyVal, String> {
        self.i += 1;
        let mut v = Vec::new();
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == b']' {
            self.i += 1;
            return Ok(PyVal::List(v));
        }
        loop {
            self.ws();
            v.push(self.value()?);
            self.ws();
            if self.i >= self.b.len() {
                return self.err("Expecting ',' delimiter");
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(PyVal::List(v));
                }
                _ => return self.err("Expecting ',' delimiter"),
            }
        }
    }
    fn object(&mut self) -> Result<PyVal, String> {
        self.i += 1;
        let mut kv: Vec<(String, PyVal)> = Vec::new();
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == b'}' {
            self.i += 1;
            return Ok(PyVal::Dict(kv));
        }
        loop {
            self.ws();
            if self.i >= self.b.len() || self.b[self.i] != b'"' {
                return self.err("Expecting property name enclosed in double quotes");
            }
            let k = self.string()?;
            self.ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                return self.err("Expecting ':' delimiter");
            }
            self.i += 1;
            self.ws();
            let v = self.value()?;
            // dict semantics: a repeated key keeps its first position, last value wins
            if let Some(slot) = kv.iter_mut().find(|(kk, _)| *kk == k) {
                slot.1 = v;
            } else {
                kv.push((k, v));
            }
            self.ws();
            if self.i >= self.b.len() {
                return self.err("Expecting ',' delimiter");
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Ok(PyVal::Dict(kv));
                }
                _ => return self.err("Expecting ',' delimiter"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repr() {
        for (x, s) in [
            (1.0, "1.0"), (0.1, "0.1"), (1e16, "1e+16"), (1e15, "1000000000000000.0"), (0.0001, "0.0001"),
            (0.00001, "1e-05"), (-0.0, "-0.0"), (123.456, "123.456"), (1.5e-7, "1.5e-07"), (2.5e300, "2.5e+300"),
        ] {
            assert_eq!(float_repr(x), s);
        }
        assert_eq!(round_f(0.0625, 3), 0.062);
        assert_eq!(round_f(2.0005, 3), 2.001); // 2.0005 is above the tie in binary (Python: 2.001)
    }
    #[test]
    fn roundtrip() {
        let s = r#"{"a":1,"b":[1.5,-2,"xé😀"],"c":null,"a":2}"#;
        let v = loads(s).unwrap();
        assert_eq!(dumps_compact(&v), "{\"a\":2,\"b\":[1.5,-2,\"x\u{e9}\u{1f600}\"],\"c\":null}");
        assert_eq!(dumps_default(&v), "{\"a\": 2, \"b\": [1.5, -2, \"x\\u00e9\\ud83d\\ude00\"], \"c\": null}");
    }
}
