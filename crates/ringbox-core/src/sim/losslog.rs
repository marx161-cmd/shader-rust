//! losslog.py -- LOSS LOG: the last WINDOW_SU of body state + event lines dumped to <DIR>/<source>-<utc>-<moon>-<reason>.npz
//! (+ .json) whenever a moon is lost; KEPT windows when something went right.
//!
//! Differences from the Python (documented, not behavioural for the sim):
//!  - the .npz is written SYNCHRONOUSLY (Python: a background thread); a write failure is printed before the
//!    "LOSS LOGGED" line is appended (Python: whenever the thread gets to it).
//!  - the str columns (mode, team_target, ..., rules, ev, names) are written as numpy unicode arrays '<U{n}' instead of
//!    pickled object arrays (np.load(..., allow_pickle=False) reads them; .tolist() gives the same str values).
//!  - deflate entries without the zip64 extra numpy's zipfile adds (np.load does not care).
//!  - `{e!r}` of an OS error is approximated as `PermissionError(13, 'Permission denied')` from the Rust io::Error.
//!  - random.random() of the farm's kept-window lottery is a private xorshift64* stream (state in self.ll["rng"]).
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};
use std::io;

// ================================================================ md5 (RFC 1321)
pub(crate) struct LlMd5 { st: [u32; 4], buf: Vec<u8>, len: u64 }
impl LlMd5 {
    pub(crate) fn new() -> LlMd5 { LlMd5 { st: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: Vec::new(), len: 0 } }
    fn block(&mut self, b: &[u8]) {
        const S: [u32; 64] = [7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
            9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15,
            21, 6, 10, 15, 21, 6, 10, 15, 21];
        let mut m = [0u32; 16];
        for i in 0..16 { m[i] = u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]); }
        let [mut a, mut bb, mut c, mut d] = self.st;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((bb & c) | (!bb & d), i),
                1 => ((d & bb) | (!d & c), (5 * i + 1) % 16),
                2 => (bb ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (bb | !d), (7 * i) % 16),
            };
            let k = ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32;
            let f2 = f.wrapping_add(a).wrapping_add(k).wrapping_add(m[g]);
            a = d;
            d = c;
            c = bb;
            bb = bb.wrapping_add(f2.rotate_left(S[i]));
        }
        self.st[0] = self.st[0].wrapping_add(a);
        self.st[1] = self.st[1].wrapping_add(bb);
        self.st[2] = self.st[2].wrapping_add(c);
        self.st[3] = self.st[3].wrapping_add(d);
    }
    pub(crate) fn update(&mut self, data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        self.buf.extend_from_slice(data);
        let n = self.buf.len() / 64 * 64;
        let full: Vec<u8> = self.buf.drain(..n).collect();
        for ch in full.chunks(64) { self.block(ch); }
    }
    pub(crate) fn hexdigest(mut self) -> String {
        let bits = self.len.wrapping_mul(8);
        let mut pad = vec![0x80u8];
        while (self.buf.len() + pad.len()) % 64 != 56 { pad.push(0); }
        pad.extend_from_slice(&bits.to_le_bytes());
        let save = self.len;
        self.update(&pad);
        self.len = save;
        self.st.iter().flat_map(|w| w.to_le_bytes()).map(|b| format!("{b:02x}")).collect()
    }
}

// ================================================================ crc32 (zip)
fn ll_crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 { c = if c & 1 != 0 { 0xedb88320 ^ (c >> 1) } else { c >> 1 }; }
        table[i as usize] = c;
    }
    let mut crc = 0xffffffffu32;
    for b in data { crc = table[((crc ^ *b as u32) & 0xff) as usize] ^ (crc >> 8); }
    crc ^ 0xffffffff
}

// ================================================================ .npy / .npz writer
/// one array of an .npz: name (without .npy), numpy descr ('<f8', '|b1', '<U7' ...), shape, raw little-endian data
pub(crate) struct LlNpy { pub name: String, pub descr: String, pub shape: Vec<usize>, pub data: Vec<u8> }
impl LlNpy {
    pub(crate) fn f64(name: &str, shape: &[usize], v: &[f64]) -> LlNpy {
        LlNpy { name: name.into(), descr: "<f8".into(), shape: shape.to_vec(), data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub(crate) fn f32(name: &str, shape: &[usize], v: &[f64]) -> LlNpy {
        LlNpy { name: name.into(), descr: "<f4".into(), shape: shape.to_vec(), data: v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect() }
    }
    pub(crate) fn i64(name: &str, shape: &[usize], v: &[i64]) -> LlNpy {
        LlNpy { name: name.into(), descr: "<i8".into(), shape: shape.to_vec(), data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    }
    pub(crate) fn bool(name: &str, shape: &[usize], v: &[bool]) -> LlNpy {
        LlNpy { name: name.into(), descr: "|b1".into(), shape: shape.to_vec(), data: v.iter().map(|x| *x as u8).collect() }
    }
    /// 1-D unicode array (numpy '<U{max chars}', at least '<U1')
    pub(crate) fn strs(name: &str, v: &[String]) -> LlNpy {
        let n = v.iter().map(|s| s.chars().count()).max().unwrap_or(1).max(1);
        let mut data = Vec::with_capacity(v.len() * n * 4);
        for s in v {
            let mut k = 0;
            for c in s.chars() { data.extend_from_slice(&(c as u32).to_le_bytes()); k += 1; }
            for _ in k..n { data.extend_from_slice(&[0u8; 4]); }
        }
        LlNpy { name: name.into(), descr: format!("<U{n}"), shape: vec![v.len()], data }
    }
    /// the .npy file bytes (format 1.0, header padded like numpy's: growth space + 64-byte alignment)
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let shape = match self.shape.len() {
            0 => "()".to_string(),
            1 => format!("({},)", self.shape[0]),
            _ => format!("({})", self.shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
        };
        let mut h = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", self.descr, shape);
        if !self.shape.is_empty() {
            let d = self.shape[0].to_string().len();
            h.push_str(&" ".repeat(21usize.saturating_sub(d)));
        }
        let hlen = h.len() + 1;
        let padlen = 64 - ((8 + 2 + hlen) % 64);
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&((hlen + padlen) as u16).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        out.extend(std::iter::repeat(b' ').take(padlen));
        out.push(b'\n');
        out.extend_from_slice(&self.data);
        out
    }
}

/// np.savez (compress=false: stored) / np.savez_compressed (compress=true: deflate) of `arrs` to `path`
pub(crate) fn ll_write_npz(path: &str, arrs: &[LlNpy], compress: bool) -> io::Result<()> {
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    let (dtime, ddate) = (0u16, (0u16 << 9) | (1 << 5) | 1); // 1980-01-01 00:00
    for a in arrs {
        let raw = a.bytes();
        let crc = ll_crc32(&raw);
        let body = if compress { miniz_oxide::deflate::compress_to_vec(&raw, 6) } else { raw.clone() };
        let method: u16 = if compress { 8 } else { 0 };
        let name = format!("{}.npy", a.name);
        let off = out.len() as u32;
        let le16 = |v: &mut Vec<u8>, x: u16| v.extend_from_slice(&x.to_le_bytes());
        let le32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        le32(&mut out, 0x04034b50);
        le16(&mut out, 20);
        le16(&mut out, 0);
        le16(&mut out, method);
        le16(&mut out, dtime);
        le16(&mut out, ddate);
        le32(&mut out, crc);
        le32(&mut out, body.len() as u32);
        le32(&mut out, raw.len() as u32);
        le16(&mut out, name.len() as u16);
        le16(&mut out, 0);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&body);
        le32(&mut central, 0x02014b50);
        le16(&mut central, 20);
        le16(&mut central, 20);
        le16(&mut central, 0);
        le16(&mut central, method);
        le16(&mut central, dtime);
        le16(&mut central, ddate);
        le32(&mut central, crc);
        le32(&mut central, body.len() as u32);
        le32(&mut central, raw.len() as u32);
        le16(&mut central, name.len() as u16);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le32(&mut central, 0o600 << 16);
        le32(&mut central, off);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_off = out.len() as u32;
    let cd_len = central.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x06054b50u32.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(arrs.len() as u16).to_le_bytes());
    out.extend_from_slice(&(arrs.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    std::fs::write(path, out)
}

/// repr(OSError) the way Python prints `{e!r}` for the common errnos
pub(crate) fn ll_err_repr(e: &io::Error) -> String {
    match e.raw_os_error() {
        Some(n) => {
            let cls = match n {
                2 => "FileNotFoundError", 13 | 1 => "PermissionError", 17 => "FileExistsError",
                20 => "NotADirectoryError", 21 => "IsADirectoryError", _ => "OSError",
            };
            let msg = e.to_string();
            let msg = msg.split(" (os error").next().unwrap_or("").to_string();
            format!("{cls}({n}, {})", pyfmt::repr_str(&msg))
        }
        None => format!("OSError({})", pyfmt::repr_str(&e.to_string())),
    }
}

// ================================================================ json.dumps
fn ll_json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) { out.push_str(&format!("\\u{:04x}", u)); }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
fn ll_json_float(x: f64) -> String {
    if x.is_nan() { "NaN".into() } else if x == f64::INFINITY { "Infinity".into() } else if x == f64::NEG_INFINITY { "-Infinity".into() } else { pyfmt::repr_f(x) }
}
/// json.dumps(o, separators=(",", ":")) when indent is None, json.dumps(o, indent=indent) otherwise; default=str
pub(crate) fn ll_json(o: &V, indent: Option<usize>) -> String {
    let mut s = String::new();
    ll_json_into(o, indent, 0, &mut s);
    s
}
fn ll_json_into(o: &V, indent: Option<usize>, lvl: usize, out: &mut String) {
    let nl = |out: &mut String, l: usize| {
        if let Some(n) = indent { out.push('\n'); out.push_str(&" ".repeat(n * l)); }
    };
    match o {
        V::None => out.push_str("null"),
        V::B(b) => out.push_str(if *b { "true" } else { "false" }),
        V::I(i) => out.push_str(&i.to_string()),
        V::F(x) => out.push_str(&ll_json_float(*x)),
        V::S(s) => ll_json_str(s, out),
        V::L(_) | V::T(_) => {
            let items = o.iter_vec();
            if items.is_empty() { out.push_str("[]"); return; }
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 { out.push(','); }
                nl(out, lvl + 1);
                ll_json_into(x, indent, lvl + 1, out);
            }
            nl(out, lvl);
            out.push(']');
        }
        V::D(_) => {
            let items = o.items();
            if items.is_empty() { out.push_str("{}"); return; }
            out.push('{');
            for (i, (k, v)) in items.iter().enumerate() {
                if i > 0 { out.push(','); }
                nl(out, lvl + 1);
                let ks = match k {
                    V::S(s) => s.to_string(),
                    V::B(b) => if *b { "true".into() } else { "false".into() },
                    V::None => "null".into(),
                    V::F(x) => ll_json_float(*x),
                    _ => k.pystr(),
                };
                ll_json_str(&ks, out);
                out.push_str(if indent.is_some() { ": " } else { ":" });
                ll_json_into(v, indent, lvl + 1, out);
            }
            nl(out, lvl);
            out.push('}');
        }
        _ => ll_json_str(&o.pystr(), out), // default=str
    }
}

/// ndarray.tolist()
fn ll_tolist(a: &Arr) -> V {
    let conv = |x: f64| -> V {
        match a.dtype {
            "?" | "b1" => V::B(x != 0.0),
            d if d.starts_with('i') || d.starts_with('u') => V::I(x as i64),
            _ => V::F(x),
        }
    };
    fn rec(a: &Arr, dim: usize, off: usize, conv: &dyn Fn(f64) -> V) -> V {
        if dim == a.shape.len() { return conv(a.data[off]); }
        let stride: usize = a.shape[dim + 1..].iter().product();
        V::list((0..a.shape[dim]).map(|i| rec(a, dim + 1, off + i * stride, conv)).collect())
    }
    rec(a, 0, 0, &conv)
}

/// expanduser of a path
fn ll_expanduser(p: &str) -> String {
    if p == "~" || p.starts_with("~/") { crate::home_path(&p[1..]) } else { p.to_string() }
}
/// losslog.DIR
fn ll_dir() -> String {
    match std::env::var("RINGBOX_LOSSLOG_DIR") { Ok(d) => ll_expanduser(&d), Err(_) => LL_DIR() }
}
/// losslog.ENABLED
fn ll_enabled() -> bool { std::env::var("RINGBOX_LOSSLOG").map(|v| v != "0").unwrap_or(true) }

/// datetime.fromtimestamp(t, utc).strftime("%Y%m%d-%H%M%S")
fn ll_utc_stamp(t: f64) -> String {
    let secs = t.floor() as i64;
    let days = secs.div_euclid(86400);
    let sod = secs.rem_euclid(86400);
    // civil_from_days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", y, m, d, sod / 3600, (sod % 3600) / 60, sod % 60)
}

fn ll_basename(p: &str) -> String { p.rsplit('/').next().unwrap_or(p).to_string() }

/// platform.node()
fn ll_hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname").map(|s| s.trim().to_string())
        .or_else(|_| std::env::var("HOSTNAME")).unwrap_or_default()
}

/// str.split()[i] (whitespace split), "" -> IndexError panic like Python
fn ll_word(s: &str, i: usize) -> String {
    s.split_whitespace().nth(i).unwrap_or_else(|| panic!("IndexError: list index out of range")).to_string()
}

impl Rb {
    /// random.random() for the farm's kept lottery (xorshift64*, seeded from the clock)
    fn ll_random(&mut self) -> f64 {
        let mut x = match self.ll.g("rng") {
            V::I(i) => i as u64,
            _ => (self.clock.time().to_bits() ^ 0x9e3779b97f4a7c15) | 1,
        };
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.ll.set("rng", V::I(x as i64));
        (x.wrapping_mul(0x2545f4914f6cdd1d) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `def code_hash():`  (reference line 44)
    /// Short hash of sim.py + losslog.py (no git on the phone / farm hosts): which rules recorded the window.
    pub fn losslog_code_hash(&mut self) -> V {
        let c = self.ll.g("_CODE");
        if c.is_none() {
            let mut h = LlMd5::new();
            h.update(include_bytes!("../../../../reference/ringbox-brain/sim/ctrl_ringbox_v2.mp/sim.py"));
            h.update(include_bytes!("../../../../reference/ringbox-brain/sim/ctrl_ringbox_v2.mp/losslog.py"));
            let hx = h.hexdigest();
            self.ll.set("_CODE", V::from(&hx[..10]));
        }
        self.ll.g("_CODE")
    }

    /// `def source():`  (reference line 62)
    /// desktop / phone / farm, or RINGBOX_SOURCE.
    pub fn losslog_source(&mut self) -> V {
        if let Ok(s) = std::env::var("RINGBOX_SOURCE") {
            if !s.is_empty() { return V::from(s); }
        }
        if std::env::var("RINGBOX_HEADLESS").map(|v| v == "1").unwrap_or(false) {
            return V::s("farm");
        }
        V::s(if matches!(std::env::consts::ARCH, "aarch64" | "arm64") { "phone" } else { "desktop" })
    }

    /// `def _state(w):`  (reference line 72)
    pub fn losslog__state(&mut self, w: &V) -> V {
        let L = w.g("_loss");
        if L.is_none() || L.gk("sim") != w.gk("sim") {
            let L = dict! {"sim" => w.gk("sim"), "samples" => V::new_deque(), "events" => V::new_deque(),
                "next_t" => -1e9, "moons" => V::new_set(), "n" => 0i64, "sep_prev" => V::None, "sep_min" => 9.9,
                "kept_t" => V::new_dict(), "kept_n" => V::new_dict(), "danger" => V::new_set()};
            w.set("_loss", L.clone());
            return L;
        }
        L
    }

    /// `def _enc(o):`  (reference line 87)
    /// JSON for the rules' state: numpy arrays / scalars tagged so a replay gets them back as arrays.
    pub fn losslog__enc(&mut self, o: &V) -> V {
        match o {
            V::A(a) => dict! {"__np__" => ll_tolist(&a.borrow())},
            V::D(_) => {
                let out = V::new_dict();
                for (k, v) in o.items() {
                    let e = self.losslog__enc(&v);
                    out.set(V::from(k.pystr()), e);
                }
                out
            }
            V::L(_) | V::T(_) => V::list(o.iter_vec().iter().map(|v| self.losslog__enc(v)).collect()),
            V::None | V::B(_) | V::I(_) | V::F(_) | V::S(_) => o.clone(),
            _ => V::from(o.pystr()),
        }
    }

    /// `def rules_state(w):`  (reference line 102)
    pub fn losslog_rules_state(&mut self, w: &V) -> V {
        let d = V::new_dict();
        for k in LL_RULE_KEYS {
            if w.has(*k) {
                let e = self.losslog__enc(&w.g(*k));
                d.set(*k, e);
            }
        }
        V::from(ll_json(&d, None))
    }

    /// `def _sample(w, s, t, S):`  (reference line 106)
    pub fn losslog__sample(&mut self, w: &V, s: &V, t: &V, S: &V) -> V {
        let simv = w.gk("sim");
        let rows = V::new_dict();
        for (k, nm) in w.gk("ids").iter_vec().iter().enumerate() {
            let p = simv.particle(k).pt();
            rows.set(nm.clone(), tup![p.x, p.y, p.z, p.vx, p.vy, p.vz, p.m, p.r]);
        }
        let tm = { let x = w.g("team"); if x.truthy() { x } else { V::new_dict() } };
        let ships = { let x = w.g("ships"); if x.truthy() { x } else { V::new_dict() } };
        let sh = V::list(vec![]);
        for sn in SHIPS {
            let d = { let x = ships.g(*sn); if x.truthy() { x } else { V::new_dict() } };
            let a = d.g("a");
            let av: Vec<V> = if a.is_some() { a.fvec() } else { vec![0.0, 0.0, 0.0] }.into_iter().map(V::F).collect();
            let rl = d.get_or("reload", 0.0);
            let rl = if rl.truthy() { rl.f() } else { 0.0 };
            sh.push(tup![d.g("laser").truthy(), V::list(av), rl]);
        }
        let g = { let x = s.g("grab"); if x.truthy() { x } else { V::new_dict() } };
        let held = if g.g("on").truthy() {
            g.get_or("held", V::tuple(vec![])).iter_vec().iter().map(|x| x.at(0).pystr()).collect::<Vec<_>>().join(",")
        } else {
            String::new()
        };
        let pm = self._PLAYER.get_or("mode", "off");
        let st = { let x = w.g("star"); if x.truthy() { x } else { V::new_dict() } };
        let exit_to = st.g("exit_to");
        let star = format!("{}:{}:{}:{}", st.get_or("phase", "").pystr(), pyfmt::fmt(st.get_or("sense", -1.0).f(), "+.0f"),
            pyfmt::fmt(st.get_or("tz", 1.0).f(), "+.0f"), if exit_to.truthy() { exit_to.pystr() } else { String::new() });
        let retro = w.g("retro");
        let t0 = tm.get_or("t0", 0.0);
        let rules = self.losslog_rules_state(w);
        dict! {"t" => t.clone(), "rows" => rows, "mode" => w.g("mode").pystr(), "team_target" => tm.g("target").pystr(),
            "team_mode" => tm.g("mode").pystr(), "player_mode" => pm.pystr(), "grab" => held, "ships" => sh, "star" => star,
            "retro" => if retro.truthy() { retro.pystr() } else { String::new() },
            "team_t0" => if t0.truthy() { t0.f() } else { 0.0 }, "rules" => rules}
    }

    /// `def tick(S, w, s):`  (reference line 130)
    /// Call once per sim.step after ships_step and BEFORE the log is drained (reads this step's w['log']).
    pub fn losslog_tick(&mut self, S: &V, w: &V, s: &V) -> V {
        self.tr("losslog_tick", w);
        if !ll_enabled() || w.g("sim").is_none() {
            return V::None;
        }
        let L = self.losslog__state(w);
        let t = self.sim_t(w);
        let log = w.gk("log");
        let events = L.gk("events");
        for line in log.iter_vec() {
            events.push(tup![t, line]);
        }
        if t >= L.gk("next_t").f() {
            let smp = self.losslog__sample(w, s, &V::F(t), S);
            L.gk("samples").push(smp);
            L.set("next_t", t + LL_SAMPLE_SU);
        }
        let t0 = t - LL_WINDOW_SU;
        let samples = L.gk("samples");
        while samples.truthy() && samples.at(0).gk("t").f() < t0 {
            samples.popleft();
        }
        while events.truthy() && events.at(0).at(0).f() < t0 {
            events.popleft();
        }
        let moons = V::new_set();
        for nm in w.gk("ids").iter_vec() {
            if self.kind(&nm).str_eq("moon") {
                moons.push(nm);
            }
        }
        let mut lost: Vec<String> = L.gk("moons").keys().into_iter().filter(|nm| !moons.contains(nm))
            .map(|nm| nm.st().to_string()).collect();
        L.set("moons", moons);
        self.losslog__kept(S, w, &L, &V::F(t));
        lost.sort();
        for nm in lost {
            let lines: Vec<V> = log.iter_vec().into_iter().filter(|ln| ln.as_str().contains(nm.as_str())).collect();
            if nm == FEED_SLOT {
                continue; // the feed moon is ring food by design (never a design slot): not a loss
            }
            let mut reason = "gone";
            for kt in LL_REASONS {
                if lines.iter().any(|ln| ln.as_str().contains(kt[0])) {
                    reason = kt[1];
                    break;
                }
            }
            match self.ll_dump(w, &L, &nm, reason, &V::list(lines), t) {
                Ok(path) => log.push(format!("LOSS LOGGED {nm} ({reason}) -> {}", ll_basename(&path))),
                Err(e) => self.eprint(format!("ringbox: losslog FAILED for {nm}: {e}")),
            }
        }
        V::None
    }

    /// `def _kept_ok(L, kind, t):`  (reference line 166)
    /// Rate limit of the KEPT windows: NEAR_EVERY su between two of a kind; on the farm at most KEPT_FARM_MAX per kind
    /// per run, each candidate taken with probability KEPT_FARM_P (so the background set stays about the size of the loss set).
    pub fn losslog__kept_ok(&mut self, L: &V, kind: &V, t: &V) -> V {
        let t = t.f();
        let kept_t = L.gk("kept_t");
        let kept_n = L.gk("kept_n");
        if t - kept_t.get_or(kind.clone(), -1e9).f() <= LL_NEAR_EVERY {
            return V::B(false);
        }
        if self.losslog_source().str_eq("farm") {
            if kept_n.get_or(kind.clone(), 0i64).i() >= LL_KEPT_FARM_MAX {
                return V::B(false);
            }
            if self.ll_random() > LL_KEPT_FARM_P {
                kept_t.set(kind.clone(), t);
                return V::B(false);
            }
        }
        kept_t.set(kind.clone(), t);
        let n = kept_n.get_or(kind.clone(), 0i64).i() + 1;
        kept_n.set(kind.clone(), n);
        V::B(true)
    }

    /// `def _kept(S, w, L, t):`  (reference line 182)
    /// KEPT windows: the same 72 su dump when something went RIGHT -- a pair pass closer than NEAR_PAIR that opened up
    /// again, or a danger rescue that finished. Reason "kept-<kind>"; the oracle never solves them (nothing was lost).
    pub fn losslog__kept(&mut self, S: &V, w: &V, L: &V, t: &V) -> V {
        if let Err(e) = self.ll_kept(w, L, t.f()) {
            self.eprint(format!("ringbox: losslog kept FAILED: {e}"));
        }
        V::None
    }

    /// `def dump(S, w, L, moon, reason, lines, t_loss):`  (reference line 212)
    /// 2026-11-05: snapshot in the frame (cheap), pack + compress + write in a BACKGROUND THREAD -- the in-frame
    /// savez_compressed + code_hash made a ~100 ms hitch on every kept-pairpass dump (and 1.6 s once). -> the .npz path.
    pub fn losslog_dump(&mut self, S: &V, w: &V, L: &V, moon: &V, reason: &V, lines: &V, t_loss: &V) -> V {
        match self.ll_dump(w, L, &moon.pystr(), reason.as_str(), lines, t_loss.f()) {
            Ok(p) => V::from(p),
            Err(e) => panic!("{e}"),
        }
    }

    /// _kept's body; Err = the exception text `{e!r}`
    fn ll_kept(&mut self, w: &V, L: &V, t: f64) -> Result<(), String> {
        let sep = self._pair_sep(w).f();
        if sep < 9.0 {
            L.set("sep_min", np::pymin(L.gk("sep_min").f(), sep));
            let sp = L.gk("sep_prev");
            if sp.is_some() && sep > sp.f() && L.gk("sep_min").f() < LL_NEAR_PAIR
                && self.losslog__kept_ok(L, &V::s("pairpass"), &V::F(t)).truthy() {
                let sm = pyfmt::fmt(L.gk("sep_min").f(), ".3f");
                let lines = list![format!("pair pass at {sm} and opening again")];
                let path = self.ll_dump(w, L, PAIR[0], "kept-pairpass", &lines, t)?;
                w.gk("log").push(format!("KEPT LOGGED pair pass {sm} -> {}", ll_basename(&path)));
            }
            let sp = L.gk("sep_prev");
            if if sp.is_some() { sep > sp.f() } else { false } {
                if L.gk("sep_min").f() < sep - 0.2 {
                    L.set("sep_min", 9.9); // well past the minimum: arm the next pass
                }
            }
            L.set("sep_prev", sep);
        }
        let log = w.gk("log");
        let danger = L.gk("danger");
        let mut i = 0;
        while i < log.len() {
            // live length: Python's for-loop sees the lines appended inside it
            let ln = log.at(i as i64);
            let ln = ln.as_str().to_string();
            i += 1;
            if ln.starts_with("TEAM takes ") && ln.contains("(danger") {
                danger.push(ll_word(&ln, 2));
            } else if ln.starts_with("TEAM done: ") && ln.contains("orbit is back") {
                let nm = ll_word(&ln, 2).trim_end_matches(|c| c == '\'' || c == 's').to_string();
                if danger.contains(&V::from(nm.as_str())) && self.losslog__kept_ok(L, &V::s("danger"), &V::F(t)).truthy() {
                    danger.discard(&V::from(nm.as_str()));
                    let path = self.ll_dump(w, L, &nm, "kept-danger", &list![ln.clone()], t)?;
                    log.push(format!("KEPT LOGGED danger rescue of {nm} -> {}", ll_basename(&path)));
                }
            } else if ln.starts_with("TEAM drops ") || ln.starts_with("TEAM leaves ") {
                danger.discard(&V::from(ll_word(&ln, 2).trim_end_matches(':')));
            }
        }
        Ok(())
    }

    /// dump(): Err only where the Python raises in the caller's frame (makedirs); the write itself prints its failure.
    fn ll_dump(&mut self, w: &V, L: &V, moon: &str, reason: &str, lines: &V, t_loss: f64) -> Result<String, String> {
        let dir = ll_dir();
        std::fs::create_dir_all(&dir).map_err(|e| ll_err_repr(&e))?;
        let samples = L.gk("samples").iter_vec();
        let events = L.gk("events").iter_vec();
        let stamp = ll_utc_stamp(self.clock.time());
        let src = self.losslog_source().pystr();
        let base = format!("{}/{src}-{stamp}-{moon}-{reason}", dir.trim_end_matches('/'));
        let n = L.gk("n").i() + 1;
        L.set("n", n);
        let mut kinds: Vec<(String, String)> = Vec::new();
        for smp in &samples {
            for nm in smp.gk("rows").keys() {
                let nm = nm.pystr();
                if !kinds.iter().any(|(k, _)| *k == nm) {
                    let kd = self.kind(&V::from(nm.as_str())).pystr();
                    kinds.push((nm, kd));
                }
            }
        }
        let n_ships = SHIPS.len();
        let fdict = |d: V| -> V {
            let out = V::new_dict();
            if d.truthy() { for (k, v) in d.items() { out.set(V::from(k.pystr()), v.f()); } }
            out
        };
        let moons_design = V::list(MOONS.iter().map(|m| list![m.0, m.1, m.2]).collect());
        let argv = V::list(std::env::args().take(2).map(V::from).collect());
        let cwd = std::env::current_dir().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        let meta = dict! {"source" => src.as_str(), "host" => ll_hostname(), "moon" => moon, "reason" => reason,
            "lines" => lines.clone(), "t_loss" => t_loss, "window_su" => LL_WINDOW_SU, "sample_su" => LL_SAMPLE_SU,
            "sim_rate" => SIM_RATE, "n_samples" => samples.len(),
            "t_first" => if samples.is_empty() { V::None } else { samples[0].gk("t") },
            "mode" => w.g("mode").pystr(),
            "hand_in_window" => events.iter().any(|e| e.at(1).as_str().contains("HAND")),
            "player_in_window" => samples.iter().any(|s| !s.gk("player_mode").str_eq("off")),
            "grab_in_window" => samples.iter().any(|s| s.gk("grab").truthy()),
            "home" => fdict(w.g("home")), "mass0" => fdict(w.g("mass0")),
            "moons_design" => moons_design, "roche_r" => ROCHE_R, "r_exit" => R_EXIT,
            "argv" => argv, "cwd" => cwd, "utc" => stamp.as_str(), "kept" => reason.starts_with("kept-")};

        // write() -- synchronous here (Python: a daemon thread)
        let res: Result<(), String> = (|| {
            let order = |k: &str| -> i64 { match k { "star" => 0, "moon" => 1, "ship" => 2, "nuke" => 3, _ => 9 } };
            let mut names: Vec<(i64, String)> = kinds.iter().map(|(nm, kd)| (order(kd), nm.clone())).collect();
            names.sort();
            let names: Vec<String> = names.into_iter().map(|x| x.1).collect();
            let T = samples.len();
            let N = names.len();
            let mut X = vec![f64::NAN; T * N * 8];
            for (i, smp) in samples.iter().enumerate() {
                for (nm, row) in smp.gk("rows").items() {
                    let j = names.iter().position(|x| *x == nm.pystr()).unwrap();
                    let r = row.fvec();
                    for c in 0..8 { X[(i * N + j) * 8 + c] = r[c]; }
                }
            }
            let col = |key: &str| -> Vec<String> { samples.iter().map(|s| s.gk(key).pystr()).collect() };
            let mut laser = Vec::new();
            let mut thrust = Vec::new();
            let mut reload = Vec::new();
            for smp in &samples {
                for sh in smp.gk("ships").iter_vec() {
                    laser.push(sh.at(0).truthy());
                    thrust.extend(sh.at(1).fvec());
                    reload.push(sh.at(2).f());
                }
            }
            if laser.len() != T * n_ships || thrust.len() != T * n_ships * 3 {
                return Err("ValueError('cannot reshape array')".to_string());
            }
            let fcol = |key: &str| -> Vec<f64> { samples.iter().map(|s| s.gk(key).f()).collect() };
            let ev_t: Vec<f64> = events.iter().map(|e| e.at(0).f()).collect();
            let ev: Vec<String> = events.iter().map(|e| e.at(1).pystr()).collect();
            let arrs = vec![
                LlNpy::f64("t", &[T], &fcol("t")),
                LlNpy::strs("names", &names),
                LlNpy::f64("X", &[T, N, 8], &X),
                LlNpy::strs("mode", &col("mode")),
                LlNpy::strs("team_target", &col("team_target")),
                LlNpy::strs("team_mode", &col("team_mode")),
                LlNpy::strs("player_mode", &col("player_mode")),
                LlNpy::strs("grab", &col("grab")),
                LlNpy::bool("laser", &[T, n_ships], &laser),
                LlNpy::f64("thrust", &[T, n_ships, 3], &thrust),
                LlNpy::f64("reload", &[T, n_ships], &reload),
                LlNpy::strs("star", &col("star")),
                LlNpy::strs("retro", &col("retro")),
                LlNpy::f64("team_t0", &[T], &fcol("team_t0")),
                LlNpy::strs("rules", &col("rules")),
                LlNpy::f64("ev_t", &[ev_t.len()], &ev_t),
                LlNpy::strs("ev", &ev),
            ];
            ll_write_npz(&format!("{base}.npz"), &arrs, true).map_err(|e| ll_err_repr(&e))?;
            Ok(())
        })();
        let res = res.and_then(|_| {
            let code = self.losslog_code_hash();
            meta.set("code", code);
            std::fs::write(format!("{base}.json"), ll_json(&meta, Some(1))).map_err(|e| ll_err_repr(&e))
        });
        if let Err(e) = res {
            self.eprint(format!("ringbox: losslog write FAILED ({base}): {e}"));
        }
        Ok(format!("{base}.npz"))
    }
}

#[cfg(test)]
mod ll_tests {
    use super::*;
    #[test]
    fn md5_json_npy() {
        let mut h = LlMd5::new();
        h.update(b"abc");
        assert_eq!(h.hexdigest(), "900150983cd24fb0d6963f7d28e17f72");
        let mut h = LlMd5::new();
        h.update(include_bytes!("../../../../reference/ringbox-brain/sim/ctrl_ringbox_v2.mp/sim.py"));
        h.update(include_bytes!("../../../../reference/ringbox-brain/sim/ctrl_ringbox_v2.mp/losslog.py"));
        assert_eq!(&h.hexdigest()[..10], "bf87906c24");
        let d = dict! {"a" => list![1i64, dict!{"x" => V::None}], "b" => f64::NAN};
        assert_eq!(ll_json(&d, None), r#"{"a":[1,{"x":null}],"b":NaN}"#);
        assert_eq!(ll_json(&dict! {"a" => list![1i64, 2.0, V::new_dict()], "e" => "é\n"}, Some(1)),
            "{\n \"a\": [\n  1,\n  2.0,\n  {}\n ],\n \"e\": \"\\u00e9\\n\"\n}");
        let b = LlNpy::strs("x", &["ab".into(), "c".into()]).bytes();
        assert_eq!(b.len(), 128 + 16);
        assert_eq!(&b[..24], b"\x93NUMPY\x01\x00v\x00{'descr': '<U2");
        assert_eq!(ll_utc_stamp(1763600000.5), "20251120-005320");
    }
}
#[cfg(test)]
mod ll_npz_test {
    use super::*;
    #[test]
    fn write_npz() {
        let Ok(p) = std::env::var("LL_NPZ_TEST") else { return };
        let a = vec![LlNpy::f64("X", &[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN]), LlNpy::strs("ev", &["HAND boop é".into(), "".into()]),
            LlNpy::bool("laser", &[0, 2], &[]), LlNpy::i64("version", &[], &[7]), LlNpy::f32("c", &[2], &[0.1, 0.2])];
        ll_write_npz(&format!("{p}c.npz"), &a, true).unwrap();
        ll_write_npz(&format!("{p}s.npz"), &a, false).unwrap();
    }
}
