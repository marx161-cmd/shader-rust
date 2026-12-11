//! Minimal .npz reader (zip of .npy; stored or deflate, zip64 extras) -- what np.load gives the brain.
use std::collections::HashMap;
use std::fs;
use std::io;

pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub fortran: bool,
    pub data: Vec<u8>,
}

fn f16_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    if e == 0 {
        s * m * 2f64.powi(-24)
    } else if e == 31 {
        if m == 0.0 { s * f64::INFINITY } else { f64::NAN }
    } else {
        s * (1.0 + m / 1024.0) * 2f64.powi(e - 15)
    }
}

impl Npy {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    /// all elements as f64 (C order; Fortran-ordered 2-D arrays are transposed back).
    pub fn to_f64(&self) -> io::Result<Vec<f64>> {
        let d = &self.data;
        let n = self.len();
        let bad = || io::Error::new(io::ErrorKind::InvalidData, format!("npy dtype {} unsupported", self.descr));
        let le = !self.descr.starts_with('>');
        let kind = &self.descr[1..];
        let mut v = Vec::with_capacity(n);
        macro_rules! rd {
            ($t:ty, $sz:expr, $conv:expr) => {{
                if d.len() < n * $sz {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "npy data short"));
                }
                for i in 0..n {
                    let mut b = [0u8; $sz];
                    b.copy_from_slice(&d[i * $sz..(i + 1) * $sz]);
                    let x = if le { <$t>::from_le_bytes(b) } else { <$t>::from_be_bytes(b) };
                    v.push($conv(x));
                }
            }};
        }
        match kind {
            "f8" => rd!(f64, 8, |x: f64| x),
            "f4" => rd!(f32, 4, |x: f32| x as f64),
            "f2" => rd!(u16, 2, f16_to_f64),
            "i8" => rd!(i64, 8, |x: i64| x as f64),
            "i4" => rd!(i32, 4, |x: i32| x as f64),
            "i2" => rd!(i16, 2, |x: i16| x as f64),
            "i1" => rd!(i8, 1, |x: i8| x as f64),
            "u8" => rd!(u64, 8, |x: u64| x as f64),
            "u4" => rd!(u32, 4, |x: u32| x as f64),
            "u2" => rd!(u16, 2, |x: u16| x as f64),
            "u1" | "b1" => rd!(u8, 1, |x: u8| x as f64),
            _ => return Err(bad()),
        }
        if self.fortran && self.shape.len() == 2 {
            let (r, c) = (self.shape[0], self.shape[1]);
            let mut t = vec![0.0; n];
            for i in 0..r {
                for j in 0..c {
                    t[i * c + j] = v[j * r + i];
                }
            }
            v = t;
        }
        Ok(v)
    }
    /// raw bytes of a uint8 array (meta_json).
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}

fn parse_npy(b: &[u8]) -> io::Result<Npy> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("npy: {m}"));
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("magic"));
    }
    let (hl, off) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    if b.len() < off + hl {
        return Err(bad("header short"));
    }
    let h = std::str::from_utf8(&b[off..off + hl]).map_err(|_| bad("header utf8"))?;
    let field = |k: &str| -> Option<&str> {
        let i = h.find(&format!("'{k}'"))?;
        let r = &h[i + k.len() + 2..];
        let r = r[r.find(':')? + 1..].trim_start();
        Some(r)
    };
    let descr = field("descr").ok_or_else(|| bad("descr"))?;
    let q = descr.chars().next().ok_or_else(|| bad("descr"))?;
    let descr = descr[1..].split(q).next().unwrap_or("").to_string();
    let fortran = field("fortran_order").map(|r| r.starts_with("True")).unwrap_or(false);
    let sh = field("shape").ok_or_else(|| bad("shape"))?;
    let sh = &sh[1..sh.find(')').ok_or_else(|| bad("shape"))?];
    let shape: Vec<usize> = sh.split(',').map(|x| x.trim()).filter(|x| !x.is_empty())
        .map(|x| x.parse::<usize>().map_err(|_| bad("shape int"))).collect::<io::Result<_>>()?;
    Ok(Npy { descr, shape, fortran, data: b[off + hl..].to_vec() })
}

struct Entry {
    method: u16,
    csize: u64,
    usize_: u64,
    offset: u64,
}

pub struct Npz {
    raw: Vec<u8>,
    entries: HashMap<String, Entry>,
    pub files: Vec<String>,
}

fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }
fn u64le(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}

impl Npz {
    pub fn open(path: &str) -> io::Result<Npz> {
        let raw = fs::read(path)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("npz {path}: {m}"));
        if raw.len() < 22 {
            return Err(bad("too short"));
        }
        let mut eocd = None;
        let lo = raw.len().saturating_sub(22 + 65535);
        let mut i = raw.len() - 22;
        loop {
            if u32le(&raw, i) == 0x06054b50 {
                eocd = Some(i);
                break;
            }
            if i == lo {
                break;
            }
            i -= 1;
        }
        let e = eocd.ok_or_else(|| bad("no end record"))?;
        let mut n = u16le(&raw, e + 10) as u64;
        let mut cd = u32le(&raw, e + 16) as u64;
        if (n == 0xffff || cd == 0xffffffff) && e >= 20 && u32le(&raw, e - 20) == 0x07064b50 {
            let z = u64le(&raw, e - 12) as usize;
            if z + 56 <= raw.len() && u32le(&raw, z) == 0x06064b50 {
                n = u64le(&raw, z + 32);
                cd = u64le(&raw, z + 48);
            }
        }
        let mut entries = HashMap::new();
        let mut files = Vec::new();
        let mut p = cd as usize;
        for _ in 0..n {
            if p + 46 > raw.len() || u32le(&raw, p) != 0x02014b50 {
                return Err(bad("central directory"));
            }
            let method = u16le(&raw, p + 10);
            let mut csize = u32le(&raw, p + 20) as u64;
            let mut usz = u32le(&raw, p + 24) as u64;
            let nl = u16le(&raw, p + 28) as usize;
            let xl = u16le(&raw, p + 30) as usize;
            let cl = u16le(&raw, p + 32) as usize;
            let mut off = u32le(&raw, p + 42) as u64;
            let name = String::from_utf8_lossy(&raw[p + 46..p + 46 + nl]).to_string();
            let mut x = p + 46 + nl;
            let xe = x + xl;
            while x + 4 <= xe {
                let id = u16le(&raw, x);
                let sz = u16le(&raw, x + 2) as usize;
                if id == 1 {
                    let mut q = x + 4;
                    if usz == 0xffffffff { usz = u64le(&raw, q); q += 8; }
                    if csize == 0xffffffff { csize = u64le(&raw, q); q += 8; }
                    if off == 0xffffffff { off = u64le(&raw, q); }
                }
                x += 4 + sz;
            }
            p = xe + cl;
            files.push(name.trim_end_matches(".npy").to_string());
            entries.insert(name, Entry { method, csize, usize_: usz, offset: off });
        }
        Ok(Npz { raw, entries, files })
    }

    pub fn has(&self, key: &str) -> bool {
        self.entries.contains_key(&format!("{key}.npy"))
    }

    pub fn get(&self, key: &str) -> io::Result<Npy> {
        let e = self.entries.get(&format!("{key}.npy"))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("npz key {key}")))?;
        let r = &self.raw;
        let o = e.offset as usize;
        if o + 30 > r.len() || u32le(r, o) != 0x04034b50 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "local header"));
        }
        let start = o + 30 + u16le(r, o + 26) as usize + u16le(r, o + 28) as usize;
        let end = start + e.csize as usize;
        if end > r.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "entry past end"));
        }
        let body = &r[start..end];
        let data = match e.method {
            0 => body.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(body, e.usize_ as usize + 1)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "inflate"))?,
            m => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("zip method {m}"))),
        };
        parse_npy(&data)
    }

    pub fn f64(&self, key: &str) -> io::Result<Vec<f64>> {
        self.get(key)?.to_f64()
    }
}
