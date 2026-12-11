//! pickle protocol 5 reader / writer for the save slots (world.pkl): dicts, lists, tuples, sets, deques, numpy arrays
//! and scalars, rebound.Simulation.
//!
//! READER (`loads` / `load`): the protocol 0-5 opcodes CPython's pickler emits for these objects (no text-mode
//! INT/LONG/FLOAT/STRING, no persistent ids, no out-of-band buffers). The memo keeps SHARING: an object referenced
//! twice comes back as the same `Rc` (w["_loss"]["sim"] IS w["sim"]). Globals understood:
//!   collections.deque                         -> V::Q (APPEND/APPENDS fill it)
//!   rebound.simulation.Simulation(bytes)      -> V::Sim (the caller re-installs the collision resolver, load_world)
//!   numpy._core.numeric._frombuffer(buf, dtype, shape, order) (also numpy.core.numeric) -> V::A (Arr.dtype keeps
//!                                                the numpy dtype: "f8" "f4" "f2" "i8" "i4" "i2" "i1" "u8" "u4" "u2" "u1" "?")
//!   numpy._core.multiarray.scalar(dtype, raw)  (also numpy.core.multiarray) -> V::F / V::I / V::B
//!   numpy.dtype(name, align, copy) + BUILD(state) -> internal dtype (byte order from the state)
//! Arrays are stored as f64 (Arr.data): int64 / uint64 beyond 2**53 lose precision.
//!
//! WRITER (`dumps` / `dump`): protocol 5, unframed. CPython 3.12+ / numpy 2.x / rebound 5.2.2 unpickle it to the same
//! structure: floats BINFLOAT, ints BININT1/BININT2/BININT/LONG1, str (SHORT_)BINUNICODE, containers memoized when
//! first written and re-referenced by BINGET/LONG_BINGET (sharing + cycles survive), sets EMPTY_SET+ADDITEMS, deques
//! `collections.deque()` + APPENDS (like CPython), arrays `numpy._core.numeric._frombuffer(bytearray, dtype, shape,
//! 'C')` (like numpy 2 under protocol 5), Simulation `rebound.simulation.Simulation(bytes)`. V has no numpy-scalar
//! kind: every float is written as a Python float (np.float64(x) == x). V::H (handles) and V::P (particle views) are
//! not picklable (error).
use crate::value::{Arr, Dict, V};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

// ------------------------------------------------------------------------------------------- dtypes
/// numpy dtype name (as numpy's __reduce__ spells it, or a typestr char form) -> Arr.dtype code
pub fn dtype_code(name: &str) -> Option<&'static str> {
    let n = name.trim_start_matches(['<', '>', '|', '=']);
    Some(match n {
        "f8" | "float64" | "d" => "f8",
        "f4" | "float32" | "f" => "f4",
        "f2" | "float16" | "e" => "f2",
        "i8" | "int64" | "q" | "l" => "i8",
        "i4" | "int32" | "i" => "i4",
        "i2" | "int16" | "h" => "i2",
        "i1" | "int8" | "b" => "i1",
        "u8" | "uint64" | "Q" | "L" => "u8",
        "u4" | "uint32" | "I" => "u4",
        "u2" | "uint16" | "H" => "u2",
        "u1" | "uint8" | "B" => "u1",
        "b1" | "bool" | "?" => "?",
        _ => return None,
    })
}

fn dtype_size(code: &str) -> usize {
    match code {
        "f8" | "i8" | "u8" => 8,
        "f4" | "i4" | "u4" => 4,
        "f2" | "i2" | "u2" => 2,
        _ => 1,
    }
}

/// the name numpy's dtype.__reduce__ uses (dtype(name, False, True))
fn dtype_reduce_name(code: &str) -> &'static str {
    match code {
        "f8" => "f8", "f4" => "f4", "f2" => "f2", "i8" => "i8", "i4" => "i4", "i2" => "i2", "i1" => "i1",
        "u8" => "u8", "u4" => "u4", "u2" => "u2", "u1" => "u1", "?" => "b1",
        _ => panic!("dtype {code}"),
    }
}

pub fn f16_to_f64(h: u16) -> f64 {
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

/// float64 -> float16 bits, round to nearest even (numpy's astype(float16))
pub fn f64_to_f16(x: f64) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    if x.is_nan() { return sign | 0x7e00; }
    let a = x.abs();
    if a >= 65520.0 { return sign | 0x7c00; }
    if a < 2f64.powi(-25) {
        // below half the smallest subnormal (exactly half rounds to even = 0)
        return sign;
    }
    let e = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if e < -14 {
        // subnormal: value / 2^-24 rounded half even
        let q = (a / 2f64.powi(-24)).round_ties_even();
        return sign | q as u16;
    }
    let scale = 2f64.powi(e - 10);
    let q = (a / scale).round_ties_even(); // 1024..=2048
    let (q, e) = if q >= 2048.0 { (1024.0, e + 1) } else { (q, e) };
    if e > 15 { return sign | 0x7c00; }
    sign | (((e + 15) as u16) << 10) | ((q as u16) & 0x3ff)
}

pub fn decode(code: &str, raw: &[u8], big: bool) -> Result<Vec<f64>, String> {
    let sz = dtype_size(code);
    if raw.len() % sz != 0 {
        return Err(format!("buffer of {} bytes is not a multiple of {code}", raw.len()));
    }
    let mut out = Vec::with_capacity(raw.len() / sz);
    for c in raw.chunks_exact(sz) {
        let mut b = [0u8; 8];
        b[..sz].copy_from_slice(c);
        if big { b[..sz].reverse(); }
        let x = match code {
            "f8" => f64::from_le_bytes(b),
            "f4" => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            "f2" => f16_to_f64(u16::from_le_bytes([b[0], b[1]])),
            "i8" => i64::from_le_bytes(b) as f64,
            "i4" => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            "i2" => i16::from_le_bytes([b[0], b[1]]) as f64,
            "i1" => b[0] as i8 as f64,
            "u8" => u64::from_le_bytes(b) as f64,
            "u4" => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            "u2" => u16::from_le_bytes([b[0], b[1]]) as f64,
            "u1" => b[0] as f64,
            "?" => if b[0] != 0 { 1.0 } else { 0.0 },
            _ => return Err(format!("dtype {code}")),
        };
        out.push(x);
    }
    Ok(out)
}

/// little-endian bytes of the data in dtype `code` (numpy astype semantics for in-range values)
pub fn encode(code: &str, data: &[f64]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() * dtype_size(code));
    for &x in data {
        match code {
            "f8" => o.extend_from_slice(&x.to_le_bytes()),
            "f4" => o.extend_from_slice(&(x as f32).to_le_bytes()),
            "f2" => o.extend_from_slice(&f64_to_f16(x).to_le_bytes()),
            "i8" => o.extend_from_slice(&(x as i64).to_le_bytes()),
            "i4" => o.extend_from_slice(&(x as i64 as i32).to_le_bytes()),
            "i2" => o.extend_from_slice(&(x as i64 as i16).to_le_bytes()),
            "i1" => o.push(x as i64 as i8 as u8),
            "u8" => o.extend_from_slice(&(x as u64).to_le_bytes()),
            "u4" => o.extend_from_slice(&(x as i64 as u32).to_le_bytes()),
            "u2" => o.extend_from_slice(&(x as i64 as u16).to_le_bytes()),
            "u1" => o.push(x as i64 as u8),
            "?" => o.push((x != 0.0) as u8),
            _ => panic!("dtype {code}"),
        }
    }
    o
}

// ------------------------------------------------------------------------------------------- reader
#[derive(Clone)]
enum PV {
    V(V),
    Mark,
    Bytes(Rc<Vec<u8>>),
    Global(Rc<str>, Rc<str>),
    /// numpy dtype: Arr code + big-endian flag
    DType(&'static str, bool),
    /// a tuple holding something that is not a V (bytes, a dtype, a global)
    Tuple(Rc<Vec<PV>>),
}

impl PV {
    fn v(self) -> Result<V, String> {
        match self {
            PV::V(v) => Ok(v),
            PV::Mark => Err("MARK used as a value".into()),
            PV::Bytes(_) => Err("a bytes object outside the Simulation / numpy arguments (no V for bytes)".into()),
            PV::Global(m, n) => Err(format!("global {m}.{n} used as a value")),
            PV::DType(c, _) => Err(format!("numpy dtype {c} used as a value")),
            PV::Tuple(_) => Err("a tuple of bytes / dtypes used as a value".into()),
        }
    }
}

fn make_tuple(items: Vec<PV>) -> PV {
    if items.iter().all(|x| matches!(x, PV::V(_))) {
        PV::V(V::tuple(items.into_iter().map(|x| if let PV::V(v) = x { v } else { unreachable!() }).collect()))
    } else {
        PV::Tuple(Rc::new(items))
    }
}

fn tuple_items(p: &PV) -> Result<Vec<PV>, String> {
    match p {
        PV::Tuple(t) => Ok(t.as_ref().clone()),
        PV::V(V::T(t)) => Ok(t.iter().cloned().map(PV::V).collect()),
        _ => Err("REDUCE / BUILD argument is not a tuple".into()),
    }
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.i + n > self.b.len() { return Err(format!("pickle truncated at byte {}", self.i)); }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, String> { let s = self.take(2)?; Ok(u16::from_le_bytes([s[0], s[1]])) }
    fn u32(&mut self) -> Result<u32, String> { let s = self.take(4)?; Ok(u32::from_le_bytes(s.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { let s = self.take(8)?; Ok(u64::from_le_bytes(s.try_into().unwrap())) }
    fn line(&mut self) -> Result<&'a str, String> {
        let st = self.i;
        while self.i < self.b.len() && self.b[self.i] != b'\n' { self.i += 1; }
        if self.i >= self.b.len() { return Err("pickle truncated in a text line".into()); }
        let s = std::str::from_utf8(&self.b[st..self.i]).map_err(|e| e.to_string())?;
        self.i += 1;
        Ok(s)
    }
}

fn utf8(b: &[u8]) -> Result<V, String> {
    Ok(V::s(std::str::from_utf8(b).map_err(|e| format!("bad utf-8 in a pickled str: {e}"))?))
}

fn decode_long(b: &[u8]) -> Result<i64, String> {
    if b.is_empty() { return Ok(0); }
    if b.len() > 8 { return Err(format!("int of {} bytes does not fit i64", b.len())); }
    let neg = b[b.len() - 1] & 0x80 != 0;
    let mut x = [if neg { 0xffu8 } else { 0 }; 8];
    x[..b.len()].copy_from_slice(b);
    Ok(i64::from_le_bytes(x))
}

fn reduce(f: PV, args: PV) -> Result<PV, String> {
    let (m, n) = match &f {
        PV::Global(m, n) => (m.to_string(), n.to_string()),
        _ => return Err("REDUCE of a non-global callable".into()),
    };
    let a = tuple_items(&args)?;
    match (m.as_str(), n.as_str()) {
        ("collections", "deque") => {
            let q = V::new_deque();
            if let Some(PV::V(init)) = a.first() {
                q.extend(init.iter_vec());
            }
            if let Some(PV::V(ml)) = a.get(1) {
                if ml.is_some() { return Err("deque with maxlen is not supported by V::Q".into()); }
            }
            Ok(PV::V(q))
        }
        ("rebound.simulation", "Simulation") | ("rebound", "Simulation") => {
            let b = match a.first() { Some(PV::Bytes(b)) => b.clone(), _ => return Err("Simulation(...) without bytes".into()) };
            let s = crate::reb::Sim::from_bytes(&b)?;
            Ok(PV::V(V::Sim(Rc::new(RefCell::new(s)))))
        }
        ("numpy._core.numeric", "_frombuffer") | ("numpy.core.numeric", "_frombuffer") => {
            if a.len() < 3 { return Err("_frombuffer: too few args".into()); }
            let buf = match &a[0] { PV::Bytes(b) => b.clone(), _ => return Err("_frombuffer: buffer is not bytes".into()) };
            let (code, big) = match &a[1] { PV::DType(c, b) => (*c, *b), _ => return Err("_frombuffer: no dtype".into()) };
            let shape: Vec<usize> = match &a[2] {
                PV::V(V::T(t)) => t.iter().map(|x| x.us()).collect(),
                PV::V(x) if x.is_int() => vec![x.us()],
                _ => return Err("_frombuffer: bad shape".into()),
            };
            let order = match a.get(3) { Some(PV::V(V::S(s))) => s.to_string(), _ => "C".to_string() };
            let mut data = decode(code, &buf, big)?;
            let n: usize = shape.iter().product();
            if n != data.len() { return Err(format!("_frombuffer: {} elements for shape {:?}", data.len(), shape)); }
            if order == "F" && shape.len() > 1 {
                // element at C index (i0..ik) sits at F offset sum(i_j * prod(shape[..j]))
                let mut c = vec![0.0; n];
                let mut idx = vec![0usize; shape.len()];
                for ci in 0..n {
                    let mut off = 0;
                    let mut st = 1;
                    for (j, &ij) in idx.iter().enumerate() { off += ij * st; st *= shape[j]; }
                    c[ci] = data[off];
                    for j in (0..shape.len()).rev() {
                        idx[j] += 1;
                        if idx[j] < shape[j] { break; }
                        idx[j] = 0;
                    }
                }
                data = c;
            }
            Ok(PV::V(V::arr(Arr { dtype: code, shape, data })))
        }
        ("numpy._core.multiarray", "scalar") | ("numpy.core.multiarray", "scalar") => {
            let (code, big) = match a.first() { Some(PV::DType(c, b)) => (*c, *b), _ => return Err("scalar: no dtype".into()) };
            let raw: Vec<u8> = match a.get(1) {
                Some(PV::Bytes(b)) => b.to_vec(),
                Some(PV::V(V::S(s))) => s.chars().map(|c| c as u32 as u8).collect(), // py2-style latin-1 str
                _ => return Err("scalar: no raw bytes".into()),
            };
            let x = decode(code, &raw, big)?;
            if x.len() != 1 { return Err("scalar: wrong byte count".into()); }
            Ok(PV::V(match code {
                "f8" | "f4" | "f2" => V::F(x[0]),
                "?" => V::B(x[0] != 0.0),
                "i8" | "u8" if raw.len() == 8 => {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&raw);
                    if big { b.reverse(); }
                    V::I(i64::from_le_bytes(b))
                }
                _ => V::I(x[0] as i64),
            }))
        }
        ("numpy", "dtype") => {
            let name = match a.first() { Some(PV::V(V::S(s))) => s.to_string(), _ => return Err("dtype: no name".into()) };
            let code = dtype_code(&name).ok_or_else(|| format!("numpy dtype '{name}' is not supported"))?;
            Ok(PV::DType(code, name.starts_with('>')))
        }
        ("builtins", "set") | ("__builtin__", "set") => {
            let s = V::new_set();
            if let Some(PV::V(init)) = a.first() { for x in init.iter_vec() { s.push(x); } }
            Ok(PV::V(s))
        }
        ("builtins", "frozenset") | ("__builtin__", "frozenset") => {
            let s = V::new_set();
            if let Some(PV::V(init)) = a.first() { for x in init.iter_vec() { s.push(x); } }
            Ok(PV::V(s))
        }
        ("builtins", "bytearray") | ("builtins", "bytes") | ("_codecs", "encode") => {
            Err(format!("{m}.{n}: protocol < 3 bytes are not supported"))
        }
        _ => Err(format!("pickle global {m}.{n} is not supported")),
    }
}

/// pickle.loads
pub fn loads(data: &[u8]) -> Result<V, String> {
    let mut r = Rd { b: data, i: 0 };
    let mut st: Vec<PV> = Vec::new();
    let mut memo: HashMap<u64, PV> = HashMap::new();
    let mut nmemo: u64 = 0;
    fn pop(st: &mut Vec<PV>) -> Result<PV, String> { st.pop().ok_or_else(|| "pickle stack underflow".to_string()) }
    fn pop_mark(st: &mut Vec<PV>) -> Result<Vec<PV>, String> {
        let k = st.iter().rposition(|x| matches!(x, PV::Mark)).ok_or("MARK not found")?;
        let items = st.split_off(k + 1);
        st.pop();
        Ok(items)
    }
    fn top(st: &[PV]) -> Result<V, String> {
        match st.last() { Some(PV::V(v)) => Ok(v.clone()), _ => Err("container expected on the stack".into()) }
    }
    loop {
        let op = r.u8()?;
        match op {
            0x80 => { let p = r.u8()?; if p > 5 { return Err(format!("pickle protocol {p}")); } } // PROTO
            0x95 => { r.u64()?; }                                                              // FRAME
            b'.' => break,                                                                      // STOP
            b'(' => st.push(PV::Mark),
            b'0' => { pop(&mut st)?; }                                                          // POP
            b'1' => { pop_mark(&mut st)?; }                                                     // POP_MARK
            b'2' => { let x = st.last().cloned().ok_or("DUP of nothing")?; st.push(x); }
            b'N' => st.push(PV::V(V::None)),
            0x88 => st.push(PV::V(V::B(true))),
            0x89 => st.push(PV::V(V::B(false))),
            b'J' => { let x = r.u32()? as i32; st.push(PV::V(V::I(x as i64))); }
            b'K' => { let x = r.u8()?; st.push(PV::V(V::I(x as i64))); }
            b'M' => { let x = r.u16()?; st.push(PV::V(V::I(x as i64))); }
            0x8a => { let n = r.u8()? as usize; let b = r.take(n)?; st.push(PV::V(V::I(decode_long(b)?))); }
            0x8b => { let n = r.u32()? as usize; let b = r.take(n)?; st.push(PV::V(V::I(decode_long(b)?))); }
            b'G' => { let b = r.take(8)?; st.push(PV::V(V::F(f64::from_be_bytes(b.try_into().unwrap())))); }
            b'I' => {
                // INT (protocol 0): "01"/"00" are True/False
                let l = r.line()?;
                let v = match l { "01" => V::B(true), "00" => V::B(false), _ => V::I(l.parse().map_err(|_| format!("INT {l}"))?) };
                st.push(PV::V(v));
            }
            b'L' => { let l = r.line()?.trim_end_matches('L'); st.push(PV::V(V::I(l.parse().map_err(|_| format!("LONG {l}"))?))); }
            b'F' => { let l = r.line()?; st.push(PV::V(V::F(l.parse().map_err(|_| format!("FLOAT {l}"))?))); }
            0x8c => { let n = r.u8()? as usize; let b = r.take(n)?; st.push(PV::V(utf8(b)?)); }
            b'X' => { let n = r.u32()? as usize; let b = r.take(n)?; st.push(PV::V(utf8(b)?)); }
            0x8d => { let n = r.u64()? as usize; let b = r.take(n)?; st.push(PV::V(utf8(b)?)); }
            b'U' => { let n = r.u8()? as usize; let b = r.take(n)?; st.push(PV::V(V::s(&b.iter().map(|&c| c as char).collect::<String>()))); }
            b'T' => { let n = r.u32()? as usize; let b = r.take(n)?; st.push(PV::V(V::s(&b.iter().map(|&c| c as char).collect::<String>()))); }
            b'C' => { let n = r.u8()? as usize; st.push(PV::Bytes(Rc::new(r.take(n)?.to_vec()))); }
            b'B' => { let n = r.u32()? as usize; st.push(PV::Bytes(Rc::new(r.take(n)?.to_vec()))); }
            0x8e => { let n = r.u64()? as usize; st.push(PV::Bytes(Rc::new(r.take(n)?.to_vec()))); }
            0x96 => { let n = r.u64()? as usize; st.push(PV::Bytes(Rc::new(r.take(n)?.to_vec()))); }
            b')' => st.push(PV::V(V::tuple(vec![]))),
            b't' => { let it = pop_mark(&mut st)?; st.push(make_tuple(it)); }
            0x85 => { let a = pop(&mut st)?; st.push(make_tuple(vec![a])); }
            0x86 => { let b = pop(&mut st)?; let a = pop(&mut st)?; st.push(make_tuple(vec![a, b])); }
            0x87 => { let c = pop(&mut st)?; let b = pop(&mut st)?; let a = pop(&mut st)?; st.push(make_tuple(vec![a, b, c])); }
            b']' => st.push(PV::V(V::list(vec![]))),
            b'l' => { let it = pop_mark(&mut st)?; let v: Result<Vec<V>, String> = it.into_iter().map(|x| x.v()).collect(); st.push(PV::V(V::list(v?))); }
            b'a' => { let x = pop(&mut st)?.v()?; let l = top(&st)?; l.push(x); }
            b'e' => {
                let it = pop_mark(&mut st)?;
                let l = top(&st)?;
                let v: Result<Vec<V>, String> = it.into_iter().map(|x| x.v()).collect();
                l.extend(v?);
            }
            b'}' => st.push(PV::V(V::new_dict())),
            b'd' => {
                let it = pop_mark(&mut st)?;
                let mut m = Dict::new();
                let mut it = it.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) { m.insert(k.v()?, v.v()?); }
                st.push(PV::V(V::dict_from(m)));
            }
            b's' => { let v = pop(&mut st)?.v()?; let k = pop(&mut st)?.v()?; top(&st)?.set(k, v); }
            b'u' => {
                let it = pop_mark(&mut st)?;
                let d = top(&st)?;
                let mut it = it.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) { d.set(k.v()?, v.v()?); }
            }
            0x8f => st.push(PV::V(V::new_set())),
            0x90 => {
                let it = pop_mark(&mut st)?;
                let s = top(&st)?;
                for x in it { s.push(x.v()?); }
            }
            0x91 => {
                let it = pop_mark(&mut st)?;
                let s = V::new_set();
                for x in it { s.push(x.v()?); }
                st.push(PV::V(s));
            }
            0x94 => { let x = st.last().cloned().ok_or("MEMOIZE of nothing")?; memo.insert(nmemo, x); nmemo += 1; } // MEMOIZE
            b'q' => { let k = r.u8()? as u64; memo.insert(k, st.last().cloned().ok_or("BINPUT of nothing")?); }
            b'r' => { let k = r.u32()? as u64; memo.insert(k, st.last().cloned().ok_or("LONG_BINPUT of nothing")?); }
            b'p' => { let k: u64 = r.line()?.parse().map_err(|_| "PUT")?; memo.insert(k, st.last().cloned().ok_or("PUT of nothing")?); }
            b'h' => { let k = r.u8()? as u64; st.push(memo.get(&k).cloned().ok_or_else(|| format!("memo {k} missing"))?); }
            b'j' => { let k = r.u32()? as u64; st.push(memo.get(&k).cloned().ok_or_else(|| format!("memo {k} missing"))?); }
            b'g' => { let k: u64 = r.line()?.parse().map_err(|_| "GET")?; st.push(memo.get(&k).cloned().ok_or_else(|| format!("memo {k} missing"))?); }
            b'c' => { let m = r.line()?; let n = r.line()?; st.push(PV::Global(Rc::from(m), Rc::from(n))); }
            0x93 => {
                let n = pop(&mut st)?.v()?;
                let m = pop(&mut st)?.v()?;
                st.push(PV::Global(m.st(), n.st()));
            }
            b'R' => { let args = pop(&mut st)?; let f = pop(&mut st)?; st.push(reduce(f, args)?); }
            0x81 => { let args = pop(&mut st)?; let cls = pop(&mut st)?; st.push(reduce(cls, args)?); } // NEWOBJ
            b'b' => {
                let state = pop(&mut st)?;
                let obj = st.last_mut().ok_or("BUILD of nothing")?;
                match obj {
                    PV::DType(_, big) => {
                        let s = tuple_items(&state)?;
                        if let Some(PV::V(V::S(o))) = s.get(1) { *big = &**o == ">"; }
                    }
                    PV::V(V::Q(_)) | PV::V(V::Set(_)) if matches!(state, PV::V(V::None)) => {}
                    _ => return Err("BUILD on an object other than a numpy dtype".into()),
                }
            }
            _ => return Err(format!("pickle opcode 0x{op:02x} at byte {} is not supported", r.i - 1)),
        }
    }
    pop(&mut st)?.v()
}

/// pickle.load(open(path, "rb"))
pub fn load(path: &str) -> Result<V, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    loads(&b)
}

// ------------------------------------------------------------------------------------------- writer
struct Wr {
    o: Vec<u8>,
    n: u32,
    /// container identity (Rc pointer) -> memo index
    ids: HashMap<usize, u32>,
    globals: HashMap<(&'static str, &'static str), u32>,
    dtypes: HashMap<&'static str, u32>,
    /// keeps every memoized object alive while writing (the pointer keys stay unique)
    keep: Vec<V>,
}

const BATCH: usize = 1000;

impl Wr {
    fn memoize(&mut self) -> u32 { self.o.push(0x94); self.n += 1; self.n - 1 }
    fn get(&mut self, k: u32) {
        if k < 256 { self.o.push(b'h'); self.o.push(k as u8); } else { self.o.push(b'j'); self.o.extend_from_slice(&k.to_le_bytes()); }
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        if b.len() < 256 {
            self.o.push(0x8c);
            self.o.push(b.len() as u8);
        } else if b.len() <= u32::MAX as usize {
            self.o.push(b'X');
            self.o.extend_from_slice(&(b.len() as u32).to_le_bytes());
        } else {
            self.o.push(0x8d);
            self.o.extend_from_slice(&(b.len() as u64).to_le_bytes());
        }
        self.o.extend_from_slice(b);
    }
    fn int(&mut self, i: i64) {
        if (0..256).contains(&i) {
            self.o.push(b'K'); self.o.push(i as u8);
        } else if (0..65536).contains(&i) {
            self.o.push(b'M'); self.o.extend_from_slice(&(i as u16).to_le_bytes());
        } else if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
            self.o.push(b'J'); self.o.extend_from_slice(&(i as i32).to_le_bytes());
        } else {
            // LONG1: shortest two's complement little-endian
            let b = i.to_le_bytes();
            let mut n = 8;
            while n > 1 {
                let last = b[n - 1];
                let prev_sign = b[n - 2] & 0x80;
                if (last == 0x00 && prev_sign == 0) || (last == 0xff && prev_sign != 0) { n -= 1; } else { break; }
            }
            self.o.push(0x8a); self.o.push(n as u8); self.o.extend_from_slice(&b[..n]);
        }
    }
    fn bytes(&mut self, b: &[u8], bytearray: bool) {
        if bytearray {
            self.o.push(0x96); self.o.extend_from_slice(&(b.len() as u64).to_le_bytes());
        } else if b.len() < 256 {
            self.o.push(b'C'); self.o.push(b.len() as u8);
        } else if b.len() <= u32::MAX as usize {
            self.o.push(b'B'); self.o.extend_from_slice(&(b.len() as u32).to_le_bytes());
        } else {
            self.o.push(0x8e); self.o.extend_from_slice(&(b.len() as u64).to_le_bytes());
        }
        self.o.extend_from_slice(b);
    }
    fn global(&mut self, m: &'static str, n: &'static str) {
        if let Some(&k) = self.globals.get(&(m, n)) { return self.get(k); }
        self.str(m);
        self.str(n);
        self.o.push(0x93);
        let k = self.memoize();
        self.globals.insert((m, n), k);
    }
    fn dtype(&mut self, code: &'static str) {
        if let Some(&k) = self.dtypes.get(code) { return self.get(k); }
        self.global("numpy", "dtype");
        self.str(dtype_reduce_name(code));
        self.o.push(0x89);
        self.o.push(0x88);
        self.o.push(0x87); // TUPLE3
        self.o.push(b'R');
        let k = self.memoize();
        self.dtypes.insert(code, k);
        // state (3, '<' | '|', None, None, None, -1, -1, 0)
        self.o.push(b'(');
        self.int(3);
        self.str(if dtype_size(code) == 1 { "|" } else { "<" });
        self.o.extend_from_slice(b"NNN");
        self.int(-1);
        self.int(-1);
        self.int(0);
        self.o.push(b't');
        self.o.push(b'b');
    }
    /// a container already written? -> BINGET and true
    fn seen(&mut self, p: usize) -> bool {
        if let Some(&k) = self.ids.get(&p) { self.get(k); true } else { false }
    }
    fn remember(&mut self, p: usize, v: &V) {
        let k = self.memoize();
        self.ids.insert(p, k);
        self.keep.push(v.clone());
    }
    fn items(&mut self, xs: &[V], one: u8, many: u8) -> Result<(), String> {
        for ch in xs.chunks(BATCH) {
            if ch.len() == 1 {
                self.val(&ch[0])?;
                self.o.push(one);
            } else {
                self.o.push(b'(');
                for x in ch { self.val(x)?; }
                self.o.push(many);
            }
        }
        Ok(())
    }
    fn val(&mut self, v: &V) -> Result<(), String> {
        match v {
            V::None => self.o.push(b'N'),
            V::B(b) => self.o.push(if *b { 0x88 } else { 0x89 }),
            V::I(i) => self.int(*i),
            V::F(x) => { self.o.push(b'G'); self.o.extend_from_slice(&x.to_be_bytes()); }
            V::S(s) => self.str(s),
            V::T(t) => {
                match t.len() {
                    0 => self.o.push(b')'),
                    1..=3 => { for x in t.iter() { self.val(x)?; } self.o.push([0x85, 0x86, 0x87][t.len() - 1]); }
                    _ => { self.o.push(b'('); for x in t.iter() { self.val(x)?; } self.o.push(b't'); }
                }
            }
            V::L(l) => {
                let p = Rc::as_ptr(l) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                self.o.push(b']');
                self.remember(p, v);
                let xs = l.borrow().clone();
                self.items(&xs, b'a', b'e')?;
            }
            V::Q(q) => {
                let p = Rc::as_ptr(q) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                self.global("collections", "deque");
                self.o.push(b')');
                self.o.push(b'R');
                self.remember(p, v);
                let xs: Vec<V> = q.borrow().iter().cloned().collect();
                self.items(&xs, b'a', b'e')?;
            }
            V::D(d) => {
                let p = Rc::as_ptr(d) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                self.o.push(b'}');
                self.remember(p, v);
                let kv: Vec<(V, V)> = d.borrow().iter().map(|(k, x)| (k.clone(), x.clone())).collect();
                for ch in kv.chunks(BATCH) {
                    if ch.len() == 1 {
                        self.val(&ch[0].0)?; self.val(&ch[0].1)?; self.o.push(b's');
                    } else {
                        self.o.push(b'(');
                        for (k, x) in ch { self.val(k)?; self.val(x)?; }
                        self.o.push(b'u');
                    }
                }
            }
            V::Set(s) => {
                let p = Rc::as_ptr(s) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                self.o.push(0x8f);
                self.remember(p, v);
                let xs: Vec<V> = s.borrow().keys().cloned().collect();
                for ch in xs.chunks(BATCH) {
                    self.o.push(b'(');
                    for x in ch { self.val(x)?; }
                    self.o.push(0x90);
                }
            }
            V::A(a) => {
                let p = Rc::as_ptr(a) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                let (code, shape, raw) = {
                    let a = a.borrow();
                    let code = dtype_code(a.dtype).ok_or_else(|| format!("array dtype '{}' cannot be pickled", a.dtype))?;
                    (code, a.shape.clone(), encode(code, &a.data))
                };
                self.global("numpy._core.numeric", "_frombuffer");
                self.o.push(b'(');
                self.bytes(&raw, true);
                self.dtype(code);
                self.val(&V::tuple(shape.iter().map(|&n| V::I(n as i64)).collect()))?;
                self.str("C");
                self.o.push(b't');
                self.o.push(b'R');
                self.remember(p, v);
            }
            V::Sim(s) => {
                let p = Rc::as_ptr(s) as *const u8 as usize;
                if self.seen(p) { return Ok(()); }
                let raw = s.borrow().to_bytes();
                self.global("rebound.simulation", "Simulation");
                self.bytes(&raw, false);
                self.o.push(0x85);
                self.o.push(b'R');
                self.remember(p, v);
            }
            V::H(h) => return Err(format!("a GPU handle <{h}> cannot be pickled")),
            V::P(_, k) => return Err(format!("a REBOUND particle view (index {k}) cannot be pickled")),
        }
        Ok(())
    }
}

/// pickle.dumps(v, protocol=5); panics on an unpicklable value (a GPU handle, a particle view) like Python's
/// PicklingError would raise
pub fn dumps(v: &V) -> Vec<u8> {
    try_dumps(v).unwrap_or_else(|e| panic!("PicklingError: {e}"))
}

/// pickle.dumps(v, protocol=5) -> Err for an unpicklable value
pub fn try_dumps(v: &V) -> Result<Vec<u8>, String> {
    let mut w = Wr { o: vec![0x80, 5], n: 0, ids: HashMap::new(), globals: HashMap::new(), dtypes: HashMap::new(), keep: Vec::new() };
    w.val(v)?;
    w.o.push(b'.');
    Ok(w.o)
}

/// pickle.dump(v, open(path, "wb"), protocol=5)
pub fn dump(path: &str, v: &V) -> Result<(), String> {
    let b = try_dumps(v)?;
    std::fs::write(path, b).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../parity-data/ringbox-home/.shader/savestates/ringbox");

    #[test]
    fn scalars_roundtrip() {
        let v = crate::dict! {"a" => 1i64, "b" => -70000i64, "c" => 1i64 << 40, "d" => -(1i64 << 62), "e" => 0.25,
            "f" => V::None, "g" => true, "h" => V::tuple(vec![V::I(1), V::s("x"), V::F(2.0), V::B(false)])};
        let b = dumps(&v);
        let w = loads(&b).unwrap();
        assert_eq!(v, w);
    }

    #[test]
    fn f16() {
        for h in 0u16..0x7c00 {
            assert_eq!(f64_to_f16(f16_to_f64(h)), h, "{h:#x}");
        }
    }

    /// loads every save slot, writes it back to $PICKLE_OUT (default: the target dir) as <slot>.pkl.
    /// A Python checker (venv with numpy 2 + rebound 5.2.2) then pickle.loads both and compares recursively (2026-11-20:
    /// all four slots equal; sharing kept; Simulation bytes equal except the particle pointer fields).
    #[test]
    fn slots_roundtrip() {
        let out = std::env::var("PICKLE_OUT").unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
        let Ok(rd) = std::fs::read_dir(SLOTS) else { eprintln!("no slots at {SLOTS}; skipped"); return; };
        for e in rd.flatten() {
            let p = e.path().join("world.pkl");
            if !p.exists() { continue; }
            let slot = e.file_name().to_string_lossy().into_owned();
            let v = load(p.to_str().unwrap()).unwrap_or_else(|e| panic!("{slot}: {e}"));
            // sharing survives: w["_loss"]["sim"] is w["sim"]
            let w = v.gk("w");
            let ls = w.g("_loss");
            if ls.is_dict() && ls.has("sim") {
                if let (V::Sim(a), V::Sim(b)) = (w.gk("sim"), ls.gk("sim")) { assert!(Rc::ptr_eq(&a, &b), "{slot}: sim not shared"); }
            }
            let b = dumps(&v);
            let v2 = loads(&b).unwrap();
            assert!(v2.gk("w").gk("sim").sim_rc().borrow().n() == w.gk("sim").sim_rc().borrow().n());
            std::fs::write(format!("{out}/{slot}.pkl"), &b).unwrap();
            eprintln!("{slot}: {} -> {} bytes", std::fs::metadata(&p).unwrap().len(), b.len());
        }
    }
}
