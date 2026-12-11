//! Pickle protocol 0..5 decoder and protocol 5 encoder for plain Python data
//! plus numpy ndarrays, numpy scalars and numpy dtypes.
//!
//! Decoding runs a small pickle VM. Only a fixed allow-list of GLOBALs is
//! accepted (numpy reconstruction helpers + a few builtins); anything else is
//! an [`Error::UnknownGlobal`] naming `module.qualname`.
//!
//! Encoding mirrors what numpy itself emits under protocol 5:
//! `numpy._core.numeric._frombuffer(bytearray, dtype, shape, 'C')` for arrays and
//! `numpy._core.multiarray.scalar(dtype, bytes)` for numpy scalars.

use crate::{NdArray, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Input ended in the middle of an opcode.
    Truncated,
    /// Opcode byte not supported (with offset).
    UnknownOpcode(u8, usize),
    /// A GLOBAL / STACK_GLOBAL this decoder does not know: "module.name".
    UnknownGlobal(String),
    /// Out-of-band buffers, persistent ids, extension registry, ...
    Unsupported(String),
    /// Structurally invalid pickle (stack underflow, wrong types, bad memo, ...).
    Invalid(String),
    /// A Python int that does not fit in i64.
    IntOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated => write!(f, "pickle: truncated data"),
            Error::UnknownOpcode(op, at) => write!(f, "pickle: unknown opcode 0x{op:02x} at offset {at}"),
            Error::UnknownGlobal(g) => write!(f, "pickle: unsupported global '{g}'"),
            Error::Unsupported(s) => write!(f, "pickle: unsupported: {s}"),
            Error::Invalid(s) => write!(f, "pickle: invalid: {s}"),
            Error::IntOverflow => write!(f, "pickle: int does not fit in i64"),
        }
    }
}
impl std::error::Error for Error {}

type R = Rc<RefCell<Obj>>;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Dt {
    kind: char,
    size: usize,
    order: char, // '<' '>' '|' '='
}

impl Dt {
    fn descr(&self) -> String {
        let order = if self.size == 1 || self.kind == 'b' { '|' } else { '<' };
        format!("{order}{}{}", self.kind, self.size)
    }
    fn parse(code: &str) -> Result<Dt, Error> {
        let mut s = code;
        let mut order = '=';
        if let Some(c) = s.chars().next() {
            if "<>|=".contains(c) {
                order = c;
                s = &s[1..];
            }
        }
        let mut chars = s.chars();
        let kind = chars.next().ok_or_else(|| Error::Invalid("empty dtype".into()))?;
        let size: usize = chars
            .as_str()
            .parse()
            .map_err(|_| Error::Unsupported(format!("numpy dtype '{code}'")))?;
        let ok = match kind {
            'f' => matches!(size, 2 | 4 | 8),
            'i' | 'u' => matches!(size, 1 | 2 | 4 | 8),
            'b' => size == 1,
            'c' => matches!(size, 8 | 16),
            _ => false,
        };
        if !ok {
            return Err(Error::Unsupported(format!("numpy dtype '{code}' (only f2/f4/f8, i/u 1-8, b1, c8/c16)")));
        }
        Ok(Dt { kind, size, order })
    }
    /// Element byte-swap needed to get little-endian data.
    fn swap_unit(&self) -> usize {
        if self.order == '>' && self.size > 1 {
            if self.kind == 'c' {
                self.size / 2
            } else {
                self.size
            }
        } else {
            0
        }
    }
}

#[derive(Debug)]
enum Obj {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    ByteArray(Vec<u8>),
    List(Vec<R>),
    Tuple(Vec<R>),
    Dict(Vec<(R, R)>),
    Set(Vec<R>),
    Global(&'static str),
    Dtype(Dt),
    Array(NdArray),
    Scalar(NdArray),
    /// ndarray from `_reconstruct`, waiting for BUILD.
    PendingArray,
}

fn new(o: Obj) -> R {
    Rc::new(RefCell::new(o))
}

/// Canonical names of the globals we accept; aliases map onto these.
fn canon_global(module: &str, name: &str) -> Option<&'static str> {
    Some(match (module, name) {
        ("numpy", "dtype") => "dtype",
        ("numpy", "ndarray") => "ndarray",
        ("numpy._core.numeric" | "numpy.core.numeric", "_frombuffer") => "_frombuffer",
        ("numpy._core.multiarray" | "numpy.core.multiarray", "_reconstruct") => "_reconstruct",
        ("numpy._core.multiarray" | "numpy.core.multiarray", "scalar") => "scalar",
        ("builtins" | "__builtin__", "bytearray") => "bytearray",
        ("builtins" | "__builtin__", "set") => "set",
        ("builtins" | "__builtin__", "frozenset") => "frozenset",
        ("builtins" | "__builtin__", "bytes") => "bytes",
        ("_codecs", "encode") => "_codecs.encode",
        _ => return None,
    })
}

struct Vm<'a> {
    d: &'a [u8],
    pos: usize,
    stack: Vec<R>,
    marks: Vec<usize>,
    memo: HashMap<u32, R>,
}

impl<'a> Vm<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.pos.checked_add(n).ok_or(Error::Truncated)?;
        if end > self.d.len() {
            return Err(Error::Truncated);
        }
        let s = &self.d[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len64(&mut self) -> Result<usize, Error> {
        usize::try_from(self.u64()?).map_err(|_| Error::Truncated)
    }
    fn line(&mut self) -> Result<&'a str, Error> {
        let rest = &self.d[self.pos..];
        let nl = rest.iter().position(|&b| b == b'\n').ok_or(Error::Truncated)?;
        let s = std::str::from_utf8(&rest[..nl]).map_err(|_| Error::Invalid("non-utf8 text line".into()))?;
        self.pos += nl + 1;
        Ok(s)
    }
    fn utf8(&mut self, n: usize) -> Result<Obj, Error> {
        let b = self.take(n)?;
        // Python pickles lone surrogates with 'surrogatepass'; be lenient.
        Ok(Obj::Str(String::from_utf8_lossy(b).into_owned()))
    }
    fn push(&mut self, o: Obj) {
        self.stack.push(new(o));
    }
    fn pop(&mut self) -> Result<R, Error> {
        if let Some(&m) = self.marks.last() {
            if self.stack.len() <= m {
                return Err(Error::Invalid("pop below mark".into()));
            }
        }
        self.stack.pop().ok_or_else(|| Error::Invalid("stack underflow".into()))
    }
    fn top(&self) -> Result<R, Error> {
        self.stack.last().cloned().ok_or_else(|| Error::Invalid("stack empty".into()))
    }
    fn pop_mark(&mut self) -> Result<Vec<R>, Error> {
        let m = self.marks.pop().ok_or_else(|| Error::Invalid("no MARK".into()))?;
        if m > self.stack.len() {
            return Err(Error::Invalid("mark past stack".into()));
        }
        Ok(self.stack.split_off(m))
    }
    fn memo_get(&self, i: u32) -> Result<R, Error> {
        self.memo.get(&i).cloned().ok_or_else(|| Error::Invalid(format!("memo key {i} missing")))
    }
    fn memo_put(&mut self, i: u32) -> Result<(), Error> {
        let t = self.top()?;
        self.memo.insert(i, t);
        Ok(())
    }
    fn set_items(&mut self, dict: &R, items: Vec<R>) -> Result<(), Error> {
        if items.len() % 2 != 0 {
            return Err(Error::Invalid("odd SETITEMS".into()));
        }
        let mut b = dict.borrow_mut();
        let Obj::Dict(d) = &mut *b else {
            return Err(Error::Invalid("SETITEM(S) on non-dict".into()));
        };
        let mut it = items.into_iter();
        while let (Some(k), Some(v)) = (it.next(), it.next()) {
            if let Some(slot) = d.iter_mut().find(|(ek, _)| key_eq(&ek.borrow(), &k.borrow())) {
                slot.1 = v;
            } else {
                d.push((k, v));
            }
        }
        Ok(())
    }
    fn global(&mut self, module: &str, name: &str) -> Result<(), Error> {
        match canon_global(module, name) {
            Some(g) => {
                self.push(Obj::Global(g));
                Ok(())
            }
            None => Err(Error::UnknownGlobal(format!("{module}.{name}"))),
        }
    }

    fn run(&mut self) -> Result<R, Error> {
        loop {
            let at = self.pos;
            let op = self.u8()?;
            match op {
                0x80 => {
                    let p = self.u8()?;
                    if p > 5 {
                        return Err(Error::Unsupported(format!("pickle protocol {p}")));
                    }
                }
                0x95 => {
                    self.u64()?; // FRAME: frames are contiguous in-band data
                }
                b'.' => return self.pop(),
                b'(' => self.marks.push(self.stack.len()),
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let t = self.top()?;
                    self.stack.push(t);
                }
                b'N' => self.push(Obj::None),
                0x88 => self.push(Obj::Bool(true)),
                0x89 => self.push(Obj::Bool(false)),
                b'I' => {
                    let s = self.line()?;
                    let o = match s {
                        "01" => Obj::Bool(true),
                        "00" => Obj::Bool(false),
                        _ => Obj::Int(s.trim().parse().map_err(|_| Error::IntOverflow)?),
                    };
                    self.push(o);
                }
                b'J' => {
                    let v = self.i32()?;
                    self.push(Obj::Int(v as i64));
                }
                b'K' => {
                    let v = self.u8()?;
                    self.push(Obj::Int(v as i64));
                }
                b'M' => {
                    let v = self.u16()?;
                    self.push(Obj::Int(v as i64));
                }
                b'L' => {
                    let s = self.line()?;
                    let s = s.trim().trim_end_matches('L');
                    self.push(Obj::Int(s.parse().map_err(|_| Error::IntOverflow)?));
                }
                0x8a => {
                    let n = self.u8()? as usize;
                    let b = self.take(n)?;
                    self.push(Obj::Int(long_le(b)?));
                }
                0x8b => {
                    let n = self.i32()?;
                    if n < 0 {
                        return Err(Error::Invalid("negative LONG4 length".into()));
                    }
                    let b = self.take(n as usize)?;
                    self.push(Obj::Int(long_le(b)?));
                }
                b'F' => {
                    let s = self.line()?;
                    let v: f64 = s.trim().parse().map_err(|_| Error::Invalid(format!("FLOAT '{s}'")))?;
                    self.push(Obj::Float(v));
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into().unwrap());
                    self.push(Obj::Float(v));
                }
                // py2 str opcodes -> Str (latin-1, which is what encoding='latin1' gives)
                b'S' => {
                    let s = self.line()?.trim();
                    let inner = s.get(1..s.len().saturating_sub(1)).unwrap_or("");
                    self.push(Obj::Str(inner.to_string()));
                }
                b'T' => {
                    let n = self.i32()?;
                    let b = self.take(n.max(0) as usize)?;
                    self.push(Obj::Str(b.iter().map(|&c| c as char).collect()));
                }
                b'U' => {
                    let n = self.u8()? as usize;
                    let b = self.take(n)?;
                    self.push(Obj::Str(b.iter().map(|&c| c as char).collect()));
                }
                b'V' => {
                    let s = self.line()?;
                    self.push(Obj::Str(s.to_string()));
                }
                b'X' => {
                    let n = self.u32()? as usize;
                    let o = self.utf8(n)?;
                    self.stack.push(new(o));
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    let o = self.utf8(n)?;
                    self.stack.push(new(o));
                }
                0x8d => {
                    let n = self.len64()?;
                    let o = self.utf8(n)?;
                    self.stack.push(new(o));
                }
                b'B' => {
                    let n = self.u32()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.push(Obj::Bytes(b));
                }
                b'C' => {
                    let n = self.u8()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.push(Obj::Bytes(b));
                }
                0x8e => {
                    let n = self.len64()?;
                    let b = self.take(n)?.to_vec();
                    self.push(Obj::Bytes(b));
                }
                0x96 => {
                    let n = self.len64()?;
                    let b = self.take(n)?.to_vec();
                    self.push(Obj::ByteArray(b));
                }
                0x97 | 0x98 => {
                    return Err(Error::Unsupported("out-of-band buffers (NEXT_BUFFER/READONLY_BUFFER)".into()))
                }
                b']' => self.push(Obj::List(vec![])),
                b'l' => {
                    let items = self.pop_mark()?;
                    self.push(Obj::List(items));
                }
                b'a' => {
                    let v = self.pop()?;
                    let l = self.top()?;
                    match &mut *l.borrow_mut() {
                        Obj::List(items) => items.push(v),
                        _ => return Err(Error::Invalid("APPEND to non-list".into())),
                    };
                }
                b'e' => {
                    let vs = self.pop_mark()?;
                    let l = self.top()?;
                    match &mut *l.borrow_mut() {
                        Obj::List(items) => items.extend(vs),
                        _ => return Err(Error::Invalid("APPENDS to non-list".into())),
                    };
                }
                b')' => self.push(Obj::Tuple(vec![])),
                b't' => {
                    let items = self.pop_mark()?;
                    self.push(Obj::Tuple(items));
                }
                0x85..=0x87 => {
                    let n = (op - 0x84) as usize;
                    if self.stack.len() < n + self.marks.last().copied().unwrap_or(0) {
                        return Err(Error::Invalid("TUPLEn underflow".into()));
                    }
                    let items = self.stack.split_off(self.stack.len() - n);
                    self.push(Obj::Tuple(items));
                }
                b'}' => self.push(Obj::Dict(vec![])),
                b'd' => {
                    let items = self.pop_mark()?;
                    let d = new(Obj::Dict(vec![]));
                    self.set_items(&d, items)?;
                    self.stack.push(d);
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    let d = self.top()?;
                    self.set_items(&d, vec![k, v])?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    let d = self.top()?;
                    self.set_items(&d, items)?;
                }
                0x8f => self.push(Obj::Set(vec![])),
                0x90 => {
                    let vs = self.pop_mark()?;
                    let s = self.top()?;
                    match &mut *s.borrow_mut() {
                        Obj::Set(items) => items.extend(vs),
                        _ => return Err(Error::Invalid("ADDITEMS to non-set".into())),
                    };
                }
                0x91 => {
                    let items = self.pop_mark()?;
                    self.push(Obj::Set(items));
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.global(module, name)?;
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    let (m, n) = match (&*module.borrow(), &*name.borrow()) {
                        (Obj::Str(m), Obj::Str(n)) => (m.clone(), n.clone()),
                        _ => return Err(Error::Invalid("STACK_GLOBAL needs two str".into())),
                    };
                    self.global(&m, &n)?;
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let r = reduce(&func.borrow(), &args.borrow())?;
                    self.push(r);
                }
                b'b' => {
                    let state = self.pop()?;
                    let target = self.top()?;
                    let built = build(&target.borrow(), &state.borrow())?;
                    *target.borrow_mut() = built;
                }
                b'p' => {
                    let s = self.line()?;
                    let i = s.trim().parse().map_err(|_| Error::Invalid("PUT index".into()))?;
                    self.memo_put(i)?;
                }
                b'q' => {
                    let i = self.u8()? as u32;
                    self.memo_put(i)?;
                }
                b'r' => {
                    let i = self.u32()?;
                    self.memo_put(i)?;
                }
                0x94 => {
                    let i = self.memo.len() as u32;
                    self.memo_put(i)?;
                }
                b'g' => {
                    let s = self.line()?;
                    let i = s.trim().parse().map_err(|_| Error::Invalid("GET index".into()))?;
                    let o = self.memo_get(i)?;
                    self.stack.push(o);
                }
                b'h' => {
                    let i = self.u8()? as u32;
                    let o = self.memo_get(i)?;
                    self.stack.push(o);
                }
                b'j' => {
                    let i = self.u32()?;
                    let o = self.memo_get(i)?;
                    self.stack.push(o);
                }
                b'P' | b'Q' => return Err(Error::Unsupported("persistent ids".into())),
                0x82..=0x84 => return Err(Error::Unsupported("copyreg extension codes".into())),
                0x81 | 0x92 | b'o' | b'i' => {
                    return Err(Error::Unsupported("NEWOBJ/OBJ/INST (class instances)".into()))
                }
                _ => return Err(Error::UnknownOpcode(op, at)),
            }
        }
    }
}

fn long_le(b: &[u8]) -> Result<i64, Error> {
    if b.is_empty() {
        return Ok(0);
    }
    if b.len() > 8 {
        // allow redundant sign-extension bytes
        let neg = b[b.len() - 1] & 0x80 != 0;
        let fill = if neg { 0xff } else { 0 };
        if b[8..].iter().any(|&x| x != fill) || ((b[7] & 0x80 != 0) != neg) {
            return Err(Error::IntOverflow);
        }
        return long_le(&b[..8]);
    }
    let neg = b[b.len() - 1] & 0x80 != 0;
    let mut buf = if neg { [0xffu8; 8] } else { [0u8; 8] };
    buf[..b.len()].copy_from_slice(b);
    Ok(i64::from_le_bytes(buf))
}

fn key_eq(a: &Obj, b: &Obj) -> bool {
    match (a, b) {
        (Obj::Str(x), Obj::Str(y)) => x == y,
        (Obj::Int(x), Obj::Int(y)) => x == y,
        (Obj::Bool(x), Obj::Bool(y)) => x == y,
        (Obj::Int(x), Obj::Bool(y)) | (Obj::Bool(y), Obj::Int(x)) => *x == *y as i64,
        (Obj::Float(x), Obj::Float(y)) => x == y,
        (Obj::Bytes(x), Obj::Bytes(y)) => x == y,
        (Obj::None, Obj::None) => true,
        _ => false,
    }
}

fn tuple_items(o: &Obj, what: &str) -> Result<Vec<R>, Error> {
    match o {
        Obj::Tuple(v) => Ok(v.clone()),
        _ => Err(Error::Invalid(format!("{what}: expected tuple"))),
    }
}

fn as_shape(o: &Obj) -> Result<Vec<usize>, Error> {
    match o {
        Obj::Tuple(v) | Obj::List(v) => v
            .iter()
            .map(|x| match &*x.borrow() {
                Obj::Int(i) if *i >= 0 => Ok(*i as usize),
                _ => Err(Error::Invalid("shape element not a non-negative int".into())),
            })
            .collect(),
        Obj::Int(i) if *i >= 0 => Ok(vec![*i as usize]),
        _ => Err(Error::Invalid("shape not a tuple".into())),
    }
}

fn bytes_of(o: &Obj, what: &str) -> Result<Vec<u8>, Error> {
    match o {
        Obj::Bytes(b) | Obj::ByteArray(b) => Ok(b.clone()),
        // py2-era scalar/ndarray pickles loaded with encoding='latin1'
        Obj::Str(s) if s.chars().all(|c| (c as u32) < 256) => Ok(s.chars().map(|c| c as u8).collect()),
        _ => Err(Error::Invalid(format!("{what}: expected bytes"))),
    }
}

fn dtype_of(o: &Obj) -> Result<Dt, Error> {
    match o {
        Obj::Dtype(d) => Ok(*d),
        _ => Err(Error::Invalid("expected numpy dtype".into())),
    }
}

/// Generic strided gather: source is C-contiguous with `src_shape`; output is
/// `src.transpose(perm)` in C order.
fn permute(data: &[u8], item: usize, src_shape: &[usize], perm: &[usize]) -> Result<(Vec<u8>, Vec<usize>), Error> {
    let nd = src_shape.len();
    if perm.len() != nd || {
        let mut seen = vec![false; nd];
        perm.iter().any(|&p| p >= nd || std::mem::replace(&mut seen[p], true))
    } {
        return Err(Error::Invalid(format!("bad axis order {perm:?} for ndim {nd}")));
    }
    let mut cstr = vec![item; nd];
    for i in (0..nd.saturating_sub(1)).rev() {
        cstr[i] = cstr[i + 1] * src_shape[i + 1];
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| src_shape[p]).collect();
    let strides: Vec<usize> = perm.iter().map(|&p| cstr[p]).collect();
    let n: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(n * item);
    if n > 0 {
        let mut idx = vec![0usize; nd];
        for _ in 0..n {
            let off: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
            out.extend_from_slice(&data[off..off + item]);
            for ax in (0..nd).rev() {
                idx[ax] += 1;
                if idx[ax] < out_shape[ax] {
                    break;
                }
                idx[ax] = 0;
            }
        }
    }
    Ok((out, out_shape))
}

fn make_array(mut data: Vec<u8>, dt: Dt, shape: Vec<usize>, order: &str, axis_order: Option<Vec<usize>>) -> Result<NdArray, Error> {
    let n: usize = shape.iter().product();
    if data.len() != n * dt.size {
        return Err(Error::Invalid(format!(
            "array buffer is {} bytes, shape {:?} x {} needs {}",
            data.len(),
            shape,
            dt.size,
            n * dt.size
        )));
    }
    let su = dt.swap_unit();
    if su > 1 {
        for c in data.chunks_exact_mut(su) {
            c.reverse();
        }
    }
    let (data, shape) = match (order, axis_order) {
        ("F", _) if shape.len() > 1 => {
            let src: Vec<usize> = shape.iter().rev().copied().collect();
            let perm: Vec<usize> = (0..shape.len()).rev().collect();
            permute(&data, dt.size, &src, &perm)?
        }
        ("K", Some(ax)) => permute(&data, dt.size, &shape, &ax)?,
        _ => (data, shape),
    };
    Ok(NdArray { descr: dt.descr(), shape, data })
}

fn reduce(func: &Obj, args: &Obj) -> Result<Obj, Error> {
    let Obj::Global(g) = func else {
        return Err(Error::Invalid("REDUCE on non-callable".into()));
    };
    let a = tuple_items(args, g)?;
    let arg = |i: usize| -> Result<std::cell::Ref<'_, Obj>, Error> {
        a.get(i).map(|r| r.borrow()).ok_or_else(|| Error::Invalid(format!("{g}: missing arg {i}")))
    };
    Ok(match *g {
        "dtype" => match &*arg(0)? {
            Obj::Str(code) => Obj::Dtype(Dt::parse(code)?),
            _ => return Err(Error::Invalid("dtype arg not str".into())),
        },
        "_frombuffer" => {
            let data = bytes_of(&*arg(0)?, "_frombuffer")?;
            let dt = dtype_of(&*arg(1)?)?;
            let shape = as_shape(&*arg(2)?)?;
            let order = match &*arg(3)? {
                Obj::Str(s) => s.clone(),
                _ => return Err(Error::Invalid("_frombuffer order not str".into())),
            };
            let axis = match a.get(4).map(|r| r.borrow()) {
                Some(r) if !matches!(&*r, Obj::None) => Some(as_shape(&r)?),
                _ => None,
            };
            Obj::Array(make_array(data, dt, shape, &order, axis)?)
        }
        "_reconstruct" => Obj::PendingArray,
        "scalar" => {
            let dt = dtype_of(&*arg(0)?)?;
            let data = bytes_of(&*arg(1)?, "scalar")?;
            Obj::Scalar(make_array(data, dt, vec![], "C", None)?)
        }
        "bytearray" | "bytes" => {
            let b = match a.first().map(|r| r.borrow()) {
                None => vec![],
                Some(r) => match &*r {
                    Obj::Str(s) => s.chars().map(|c| c as u32 as u8).collect(),
                    Obj::List(items) => items
                        .iter()
                        .map(|x| match &*x.borrow() {
                            Obj::Int(i) => Ok(*i as u8),
                            _ => Err(Error::Invalid("bytearray list item".into())),
                        })
                        .collect::<Result<_, _>>()?,
                    o => bytes_of(o, "bytearray")?,
                },
            };
            if *g == "bytes" { Obj::Bytes(b) } else { Obj::ByteArray(b) }
        }
        "set" | "frozenset" => match a.first().map(|r| r.borrow()) {
            None => Obj::Set(vec![]),
            Some(r) => match &*r {
                Obj::List(v) | Obj::Tuple(v) | Obj::Set(v) => Obj::Set(v.clone()),
                _ => return Err(Error::Invalid("set arg".into())),
            },
        },
        "_codecs.encode" => match &*arg(0)? {
            Obj::Str(s) => Obj::Bytes(s.chars().map(|c| c as u32 as u8).collect()),
            _ => return Err(Error::Invalid("_codecs.encode arg".into())),
        },
        "ndarray" => return Err(Error::Unsupported("calling numpy.ndarray directly".into())),
        other => return Err(Error::UnknownGlobal(other.to_string())),
    })
}

fn build(target: &Obj, state: &Obj) -> Result<Obj, Error> {
    match target {
        Obj::Dtype(dt) => {
            let st = tuple_items(state, "dtype state")?;
            if st.len() < 8 {
                return Err(Error::Invalid("dtype state too short".into()));
            }
            let order = match &*st[1].borrow() {
                Obj::Str(s) if s.len() == 1 => s.chars().next().unwrap(),
                _ => return Err(Error::Invalid("dtype byteorder".into())),
            };
            for (i, what) in [(2, "subarray"), (3, "names"), (4, "fields")] {
                if !matches!(&*st[i].borrow(), Obj::None) {
                    return Err(Error::Unsupported(format!("structured/sub-array dtype ({what})")));
                }
            }
            Ok(Obj::Dtype(Dt { order, ..*dt }))
        }
        Obj::PendingArray => {
            // (version, shape, dtype, is_fortran, rawdata)  (version optional in very old pickles)
            let mut st = tuple_items(state, "ndarray state")?;
            if st.len() == 5 {
                st.remove(0);
            }
            if st.len() != 4 {
                return Err(Error::Invalid("ndarray state length".into()));
            }
            let shape = as_shape(&st[0].borrow())?;
            let dt = dtype_of(&st[1].borrow())?;
            let fortran = match &*st[2].borrow() {
                Obj::Bool(b) => *b,
                Obj::Int(i) => *i != 0,
                _ => return Err(Error::Invalid("is_fortran".into())),
            };
            let data = match &*st[3].borrow() {
                Obj::List(_) => return Err(Error::Unsupported("object-dtype ndarray".into())),
                o => bytes_of(o, "ndarray rawdata")?,
            };
            Ok(Obj::Array(make_array(data, dt, shape, if fortran { "F" } else { "C" }, None)?))
        }
        _ => Err(Error::Unsupported("BUILD on a non-numpy object".into())),
    }
}

fn to_value(r: &R, depth: usize) -> Result<Value, Error> {
    if depth > 1000 {
        return Err(Error::Unsupported("recursive or too deeply nested structure".into()));
    }
    let seq = |v: &Vec<R>| v.iter().map(|x| to_value(x, depth + 1)).collect::<Result<Vec<_>, _>>();
    Ok(match &*r.borrow() {
        Obj::None => Value::None,
        Obj::Bool(b) => Value::Bool(*b),
        Obj::Int(i) => Value::Int(*i),
        Obj::Float(f) => Value::Float(*f),
        Obj::Str(s) => Value::Str(s.clone()),
        Obj::Bytes(b) | Obj::ByteArray(b) => Value::Bytes(b.clone()),
        Obj::List(v) | Obj::Set(v) => Value::List(seq(v)?),
        Obj::Tuple(v) => Value::Tuple(seq(v)?),
        Obj::Dict(v) => Value::Dict(
            v.iter()
                .map(|(k, x)| Ok((to_value(k, depth + 1)?, to_value(x, depth + 1)?)))
                .collect::<Result<_, Error>>()?,
        ),
        Obj::Dtype(d) => Value::Dtype(d.descr()),
        Obj::Array(a) => Value::Array(a.clone()),
        Obj::Scalar(a) => Value::NpScalar(a.clone()),
        Obj::Global(g) => return Err(Error::Unsupported(format!("bare global '{g}' as a value"))),
        Obj::PendingArray => return Err(Error::Invalid("ndarray without BUILD state".into())),
    })
}

/// Decode a pickle (protocol 0..5, in-band buffers only).
pub fn loads(data: &[u8]) -> Result<Value, Error> {
    let mut vm = Vm { d: data, pos: 0, stack: vec![], marks: vec![], memo: HashMap::new() };
    let r = vm.run()?;
    to_value(&r, 0)
}

// ---------------------------------------------------------------- encoder

struct W(Vec<u8>);

impl W {
    fn op(&mut self, b: u8) {
        self.0.push(b);
    }
    fn int(&mut self, i: i64) {
        if (0..256).contains(&i) {
            self.0.extend([b'K', i as u8]);
        } else if (0..65536).contains(&i) {
            self.op(b'M');
            self.0.extend((i as u16).to_le_bytes());
        } else if i32::try_from(i).is_ok() {
            self.op(b'J');
            self.0.extend((i as i32).to_le_bytes());
        } else {
            // LONG1, minimal two's complement little endian
            let b = i.to_le_bytes();
            let mut n = 8;
            while n > 1 {
                let top = b[n - 1];
                let next_sign = b[n - 2] & 0x80 != 0;
                if (top == 0 && !next_sign) || (top == 0xff && next_sign) {
                    n -= 1;
                } else {
                    break;
                }
            }
            self.0.extend([0x8a, n as u8]);
            self.0.extend(&b[..n]);
        }
    }
    fn str(&mut self, s: &str) {
        let n = s.len();
        if n < 256 {
            self.0.extend([0x8c, n as u8]);
        } else if n <= u32::MAX as usize {
            self.op(b'X');
            self.0.extend((n as u32).to_le_bytes());
        } else {
            self.op(0x8d);
            self.0.extend((n as u64).to_le_bytes());
        }
        self.0.extend(s.as_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        let n = b.len();
        if n < 256 {
            self.0.extend([b'C', n as u8]);
        } else if n <= u32::MAX as usize {
            self.op(b'B');
            self.0.extend((n as u32).to_le_bytes());
        } else {
            self.op(0x8e);
            self.0.extend((n as u64).to_le_bytes());
        }
        self.0.extend(b);
    }
    fn global(&mut self, module: &str, name: &str) {
        self.str(module);
        self.str(name);
        self.op(0x93);
    }
    /// numpy.dtype(code, False, True) + BUILD (3, order, None, None, None, -1, -1, 0)
    fn dtype(&mut self, descr: &str) -> Result<(), Error> {
        let dt = Dt::parse(descr)?;
        if dt.order == '>' {
            return Err(Error::Unsupported("big-endian descr in Value (data must be little endian)".into()));
        }
        self.global("numpy", "dtype");
        self.str(&format!("{}{}", dt.kind, dt.size));
        self.op(0x89);
        self.op(0x88);
        self.op(0x87);
        self.op(b'R');
        self.op(b'(');
        self.int(3);
        self.str(if dt.size == 1 || dt.kind == 'b' { "|" } else { "<" });
        self.0.extend(b"NNN");
        self.int(-1);
        self.int(-1);
        self.int(0);
        self.op(b't');
        self.op(b'b');
        Ok(())
    }
    fn check_array(a: &NdArray) -> Result<(), Error> {
        let dt = Dt::parse(&a.descr)?;
        let n: usize = a.shape.iter().product();
        if n * dt.size != a.data.len() {
            return Err(Error::Invalid(format!(
                "NdArray {} shape {:?}: {} data bytes, expected {}",
                a.descr,
                a.shape,
                a.data.len(),
                n * dt.size
            )));
        }
        Ok(())
    }
    fn value(&mut self, v: &Value, depth: usize) -> Result<(), Error> {
        if depth > 1000 {
            return Err(Error::Invalid("value nested too deeply".into()));
        }
        match v {
            Value::None => self.op(b'N'),
            Value::Bool(true) => self.op(0x88),
            Value::Bool(false) => self.op(0x89),
            Value::Int(i) => self.int(*i),
            Value::Float(f) => {
                self.op(b'G');
                self.0.extend(f.to_be_bytes());
            }
            Value::Str(s) => self.str(s),
            Value::Bytes(b) => self.bytes(b),
            Value::List(items) => {
                self.op(b']');
                for chunk in items.chunks(1000) {
                    if chunk.len() == 1 {
                        self.value(&chunk[0], depth + 1)?;
                        self.op(b'a');
                    } else {
                        self.op(b'(');
                        for x in chunk {
                            self.value(x, depth + 1)?;
                        }
                        self.op(b'e');
                    }
                }
            }
            Value::Tuple(items) => match items.len() {
                0 => self.op(b')'),
                1..=3 => {
                    for x in items {
                        self.value(x, depth + 1)?;
                    }
                    self.op(0x84 + items.len() as u8);
                }
                _ => {
                    self.op(b'(');
                    for x in items {
                        self.value(x, depth + 1)?;
                    }
                    self.op(b't');
                }
            },
            Value::Dict(items) => {
                self.op(b'}');
                for chunk in items.chunks(1000) {
                    self.op(b'(');
                    for (k, x) in chunk {
                        self.value(k, depth + 1)?;
                        self.value(x, depth + 1)?;
                    }
                    self.op(b'u');
                }
            }
            Value::Dtype(d) => self.dtype(d)?,
            Value::Array(a) => {
                Self::check_array(a)?;
                self.global("numpy._core.numeric", "_frombuffer");
                self.op(b'(');
                self.op(0x96); // BYTEARRAY8: writable array on the Python side, like numpy's own protocol-5 output
                self.0.extend((a.data.len() as u64).to_le_bytes());
                self.0.extend(&a.data);
                self.dtype(&a.descr)?;
                let shape: Vec<Value> = a.shape.iter().map(|&s| Value::Int(s as i64)).collect();
                self.value(&Value::Tuple(shape), depth + 1)?;
                self.str("C");
                self.op(b't');
                self.op(b'R');
            }
            Value::NpScalar(a) => {
                Self::check_array(a)?;
                if a.len() != 1 {
                    return Err(Error::Invalid("NpScalar must hold exactly one element".into()));
                }
                self.global("numpy._core.multiarray", "scalar");
                self.dtype(&a.descr)?;
                self.bytes(&a.data);
                self.op(0x86);
                self.op(b'R');
            }
        }
        Ok(())
    }
}

/// Encode as pickle protocol 5. Errors only for inconsistent NdArrays /
/// unsupported dtypes; use [`dumps`] when the value is known-good.
pub fn try_dumps(v: &Value) -> Result<Vec<u8>, Error> {
    let mut w = W(Vec::with_capacity(64));
    w.0.extend([0x80, 5]);
    w.value(v, 0)?;
    w.op(b'.');
    Ok(w.0)
}

/// Encode as pickle protocol 5. Panics on an inconsistent NdArray
/// (data length != product(shape) * itemsize) or an unsupported descr.
pub fn dumps(v: &Value) -> Vec<u8> {
    try_dumps(v).unwrap_or_else(|e| panic!("pywire::pickle::dumps: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_basic() {
        let v = Value::dict(vec![
            ("a", Value::Int(-5)),
            ("b", Value::Int(1 << 40)),
            ("c", Value::Int(i64::MIN)),
            ("d", Value::Int(70000)),
            ("e", Value::Float(1.5)),
            ("f", Value::Tuple(vec![Value::Int(1), Value::None, Value::Bool(true), Value::str("x")])),
            ("g", Value::List(vec![Value::Bytes(vec![1, 2, 3]); 1500])),
            ("h", Value::f64_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])),
            ("i", Value::np_float64(3.5)),
            ("j", Value::Dtype("<f4".into())),
            ("k", Value::Array(NdArray::from_bool(&[true, false], &[2]))),
            ("l", Value::f64_array(&[], &[0, 3])),
            ("m", Value::f64_array(&[2.0], &[])),
        ]);
        assert_eq!(loads(&dumps(&v)).unwrap(), v);
    }

    #[test]
    fn long_ints() {
        for i in [0i64, 255, 256, 65535, 65536, -1, -129, 1 << 31, -(1 << 31) - 1, i64::MAX, i64::MIN, 128, -128, 0x80_0000_0000] {
            assert_eq!(loads(&dumps(&Value::Int(i))).unwrap(), Value::Int(i), "{i}");
        }
        assert_eq!(long_le(&[0xff, 0x00]).unwrap(), 255);
        assert_eq!(long_le(&[0x00, 0x80]).unwrap(), -32768);
        assert!(long_le(&[0, 0, 0, 0, 0, 0, 0, 0, 1]).is_err());
    }

    #[test]
    fn permute_fortran_and_k() {
        // Fortran (2,3) of arange(6): memory 0 3 1 4 2 5
        let data: Vec<u8> = [0u8, 3, 1, 4, 2, 5].to_vec();
        let dt = Dt { kind: 'u', size: 1, order: '|' };
        let a = make_array(data, dt, vec![2, 3], "F", None).unwrap();
        assert_eq!(a.data, vec![0, 1, 2, 3, 4, 5]);
        // K with axis_order (2,0,1) on (2,3,4) -> (4,2,3)
        let data: Vec<u8> = (0..24).collect();
        let a = make_array(data, dt, vec![2, 3, 4], "K", Some(vec![2, 0, 1])).unwrap();
        assert_eq!(a.shape, vec![4, 2, 3]);
        assert_eq!(&a.data[..6], &[0, 4, 8, 12, 16, 20]);
        assert_eq!(&a.data[6..8], &[1, 5]);
    }

    #[test]
    fn unknown_global_named() {
        let p = b"\x80\x04\x8c\x02os\x8c\x06system\x93.";
        match loads(p) {
            Err(Error::UnknownGlobal(g)) => assert_eq!(g, "os.system"),
            other => panic!("{other:?}"),
        }
    }
}
