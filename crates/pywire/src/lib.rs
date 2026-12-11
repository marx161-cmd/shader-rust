//! pywire: talk to a Python `multiprocessing.connection` peer from Rust.
//!
//! * [`conn`]   -- wire framing + HMAC challenge handshake (client and listener).
//! * [`pickle`] -- pickle protocol 5 `loads`/`dumps` for plain Python data and
//!   numpy ndarrays / numpy scalars / numpy dtypes.
//! * [`Value`] / [`NdArray`] -- the data model both sides exchange.
//!
//! std only, no dependencies.

pub mod conn;
mod hash;
pub mod pickle;

pub use conn::{client_tcp, client_tcp_timeout, client_unix, Connection, Listener};
pub use hash::{hmac_md5, hmac_sha256};

/// A decoded Python object.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    /// Python int (must fit i64).
    Int(i64),
    Float(f64),
    Str(String),
    /// bytes (bytearray also decodes to this).
    Bytes(Vec<u8>),
    /// list (set / frozenset also decode to this).
    List(Vec<Value>),
    Tuple(Vec<Value>),
    /// dict, insertion order kept.
    Dict(Vec<(Value, Value)>),
    /// numpy.ndarray (any ndim, incl. 0-d and empty).
    Array(NdArray),
    /// numpy scalar such as np.float64(1.5) / np.int64(7) / np.bool_(True); shape is [].
    NpScalar(NdArray),
    /// a numpy.dtype object, as its descr string (e.g. "<f4").
    Dtype(String),
}

/// A numpy array: dtype descr, shape, raw little-endian C-order bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArray {
    /// numpy dtype str: "<f8", "<f4", "<f2", "<i8", "|i1", "|u1", "|b1", "<c16", ...
    pub descr: String,
    pub shape: Vec<usize>,
    /// C order, little endian.
    pub data: Vec<u8>,
}

impl NdArray {
    /// Kind char: 'f', 'i', 'u', 'b', 'c'.
    pub fn kind(&self) -> char {
        self.descr.chars().nth(1).unwrap_or('?')
    }
    /// Bytes per element.
    pub fn itemsize(&self) -> usize {
        self.descr.get(2..).and_then(|s| s.parse().ok()).unwrap_or(0)
    }
    /// Number of elements (product of shape; 1 for 0-d).
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn from_raw(descr: &str, data: Vec<u8>, shape: &[usize]) -> NdArray {
        let a = NdArray { descr: descr.to_string(), shape: shape.to_vec(), data };
        assert_eq!(
            a.len() * a.itemsize(),
            a.data.len(),
            "pywire: shape {:?} does not match element count",
            shape
        );
        a
    }
    /// float64 array. Panics if `shape` does not match `v.len()`.
    pub fn from_f64(v: &[f64], shape: &[usize]) -> NdArray {
        Self::from_raw("<f8", v.iter().flat_map(|x| x.to_le_bytes()).collect(), shape)
    }
    /// float32 array.
    pub fn from_f32(v: &[f32], shape: &[usize]) -> NdArray {
        Self::from_raw("<f4", v.iter().flat_map(|x| x.to_le_bytes()).collect(), shape)
    }
    /// int64 array.
    pub fn from_i64(v: &[i64], shape: &[usize]) -> NdArray {
        Self::from_raw("<i8", v.iter().flat_map(|x| x.to_le_bytes()).collect(), shape)
    }
    /// int32 array.
    pub fn from_i32(v: &[i32], shape: &[usize]) -> NdArray {
        Self::from_raw("<i4", v.iter().flat_map(|x| x.to_le_bytes()).collect(), shape)
    }
    /// uint8 array.
    pub fn from_u8(v: &[u8], shape: &[usize]) -> NdArray {
        Self::from_raw("|u1", v.to_vec(), shape)
    }
    /// bool array.
    pub fn from_bool(v: &[bool], shape: &[usize]) -> NdArray {
        Self::from_raw("|b1", v.iter().map(|&b| b as u8).collect(), shape)
    }
    /// 1-d float64 array.
    pub fn vec_f64(v: &[f64]) -> NdArray {
        Self::from_f64(v, &[v.len()])
    }

    /// Element `i` (flat C index) as f64; None for non-numeric dtypes or out of range.
    pub fn get_f64(&self, i: usize) -> Option<f64> {
        let n = self.itemsize();
        let b = self.data.get(i * n..i * n + n)?;
        Some(match (self.kind(), n) {
            ('f', 8) => f64::from_le_bytes(b.try_into().ok()?),
            ('f', 4) => f32::from_le_bytes(b.try_into().ok()?) as f64,
            ('f', 2) => f16_to_f64(u16::from_le_bytes([b[0], b[1]])),
            ('i', 1) => b[0] as i8 as f64,
            ('i', 2) => i16::from_le_bytes([b[0], b[1]]) as f64,
            ('i', 4) => i32::from_le_bytes(b.try_into().ok()?) as f64,
            ('i', 8) => i64::from_le_bytes(b.try_into().ok()?) as f64,
            ('u', 1) | ('b', 1) => b[0] as f64,
            ('u', 2) => u16::from_le_bytes([b[0], b[1]]) as f64,
            ('u', 4) => u32::from_le_bytes(b.try_into().ok()?) as f64,
            ('u', 8) => u64::from_le_bytes(b.try_into().ok()?) as f64,
            _ => return None,
        })
    }
    /// Element `i` as i64 for integer / bool dtypes (u8 values > i64::MAX -> None).
    pub fn get_i64(&self, i: usize) -> Option<i64> {
        let n = self.itemsize();
        let b = self.data.get(i * n..i * n + n)?;
        Some(match (self.kind(), n) {
            ('i', 1) => b[0] as i8 as i64,
            ('i', 2) => i16::from_le_bytes([b[0], b[1]]) as i64,
            ('i', 4) => i32::from_le_bytes(b.try_into().ok()?) as i64,
            ('i', 8) => i64::from_le_bytes(b.try_into().ok()?),
            ('u', 1) | ('b', 1) => b[0] as i64,
            ('u', 2) => u16::from_le_bytes([b[0], b[1]]) as i64,
            ('u', 4) => u32::from_le_bytes(b.try_into().ok()?) as i64,
            ('u', 8) => i64::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok()?,
            _ => return None,
        })
    }
    /// All elements as f64 (C order, flattened). None for non-numeric dtypes.
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        (0..self.len()).map(|i| self.get_f64(i)).collect()
    }
    /// All elements as f32 (C order, flattened).
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        if self.descr == "<f4" {
            return Some(
                self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            );
        }
        Some(self.to_f64_vec()?.into_iter().map(|x| x as f32).collect())
    }
    /// All elements as i64 for integer / bool dtypes.
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        (0..self.len()).map(|i| self.get_i64(i)).collect()
    }
}

/// IEEE half -> f64.
pub fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f64;
    match exp {
        0 => sign * frac * 2f64.powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        e => sign * (1.0 + frac / 1024.0) * 2f64.powi(e - 15),
    }
}

impl Value {
    pub fn str(s: impl Into<String>) -> Value {
        Value::Str(s.into())
    }
    /// Str-keyed dict, order kept.
    pub fn dict<K: Into<String>>(items: Vec<(K, Value)>) -> Value {
        Value::Dict(items.into_iter().map(|(k, v)| (Value::Str(k.into()), v)).collect())
    }
    pub fn tuple(items: Vec<Value>) -> Value {
        Value::Tuple(items)
    }
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(items)
    }
    pub fn array(a: NdArray) -> Value {
        Value::Array(a)
    }
    /// float64 ndarray value.
    pub fn f64_array(v: &[f64], shape: &[usize]) -> Value {
        Value::Array(NdArray::from_f64(v, shape))
    }
    /// float32 ndarray value.
    pub fn f32_array(v: &[f32], shape: &[usize]) -> Value {
        Value::Array(NdArray::from_f32(v, shape))
    }
    /// np.float64(x)
    pub fn np_float64(x: f64) -> Value {
        Value::NpScalar(NdArray::from_f64(&[x], &[]))
    }
    /// np.float32(x)
    pub fn np_float32(x: f32) -> Value {
        Value::NpScalar(NdArray::from_f32(&[x], &[]))
    }
    /// np.int64(x)
    pub fn np_int64(x: i64) -> Value {
        Value::NpScalar(NdArray::from_i64(&[x], &[]))
    }
    /// np.bool_(x)
    pub fn np_bool(x: bool) -> Value {
        Value::NpScalar(NdArray::from_bool(&[x], &[]))
    }

    /// Lookup in a dict by str key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Dict(items) => items.iter().find_map(|(k, v)| match k {
                Value::Str(s) if s == key => Some(v),
                _ => None,
            }),
            _ => None,
        }
    }
    /// Mutable lookup in a dict by str key.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Dict(items) => items.iter_mut().find_map(|(k, v)| match k {
                Value::Str(s) if s == key => Some(v),
                _ => None,
            }),
            _ => None,
        }
    }
    /// Insert or replace a str key in a dict (no-op if self is not a dict).
    pub fn insert(&mut self, key: &str, value: Value) {
        if let Some(slot) = self.get_mut(key) {
            *slot = value;
        } else if let Value::Dict(items) = self {
            items.push((Value::str(key), value));
        }
    }
    pub fn is_none(&self) -> bool {
        matches!(self, Value::None)
    }
    /// Float, Int, Bool, numpy scalars and size-1 arrays of any numeric dtype.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            Value::Bool(b) => Some(*b as u8 as f64),
            Value::Array(a) | Value::NpScalar(a) if a.len() == 1 => a.get_f64(0),
            _ => None,
        }
    }
    /// Int, Bool, integer/bool numpy scalars and size-1 integer arrays (floats -> None).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            Value::Array(a) | Value::NpScalar(a) if a.len() == 1 => a.get_i64(0),
            _ => None,
        }
    }
    /// Bool, Int (!= 0), np.bool_ / integer scalars.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => self.as_i64().map(|i| i != 0),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(b) => Some(b),
            _ => None,
        }
    }
    /// Items of a List or Tuple.
    pub fn as_seq(&self) -> Option<&[Value]> {
        match self {
            Value::List(v) | Value::Tuple(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_dict(&self) -> Option<&[(Value, Value)]> {
        match self {
            Value::Dict(v) => Some(v),
            _ => None,
        }
    }
    /// The NdArray of an Array or NpScalar.
    pub fn as_array(&self) -> Option<&NdArray> {
        match self {
            Value::Array(a) | Value::NpScalar(a) => Some(a),
            _ => None,
        }
    }
    /// Any numeric array / scalar / number / (nested) list or tuple of numbers ->
    /// flattened Vec<f64> (C order). f16 supported.
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            Value::Array(a) | Value::NpScalar(a) => a.to_f64_vec(),
            Value::List(v) | Value::Tuple(v) => {
                let mut out = Vec::with_capacity(v.len());
                for x in v {
                    out.extend(x.to_f64_vec()?);
                }
                Some(out)
            }
            other => other.as_f64().map(|x| vec![x]),
        }
    }
    /// Shape of an Array / NpScalar.
    pub fn shape(&self) -> Option<&[usize]> {
        self.as_array().map(|a| a.shape.as_slice())
    }
}

impl From<f64> for Value {
    fn from(x: f64) -> Self {
        Value::Float(x)
    }
}
impl From<i64> for Value {
    fn from(x: i64) -> Self {
        Value::Int(x)
    }
}
impl From<bool> for Value {
    fn from(x: bool) -> Self {
        Value::Bool(x)
    }
}
impl From<&str> for Value {
    fn from(x: &str) -> Self {
        Value::Str(x.to_string())
    }
}
impl From<String> for Value {
    fn from(x: String) -> Self {
        Value::Str(x)
    }
}
impl From<NdArray> for Value {
    fn from(a: NdArray) -> Self {
        Value::Array(a)
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(x: Option<T>) -> Self {
        x.map(Into::into).unwrap_or(Value::None)
    }
}
