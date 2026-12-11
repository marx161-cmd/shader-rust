//! Python-like dynamic values for a FAITHFUL line-by-line port of ctrl_ringbox sim.py.
//!
//! sim.py keeps its whole world in nested dicts (`w["team"]["target"]`, `w["ships"][sn]["a"]`, ...) that are shared by
//! reference and mutated in place. `V` reproduces exactly that: dicts / lists / deques / numpy arrays are `Rc<RefCell>`
//! (cloning a `V` clones the REFERENCE, like Python), tuples / strings / numbers are immutable values.
//!
//! Conventions (see PORTING notes in lib.rs):
//!   d.g("k")            -> d["k"] / d.get("k")   (None when missing; panics on a non-dict like Python's TypeError)
//!   d.get_or("k", x)    -> d.get("k", x)          (x only when the key is MISSING, a stored None stays None)
//!   d.set("k", x)       -> d["k"] = x
//!   d.has("k")          -> "k" in d
//!   v.f() / v.i() / v.b() / v.s() / v.v3()  -> float(v) / int(v) / bool(v) / str / 3-vector
//!   v.is_none()         -> v is None
use indexmap::IndexMap;
use std::cell::{Ref, RefCell, RefMut};
use std::collections::VecDeque;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

pub type V3 = [f64; 3];

/// numpy ndarray (C order). Every array sim.py builds is float64 unless it says otherwise; `dtype` keeps the numpy
/// dtype string for pickling / the feed ("f8", "f4", "i8", "u4", "?").
#[derive(Clone, Debug, PartialEq)]
pub struct Arr {
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}
impl Arr {
    pub fn new1(v: Vec<f64>) -> Arr { Arr { dtype: "f8", shape: vec![v.len()], data: v } }
    pub fn v3(x: V3) -> Arr { Arr::new1(x.to_vec()) }
    pub fn zeros(shape: &[usize]) -> Arr { Arr { dtype: "f8", shape: shape.to_vec(), data: vec![0.0; shape.iter().product()] } }
    pub fn len(&self) -> usize { self.shape.first().copied().unwrap_or(0) }
    pub fn to_v3(&self) -> V3 {
        assert!(self.data.len() >= 3, "array of {} elements used as a 3-vector", self.data.len());
        [self.data[0], self.data[1], self.data[2]]
    }
}

pub type Dict = IndexMap<V, V>;

#[derive(Clone)]
pub enum V {
    None,
    B(bool),
    I(i64),
    F(f64),
    S(Rc<str>),
    /// tuple (immutable)
    T(Rc<Vec<V>>),
    L(Rc<RefCell<Vec<V>>>),
    D(Rc<RefCell<Dict>>),
    /// set (insertion order; Python's own set order is hash order -- sim.py never depends on it for output)
    Set(Rc<RefCell<IndexMap<V, ()>>>),
    /// collections.deque
    Q(Rc<RefCell<VecDeque<V>>>),
    A(Rc<RefCell<Arr>>),
    /// the REBOUND simulation object (w["sim"]); identity = Rc pointer
    Sim(Rc<RefCell<crate::reb::Sim>>),
    /// an opaque handle (GPU texture / kernel name in api.state), compares by name
    H(Rc<str>),
    /// a REBOUND particle VIEW = Python's `sim.particles[k]`: every read / write goes to the LIVE simulation at index k
    /// (like the ctypes view: after sim.remove() the same index shows the next particle). Never used inside the
    /// collision callback (the sim is mutably borrowed there; the resolver gets the raw particles).
    P(Rc<RefCell<crate::reb::Sim>>, usize),
}

pub const NONE: V = V::None;

// ---------------------------------------------------------------- equality / hashing (dict keys, ==, in)
impl PartialEq for V {
    fn eq(&self, o: &V) -> bool {
        use V::*;
        match (self, o) {
            (None, None) => true,
            (B(a), B(b)) => a == b,
            (I(a), I(b)) => a == b,
            (F(a), F(b)) => a == b,
            (I(a), F(b)) | (F(b), I(a)) => (*a as f64) == *b,
            (B(a), I(b)) | (I(b), B(a)) => (*a as i64) == *b,
            (B(a), F(b)) | (F(b), B(a)) => (*a as i64 as f64) == *b,
            (S(a), S(b)) => a == b,
            (H(a), H(b)) => a == b,
            (T(a), T(b)) => a == b,
            (L(a), L(b)) => Rc::ptr_eq(a, b) || *a.borrow() == *b.borrow(),
            (T(a), L(b)) | (L(b), T(a)) => { let _ = (a, b); false }   // Python: (1,) != [1]
            (D(a), D(b)) => Rc::ptr_eq(a, b) || {
                let (x, y) = (a.borrow(), b.borrow());
                x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).map(|w| w == v).unwrap_or(false))
            },
            (Set(a), Set(b)) => Rc::ptr_eq(a, b) || {
                let (x, y) = (a.borrow(), b.borrow());
                x.len() == y.len() && x.keys().all(|k| y.contains_key(k))
            },
            (Sim(a), Sim(b)) => Rc::ptr_eq(a, b),
            (P(a, i), P(b, j)) => Rc::ptr_eq(a, b) && i == j,
            (A(a), A(b)) => Rc::ptr_eq(a, b),
            (Q(a), Q(b)) => Rc::ptr_eq(a, b) || *a.borrow() == *b.borrow(),
            _ => false,
        }
    }
}
impl Eq for V {}
impl Hash for V {
    fn hash<H: Hasher>(&self, h: &mut H) {
        match self {
            V::None => 0u8.hash(h),
            V::B(b) => (*b as i64).hash(h),
            V::I(i) => i.hash(h),
            V::F(f) => { if f.fract() == 0.0 && f.abs() < 9.0e15 { (*f as i64).hash(h) } else { f.to_bits().hash(h) } }
            V::S(s) | V::H(s) => s.hash(h),
            V::T(t) => { for x in t.iter() { x.hash(h) } }
            _ => panic!("unhashable type: {}", self.type_name()),
        }
    }
}

impl fmt::Debug for V {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.repr()) }
}

// ---------------------------------------------------------------- conversions into V
impl From<f64> for V { fn from(x: f64) -> V { V::F(x) } }
impl From<f32> for V { fn from(x: f32) -> V { V::F(x as f64) } }
impl From<i64> for V { fn from(x: i64) -> V { V::I(x) } }
impl From<i32> for V { fn from(x: i32) -> V { V::I(x as i64) } }
impl From<u32> for V { fn from(x: u32) -> V { V::I(x as i64) } }
impl From<usize> for V { fn from(x: usize) -> V { V::I(x as i64) } }
impl From<bool> for V { fn from(x: bool) -> V { V::B(x) } }
impl From<&str> for V { fn from(x: &str) -> V { V::S(Rc::from(x)) } }
impl From<String> for V { fn from(x: String) -> V { V::S(Rc::from(x.as_str())) } }
impl From<&String> for V { fn from(x: &String) -> V { V::S(Rc::from(x.as_str())) } }
impl From<Rc<str>> for V { fn from(x: Rc<str>) -> V { V::S(x) } }
/// a 3-vector becomes a NEW float64 numpy array (np.array(x))
impl From<V3> for V { fn from(x: V3) -> V { V::A(Rc::new(RefCell::new(Arr::v3(x)))) } }
impl From<Arr> for V { fn from(x: Arr) -> V { V::A(Rc::new(RefCell::new(x))) } }
impl From<&V> for V { fn from(x: &V) -> V { x.clone() } }
impl<T: Into<V>> From<Option<T>> for V {
    fn from(x: Option<T>) -> V { match x { Some(v) => v.into(), None => V::None } }
}
impl From<()> for V { fn from(_: ()) -> V { V::None } }

/// Build a tuple: `tup![a, b, c]`
#[macro_export]
macro_rules! tup { ($($x:expr),* $(,)?) => { $crate::value::V::T(std::rc::Rc::new(vec![$($crate::value::V::from($x)),*])) }; }
/// Build a list: `list![a, b]`
#[macro_export]
macro_rules! list { ($($x:expr),* $(,)?) => { $crate::value::V::list(vec![$($crate::value::V::from($x)),*]) }; }
/// Build a dict with string keys: `dict!{"a" => 1.0, "b" => V::None}`
#[macro_export]
macro_rules! dict {
    ($($k:expr => $v:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut m = $crate::value::Dict::new();
        $( m.insert($crate::value::V::from($k), $crate::value::V::from($v)); )*
        $crate::value::V::D(std::rc::Rc::new(std::cell::RefCell::new(m)))
    }};
}

impl V {
    // ------------------------------------------------------------ constructors
    pub fn s(x: &str) -> V { V::S(Rc::from(x)) }
    pub fn list(v: Vec<V>) -> V { V::L(Rc::new(RefCell::new(v))) }
    pub fn tuple(v: Vec<V>) -> V { V::T(Rc::new(v)) }
    pub fn new_dict() -> V { V::D(Rc::new(RefCell::new(Dict::new()))) }
    pub fn dict_from(m: Dict) -> V { V::D(Rc::new(RefCell::new(m))) }
    pub fn new_set() -> V { V::Set(Rc::new(RefCell::new(IndexMap::new()))) }
    pub fn set_from(items: Vec<V>) -> V { V::Set(Rc::new(RefCell::new(items.into_iter().map(|k| (k, ())).collect()))) }
    pub fn new_deque() -> V { V::Q(Rc::new(RefCell::new(VecDeque::new()))) }
    pub fn arr(a: Arr) -> V { V::A(Rc::new(RefCell::new(a))) }
    pub fn arr1(v: Vec<f64>) -> V { V::arr(Arr::new1(v)) }
    pub fn zeros3() -> V { V::from([0.0, 0.0, 0.0]) }
    pub fn handle(x: &str) -> V { V::H(Rc::from(x)) }

    pub fn type_name(&self) -> &'static str {
        match self {
            V::None => "NoneType", V::B(_) => "bool", V::I(_) => "int", V::F(_) => "float", V::S(_) => "str",
            V::T(_) => "tuple", V::L(_) => "list", V::D(_) => "dict", V::Set(_) => "set", V::Q(_) => "deque",
            V::A(_) => "ndarray", V::Sim(_) => "Simulation", V::H(_) => "handle", V::P(..) => "Particle",
        }
    }

    // ------------------------------------------------------------ scalar access (Python's float()/int()/bool())
    pub fn is_none(&self) -> bool { matches!(self, V::None) }
    pub fn is_some(&self) -> bool { !self.is_none() }
    /// float(v)  (0-d / 1-element arrays allowed like numpy scalars)
    pub fn f(&self) -> f64 {
        match self {
            V::F(x) => *x, V::I(i) => *i as f64, V::B(b) => *b as i64 as f64,
            V::A(a) => { let a = a.borrow(); assert!(a.data.len() == 1, "float() of an array of {}", a.data.len()); a.data[0] }
            _ => panic!("float() of {}", self.repr()),
        }
    }
    /// int(v): truncation toward zero like Python int(float)
    pub fn i(&self) -> i64 {
        match self {
            V::I(i) => *i, V::B(b) => *b as i64,
            V::F(x) => { assert!(x.is_finite(), "int() of {x}"); x.trunc() as i64 }
            _ => panic!("int() of {}", self.repr()),
        }
    }
    pub fn us(&self) -> usize { let i = self.i(); assert!(i >= 0, "negative index {i}"); i as usize }
    /// bool(v) -- Python truthiness
    pub fn b(&self) -> bool { self.truthy() }
    pub fn truthy(&self) -> bool {
        match self {
            V::None => false, V::B(b) => *b, V::I(i) => *i != 0, V::F(x) => *x != 0.0, V::S(s) => !s.is_empty(),
            V::T(t) => !t.is_empty(), V::L(l) => !l.borrow().is_empty(), V::D(d) => !d.borrow().is_empty(),
            V::Set(s) => !s.borrow().is_empty(), V::Q(q) => !q.borrow().is_empty(),
            V::A(a) => { let a = a.borrow(); assert!(a.data.len() == 1, "truth value of an array with more than one element is ambiguous"); a.data[0] != 0.0 }
            V::Sim(_) | V::H(_) | V::P(..) => true,
        }
    }
    /// the str (panics on non-str)
    pub fn st(&self) -> Rc<str> {
        match self { V::S(s) | V::H(s) => s.clone(), _ => panic!("expected str, got {}", self.repr()) }
    }
    /// borrow as &str (str or handle)
    pub fn as_str(&self) -> &str {
        match self { V::S(s) | V::H(s) => s, _ => panic!("expected str, got {}", self.repr()) }
    }
    pub fn is_str(&self) -> bool { matches!(self, V::S(_)) }
    pub fn str_eq(&self, x: &str) -> bool { matches!(self, V::S(s) if &**s == x) }
    pub fn is_int(&self) -> bool { matches!(self, V::I(_)) }
    pub fn is_float(&self) -> bool { matches!(self, V::F(_)) }
    pub fn is_num(&self) -> bool { matches!(self, V::I(_) | V::F(_) | V::B(_)) }
    pub fn is_dict(&self) -> bool { matches!(self, V::D(_)) }
    pub fn is_arr(&self) -> bool { matches!(self, V::A(_)) }
    /// a 3-vector from an array / tuple / list of 3 numbers
    pub fn v3(&self) -> V3 {
        match self {
            V::A(a) => a.borrow().to_v3(),
            V::T(t) => { assert!(t.len() >= 3, "{} as a 3-vector", self.repr()); [t[0].f(), t[1].f(), t[2].f()] }
            V::L(l) => { let l = l.borrow(); assert!(l.len() >= 3); [l[0].f(), l[1].f(), l[2].f()] }
            _ => panic!("{} as a 3-vector", self.repr()),
        }
    }
    /// all elements as f64 (array / tuple / list of numbers, flattened)
    pub fn fvec(&self) -> Vec<f64> {
        match self {
            V::A(a) => a.borrow().data.clone(),
            V::T(t) => t.iter().map(|x| x.f()).collect(),
            V::L(l) => l.borrow().iter().map(|x| x.f()).collect(),
            V::F(_) | V::I(_) | V::B(_) => vec![self.f()],
            _ => panic!("{} as numbers", self.repr()),
        }
    }
    pub fn arr_ref(&self) -> Ref<'_, Arr> { match self { V::A(a) => a.borrow(), _ => panic!("expected ndarray, got {}", self.repr()) } }
    pub fn arr_mut(&self) -> RefMut<'_, Arr> { match self { V::A(a) => a.borrow_mut(), _ => panic!("expected ndarray, got {}", self.repr()) } }
    /// a NEW array with the same contents (np.array(x, dtype=float) / x.copy())
    pub fn arr_copy(&self) -> V {
        match self {
            V::A(a) => V::arr(a.borrow().clone()),
            _ => { let d = self.fvec(); V::arr1(d) }
        }
    }

    // ------------------------------------------------------------ dict access
    fn dict(&self) -> &Rc<RefCell<Dict>> {
        match self { V::D(d) => d, _ => panic!("'{}' object is not subscriptable by key (expected dict)", self.type_name()) }
    }
    pub fn dref(&self) -> Ref<'_, Dict> { self.dict().borrow() }
    pub fn dmut(&self) -> RefMut<'_, Dict> { self.dict().borrow_mut() }
    /// d.get(k) -> value or None
    pub fn g<K: Into<V>>(&self, k: K) -> V { self.dict().borrow().get(&k.into()).cloned().unwrap_or(V::None) }
    /// (d or {}).get(k): None stays None, a dict is looked up
    pub fn og<K: Into<V>>(&self, k: K) -> V { if self.truthy() { self.g(k) } else { V::None } }
    /// d[k] -- panics (KeyError) when missing
    pub fn gk<K: Into<V>>(&self, k: K) -> V {
        let k = k.into();
        self.dict().borrow().get(&k).cloned().unwrap_or_else(|| panic!("KeyError: {}", k.repr()))
    }
    /// d.get(k, default)
    pub fn get_or<K: Into<V>, D: Into<V>>(&self, k: K, dflt: D) -> V {
        self.dict().borrow().get(&k.into()).cloned().unwrap_or_else(|| dflt.into())
    }
    pub fn set<K: Into<V>, X: Into<V>>(&self, k: K, x: X) { self.dict().borrow_mut().insert(k.into(), x.into()); }
    pub fn has<K: Into<V>>(&self, k: K) -> bool {
        match self {
            V::D(d) => d.borrow().contains_key(&k.into()),
            _ => self.contains(&k.into()),
        }
    }
    /// d.pop(k, None) (shift_remove keeps Python's insertion order)
    pub fn pop<K: Into<V>>(&self, k: K) -> V { self.dict().borrow_mut().shift_remove(&k.into()).unwrap_or(V::None) }
    /// d.pop(k, default)
    pub fn pop_or<K: Into<V>, D: Into<V>>(&self, k: K, d: D) -> V {
        self.dict().borrow_mut().shift_remove(&k.into()).unwrap_or_else(|| d.into())
    }
    /// d.setdefault(k, default) -> the stored value
    pub fn setdefault<K: Into<V>, D: Into<V>>(&self, k: K, d: D) -> V {
        let k = k.into();
        let mut m = self.dict().borrow_mut();
        if let Some(v) = m.get(&k) { return v.clone(); }
        let v = d.into();
        m.insert(k, v.clone());
        v
    }
    /// d.update(other) (other: dict)
    pub fn update(&self, other: &V) {
        let items: Vec<(V, V)> = other.dict().borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut m = self.dict().borrow_mut();
        for (k, v) in items { m.insert(k, v); }
    }
    /// d.update(a=.., b=..): `d.upd(&[("a", x.into()), ...])`
    pub fn upd(&self, kv: &[(&str, V)]) {
        let mut m = self.dict().borrow_mut();
        for (k, v) in kv { m.insert(V::s(k), v.clone()); }
    }
    pub fn keys(&self) -> Vec<V> {
        match self {
            V::D(d) => d.borrow().keys().cloned().collect(),
            V::Set(s) => s.borrow().keys().cloned().collect(),
            _ => panic!("keys() of {}", self.type_name()),
        }
    }
    pub fn values(&self) -> Vec<V> { self.dict().borrow().values().cloned().collect() }
    pub fn items(&self) -> Vec<(V, V)> { self.dict().borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect() }
    /// dict(d) / d.copy() / list(l) / set(s) -- shallow copy
    pub fn shallow_copy(&self) -> V {
        match self {
            V::D(d) => V::dict_from(d.borrow().clone()),
            V::L(l) => V::list(l.borrow().clone()),
            V::Set(s) => V::Set(Rc::new(RefCell::new(s.borrow().clone()))),
            V::Q(q) => V::Q(Rc::new(RefCell::new(q.borrow().clone()))),
            V::A(a) => V::arr(a.borrow().clone()),
            _ => self.clone(),
        }
    }
    /// copy.deepcopy
    pub fn deep_copy(&self) -> V {
        match self {
            V::D(d) => V::dict_from(d.borrow().iter().map(|(k, v)| (k.clone(), v.deep_copy())).collect()),
            V::L(l) => V::list(l.borrow().iter().map(|v| v.deep_copy()).collect()),
            V::T(t) => V::tuple(t.iter().map(|v| v.deep_copy()).collect()),
            V::Set(s) => V::Set(Rc::new(RefCell::new(s.borrow().clone()))),
            V::Q(q) => V::Q(Rc::new(RefCell::new(q.borrow().iter().map(|v| v.deep_copy()).collect()))),
            V::A(a) => V::arr(a.borrow().clone()),
            _ => self.clone(),
        }
    }

    // ------------------------------------------------------------ sequences (list / tuple / deque / array / str)
    pub fn len(&self) -> usize {
        match self {
            V::T(t) => t.len(), V::L(l) => l.borrow().len(), V::D(d) => d.borrow().len(), V::Set(s) => s.borrow().len(),
            V::Q(q) => q.borrow().len(), V::A(a) => a.borrow().len(), V::S(s) => s.chars().count(),
            _ => panic!("len() of {}", self.type_name()),
        }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// x[i] with Python negative indices; arrays give F (1-D) or a row copy (2-D)
    pub fn at(&self, i: i64) -> V {
        let n = self.len() as i64;
        let j = if i < 0 { i + n } else { i };
        assert!(j >= 0 && j < n, "IndexError: index {i} out of range ({n})");
        let j = j as usize;
        match self {
            V::T(t) => t[j].clone(),
            V::L(l) => l.borrow()[j].clone(),
            V::Q(q) => q.borrow()[j].clone(),
            V::A(a) => {
                let a = a.borrow();
                if a.shape.len() <= 1 { V::F(a.data[j]) } else {
                    let w: usize = a.shape[1..].iter().product();
                    V::arr(Arr { dtype: a.dtype, shape: a.shape[1..].to_vec(), data: a.data[j * w..(j + 1) * w].to_vec() })
                }
            }
            V::S(s) => V::s(&s.chars().nth(j).unwrap().to_string()),
            _ => panic!("'{}' object is not subscriptable", self.type_name()),
        }
    }
    /// x[i] as float
    pub fn atf(&self, i: i64) -> f64 { self.at(i).f() }
    /// l[i] = x (list / array element)
    pub fn set_at<X: Into<V>>(&self, i: i64, x: X) {
        let n = self.len() as i64;
        let j = if i < 0 { i + n } else { i };
        assert!(j >= 0 && j < n, "IndexError: assignment index {i} out of range ({n})");
        match self {
            V::L(l) => l.borrow_mut()[j as usize] = x.into(),
            V::A(a) => a.borrow_mut().data[j as usize] = x.into().f(),
            V::Q(q) => q.borrow_mut()[j as usize] = x.into(),
            _ => panic!("'{}' object does not support item assignment", self.type_name()),
        }
    }
    /// the elements (a snapshot: for x in list(seq))
    pub fn iter_vec(&self) -> Vec<V> {
        match self {
            V::T(t) => t.as_ref().clone(),
            V::L(l) => l.borrow().clone(),
            V::Q(q) => q.borrow().iter().cloned().collect(),
            V::D(d) => d.borrow().keys().cloned().collect(),
            V::Set(s) => s.borrow().keys().cloned().collect(),
            V::A(a) => {
                let n = self.len();
                if a.borrow().shape.len() <= 1 { a.borrow().data.iter().map(|x| V::F(*x)).collect() } else { (0..n as i64).map(|i| self.at(i)).collect() }
            }
            V::S(s) => s.chars().map(|c| V::s(&c.to_string())).collect(),
            _ => panic!("'{}' object is not iterable", self.type_name()),
        }
    }
    /// x in seq / key in dict / sub in str
    pub fn contains(&self, x: &V) -> bool {
        match self {
            V::T(t) => t.iter().any(|y| y == x),
            V::L(l) => l.borrow().iter().any(|y| y == x),
            V::Q(q) => q.borrow().iter().any(|y| y == x),
            V::D(d) => d.borrow().contains_key(x),
            V::Set(s) => s.borrow().contains_key(x),
            V::S(s) => s.contains(x.as_str()),
            V::A(a) => { let v = x.f(); a.borrow().data.iter().any(|y| *y == v) }
            _ => panic!("argument of type '{}' is not iterable", self.type_name()),
        }
    }
    pub fn contains_str(&self, x: &str) -> bool { self.contains(&V::s(x)) }
    fn list_rc(&self) -> &Rc<RefCell<Vec<V>>> { match self { V::L(l) => l, _ => panic!("expected list, got {}", self.type_name()) } }
    pub fn lref(&self) -> Ref<'_, Vec<V>> { self.list_rc().borrow() }
    pub fn lmut(&self) -> RefMut<'_, Vec<V>> { self.list_rc().borrow_mut() }
    /// list.append / deque.append / set.add
    pub fn push<X: Into<V>>(&self, x: X) {
        match self {
            V::L(l) => l.borrow_mut().push(x.into()),
            V::Q(q) => q.borrow_mut().push_back(x.into()),
            V::Set(s) => { s.borrow_mut().insert(x.into(), ()); }
            _ => panic!("append on {}", self.type_name()),
        }
    }
    /// list.extend
    pub fn extend(&self, xs: Vec<V>) { match self { V::L(l) => l.borrow_mut().extend(xs), V::Q(q) => q.borrow_mut().extend(xs), _ => panic!("extend on {}", self.type_name()) } }
    /// list.insert(i, x)
    pub fn insert<X: Into<V>>(&self, i: usize, x: X) { self.lmut().insert(i, x.into()) }
    /// list.remove(x) (first occurrence; ValueError if absent) / set.remove
    pub fn remove_item(&self, x: &V) {
        match self {
            V::L(l) => { let mut l = l.borrow_mut(); let p = l.iter().position(|y| y == x).unwrap_or_else(|| panic!("ValueError: list.remove({})", x.repr())); l.remove(p); }
            V::Set(s) => { s.borrow_mut().shift_remove(x).unwrap_or_else(|| panic!("KeyError: {}", x.repr())); }
            _ => panic!("remove on {}", self.type_name()),
        }
    }
    /// set.discard
    pub fn discard(&self, x: &V) { if let V::Set(s) = self { s.borrow_mut().shift_remove(x); } else { panic!("discard on {}", self.type_name()) } }
    /// list.index(x)
    pub fn index_of(&self, x: &V) -> usize {
        self.iter_vec().iter().position(|y| y == x).unwrap_or_else(|| panic!("ValueError: {} is not in list", x.repr()))
    }
    /// list.pop() / list.pop(i) / deque.pop()
    pub fn pop_at(&self, i: i64) -> V {
        match self {
            V::L(l) => { let mut l = l.borrow_mut(); let n = l.len() as i64; let j = if i < 0 { i + n } else { i }; l.remove(j as usize) }
            V::Q(q) => { let mut q = q.borrow_mut(); if i == -1 { q.pop_back().unwrap() } else if i == 0 { q.pop_front().unwrap() } else { panic!("deque pop({i})") } }
            _ => panic!("pop on {}", self.type_name()),
        }
    }
    /// deque.popleft()
    pub fn popleft(&self) -> V { match self { V::Q(q) => q.borrow_mut().pop_front().expect("pop from an empty deque"), _ => panic!("popleft on {}", self.type_name()) } }
    /// list.clear() / dict.clear() / set.clear() / deque.clear()
    pub fn clear(&self) {
        match self {
            V::L(l) => l.borrow_mut().clear(), V::D(d) => d.borrow_mut().clear(), V::Set(s) => s.borrow_mut().clear(),
            V::Q(q) => q.borrow_mut().clear(), _ => panic!("clear on {}", self.type_name()),
        }
    }
    /// seq[a:b] with Python slice semantics (None = open end); list -> list, tuple -> tuple, array -> array
    pub fn slice(&self, a: Option<i64>, b: Option<i64>) -> V {
        let n = self.len() as i64;
        let norm = |x: i64| -> i64 { if x < 0 { (x + n).max(0) } else { x.min(n) } };
        let lo = a.map(norm).unwrap_or(0);
        let hi = b.map(norm).unwrap_or(n).max(lo);
        let (lo, hi) = (lo as usize, hi as usize);
        match self {
            V::T(t) => V::tuple(t[lo..hi].to_vec()),
            V::L(l) => V::list(l.borrow()[lo..hi].to_vec()),
            V::Q(q) => V::list(q.borrow().iter().skip(lo).take(hi - lo).cloned().collect()),
            V::A(a) => {
                let a = a.borrow();
                let w: usize = a.shape[1..].iter().product::<usize>().max(1);
                let mut sh = a.shape.clone();
                sh[0] = hi - lo;
                V::arr(Arr { dtype: a.dtype, shape: sh, data: a.data[lo * w..hi * w].to_vec() })
            }
            V::S(s) => V::s(&s.chars().skip(lo).take(hi - lo).collect::<String>()),
            _ => panic!("slice of {}", self.type_name()),
        }
    }

    // ------------------------------------------------------------ REBOUND handle / particle views
    pub fn sim_rc(&self) -> &Rc<RefCell<crate::reb::Sim>> { match self { V::Sim(s) => s, _ => panic!("expected the REBOUND simulation, got {}", self.repr()) } }
    /// sim.particles[k] as a view (self = w["sim"])
    pub fn particle(&self, k: usize) -> V { V::P(self.sim_rc().clone(), k) }
    /// the particle's CURRENT values (a copy; self = a particle view)
    pub fn pt(&self) -> crate::reb::Particle {
        match self { V::P(s, k) => *s.borrow().p(*k), _ => panic!("expected a particle, got {}", self.repr()) }
    }
    /// write through the view: `p.pmut(|q| q.vx += dv[0])`
    pub fn pmut<R>(&self, f: impl FnOnce(&mut crate::reb::Particle) -> R) -> R {
        match self { V::P(s, k) => f(s.borrow_mut().pm(*k)), _ => panic!("expected a particle, got {}", self.repr()) }
    }
    /// np.array(p.xyz) / np.array(p.vxyz) of a particle view
    pub fn xyz(&self) -> V3 { self.pt().xyz() }
    pub fn vxyz(&self) -> V3 { self.pt().vxyz() }

    // ------------------------------------------------------------ repr / str (Python formatting)
    pub fn repr(&self) -> String {
        match self {
            V::None => "None".into(),
            V::B(b) => if *b { "True".into() } else { "False".into() },
            V::I(i) => i.to_string(),
            V::F(x) => crate::pyfmt::repr_f(*x),
            V::S(s) => crate::pyfmt::repr_str(s),
            V::H(s) => format!("<{s}>"),
            V::T(t) => {
                let parts: Vec<String> = t.iter().map(|x| x.repr()).collect();
                if parts.len() == 1 { format!("({},)", parts[0]) } else { format!("({})", parts.join(", ")) }
            }
            V::L(l) => format!("[{}]", l.borrow().iter().map(|x| x.repr()).collect::<Vec<_>>().join(", ")),
            V::Q(q) => format!("deque([{}])", q.borrow().iter().map(|x| x.repr()).collect::<Vec<_>>().join(", ")),
            V::D(d) => format!("{{{}}}", d.borrow().iter().map(|(k, v)| format!("{}: {}", k.repr(), v.repr())).collect::<Vec<_>>().join(", ")),
            V::Set(s) => if s.borrow().is_empty() { "set()".into() } else { format!("{{{}}}", s.borrow().keys().map(|x| x.repr()).collect::<Vec<_>>().join(", ")) },
            V::A(a) => format!("array({:?})", a.borrow().data),
            V::Sim(_) => "<rebound.simulation.Simulation>".into(),
            V::P(_, k) => format!("<rebound.particle.Particle {k}>"),
        }
    }
    /// str(x) (f-string "{x}" without a format spec)
    pub fn pystr(&self) -> String {
        match self { V::S(s) => s.to_string(), _ => self.repr() }
    }
}

impl fmt::Display for V {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.pystr()) }
}

/// Python's sorted() key comparison for numbers / strings / tuples (TypeError on mixed kinds)
pub fn py_cmp(a: &V, b: &V) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    match (a, b) {
        (V::S(x), V::S(y)) => x.cmp(y),
        (V::T(x), V::T(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                let c = py_cmp(p, q);
                if c != Equal { return c; }
            }
            x.len().cmp(&y.len())
        }
        _ if a.is_num() && b.is_num() => a.f().partial_cmp(&b.f()).unwrap_or(Equal),
        _ => panic!("TypeError: '<' not supported between {} and {}", a.type_name(), b.type_name()),
    }
}
