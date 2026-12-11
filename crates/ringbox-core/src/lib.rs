//! ringbox-core: the RINGBOX world -- ctrl_ringbox.mp/sim.py (+ _lib/hand.py, _lib/kepler.py, ringbrain.py, losslog.py,
//! gravskin.py) ported LINE BY LINE to Rust. One source of truth for the Pixel brain (crate ringbox-brain) and the
//! desktop driver (crate ringbox-py, a Python module sim.py calls behind RINGBOX_RUST=1).
//! Reference Python: shader-rust/reference/ringbox-brain/sim/ (= shader-backdrop worktree branch ringbox-rust).
//! REBOUND 5.2.2 is the same C library (crate rebound-sys), bit-identical to the Python package's on both machines.
//!
//! # PORTING RULES (every file under src/sim/ and the module ports follow them)
//! 1. FAITHFUL: same control flow, same operation ORDER for floats (a + b + c is (a + b) + c), same constants, same
//!    log text. No "improvements", no reordering, no dead-code removal except the EXT hooks (always None in Rust:
//!    drop `if EXT[...]` branches, keep the else path) and `moderngl` filters.
//! 2. NAMES: a sim.py function `foo` is the method `Rb::foo` (same name, leading underscores kept: `self._pp(..)`).
//!    Other modules: `hand_<name>`, `kepler_<name>`, `ringbrain_<name>`, `losslog_<name>`, `gravskin_<name>`.
//!    Nested functions / closures stay local (Rust closures or private fns named `<outer>__<inner>`).
//! 3. SIGNATURES ARE UNIVERSAL (so files can be ported in parallel without agreeing on types):
//!      fn name(&mut self, [api: &mut dyn Api,] a: &V, b: &V, ...) -> V
//!    - EVERY Python parameter is `&V`, in the Python order, INCLUDING the ones with defaults. A caller that omits a
//!      default passes the default from the callee's `def` line explicitly (V::None, &V::F(1.0), ...). Keyword args
//!      are mapped to their positions.
//!    - a parameter named `api` becomes `api: &mut dyn Api` (first after self). api.state = `self.s`,
//!      api.inputs = `self.inputs`. api.run / render_uniform / kernel / texture2d / ctx.texture / tex.read() ... = the
//!      `Api` trait (rb.rs). Textures/kernels are handles V::H(key) where key is the api.state key they live under
//!      (s["gpos"] -> key "gpos"; the CLEAR kernel -> name "CLEAR").
//!    - the return is ALWAYS `V` (None -> V::None, tuples -> tup![..], numbers V::F / V::I, arrays V::from([f64;3])).
//!    - *args / **kwargs: one `&V` (tuple / dict).
//!    - Inside a function use typed locals freely (f64, [f64; 3], String) and convert at the boundary.
//! 4. VALUES (value.rs): dicts/lists/arrays are shared references like Python (`.clone()` of a V copies the reference;
//!    `.shallow_copy()` = dict(d) / list(l) / x.copy()). `w.g("k")` = w.get("k"); `w.gk("k")` = w["k"] (KeyError
//!    panics); `w.set("k", x)`; `w.get_or("k", d)`; `.f() .i() .b() .st() .v3()` = float() int() bool() str 3-vector.
//!    Python int vs float MATTERS (log text "3" vs "3.0", the phone feed's int records): keep ints as V::I.
//!    `x or y` -> `if x.truthy() { x } else { y }`; `(d.get("k") or {}).get("j")` -> `d.g("k").og("j")`.
//!    NEVER hold a `dref()/dmut()/lref()/lmut()/arr_mut()` borrow across a call that could touch the same container.
//! 5. NUMPY / MATH ROUNDING (np.rs): np.dot / @ of 3-vectors -> `np::dot3`; np.linalg.norm -> `np::norm3`;
//!    np.cross -> `np::cross3`; elementwise array ops -> add3/sub3/scale3/div3 (a / s divides, never * (1/s));
//!    math.hypot -> `np::hypot`/`hypot2`; Python % and // on floats -> `np::pymod` / `np::pyfloordiv`; round() ->
//!    `np::pyround` (half-even); builtin sum -> `np::py_sum`; np.sum/np.mean -> `np::np_sum`/`np_mean`;
//!    (n,) @ (n,k) -> `np::vec_mat`; min/max of two floats -> `np::pymin`/`pymax` (Python returns the FIRST on ties).
//!    `x ** 2` -> `x.powf(2.0)` (C pow, like Python); math.sqrt/sin/cos/atan2/exp/log -> f64 methods (libm).
//!    math.radians/degrees -> `np::radians/degrees`.
//! 6. REBOUND: w["sim"] is `V::Sim`. `sim.t` -> `self.sim_t(&w)`; `sim.N` -> `self.sim_n(&w)`;
//!    `sim.particles[k]` -> `self.part(&w, k)` (a LIVE view, V::P; `.pt()` reads a copy, `.pmut(|q| ..)` writes);
//!    `sim.add(...)` / `sim.remove(k)` / `sim.integrate(t)` / energy / angular_momentum -> helpers in helpers.rs.
//! 7. OUTPUT: print(..., file=sys.stderr) -> `self.eprint(text)` (exact same text). f-strings -> `format!` with
//!    `pyfmt::fmt(x, ".2f")` for every `{x:.2f}`-style spec, `pyfmt::repr_f(x)` for a bare float `{x}`, `v.pystr()`
//!    for a bare `{v}` of a V. time.monotonic() / time.time() -> `self.clock.monotonic()` / `self.clock.time()`.
//!    Paths: the generated `consts::NAME()` functions (they follow $HOME).
//! 8. EXCEPTIONS: `try/except OSError/ValueError` around file reads -> handle the Err; other try/except: mirror the
//!    condition explicitly. A Python crash (KeyError ...) is a panic with the same message.
//! 9. Module constants are in consts.rs (generated, UPPER names; ringbrain RB_*, losslog LL_*, gravskin GS_*,
//!    kepler KP_*). Names that change at run time are `Rb` fields: `self.STAR_LUM`, `self.RING_LOW` (knobs),
//!    `self._PLAYER` (state dicts) ... see rb.rs. A dict constant is a function: `TAG_OF()`.
#![allow(non_snake_case, clippy::too_many_arguments, clippy::needless_return, clippy::collapsible_if,
         clippy::collapsible_else_if, clippy::neg_cmp_op_on_partial_ord, clippy::nonminimal_bool)]

pub use rebound_sys as reb;
pub mod value;
pub mod pyfmt;
pub mod np;
pub mod nptanh;
pub mod consts;
pub mod rb;
pub mod helpers;
pub mod pickle;
pub mod npz;
pub mod sim;

pub use rb::{Api, Clock, Rb, RealClock};
pub use value::{Arr, V, V3};

/// os.path.expanduser("~" + rel)
pub fn home_path(rel: &str) -> String {
    let h = std::env::var("HOME").unwrap_or_else(|_| "/".into());
    format!("{}{}", h.trim_end_matches('/'), rel)
}
