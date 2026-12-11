//! numpy reductions the driver uses on 3-vectors. The desktop numpy (scipy-openblas, Haswell kernel) computes
//! np.dot / np.linalg.norm of 1-D float64 as an FMA chain fma(z, z', fma(y, y', x x')) (measured on comrade, 0 / 20000
//! mismatches); the phone port used plain left-to-right sums. One switch per process: off (phone, bit-identical with the
//! phone build before the shared core) / on (desktop module).
use std::sync::atomic::{AtomicBool, Ordering};

static BLAS_FMA: AtomicBool = AtomicBool::new(false);

pub fn set_blas_fma(on: bool) {
    BLAS_FMA.store(on, Ordering::Relaxed);
}

pub fn blas_fma() -> bool {
    BLAS_FMA.load(Ordering::Relaxed)
}

/// np.dot(a, b) of two float64 3-vectors.
#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    if blas_fma() {
        a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
    } else {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
}

/// np.linalg.norm(a) of a float64 3-vector.
#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
