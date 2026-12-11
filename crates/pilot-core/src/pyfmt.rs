//! Python f-string float formatting ({x:.Nf}): Rust's {:.N} matches it except NaN.
pub fn f(x: f64, p: usize) -> String {
    if x.is_nan() { "nan".into() } else { format!("{:.*}", p, x) }
}
