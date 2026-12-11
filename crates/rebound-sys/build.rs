// Builds the vendored REBOUND 5.2.2 C sources the way its setup.py does (-O3 -std=c99 -D_GNU_SOURCE
// -fstrict-aliasing; no SERVER / OPENGL / MPI / AVX512), plus shim.c. Default FP contraction on purpose: the Python
// packages it must match were built the same way (gcc x86-64: no FMA; Termux clang aarch64: contract=on).
// REBOUND_FFP_CONTRACT=off|on|fast overrides (parity experiments).
use std::path::PathBuf;
fn main() {
    let src = PathBuf::from("vendor/rebound-5.2.2/src");
    let mut b = cc::Build::new();
    b.include(&src).flag("-std=c99").flag("-fstrict-aliasing").flag_if_supported("-Wno-unreachable-code")
        .flag_if_supported("-Wno-unknown-pragmas").define("_GNU_SOURCE", None)
        .define("GITHASH", "b06e3fcd9e50e2d9674f6f859ecd311091dd48b0").opt_level(3).warnings(false);
    if let Ok(c) = std::env::var("REBOUND_FFP_CONTRACT") { b.flag(&format!("-ffp-contract={c}")); }
    println!("cargo:rerun-if-env-changed=REBOUND_FFP_CONTRACT");
    let mut files: Vec<_> = std::fs::read_dir(&src).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "c").unwrap_or(false)).collect();
    files.sort();
    for f in &files { b.file(f); println!("cargo:rerun-if-changed={}", f.display()); }
    let target = std::env::var("TARGET").unwrap();
    if target.starts_with("x86_64") {   // setup.py assembles the AVX512 WHFast kernels on x86-64 (never used here)
        b.file(src.join("integrator_whfast512.s"));
    }
    b.file("shim.c");
    println!("cargo:rerun-if-changed=shim.c");
    b.compile("rebound");
    if !target.contains("android") { println!("cargo:rustc-link-lib=m"); }
}
