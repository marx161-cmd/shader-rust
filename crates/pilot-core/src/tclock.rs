//! time sources: real (CLOCK_MONOTONIC / wall / CLOCK_BOOTTIME) or the parity harness' fake clock.
use std::sync::atomic::{AtomicU64, Ordering};

static FAKE: AtomicU64 = AtomicU64::new(u64::MAX);
pub const FAKE_WALL0: f64 = 1.79e9;
pub const FAKE_BOOT0: f64 = 5000.0;

pub fn set_fake(now: f64) {
    FAKE.store(now.to_bits(), Ordering::SeqCst);
}

/// back to the real clocks (parity harness teardown).
pub fn clear_fake() {
    FAKE.store(u64::MAX, Ordering::SeqCst);
}

fn fake() -> Option<f64> {
    let b = FAKE.load(Ordering::SeqCst);
    if b == u64::MAX { None } else { Some(f64::from_bits(b)) }
}

pub fn is_fake() -> bool {
    fake().is_some()
}

fn gettime(clk: libc::clockid_t) -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(clk, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

pub fn mono() -> f64 {
    fake().unwrap_or_else(|| gettime(libc::CLOCK_MONOTONIC))
}

pub fn wall() -> f64 {
    match fake() {
        Some(t) => FAKE_WALL0 + t,
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
    }
}

pub fn boot_s() -> f64 {
    match fake() {
        Some(t) => FAKE_BOOT0 + t,
        None => gettime(libc::CLOCK_BOOTTIME),
    }
}

pub fn sleep(s: f64) {
    if s > 0.0 && !is_fake() {
        std::thread::sleep(std::time::Duration::from_secs_f64(s));
    }
}
