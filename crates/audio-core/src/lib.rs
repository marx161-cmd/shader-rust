//! audio-core: the live music analysis, one copy of the logic for the desktop and the phone.
//! Plan + decisions: shader-backdrop/AUDIO_RUST_HANDOFF.md (2026-11-22).
//!
//! Rules of this crate:
//! - pure: no file, socket or clock access; the host (crate shader-audio) feeds band rows with their times;
//! - 108 bands (A0..G#9), nominally 60 rows per second on both devices;
//! - every setting is in SECONDS, frame counts are derived from the row rate the host reports.
pub mod accents;
pub mod beat;
pub mod block;
pub mod clock;
pub mod engine;
pub mod filters;
pub mod held;
pub mod level;
pub mod music;
pub mod notes;
pub mod rows;
pub mod synth;

/// band taps that matter (the desktop's 10th octave, bands 108..119, is dropped by the host).
pub const N_BANDS: usize = 108;
/// rows per second both hosts deliver.
pub const NOMINAL_RATE_HZ: f64 = 60.0;
