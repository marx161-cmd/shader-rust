"""phone_input_check.py <phone recording .npy> [desktop tap recording .npy]
The phone's bands.bin as the Rust engine would see it (raw linear RMS -> level 0..1 over -60 dB, 60 rows/s) against
the phone's own COOKED frame (desktop semantics, enveloped) and, if given, a desktop tap recording (other music!):
level statistics, the flux the accent detectors see, accent rates / strengths, and the whole engine's summary."""
import os, subprocess, sys, tempfile
import numpy as np
R = os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release")
def lvl(lin): return np.clip((20 * np.log10(np.maximum(lin, 0) + 1e-9) + 60) / 60, 0, 1)
def accents(rows):
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        rows.astype("<f4").tofile(f.name)
        out = subprocess.run([f"{R}/accents-run", f.name, "60"], capture_output=True, text=True, check=True).stdout
        eng = subprocess.run([f"{R}/engine-run", f.name, "0", "0"], capture_output=True, text=True, check=True).stdout
    ev = {"Kick": [], "Snare": [], "Hats": []}
    for l in out.splitlines():
        d, t, fx, st = l.split(); ev[d].append(float(st))
    return ev, eng
def report(name, rows):
    dur = len(rows) / 60.0; ev, eng = accents(rows)
    fl = lambda lo, hi: np.percentile(np.maximum(np.diff(rows[:, lo:hi], axis=0), 0).sum(1), [50, 90, 99]).round(3)
    print(f"== {name}: {dur:.0f} s | level mean all {rows.mean():.3f} low(2..23) {rows[:, 2:24].mean():.3f} mid(30..47) {rows[:, 30:48].mean():.3f} high(100..107) {rows[:, 100:108].mean():.3f} | max {rows.max():.3f}")
    print(f"   flux p50/p90/p99: kick {fl(2, 24)} snare {fl(30, 48)} hats {fl(100, 108)}")
    print("   accents/s (median strength): " + ", ".join(f"{d.lower()} {len(v) / dur:.2f} ({np.median(v) if v else float('nan'):.2f})" for d, v in ev.items()))
    print("   engine: " + eng.splitlines()[1][:150])
a = np.load(sys.argv[1]); raw = a[:, 2:110]; cooked = a[:, 110:218]
report("PHONE raw ring -> level (what the phone host feeds)", lvl(raw))
report("PHONE cooked frame (enveloped, desktop semantics; latest value at each frame)", cooked)
if len(sys.argv) > 2:
    d = np.load(sys.argv[2]); ts = d[:, 0]; lv = np.nan_to_num(d[:, 1:109]); slot = np.floor(ts * 60).astype(np.int64)
    report("DESKTOP tap, max per 1/60 s (what the desktop host feeds; DIFFERENT music)", np.stack([lv[slot == s].max(0) for s in np.unique(slot)]))
