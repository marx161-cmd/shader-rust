import os, subprocess, sys, tempfile, numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import band_filters, live_fallback as LF
a = np.load(sys.argv[1]); ts = a[:, 0]; bands = np.nan_to_num(a[:, 1:121]); rate = (len(a) - 1) / (ts[-1] - ts[0]); dur = ts[-1] - ts[0]
sh = np.round(band_filters.delays_s() * rate).astype(int); n = len(a) - sh.max()
comp = np.stack([bands[np.arange(n) + sh[b], b] for b in range(120)], 1)          # the renderer's delay line-up
print(f"tap: {rate:.1f} frames/s, {dur:.0f} s")
# Python as live today: AccentStream at the tap rate, 187.5 tuning
py = {}
for d, p in LF.ACCENTS.items():
    s = LF.AccentStream(d, p, rate); ev = []
    for k in range(n): ev += [e[0] for e in s.feed(comp[k], ts[k])]
    py[d] = np.array(ev)
# Rust accents: comp rows thinned to 60/s by max per slot (what shader-audio's host + engine do)
slot = np.floor(ts[:n] * 60).astype(np.int64); u = np.unique(slot)
rows60 = np.stack([comp[slot == s, :108].max(0) for s in u]).astype("<f4")
BIN = os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release/accents-run")
with tempfile.NamedTemporaryFile(suffix=".f32") as f:
    rows60.tofile(f.name); out = subprocess.run([BIN, f.name, "60"], capture_output=True, text=True, check=True).stdout
rs = {"kick": [], "snare": [], "hats": []}
for l in out.splitlines():
    d, t, fx, st = l.split(); rs[d.lower()].append((float(t) + u[0] / 60.0, float(fx), float(st)))
import mir_eval
for d in LF.ACCENTS:
    r = np.array([x[0] for x in rs[d]]); m = len(mir_eval.util.match_events(py[d], r, 0.05)) if len(r) and len(py[d]) else 0
    print(f"{d:5s}: python (187/s tuning) {len(py[d]) / dur:.2f}/s | rust (60/s tuning) {len(r) / dur:.2f}/s | matched within 50 ms: {m} "
          f"| rust strength median {np.median([x[2] for x in rs[d]]) if rs[d] else float('nan'):.2f}")
lo = comp[:, 2:24]; print(f"low bands 2..23: level mean {lo.mean():.3f} max {lo.max():.3f}; per-60/s-row flux sum p50/p90/p99 "
      f"{np.percentile(np.maximum(np.diff(rows60[:, 2:24], axis=0), 0).sum(1), [50, 90, 99]).round(3)} (kick floor = {0.02 * 22:.2f})")
