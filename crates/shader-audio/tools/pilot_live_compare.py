"""pilot_live_compare.py [seconds] -- what the pilot's live-accent hits would be from the Rust audio block (accent
ring, kick + snare, rule = pilot-core live.rs BlockRule) next to its OLD rule (the renderer tap's `onset` rising 0.08
above its 1 s average, 0.28 s gap, pilot-core ShmRule), on the music playing now. Both in heard time. Read-only."""
import math, os, sys, time
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import shared_analysis, shared_bands
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
def delay_s():
    for l in open(os.path.expanduser("~/.config/oppo-av-sync.env")):
        if l.startswith("VIDEO_DELAY_MS="): return float(l.split("=")[1]) / 1000.0
    return 0.0
D = delay_s(); r = shared_analysis.AnalysisReader(); bands = shared_bands.BandsReader()
new, old = [], []; seen = None; last_new = -9.0; base = None; last_old = -9.0; ts_prev = None; last_gen_ts = None; t0 = time.monotonic(); raw = [0, 0, 0]
while time.monotonic() - t0 < dur:
    b = r.read()
    if b is not None:
        n = int(b["accent_seq"])
        if seen is None or n - seen > 16: seen = n
        while seen != n:
            i = seen % 16; d = int(b["accent_drum"][i]); t = float(b["accent_t"][i]); s = float(b["accent_strength"][i]); seen += 1; raw[d] += 1
            if d > 1: continue
            w = 0.5 * (1.0, 0.9)[d] * min(max(s, 0.0), 1.0)
            if t - last_new > 0.28: last_new = t; new.append([t, w])
            elif new and abs(t - new[-1][0]) < 4 / 60: new[-1][1] = max(new[-1][1], w)
    f = bands.read()
    if f is not None and f["timestamp"] != last_gen_ts:
        last_gen_ts = ts = f["timestamp"]; lvl = f["onset"]
        dt = 1 / 60 if ts_prev is None else min(max(ts - ts_prev, 1e-3), 0.25); ts_prev = ts
        a = math.exp(-dt / 1.0); base = lvl if base is None else a * base + (1 - a) * lvl; ex = lvl - base; t = ts + D
        if ex > 0.08 and t - last_old > 0.28: last_old = t; old.append([t, ex])
        elif old and t - old[-1][0] < 4 / 60: old[-1][1] = max(old[-1][1], ex)
    time.sleep(0.002)
import numpy as np
def med(x): return float(np.median([h[1] for h in x])) if x else float("nan")
m = 0; j = 0
for t, _ in new:
    while j < len(old) and old[j][0] < t - 0.1: j += 1
    if j < len(old) and abs(old[j][0] - t) <= 0.1: m += 1; j += 1
now = time.monotonic(); ahead = [h[0] - now for h in new[-3:]]
print(f"{dur:.0f} s | block accents seen: kick {raw[0]}, snare {raw[1]}, hats {raw[2]}")
print(f"NEW (block, kick+snare): {len(new) / dur:.2f} hits/s, median weight {med(new):.2f} | OLD (onset rule): {len(old) / dur:.2f} hits/s, median weight {med(old):.2f} | within 100 ms of each other: {m}")
print(f"newest block hits are heard at now{ahead[-1]:+.2f} s (positive = known before they are heard)" if ahead else "no hits")
