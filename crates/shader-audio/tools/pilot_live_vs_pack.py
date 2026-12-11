"""pilot_live_vs_pack.py [seconds] -- "what would the pilot get if this song had NO pack?" measured while it has one:
the live hits (from the audio block's accent ring = the new source, and from the old onset rule) against the playing
song's analysed kick + snare hits (its pack), all placed on the song's own time line. Read-only; needs a song with a
pack playing on the desktop and shader-audio --song-layer."""
import math, os, re, sys, time
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import numpy as np, shared_analysis, shared_bands
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
D = next(float(l.split("=")[1]) / 1000 for l in open(os.path.expanduser("~/.config/oppo-av-sync.env")) if l.startswith("VIDEO_DELAY_MS="))
log = open(os.path.expanduser("~/.cache/shader-backdrop/shader-audio.log")).read()
pack = re.findall(r"song \S+ -> (.*\.npz) \(analysed hits", log)[-1]
z = np.load(pack); GAP = 0.28
cand = sorted([(float(t), 1.0 * min(max(float(a) / 0.8, 0.3), 1.0)) for t, a, *_ in z["drum_kick"]] + [(float(t), 0.9 * min(max(float(a) / 0.8, 0.3), 1.0)) for t, a, *_ in z["drum_snare"]], key=lambda x: -x[1])
ref = []
for t, w in cand:                                    # strongest first, none within the gap (the pilot's v2 rule)
    if all(abs(t - r) >= GAP for r in ref): ref.append(t)
ref = np.sort(ref)
r = shared_analysis.AnalysisReader(); bands = shared_bands.BandsReader()
new, old = [], []; seen = None; last_new = -9.0; base = None; last_old = -9.0; ts_prev = None; lg = None; t0 = time.monotonic(); anchor = []
while time.monotonic() - t0 < dur:
    b = r.read()
    if b is not None:
        sp = float(b["u_ms_song_pos"]); tw = float(b["t_write_ns"]) / 1e9
        if sp >= 0: anchor.append(sp - tw)             # song time = heard monotonic time + this
        n = int(b["accent_seq"])
        if seen is None or n - seen > 16: seen = n
        while seen != n:
            i = seen % 16; d = int(b["accent_drum"][i]); t = float(b["accent_t"][i]); s = float(b["accent_strength"][i]); seen += 1
            if d > 1: continue
            if t - last_new > GAP: last_new = t; new.append(t)
    f = bands.read()
    if f is not None and f["timestamp"] != lg:
        lg = ts = f["timestamp"]; lvl = f["onset"]; dt = 1 / 60 if ts_prev is None else min(max(ts - ts_prev, 1e-3), 0.25); ts_prev = ts
        a = math.exp(-dt); base = lvl if base is None else a * base + (1 - a) * lvl; t = ts + D
        if lvl - base > 0.08 and t - last_old > GAP: last_old = t; old.append(t)
    time.sleep(0.002)
if len(anchor) < 100: sys.exit("no song position in the block (is a song with a pack playing, and the song layer on?)")
off = float(np.median(anchor)); lo, hi = time.monotonic() - dur + off, time.monotonic() + off
rr = ref[(ref >= lo + 1) & (ref <= hi - 1)]
def score(hits, name):
    h = np.array([t + off for t in hits]); h = h[(h >= lo + 1) & (h <= hi - 1)]; best = (0, 0, 0, 0)
    for sh in np.arange(-0.15, 0.151, 0.01):
        i = j = m = 0; hh = h + sh
        while i < len(rr) and j < len(hh):
            d = hh[j] - rr[i]
            if abs(d) <= 0.07: m += 1; i += 1; j += 1
            elif d < 0: j += 1
            else: i += 1
        p, rc = m / max(len(hh), 1), m / max(len(rr), 1); f = 2 * p * rc / max(p + rc, 1e-9)
        if f > best[0]: best = (f, p, rc, sh)
    print(f"{name:28s} {len(h) / (dur - 2):.2f} hits/s | vs the pack's {len(rr) / (dur - 2):.2f}/s: P {best[1]:.2f} R {best[2]:.2f} F {best[0]:.2f} (at a constant shift of {best[3] * 1000:+.0f} ms)")
print(os.path.basename(pack), f"| song time {lo:.0f}..{hi:.0f} s")
score(new, "NEW (block accents)"); score(old, "OLD (onset rule)")
