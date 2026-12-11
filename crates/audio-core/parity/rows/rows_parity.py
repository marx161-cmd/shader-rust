"""rows_parity.py <dir with *.f32> [rows-run] -- audio-core LightSplit + HeldTone vs shader-backdrop
live_fallback.LiveFallback.step (rows 1..3, u_stem_bass / tonal, the tracker's resid feed) + held_tone.HeldTone, on
60 rows/s band rows (make them with ../beat/make_rows.py). The drums row is not compared (the accents differ by design)."""
import glob, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import held_tone, live_fallback as LF
held_tone.DEBUG_S = 0; held_tone.HeldTone._write = lambda self, msg: None
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../target-audio/release/rows-run")
worst = np.zeros(7); heldsum = 0.0
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.f32"))):
    rows = np.fromfile(p, "<f4").reshape(-1, 108)
    got = np.array([[float(x) for x in l.split()] for l in subprocess.run([BIN, p, "60"], capture_output=True, text=True, check=True).stdout.splitlines()])
    fb = LF.LiveFallback(108, use_cache=False); ht = held_tone.HeldTone(); ref = []
    for k, r in enumerate(rows):
        t = k / 60.0
        tex, sc, _ = fb.step(r, t, t)
        h = ht.update(tex[2], now=t)
        resid = np.maximum(r.astype(np.float64) - fb.h, 0.0).astype("f4")
        ref.append([sc["u_stem_bass"], sc["u_stem_tonal"], tex[2].astype(np.float64).sum(), tex[3].astype(np.float64).sum(),
                    resid.astype(np.float64).sum(), h["u_held"], h["u_held_pitch"]])
    ref = np.array(ref); worst = np.maximum(worst, np.abs(ref - got).max(0)); heldsum += (ref[:, 5] > 0.5).mean()
print("worst abs difference over all tracks:")
for n, w in zip(("u_stem_bass", "u_stem_tonal", "sum tonal row", "sum onset row", "sum resid row", "u_held", "u_held_pitch"), worst):
    print(f"  {n:14s} {w:.3e}")
print(f"held > 0.5 for {100 * heldsum / len(glob.glob(os.path.join(sys.argv[1], '*.f32'))):.1f} % of the time (mean over tracks)")
