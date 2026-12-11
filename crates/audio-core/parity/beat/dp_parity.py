"""dp_parity.py [dp-run] -- audio-core dp_beat_track vs shader-backdrop beat_track.dp_beat_track: the kick-band onset
function of the MDB-Drums rows (60 rows/s) in look-ahead sized windows (2.8 s) and whole tracks, several periods."""
import glob, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import beat_track
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../target-audio/release/dp-run")
rng = np.random.default_rng(7); n = bad = 0
for p in sorted(glob.glob(os.path.expanduser("~/stems-work/livefallback/rows/*.npz"))):
    z = np.load(p); rows = z["rows"][::3, 4:28].astype(np.float64)
    odf = np.maximum(np.diff(rows, axis=0, prepend=rows[:1]), 0.0).sum(1)
    cases = [(odf, per) for per in (20.0, 31.25, 34.1)]
    for _ in range(12):
        a = int(rng.integers(0, max(1, len(odf) - 175))); cases.append((odf[a:a + 175], float(rng.uniform(17.0, 75.0))))
    for o, per in cases:
        with tempfile.NamedTemporaryFile(suffix=".f64") as f:
            o.astype("<f8").tofile(f.name)
            got = [int(x) for x in subprocess.run([BIN, f.name, repr(per)], capture_output=True, text=True, check=True).stdout.split()]
        n += 1; bad += got != beat_track.dp_beat_track(o, per).tolist()
print(f"dp_beat_track: {n} cases, {bad} differ")
sys.exit(1 if bad else 0)
