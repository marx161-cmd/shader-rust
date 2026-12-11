"""notes_parity.py <dir with *.f32> [notes-run] -- audio-core filters + notes vs shader-backdrop band_filters.py
(delays, leak matrix) and tools/clean_chain.py (the numpy replica of tonnetz_hexpins sim.comp's cleanup): every 4th
row of the 60 rows/s band rows, first half without drum weights, second half with made-up weights on the low bands."""
import glob, os, subprocess, sys, tempfile
import numpy as np
SB = os.path.expanduser("~/builds/amd/shader-backdrop"); sys.path.insert(0, SB); sys.path.insert(0, SB + "/tools")
import band_filters as BF, clean_chain as CC
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../target-audio/release/notes-run")
orders = BF.read_orders(); ostr = "".join(str(o) for o in orders)
got = [[float(x) for x in l.split()] for l in subprocess.run([BIN, "filters", ostr], capture_output=True, text=True, check=True).stdout.splitlines()]
d = np.abs(np.array(got[0]) - BF.delays_s(orders)[:108]).max(); lk = BF.leak_matrix(108, 12, orders)
print(f"filters (orders {orders}): delays worst difference {d * 1e3:.2e} ms (max delay {BF.delays_s(orders)[:108].max() * 1e3:.0f} ms), "
      f"leak matrix worst relative difference {np.abs(np.array(got[1:]) / np.maximum(lk, 1e-300) - 1)[lk > 1e-12].max():.2e}")
CC.use_filters("butter"); worst = 0.0; n = 0; lit = 0
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.f32")))[:8]:
    rows = np.fromfile(p, "<f4").reshape(-1, 108)[::4][:300].astype(np.float64); ch = CC.Chain(); rng = np.random.default_rng(len(rows))
    inp, ref = [], []
    for k, r in enumerate(rows):
        w = None
        if k >= len(rows) // 2:
            w = np.zeros(108); w[:28] = rng.uniform(0, 1) * (rng.uniform(0, 1, 28) > 0.3)
        ref.append(CC.to_nd(ch.step(r, 4 / 60.0, w))); inp.append(np.concatenate([r, w if w is not None else -np.ones(108)]))
    with tempfile.NamedTemporaryFile(suffix=".f64") as f:
        np.array(inp, "<f8").tofile(f.name)
        got = np.array([[float(x) for x in l.split()][:108] for l in subprocess.run([BIN, "clean", ostr, f.name], capture_output=True, text=True, check=True).stdout.splitlines()])
    ref = np.array(ref); worst = max(worst, np.abs(ref - got).max()); n += len(ref); lit += (ref > 0.05).sum()
print(f"note cleanup: {n} rows, worst difference {worst:.3e} (levels 0..1); {lit / n:.1f} notes lit per row on average")
sys.exit(1 if worst > 1e-5 else 0)
