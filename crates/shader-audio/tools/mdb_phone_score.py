"""mdb_phone_score.py -- which envelope should the phone host put on JDSP's raw frames so that the SAME accent tuning
works as on the desktop? Phone-style frames of the MDB-Drums tracks (mdb_phone_rows.py) -> envelope (attack / release
ms, at 60 frames/s) -> per-band delay line-up -> the Rust accents (accents-run) -> F against the annotations (held-out
even tracks, +-50 ms; also at the best common time shift). Reference: the desktop rows at 60/s score .67 / .61 / .78."""
import os, subprocess, sys, tempfile
import numpy as np
W = os.path.expanduser("~/builds/amd/shader-backdrop-livefallback"); sys.path.insert(0, W); sys.path.insert(0, W + "/analysis/rework/livefallback")
import eval_fallback as E, band_filters as bf
BIN = os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release/accents-run")
D = os.path.expanduser("~/stems-work/audio-rust/mdb_phone_rows")
I = E.ids(); even = I[0::2]; refs = {i: E.ref_of(i) for i in I}; sh = np.round(bf.delays_s()[:108] * 60.0).astype(int)
NAME = {"Kick": "kick", "Snare": "snare", "Hats": "hats"}
def env(x, att, rel):
    if att is None: return x
    ca, cr = np.exp(-1 / (60 * att / 1000)), np.exp(-1 / (60 * rel / 1000)); s = np.zeros(108); out = np.empty_like(x)
    for k in range(len(x)):
        c = np.where(x[k] > s, ca, cr); s = c * s + (1 - c) * x[k]; out[k] = s
    return out
RAW = {i: np.load(f"{D}/{i}.npz")["raw"].astype(np.float64) for i in even}
for att, rel in ((None, None), (10, 25), (20, 25), (20, 60), (35, 45), (60, 70), (5, 120), (1, 200)):
    est = {d: {} for d in E.CLS}; dur = 0.0
    for i in even:
        e = env(RAW[i], att, rel); n = len(e) - sh.max(); c = np.stack([e[np.arange(n) + sh[b], b] for b in range(108)], 1); dur += n / 60.0
        with tempfile.NamedTemporaryFile(suffix=".f32") as f:
            c.astype("<f4").tofile(f.name); out = subprocess.run([BIN, f.name, "60"], capture_output=True, text=True, check=True).stdout
        ev = {d: [] for d in E.CLS}
        for l in out.splitlines(): d, t, _, _ = l.split(); ev[NAME[d]].append(float(t))
        for d in E.CLS: est[d][i] = np.array(ev[d])
    line = []
    for d in E.CLS:
        s0 = E.score(est[d], refs, even, E.CLS[d])
        best = max((E.score({i: est[d][i] + x for i in even}, refs, even, E.CLS[d])["F"], x) for x in np.arange(-0.05, 0.0501, 0.01))
        line.append(f"{d} F {s0['F']:.2f} P {s0['P']:.2f} R {s0['R']:.2f} {sum(len(est[d][i]) for i in even) / dur:.2f}/s (best shift {best[1] * 1000:+.0f} ms: {best[0]:.2f})")
    print(f"{'no envelope' if att is None else f'{att:3d} / {rel:3d} ms':12s} | " + " | ".join(line), flush=True)
