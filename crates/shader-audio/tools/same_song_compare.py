"""same_song_compare.py <desktop tap .npy (rec_tap.py)> <phone bands .npy> -- the SAME song recorded on both devices
at the same time: line the two up (cross-correlation of the broadband level), then compare the level per octave and
the Rust accents (desktop rows = max per 1/60 s; phone rows = raw frames + the 20 / 25 ms envelope, as the hosts do)."""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop")); import band_filters as bf
BIN = os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release/accents-run")
d = np.load(sys.argv[1]); ts = d[:, 0]; lv = np.nan_to_num(d[:, 1:109]); slot = np.floor(ts * 60).astype(np.int64)
desk = np.stack([lv[slot == s].max(0) for s in np.unique(slot)])
a = np.load(sys.argv[2]); raw = a[:, 2:110]; x = np.clip((20 * np.log10(np.maximum(raw, 0) + 1e-9) + 60) / 60, 0, 1)
ca, cr = np.exp(-1 / (60 * 0.020)), np.exp(-1 / (60 * 0.025)); s = np.zeros(108); phone = np.empty_like(x)
for k in range(len(x)):
    c = np.where(x[k] > s, ca, cr); s = c * s + (1 - c) * x[k]; phone[k] = s
sh = np.round(bf.delays_s()[:108] * 60).astype(int)
comp = lambda r: np.stack([r[np.arange(len(r) - sh.max()) + sh[b], b] for b in range(108)], 1)
desk, phone = comp(desk), comp(phone)
# line up on the mid octaves' mean level
m1, m2 = desk[:, 24:84].mean(1), phone[:, 24:84].mean(1); m1 = m1 - m1.mean(); m2 = m2 - m2.mean()
best = max(((np.dot(m1[max(0, L):len(m1) + min(0, L)][:n], m2[max(0, -L):][:n]) / (np.linalg.norm(m1[max(0, L):][:n]) * np.linalg.norm(m2[max(0, -L):][:n]) + 1e-12), L)
            for L in range(-900, 901) for n in [min(len(m1) - max(0, L), len(m2) - max(0, -L)) - 1] if n > 600), key=lambda v: v[0])
r, L = best; D = desk[max(0, L):]; P = phone[max(0, -L):]; n = min(len(D), len(P)); D, P = D[:n], P[:n]
print(f"lined up: phone is {L / 60:+.2f} s against the desktop recording, correlation {r:.2f}, overlap {n / 60:.0f} s")
print("octave (from A0):        " + "  ".join(f"{o:5d}" for o in range(9)))
print("desktop mean level:      " + "  ".join(f"{D[:, o * 12:(o + 1) * 12].mean():5.3f}" for o in range(9)))
print("phone   mean level:      " + "  ".join(f"{P[:, o * 12:(o + 1) * 12].mean():5.3f}" for o in range(9)))
print("phone - desktop, dB:     " + "  ".join(f"{60 * (P[:, o * 12:(o + 1) * 12].mean() - D[:, o * 12:(o + 1) * 12].mean()):+5.1f}" for o in range(9)))
print("per-band correlation over time, by octave: " + "  ".join(f"{np.mean([np.corrcoef(D[:, b], P[:, b])[0, 1] for b in range(o * 12, o * 12 + 12) if D[:, b].std() > 1e-6 and P[:, b].std() > 1e-6] or [float('nan')]):.2f}" for o in range(9)))
def acc(rows):
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        rows.astype("<f4").tofile(f.name); out = subprocess.run([BIN, f.name, "60"], capture_output=True, text=True, check=True).stdout
    ev = {"Kick": [], "Snare": [], "Hats": []}
    for l in out.splitlines(): k, t, _, st = l.split(); ev[k].append((float(t), float(st)))
    return ev
import mir_eval
ed, ep = acc(D), acc(P)
for k in ed:
    td, tp = np.array([e[0] for e in ed[k]]), np.array([e[0] for e in ep[k]])
    m = len(mir_eval.util.match_events(td, tp, 0.05)) if len(td) and len(tp) else 0
    print(f"{k.lower():5s}: desktop {len(td) / (n / 60):.2f}/s (strength {np.median([e[1] for e in ed[k]]) if ed[k] else float('nan'):.2f}) | phone {len(tp) / (n / 60):.2f}/s "
          f"(strength {np.median([e[1] for e in ep[k]]) if ep[k] else float('nan'):.2f}) | same moment (+-50 ms): {m}")
