"""phone_vs_file.py <phone recording .npy (phone_rec.py: seq, boottime, 108 raw)> <audio file> <song position s at
the first frame, or the word search = look through the whole file> [use only the first N s] -- is the phone's band data different from what its meter WOULD publish for the clean file?
The file -> mono 48 kHz -> the same Butterworth bank -> RMS per 800 samples (= JDSP's raw frames, no audio shaping)
is lined up with the recording (level correlation) and compared: level per octave, how much each band moves from
frame to frame, and the Rust kick accents (60 / 70 ms envelope) against the song's analysed hits if it has them."""
import hashlib, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop")); import band_filters as bf
from scipy.signal import sosfilt
BIN = os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release/accents-run")
a = np.load(sys.argv[1]); path = sys.argv[2]; search = sys.argv[3] == 'search'; pos = 0.0 if search else float(sys.argv[3])
if len(sys.argv) > 4: a = a[:int(float(sys.argv[4]) * 60)]     # only the first N seconds (the song ended inside the recording)
dur = len(a) / 60.0
lvl = lambda lin: np.clip((20 * np.log10(np.maximum(lin, 0) + 1e-9) + 60) / 60, 0, 1)
real = lvl(a[:, 2:110])
t0 = max(pos - 8.0, 0.0)
pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0}", "-t", "100000" if search else f"{dur + 16}", "-i", path, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
y = np.frombuffer(pcm, np.float32).astype(np.float64); n = len(y) // 800; sim_lin = np.zeros((n, 108))
for b, sos in enumerate(bf.all_designs()[:108]):
    if sos is not None: sim_lin[:, b] = np.sqrt((sosfilt(np.asarray(sos), y[:n * 800]).reshape(n, 800) ** 2).mean(1))
# line up + find the playback gain (dB) on the mid bands
m2 = real[:, 24:84].mean(1); m2 = m2 - m2.mean(); best = (-2, 0)
s0 = lvl(sim_lin)[:, 24:84].mean(1)
for L in range(0, n - len(real)):
    m1 = s0[L:L + len(real)]; m1 = m1 - m1.mean(); r = float(np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2) + 1e-12))
    if r > best[0]: best = (r, L)
r, L = best; lin = sim_lin[L:L + len(real)]
g = np.median(20 * np.log10(np.maximum(a[:, 2:110][:, 24:84], 1e-7)) - 20 * np.log10(np.maximum(lin[:, 24:84], 1e-7)))
sim = lvl(lin * 10 ** (g / 20))
print(f"lined up: file position {t0 + L / 60:.2f} s (media session said {pos:.2f}), correlation {r:.3f}, phone playback gain vs the file {g:+.1f} dB")
oc = lambda x, f: "  ".join(f"{f(x[:, o * 12:(o + 1) * 12]):6.3f}" for o in range(9))
print("octave from A0:                      " + "  ".join(f"{o:6d}" for o in range(9)))
print("level, clean file (no shaping):      " + oc(sim, np.mean)); print("level, the phone's real frames:      " + oc(real, np.mean))
print("real - file, dB:                     " + "  ".join(f"{60 * (real[:, o * 12:(o + 1) * 12].mean() - sim[:, o * 12:(o + 1) * 12].mean()):+6.1f}" for o in range(9)))
mv = lambda x: np.abs(np.diff(x, axis=0)).mean()
print("frame-to-frame movement, clean file: " + oc(sim, mv)); print("frame-to-frame movement, real phone: " + oc(real, mv))
print("band-by-band correlation real/file:  " + "  ".join(f"{np.mean([np.corrcoef(sim[:, b], real[:, b])[0, 1] for b in range(o * 12, o * 12 + 12) if sim[:, b].std() > 1e-6 and real[:, b].std() > 1e-6] or [np.nan]):6.2f}" for o in range(9)))
sh = np.round(bf.delays_s()[:108] * 60).astype(int)
def kicks(x, att=60, rel=70):
    ca, cr = np.exp(-1 / (60 * att / 1000)), np.exp(-1 / (60 * rel / 1000)); s = np.zeros(108); e = np.empty_like(x)
    for k in range(len(x)):
        c = np.where(x[k] > s, ca, cr); s = c * s + (1 - c) * x[k]; e[k] = s
    c = np.stack([e[np.arange(len(e) - sh.max()) + sh[b], b] for b in range(108)], 1)
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        c.astype("<f4").tofile(f.name); out = subprocess.run([BIN, f.name, "60"], capture_output=True, text=True, check=True).stdout
    return np.array([float(l.split()[1]) for l in out.splitlines() if l.startswith("Kick")])
import mir_eval
ks, kr = kicks(sim), kicks(real); m = len(mir_eval.util.match_events(ks, kr, 0.05)) if len(ks) and len(kr) else 0
print(f"kick accents (60 / 70 ms envelope): clean file {len(ks) / dur:.2f}/s, real phone {len(kr) / dur:.2f}/s, at the same moment {m}")
hp = os.path.expanduser(f"~/stems-work/derived/{hashlib.sha1(os.path.realpath(path).encode()).hexdigest()[:16]}/drum_hits.npz")
if os.path.exists(hp):
    ref = np.load(hp)["kick"][:, 0]; off = t0 + L / 60
    for name, t in (("clean file", ks), ("real phone", kr)):
        o = max(np.arange(off - 0.1, off + 0.1, 0.005), key=lambda v: len(mir_eval.util.match_events(ref, t + v, 0.05)))
        rr = ref[(ref >= o + 0.5) & (ref <= o + dur - 0.5)]; k = len(mir_eval.util.match_events(rr, t + o, 0.05)) if len(rr) and len(t) else 0
        p, rc = k / max(len(t), 1), k / max(len(rr), 1); print(f"  {name} vs the song's analysed kicks ({len(rr)}): P {p:.2f} R {rc:.2f} F {2 * p * rc / max(p + rc, 1e-9):.2f}")
else: print("  (no cached hits for this song)")
