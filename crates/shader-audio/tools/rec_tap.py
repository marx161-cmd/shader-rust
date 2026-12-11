import os, sys, time, numpy as np
sys.path.insert(0, os.environ.get("SHADER_BACKDROP_DIR", os.path.expanduser("~/audio-reactive-shaders")))
import shared_bands
r = shared_bands.BandsReader(); out = []; last = None; t0 = time.monotonic(); dur = float(sys.argv[2])
while time.monotonic() - t0 < dur:
    f = r.read()
    if f is not None and f["timestamp"] != last:
        last = f["timestamp"]; out.append([f["timestamp"], *f["bands"], *[f[k] for k in shared_bands._META_FIELDS]])
    time.sleep(0.0008)
a = np.array(out); np.save(sys.argv[1], a)
d = np.diff(a[:, 0]); print(f"{len(a)} frames in {dur:.0f} s = {len(a) / dur:.1f}/s, frame gap median {np.median(d) * 1e3:.2f} ms max {d.max() * 1e3:.1f} ms, rms mean {a[:, 121].mean():.2f}")
