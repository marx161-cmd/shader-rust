"""mdb_phone_rows.py OUT [JOBS] -- MDB-Drums full mixes -> PHONE-style band frames: what JDSP's meter publishes in the
bands.bin ring. Same audio preparation and the same Butterworth bank as the desktop rows (shader-backdrop
analysis/rework/livefallback/mdb_rows.py), but RMS over exactly 800 samples (1/60 s at 48 kHz), no envelope, no delay
line-up. Writes OUT/<id>.npz: raw float32 (T, 108) levels 0..1 (-60 dB floor), rate 60."""
import os, subprocess, sys
import numpy as np
W = os.path.expanduser("~/builds/amd/shader-backdrop-livefallback"); LIVE = os.path.expanduser("~/builds/amd/shader-backdrop")
sys.path.insert(0, W); sys.path.insert(0, os.path.join(LIVE, "analysis/rework/drums"))
MDB = os.environ.get("MDB_DRUMS_DIR", "MDB Drums")   # the MDB Drums dataset

def job(args):
    i, out = args; dst = os.path.join(out, i + ".npz")
    if os.path.exists(dst): return i
    import soundfile as sf, hits as H, band_filters as bf
    from scipy.signal import sosfilt
    x, sr = sf.read(os.path.join(MDB, "audio/full_mix", i + "_MIX.wav"), dtype="float32", always_2d=True)
    gain = H.loudness_gain(x.T)[0]; mono = x.mean(axis=1).astype(np.float32)
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-ar", "48000", "-f", "f32le", "-"],
                       input=mono.tobytes(), capture_output=True, check=True)
    y = np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64) * 10.0 ** (gain / 20.0)
    n = len(y) // 800; raw = np.zeros((n, 108), np.float32)
    for b, sos in enumerate(bf.all_designs()[:108]):
        if sos is None: continue
        v = sosfilt(np.asarray(sos), y[:n * 800])
        raw[:, b] = np.clip((20.0 * np.log10(np.sqrt((v.reshape(n, 800) ** 2).mean(axis=1)) + 1e-9) + 60.0) / 60.0, 0.0, 1.0)
    np.savez(dst + ".tmp.npz", raw=raw, rate=60.0); os.replace(dst + ".tmp.npz", dst); return i

if __name__ == "__main__":
    import multiprocessing
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    ids = sorted(f[:-len("_class.txt")] for f in os.listdir(os.path.join(MDB, "annotations/class")))
    with multiprocessing.get_context("fork").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        for i in pool.imap_unordered(job, [(i, out) for i in ids]): print("done", i, flush=True)
