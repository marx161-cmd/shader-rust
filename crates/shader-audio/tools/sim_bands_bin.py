"""sim_bands_bin.py <tap recording .npy (tools/rec_tap.py)> <out bands.bin> [seconds] [pause_at pause_len]
A stand-in for JDSP's meter on comrade: plays a recorded desktop tap as a phone bands.bin v3 (60 frames/s, 32-frame
ring, linear RMS = the recorded levels turned back to linear, features = the recording's), in real time. Optional
pause: the seq stalls for pause_len s at pause_at s (playback stopped). For testing `shader-audio --phone`."""
import mmap, os, struct, sys, time
import numpy as np
a = np.load(sys.argv[1]); out = sys.argv[2]; dur = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
pause_at, pause_len = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (1e9, 0.0)
ts = a[:, 0]; lv = np.nan_to_num(a[:, 1:109]); feat = np.nan_to_num(a[:, 121:132])
slot = np.floor(ts * 60).astype(np.int64); u = np.unique(slot)
rows = np.stack([lv[slot == s].max(0) for s in u]); feats = np.stack([feat[slot == s][-1] for s in u])
lin = (10.0 ** (3.0 * (rows - 1.0))).astype("<f4"); lin[rows <= 0] = 0.0
RING = 32; size = 432 + 32 + RING * 432 + 432 + 44
with open(out, "wb") as f: f.write(bytes(size))
fd = os.open(out, os.O_RDWR); mm = mmap.mmap(fd, size)
struct.pack_into("<5I3f", mm, 432, 0x3242444A, 3, 0, RING, 108, 60.0, 48000.0, 0.0)
t0 = time.monotonic(); seq = 0; k = 0; paused = 0.0
while time.monotonic() - t0 < dur:
    el = time.monotonic() - t0
    if pause_at <= el < pause_at + pause_len:
        paused = el - pause_at; time.sleep(0.01); continue
    want = int((el - (pause_len if el >= pause_at + pause_len else 0.0)) * 60)
    while seq < want:
        seq += 1; r = lin[k % len(lin)]; k += 1
        mm[464 + (seq % RING) * 432:464 + (seq % RING) * 432 + 432] = r.tobytes(); mm[0:432] = r.tobytes()
        off = 464 + RING * 432; mm[off:off + 432] = rows[(k - 1) % len(rows)].astype("<f4").tobytes()
        mm[off + 432:off + 476] = feats[(k - 1) % len(feats)].astype("<f4").tobytes()
        struct.pack_into("<I", mm, 440, seq)
    time.sleep(0.004)
