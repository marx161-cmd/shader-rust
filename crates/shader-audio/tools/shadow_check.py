import json, mmap, os, socket, struct, subprocess, sys, time
BIN, OUT, SOCK = sys.argv[1], sys.argv[2], sys.argv[3]
L = json.loads(subprocess.run([BIN, "--layout"], capture_output=True, text=True, check=True).stdout)
F = {f["name"]: f for f in L["fields"]}; C = {"u32": "I", "i64": "q", "f64": "d", "f32": "f"}
def read(mm):
    for _ in range(50):
        raw = bytes(mm[:L["size"]]); g = struct.unpack_from("<I", raw, 8)[0]
        if g % 2 == 0 and g == struct.unpack_from("<I", mm, 8)[0]:
            return {n: struct.unpack_from(f"<{f['count']}{C[f['type']]}", raw, f["offset"]) for n, f in F.items()}
    return None
t0 = time.time()
while not os.path.exists(OUT) or os.path.getsize(OUT) < L["size"]:
    time.sleep(0.1); assert time.time() - t0 < 5
mm = mmap.mmap(os.open(OUT, os.O_RDONLY), L["size"], prot=mmap.PROT_READ)
pid = int(sys.argv[4]); tick = os.sysconf("SC_CLK_TCK")
cpu = lambda: sum(int(x) for x in open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[11:13]) / tick
time.sleep(3); c0, w0 = cpu(), time.time(); seqs = []; rows = []
for k in range(22 * 20):
    b = read(mm); time.sleep(0.05)
    if b: seqs.append(b["seq"][0]); rows.append(b)
    if k % 80 == 0 and b:
        try: ms = json.load(open(os.path.expanduser("~/.cache/shader-backdrop/music_state.json")))
        except Exception: ms = {}
        print(f"t {time.time() - t0:5.1f} | rust bpm {b['u_beat_bpm'][0]:6.1f} conf {b['u_beat_conf'][0]:.2f} src {b['beat_source'][0]:.0f} mode {b['mode'][0]:.0f} kick {b['u_kick'][0]:.2f} "
              f"held {b['u_held'][0]:.2f} stem b/t {b['u_stem_bass'][0]:.2f}/{b['u_stem_tonal'][0]:.2f} rms {b['u_rms'][0]:.2f} score {b['music_score'][0]:.2f} delay {b['delay_s'][0]:.3f} clean lit {sum(v > 0.05 for v in b['clean'])}"
              f" || python bpm {ms.get('u_beat_bpm', float('nan')):.1f} mode {ms.get('mode')} score {ms.get('music_score', float('nan')):.2f} key {str(ms.get('key'))[:28]}", flush=True)
c1, w1 = cpu(), time.time()
print(f"host CPU {100 * (c1 - c0) / (w1 - w0):.2f} % of a core | block writes {(seqs[-1] - seqs[0]) / 2 / (w1 - w0):.1f} per s | kick rises {sum(1 for a, b in zip(rows, rows[1:]) if a['u_kick'][0] < 0.3 <= b['u_kick'][0]) / (w1 - w0):.2f}/s (sampled at 20/s)")
# tap tempo over the socket: 5 taps at 500 ms
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); now = time.monotonic_ns()
s.sendto(("taps " + " ".join(str(now - (4 - i) * 500_000_000) for i in range(5))).encode(), SOCK); time.sleep(4)
b = read(mm); print(f"after 5 taps at 120 BPM: tap_bpm {b['tap_bpm'][0]:.1f} source {b['beat_source'][0]:.0f} bpm {b['u_beat_bpm'][0]:.1f}")
s.sendto(b"tap_off", SOCK); time.sleep(0.5); b = read(mm); print(f"after tap_off: tap_bpm {b['tap_bpm'][0]:.1f} source {b['beat_source'][0]:.0f}")
