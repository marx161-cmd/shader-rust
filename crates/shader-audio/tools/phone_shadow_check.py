"""phone_shadow_check.py [seconds] -- (Termux, on the Pixel) start ~/shader-audio/shader-audio with a TEST output and
socket, say hello once a second, sample its block, report rate / values / CPU, then stop it. Touches nothing the
wallpaper reads."""
import os, signal, subprocess, sys, time
H = os.path.expanduser("~"); sys.path.insert(0, H + "/shader-audio"); import shared_analysis
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
out, sock = H + "/.shader/analysis_test.bin", os.environ["PREFIX"] + "/tmp/shader-audio-test.sock"
for f in (out, out + ".layout.json"):
    if os.path.exists(f): os.remove(f)
p = subprocess.Popen([H + "/shader-audio/shader-audio", "--out", out, "--sock", sock] + sys.argv[2:], stderr=subprocess.PIPE, text=True)
time.sleep(1.0); r = shared_analysis.AnalysisReader(out, sock); tick = os.sysconf("SC_CLK_TCK")
cpu = lambda: sum(int(x) for x in open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()[11:13]) / tick
t0 = time.time(); c0 = cpu(); last = None; prev = 0.0; rises = 0; n = 0; nh = 0; first = None
while time.time() - t0 < dur:
    if time.time() - t0 > nh: r.send("hello"); nh += 1
    b = r.read()
    if b is not None and int(b["seq"]) != last:
        last = int(b["seq"]); n += 1; first = first or (last, time.time()); end = (last, time.time()); k = float(b["u_kick"]); rises += prev < 0.3 <= k; prev = k
        if n % 300 == 0:
            i = r.info(b)
            print(f"t {time.time() - t0:4.1f} bpm {float(b['u_beat_bpm']):6.1f} conf {float(b['u_beat_conf']):.2f} src {i['beat_source']:.0f} mode {i['mode']:.0f} "
                  f"rms {float(b['u_rms']):.2f} bands max {float(b['bands'].max()):.2f} stems d/b/t {float(b['u_stem_drums']):.2f}/{float(b['u_stem_bass']):.2f}/"
                  f"{float(b['u_stem_tonal']):.2f} held {float(b['u_held']):.2f} score {i['music_score']:.2f} delay {i['delay_s']:.3f}", flush=True)
    time.sleep(0.004)
print(f"host writes {(end[0] - first[0]) / 2 / (end[1] - first[1]):.1f} blocks/s (this reader caught {n / dur:.1f}/s) | kick rises {rises / dur:.2f}/s | host CPU {100 * (cpu() - c0) / dur:.2f} % of a core | "
      f"RSS {int(open(f'/proc/{p.pid}/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e6:.1f} MB")
p.send_signal(signal.SIGTERM); time.sleep(0.3); print(p.stderr.read()[:600])
for f in (out, out + ".layout.json", sock):
    if os.path.exists(f): os.remove(f)
