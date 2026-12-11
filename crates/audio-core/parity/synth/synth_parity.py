"""synth_parity.py [synth-run] -- audio-core synth::uniforms_at vs shader-backdrop synth_clock.uniforms_at on 20000
random (count, origin, seed) + a dense walk through two cycles."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import synth_clock as SC
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../target-audio/release/synth-run")
rng = np.random.default_rng(3)
cases = [(float(rng.uniform(0, 4000)), float(rng.integers(0, 900)), int(rng.integers(0, 1 << 24))) for _ in range(20000)]
cases += [(k * 0.0625, 0.0, 7) for k in range(2 * 256 * 16)] + [(k * 0.25, 0.0, 12345) for k in range(6 * 256 * 4)]
got = subprocess.run([BIN], input="".join(f"{c!r} {o!r} {s}\n" for c, o, s in cases), capture_output=True, text=True, check=True).stdout.splitlines()
assert len(got) == len(cases)
worst = 0.0; names = 0
for (c, o, s), line in zip(cases, got):
    u = SC.uniforms_at(c, o, s); p = line.split()
    ref = [u["u_beat_count"], u["u_beat_phase"], u["u_beat_bpm"], u["u_kick"], u["u_drum_mid"], u["u_drum_high"], u["u_ms_source"],
           *u["u_ms_cur_a"], *u["u_ms_cur_b"], *u["u_ms_sec_a"], *u["u_ms_sec_b"], *u["u_ms_next_a"], *u["u_ms_next_b"],
           u["u_ms_change"], u["u_ms_change_age"], u["u_ms_next_in"], u["u_ms_drop_in"], u["u_ms_bar_phase"], u["u_ms_repeat"], u["u_ms_song_pos"]]
    worst = max(worst, max(abs(a - float(b)) for a, b in zip(ref, p[:-1]))); names += p[-1] != u["synth_section"]
print(f"synth clock: {len(cases)} cases, worst abs difference {worst:.3e}, section names differing {names}")
sys.exit(1 if worst > 1e-9 or names else 0)
