"""music_parity.py <dir with *.f32> [music-run] -- audio-core music::MusicState vs shader-backdrop
music_state.MusicState (no now-playing: the live path) on 60 rows/s band rows, with made-up but identical meta
features, drum weights and beat inputs, a silent stretch and an idle stretch (synthetic clock) in the middle."""
import glob, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/builds/amd/shader-backdrop"))
import live_fallback as LF, music_state as MS
MS.MusicState._dumped = lambda self, out, t: out
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../target-audio/release/music-run")
worst = 0.0; nrows = changes = synth = 0; f32 = lambda a: np.asarray(a, "f4").astype(np.float64)
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.f32"))):
    rows = np.fromfile(p, "<f4").reshape(-1, 108); n = len(rows)
    fb = LF.LiveFallback(108, use_cache=False); ms = MS.MusicState(108); rng = np.random.default_rng(len(rows))
    inp, ref = [], []; t = 100.0; count = 0.0
    for k, r in enumerate(rows):
        t += 1 / 60.0
        if n // 2 <= k < n // 2 + 900:                      # 15 s with no audio at all
            u = ms.idle(t); inp.append(np.concatenate([np.zeros(216), [-t], np.zeros(10)]))
            if u is None: ref.append([-9.0])
            else:
                synth += 1
                ref.append([u["u_beat_count"], ms.music_score, 1.0, u["u_ms_source"], *u["u_ms_cur_a"], *u["u_ms_cur_b"], *u["u_ms_sec_a"],
                            *u["u_ms_sec_b"], u["u_ms_change"], u["u_ms_change_age"], u["u_ms_bar_phase"]])
            continue
        quiet = n // 4 <= k < n // 4 + 150                   # 2.5 s of silence
        bands = f32(np.zeros(108) if quiet else r)
        tex, _, _ = fb.step(bands, t, t); tonal = f32(tex[2])
        lin = 10 ** (3 * (bands - 1)); tot = lin.sum() + 1e-9
        rms = 0.0 if quiet else float(np.clip(bands.max() * 0.9, 0, 1)); sub = float(bands[:12].max()) * 0.8; bass = float(bands[12:28].max()) * 0.8
        cen = float((lin * 27.5 * 2 ** (np.arange(108) / 12)).sum() / tot / 28160.0); onset = float(tex[3].mean())
        dr = [float(np.clip(tex[3][a:b].mean() * 4 + rng.uniform(0, .1), 0, 1)) for a, b in ((2, 24), (30, 48), (100, 108))]
        conf = float(np.clip(0.5 + 0.5 * np.sin(k / 200.0), 0, 1)); count += (1 / 60.0) * 2.0
        sc = {"u_kick": dr[0], "u_drum_mid": dr[1], "u_drum_high": dr[2], "u_beat_conf": conf, "u_beat_count": count}
        u = ms.update({"rms": rms, "sub": sub, "bass": bass, "centroid": cen, "onset": onset, "bands": bands.tolist()}, tonal, sc, t)
        inp.append(np.concatenate([bands, tonal, [t, rms, sub, bass, cen, onset, *dr, conf, count]]))
        ref.append([u["u_beat_count"], ms.music_score, 1.0 if ms.gate_mode == "synth" else 0.0, u["u_ms_source"], *u["u_ms_cur_a"], *u["u_ms_cur_b"],
                    *u["u_ms_sec_a"], *u["u_ms_sec_b"], u["u_ms_change"], u["u_ms_change_age"], u["u_ms_bar_phase"]])
    changes += ms.changes
    with tempfile.NamedTemporaryFile(suffix=".f64") as f:
        np.array(inp, "<f8").tofile(f.name)
        got = [[float(x) for x in l.split()] for l in subprocess.run([BIN, f.name], capture_output=True, text=True, check=True).stdout.splitlines()]
    assert len(got) == len(ref)
    for a, b in zip(ref, got):
        assert len(a) == len(b), (len(a), len(b))
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
    nrows += len(ref)
print(f"music state: {nrows} rows, worst abs difference {worst:.3e} | live section changes {changes}, synthetic rows {synth}")
sys.exit(1 if worst > 1e-6 else 0)
