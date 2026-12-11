"""song_parity.py [n songs] [song-run] -- song-core vs the Python originals on random indexed songs: the index lookup
(song_features.lookup), the beat-map steering incl. the bar lock (beat_session.BeatSession._update with a recording
tracker), the analysed drum hits / stem levels (live_fallback._find_pack -> CachedSong) and the cached u_ms_* set
(music_state.MusicState._cached), at 60 positions per song (sorted, incl. before 0 and past the end)."""
import os, sqlite3, subprocess, sys, urllib.parse
import numpy as np
SB = os.path.expanduser("~/builds/amd/shader-backdrop"); sys.path.insert(0, SB); os.chdir(SB)
import beat_session, live_fallback as LF, music_state as MS, song_features as SF
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/builds/crossplatform/shader-rust-audio/target-audio/release/song-run")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
db = SF.connect(); rng = np.random.default_rng(11)
rows = db.execute("select src, npz, yt from song_features").fetchall(); pick = [rows[i] for i in rng.choice(len(rows), N, replace=False)]
class Tracker:
    last_odf = 0.0
    def set_reference(self, phase, tbeat, count=None, bpb=None): self.got = (phase, tbeat, count, bpb)
    def clear_reference(self): self.got = None
class NP:
    def __init__(self, key): self.key, self.pos = key, 0.0
    def drain_events(self): return []
    def current(self): return {"key": self.key, "duration_s": None}, self.pos
worst = 0.0; n = 0; packs = 0; refs = 0; bad = []
for src, npz, yt in pick:
    key = ("yt:" + yt) if (yt and rng.random() < 0.3) else "file:" + urllib.parse.quote(src)
    path = SF.lookup(db, key)
    song = SF.Song(path); dur = song.duration
    pos = np.sort(np.concatenate([[-2.0, 0.0, dur, dur + 3.0], rng.uniform(0, dur, 56)]))
    out = subprocess.run([BIN, SF.DB_PATH, key] + [repr(float(p)) for p in pos], capture_output=True, text=True, check=True).stdout.splitlines()
    head = out[0].split("\t"); assert head[0] == path, (head[0], path)
    try: pack = LF._find_pack(key)
    except Exception as e: pack = None
    assert (head[2] == "true") == (pack is not None), (key, head, pack)
    packs += pack is not None
    tr = Tracker(); bs = beat_session.BeatSession(tr, enabled=False); bs.enabled = True; bs.np = NP(key); bs._feat_db = db
    ms = MS.MusicState(108)
    for k, p in enumerate(pos):
        bs.np.pos = float(p); tr.got = "unset"; bs._update()
        ref = []
        if tr.got is None or tr.got == "unset": ref += [-9.0, -9.0, -9.0]
        else:
            phase, tbeat, count, bpb = tr.got; ref += [count if (bpb and bpb > 1) else phase, tbeat, float(bpb or 0)]; refs += 1
        for d in ("kick", "snare", "hats"):
            h = pack.last_hit(d, float(p)) if pack is not None else None
            ref += [-1.0, -1.0] if h is None else [float(p) - h[0], 0.5 + 0.5 * h[1]]
        for s in ("bass", "tonal"):
            v = pack.level(s, float(p)) if pack is not None else None
            ref.append(-1.0 if v is None else v)
        if 0.0 <= p <= dur:
            u = ms._cached(song, float(p), 1000.0 + k, 0.0)
            ref += [u["u_ms_source"], *u["u_ms_cur_a"], *u["u_ms_cur_b"], *u["u_ms_sec_a"], *u["u_ms_sec_b"], *u["u_ms_next_a"], *u["u_ms_next_b"],
                    u["u_ms_change"], u["u_ms_change_age"], u["u_ms_next_in"], u["u_ms_drop_in"], u["u_ms_bar_phase"], u["u_ms_repeat"], u["u_ms_song_pos"]]
        got = [float(x) for x in out[1 + k].split()]
        assert len(got) == len(ref), (key, p, len(got), len(ref))
        d = np.abs(np.array(got) - np.array(ref, dtype=float)); n += 1
        if d.max() > 1e-6: bad.append((os.path.basename(path)[:40], round(float(p), 3), int(d.argmax()), ref[int(d.argmax())], got[int(d.argmax())]))
        worst = max(worst, float(d.max()))
print(f"song layer: {N} songs ({packs} with a verified v2 pack), {n} positions, {refs} with a beat reference; worst abs difference {worst:.3e}")
for b in bad[:8]: print("  differs:", b)
sys.exit(1 if bad else 0)
