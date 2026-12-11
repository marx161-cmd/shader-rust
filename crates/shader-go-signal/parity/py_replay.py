"""shader-go-signal parity driver, Python side.

  py_replay.py gen <seed> <n_per_kind>  > scenarios.json    random but reproducible scripted cases
  py_replay.py run scenarios.json                             run them through the ORIGINAL code
                                                               (reference/comrade/shader-go-signal + nowplaying.py)
The Rust side is `shader-go-signal --replay scenarios.json`; both print the same JSON lines (json.dumps defaults).
Kinds: go (GoSignal.step on a stubbed NowPlaying), tick (NowPlaying._tick), parse (nowplaying._parse),
measure (PhoneClock.measure + write over a scripted ssh shell and a scripted time.time()).
"""
import collections
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.normpath(os.path.join(HERE, "..", "..", "..", "reference", "comrade"))

KEYS = ["file:/m/a%20b.flac", "file:/m/%C3%BCber%20Song.mp3", "yt:zDicQfEaSWw", "meta:A|T|123000000", "file:/plain.flac",
        "file:/m/x%2", "yt:abcdef"]
NAMES = [None, "a", "Ünïcödé Bänd", "AC/DC", "", "t\"q"]


def load():
    sys.path.insert(0, REF)
    loader = importlib.machinery.SourceFileLoader("shader_go_signal", os.path.join(REF, "shader-go-signal"))
    spec = importlib.util.spec_from_loader("shader_go_signal", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ generator

def gen_go(r):
    """Mostly one song at a time like a real player: start events on a new key, Playing <-> Paused on the same
    key, seeks, gaps (gone), anchoring that lags, plus some random noise."""
    ticks = []
    pos = r.uniform(0, 100)
    key = r.choice(KEYS)
    meta = {"duration_s": r.choice([None, 0.0, 200.0, r.uniform(30, 600), 111.7005]),
            "artist": r.choice(NAMES), "title": r.choice(NAMES)}
    status = "Playing"
    for _ in range(r.randint(5, 40)):
        t = {"dt": r.choice([0.0, 0.1, 0.05, 1.0, 2.5, r.uniform(0, 10)])}
        p = r.random()
        ev = []
        if p < 0.08:
            t["track"] = "gone"
        elif p < 0.2:                                   # a new song
            key = r.choice(KEYS)
            meta = {"duration_s": r.choice([None, 0.0, 200.0, r.uniform(30, 600), 111.7005]),
                    "artist": r.choice(NAMES), "title": r.choice(NAMES)}
            status = "Playing"
            ev.append(["start", key])
            pos = r.uniform(0, 5)
            t["track"] = dict(key=key, status=status, **meta)
        elif p < 0.45:                                  # pause / resume / stopped on the same song
            status = r.choice(["Playing", "Paused", "Paused", "Stopped"])
            t["track"] = dict(key=key, status=status, **meta)
        elif p < 0.5:                                   # noise: some other song without an event
            t["track"] = {"key": r.choice(KEYS), "status": r.choice(["Playing", "Paused"]), **meta}
        if status == "Playing":
            pos += t["dt"]
        if r.random() < 0.1:
            pos = r.choice([r.uniform(0, 300), 15.1, 0.0625, 2.0005])
            ev.append(["seek", key])
        if r.random() < 0.05:
            ev.append([r.choice(["start", "seek", "end"]), r.choice(KEYS)])
        t["pos"] = pos
        if ev:
            t["events"] = ev
        if r.random() < 0.25:
            t["anch"] = r.random() < 0.75
        ticks.append(t)
    return {"kind": "go", "offset": r.choice([None, 0.0, -1.4638, r.uniform(-5, 5), r.uniform(-5, 5)]),
            "delay": r.uniform(0, 2), "t0": 1795140000.0 + r.uniform(0, 1e5), "ticks": ticks}


def gen_tick(r):
    now = 1000.0 + r.uniform(0, 1000)
    pos = r.uniform(0, 100)
    key = r.choice(KEYS)
    ticks = []
    for _ in range(r.randint(5, 40)):
        dt = r.choice([1.0, r.uniform(0.5, 1.5), 0.01, 3.0])
        now += dt
        p = r.random()
        if p < 0.1:
            obs = None
        else:
            if r.random() < 0.1:
                key = r.choice(KEYS)
            status = r.choices(["Playing", "Paused", "Stopped"], [75, 18, 7])[0]
            if status == "Playing":
                pos += dt
            if r.random() < 0.1:
                pos = r.uniform(0, 300)        # a seek
            coarse = r.random() < 0.4
            position = float(int(pos)) if coarse else pos + r.choice([0.0, r.uniform(-0.05, 0.05)])
            obs = {"player": r.choice(["vlc", "firefox", "mpv"]), "status": status, "key": key,
                   "position": position, "duration_s": r.choice([None, 200.0, r.uniform(50, 400)]),
                   "title": r.choice(["t", None]), "artist": r.choice(["a", None]), "album": None}
        ticks.append({"obs": obs, "now": now})
    return {"kind": "tick", "ticks": ticks}


def gen_parse(r):
    lines = []
    for _ in range(40):
        f = [r.choice(["vlc", "firefox.instance_1_23", "mpv", "chromium", "spotify", ""]),
             r.choice(["Playing", "Paused", "Stopped", ""]),
             r.choice(["152391993", "0", "", "abc", "1.5e6", "2000000", "-3000000", " 12 "]),
             r.choice(["210999000", "", "12a", "0", "9999999999999"]),
             r.choice(["https://music.youtube.com/watch?v=zDicQfEaSWw&list=LR", "https://x/watch?a=1&v=abc&v=abcdef_-9",
                       "file:///mnt/Music/A%20B/c.mp3", "file://", "http://x/y", "", "?v=short"]),
             r.choice(["Artist", "", "Ünï"]), r.choice(["Title", "", "Tï|tle"]), r.choice(["Album", ""])]
        n = r.choice([6, 7, 7, 8, 8, 8, 9])
        f = (f + ["extra"])[:n]
        lines.append("\t".join(f))
    return {"kind": "parse", "lines": lines}


def gen_measure(r):
    true_off = r.uniform(-3, 3)
    t = 1795140000.0 + r.uniform(0, 1e5)
    times, lines = [], []
    for _ in range(9):
        rtt = r.choice([0.02, 0.03, 0.15, r.uniform(0.01, 0.3), 0.2])
        t0, t1 = t, t + rtt
        times += [t0, t1]
        mid = t0 + r.uniform(0, rtt)
        lines.append(r.choice([f"{int((mid + true_off) * 1e9)}\n"] * 40 + ["garbage\n", "", "  42 \n"]))
        t = t1 + r.uniform(0.0, 0.01)
    times.append(t + 0.001)
    lines += [r.choice(["ok\n", "fail\n", "", " ok \n"])] * 3
    c = {"kind": "measure", "times": times, "lines": lines, "alive": r.random() < 0.6,
         "dead_proc": r.random() < 0.3, "open_fails": r.random() < 0.1,
         "send_fail_at": r.choice([None] * 6 + [1, 3, 9, 10]), "offset0": r.choice([None, 0.5])}
    if r.random() < 0.7:
        c["write_line"] = r.choice(["go 1795143054786 210.999 file:/m/a b.flac", "stop 1", "pause 1 2.000 yt:x\nmore"])
    return c


def gen(seed, n):
    r = random.Random(seed)
    cases = []
    for _ in range(n):
        cases += [gen_go(r), gen_tick(r), gen_parse(r), gen_measure(r)]
    json.dump({"seed": seed, "cases": cases}, sys.stdout)


# ------------------------------------------------------------------------------------------------ runner

def run(path):
    mod = load()
    nowplaying = mod.nowplaying
    cases = json.load(open(path, encoding="utf-8"))["cases"]
    out = []
    real_time, real_popen = mod.time.time, mod.subprocess.Popen
    for i, c in enumerate(cases):
        out.append(f"# case {i} {c['kind']}")
        if c["kind"] == "go":
            class StubNP:
                def __init__(self):
                    self.track, self.pos, self.events, self.anch = None, None, [], True

                def drain_events(self):
                    ev, self.events = self.events, []
                    return ev

                def current(self):
                    return (dict(self.track), self.pos) if self.track else (None, None)

                def anchored(self):
                    return self.anch

            clk = {"t": c["t0"]}
            np_ = StubNP()
            delay = c["delay"]
            sig = mod.GoSignal(np_, types.SimpleNamespace(offset=c["offset"]), delay_fn=lambda: delay, now_fn=lambda: clk["t"])
            for t in c["ticks"]:
                clk["t"] += t.get("dt", 0.0)
                if t.get("track") == "gone":
                    np_.track = None
                elif isinstance(t.get("track"), dict):
                    np_.track = dict(t["track"])
                if "pos" in t:
                    np_.pos = t["pos"]
                np_.events += [tuple(e) for e in t.get("events", [])]
                if "anch" in t:
                    np_.anch = t["anch"]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    m = sig.step()
                out.append(json.dumps({"msg": m, "log": buf.getvalue().splitlines()}))
        elif c["kind"] == "tick":
            np_ = nowplaying.NowPlaying()
            for t in c["ticks"]:
                now = t["now"]
                np_._tick(t["obs"], now)
                ev = np_.drain_events()
                out.append(json.dumps({"events": [list(e) for e in ev], "zero": np_._zero, "paused_at": np_._paused_at,
                                       "paused_pos": np_._paused_pos, "at": np_._at, "state": np_._state,
                                       "pos_at": np_._position_at(now) if np_._state is not None else None,
                                       "anchored": np_._zero is not None}))
        elif c["kind"] == "parse":
            for line in c["lines"]:
                o = nowplaying._parse(line.split("\t"))
                out.append(json.dumps({"obs": o, "coarse": nowplaying.is_coarse(o["position"]) if o else None}))
        elif c["kind"] == "measure":
            times = collections.deque(c["times"])
            lines = collections.deque(c["lines"])
            st = {"killed": False, "n": 0}
            sends = []

            class FakeIn:
                def write(self, s):
                    st["n"] += 1
                    if st["n"] == c.get("send_fail_at"):
                        raise BrokenPipeError()
                    sends.append(s)

                def flush(self):
                    pass

            class FakeOut:
                def readline(self):
                    return lines.popleft() if lines else ""

            class FakeProc:
                def __init__(self, alive=True):
                    self.alive, self.stdin, self.stdout = alive, FakeIn(), FakeOut()

                def poll(self):
                    return None if self.alive else 0

                def kill(self):
                    st["killed"] = True

            def popen(*a, **k):
                if c.get("open_fails"):
                    raise OSError("open fails")
                return FakeProc(True)

            mod.time.time = lambda: times.popleft() if times else 0.0
            mod.subprocess.Popen = popen
            try:
                clock = mod.PhoneClock()
                clock.offset = c.get("offset0")
                if c.get("alive"):
                    clock.proc = FakeProc(True)
                elif c.get("dead_proc"):
                    clock.proc = FakeProc(False)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    r = clock.measure()
                out.append(json.dumps({"offset": r, "measured": clock.measured, "printed": buf.getvalue().splitlines(),
                                       "killed": st["killed"], "proc_none": clock.proc is None}))
                if c.get("write_line") is not None:
                    st["killed"] = False
                    ok = clock.write(c["write_line"])
                    out.append(json.dumps({"write": ok, "sent": sends, "killed": st["killed"]}))
            finally:
                mod.time.time, mod.subprocess.Popen = real_time, real_popen
        else:
            out.append(f"unknown kind {c['kind']!r}")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(int(sys.argv[2]), int(sys.argv[3]))
    else:
        run(sys.argv[2])
