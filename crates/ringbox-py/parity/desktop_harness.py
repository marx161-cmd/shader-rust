"""DESKTOP parity harness: ctrl_ringbox.mp/sim.py (the worktree copy with the RINGBOX_RUST switch) driven like the
renderer does (setup(api), step(api, dt) with api.inputs), against a fake GPU that records every kernel dispatch and
render uniform. Run once with RINGBOX_RUST unset (Python world) and once with RINGBOX_RUST=1 (ringbox_rs), compare.
  HOME=<fake home> RINGBOX_GW=256 TZ=UTC python3 desktop_harness.py <sim.py> <out.jsonl> <steps> <inbox.rec.bin>"""
import importlib.util
import json
import math
import os
import struct
import sys
import time

SIMPY, OUT, N, INBOX = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
XB_AUTO = os.environ.get("RBX_XB_AUTO") == "1"      # 2026-11-21 AUTOPILOT core-gate scenario
FK = {"m": 1000.0}
time.monotonic = lambda: FK["m"]
time.time = lambda: 1795000000.0 + FK["m"] - 1000.0
import numpy as np  # noqa: E402

ib = open(INBOX, "rb").read()
nb = struct.unpack_from("<I", ib, 196)[0]
blobs = [struct.unpack_from("<II", ib, 200 + 8 * i) for i in range(nb)]
CNT = np.frombuffer(ib, np.uint32, blobs[0][1], blobs[0][0]).copy()
GRID = np.frombuffer(ib, np.uint32, blobs[1][1], blobs[1][0]).copy()
DT = {"f4": np.float32, "u4": np.uint32, "f2": np.float16, "i4": np.int32, "f1": np.uint8}
FMT = {"rgba32f": (4, "f4"), "r32f": (1, "f4"), "r32ui": (1, "u4"), "rgba16f": (4, "f2")}


class Tex:
    def __init__(self, name, size, comps, dtype):
        self.name, self.size, self.components, self.dtype = name, tuple(size), comps, dtype
        self.filter = None
        self.data = bytearray(int(np.prod(size)) * comps * np.dtype(DT[dtype]).itemsize)

    def write(self, data, viewport=None):
        data = bytes(data)
        if viewport is None:
            self.data[:len(data)] = data
        else:
            x, y, w, h = viewport
            isz = self.components * np.dtype(DT[self.dtype]).itemsize
            for r in range(h):
                o = ((y + r) * self.size[0] + x) * isz
                self.data[o:o + w * isz] = data[r * w * isz:(r + 1) * w * isz]

    def read(self):
        return bytes(self.data)

    def release(self):
        pass

    def use(self, location=0):
        pass


class Ctx:
    def __init__(self, api):
        self.api = api

    def texture(self, size, comps, data=None, dtype="f1"):
        t = Tex(f"ctx{len(self.api.texs)}", size, comps, dtype)
        self.api.texs.append(t)
        return t


class Kernel:
    def __init__(self, name):
        self.name = name


def jv(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, (tuple, list, np.ndarray)):
        return [jv(x) for x in v]
    if isinstance(v, str):
        return v
    if v is None:
        return None
    return repr(type(v))


class Api:
    def __init__(self):
        self.state, self.texs = {}, []
        self.inputs = {"boop": 0, "boop_xy": (0.0, 0.0), "reset": 0, "canvas": (2410.0, 2410.0)}
        self.ctx = Ctx(self)
        self.rec = {}

    def kernel(self, file, variant=None, defines=None):
        return Kernel(variant)

    def texture2d(self, size, fmt, data=None, nearest=False, wrap=False):
        c, d = FMT[fmt]
        t = Tex(f"t{len(self.texs)}", size, c, d)
        self.texs.append(t)
        return t

    def expose(self, uniform, tex):
        pass

    def run(self, kernel, groups, images=None, samplers=None, uniforms=None):
        u = uniforms or {}
        self.rec.setdefault("runs", []).append([kernel.name, list(groups), sorted(int(k) for k in (images or {})),
                                                {k: jv(v) for k, v in sorted(u.items())}])
        if kernel.name == "GRAIN":
            cnt = (images or {}).get(3)
            if cnt is not None and int(u.get("u_countLive", 0)):
                c = np.frombuffer(bytes(cnt.data), np.uint32).copy()
                c[:min(len(c), len(CNT))] = CNT[:len(c)]
                cnt.write(c.tobytes())
            grid = (images or {}).get(4)
            if grid is not None and int(u.get("u_gridOn", 0)):
                grid.write(GRID.tobytes())

    def render_uniform(self, name, value):
        self.rec.setdefault("ru", {})[name] = jv(value)


spec = importlib.util.spec_from_file_location("compute_ctrl_ringbox_mp", SIMPY)
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
api = Api()
sim.setup(api)
out = open(OUT, "w")
saved = None
for i in range(N):
    inp = api.inputs
    inp["canvas"] = (2410.0, 2410.0)
    # scripted desk inputs: boops, mouse grab drags, Xbox sticks / buttons / menu, remote presses, sliders
    if i in (40, 90, 140, 400):
        inp["boop"] += 1
        inp["boop_xy"] = (1205.0 + 300.0 * math.cos(i), 1205.0 + 300.0 * math.sin(i))
    held = 1.0 if 200 <= i < 260 else 0.0
    inp["mouse"] = (1300.0 + 2.0 * (i - 200) if held else 0.0, 1100.0, held, 0.0, 0.0, 0.0, 0.0)
    inp["pad_press"] = {}
    if i == 300:
        inp["pad_press"] = {"cam_view": 1}
    if i == 330:
        inp["pad_press"] = {"cam_ride": 1}
    if XB_AUTO and 331 <= i <= 336:                     # 2026-11-21 AUTOPILOT: 6 more RIDE presses -> the RIDE view
        inp["pad_press"] = {"cam_ride": 1}
    if i == 360:
        inp["pad_press"] = {"HUD": 1}
    if i == 380:
        inp["pad_press"] = {"SPEED +": 1}
    if i == 600:
        inp["pad_press"] = {"SPEED 1X": 1}
    if i == 700:
        inp["pad_press"] = {"FREE": 1}
    if i == 900:
        inp["pad_press"] = {"FREE": 1}
    inp["pad_sliders"] = {"cam_mode": 0.0 if i < 450 else 5.0}
    menu = 1 if i >= 500 else 0
    inp["xb"] = {"ls": [0.3 * math.sin(i / 20.0), 0.5], "rs": [0.1, -0.2], "btn": {"a": 1 if 520 <= i < 540 else 0},
                 "press": {"menu": menu, "a": 1 if i >= 530 else 0}, "hat": [0, 0], "rt": 0.8 if 540 <= i < 580 else 0.0,
                 "lt": 0.0}
    if XB_AUTO:                                         # 2026-11-21 AUTOPILOT: a scripted virtual pad (the core gate)
        inp["xb_auto"] = {"ls": [0.4 * math.sin(i / 13.0), 0.3 * math.cos(i / 17.0)], "rs": [0.2 * math.sin(i / 9.0), -0.5],
                          "rt": 0.6 if (i // 40) % 2 else 0.0, "lt": 0.3 if (i // 55) % 3 == 1 else 0.0,
                          "btn": {"lb": 1 if i % 200 == 150 else 0, "rb": 0}}
    api.rec = {}
    if i == 800:
        meta, pyw, arrays = sim.save_state(api)
        import pickle   # the renderer pickles the world right away (save_world: "pickle py RIGHT AWAY")
        saved = (json.loads(json.dumps(meta, default=str)), pickle.loads(pickle.dumps(pyw)), arrays)
        api.rec["save"] = jv([meta.get("summary"), meta.get("t_sim")])
    if i == 1000 and saved is not None:
        api.rec["load"] = sim.load_state(api, saved[0], saved[1], saved[2])
    if i == 1100:
        api.rec["fresh"] = sim.fresh_state(api)
    sim.step(api, 1.0 / 30.0)
    FK["m"] += 1.0 / 30.0
    w = api.state.get("w")
    if w is None and hasattr(sim, "_ringbox_rust"):
        pass
    out.write(json.dumps(api.rec, sort_keys=True) + "\n")
out.close()
