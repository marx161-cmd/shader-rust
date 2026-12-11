"""LOSS LOG (scope.md 2026-10-28 RESCUE CLONE, step 1): whenever a moon is LOST -- swallowed by the star, torn apart
(Roche), left the system, or merged into / shattered on another moon -- dump the last WINDOW_SU of BODY state and
the sim's event lines to ~/.cache/shader-backdrop/losses/. One hook (sim.step), three sources: the desktop renderer,
the phone brain, the headless farm. The grains are left out on purpose: they are massless in the ledger, so a rescue
burn is body physics; what the ring does to a moon (mass sweep) is the per-sample mass.

File: <source>-<utc stamp>-<moon>-<reason>.npz, keys
  t[T]            sim time of each sample (every SAMPLE_SU)
  names[N]        body ids seen in the window (star first, then moons, ships, nukes); X[:, i] is NaN while absent
  X[T, N, 8]      x y z vx vy vz mass radius (REBOUND units, star-centred frame of the live sim)
  mode[T], team_target[T], team_mode[T], player_mode[T], grab[T]   tags (str; grab = held body ids, comma-joined)
  star[T] "phase:sense:tz:exit_to", retro[T] (the retrograde moon's name or ""), team_t0[T]   state-machine bits for replays
  rules[T]        JSON of the rules' internal state (RULE_KEYS: form tracker, trims, pauses, team, ships, nukes, ...) so an
                  offline replay takes the same decisions (2026-10-28: a farm A+B collision was not reproduced without it)
  laser[T, 2] thrust[T, 2, 3] reload[T, 2]   ship0 / ship1 at each sample
  ev_t[E], ev[E]  every "ringbox:" log line in the window with its sim time (HAND boops, nukes, mode changes, ...)
+ a .json next to it with the loss itself (moon, reason, log lines, mode at the loss, hand_in_window, home / mass0).
Which losses were INTENDED (star sling plunges, your own flings) is decided at training time from the tags, not here.
Off: RINGBOX_LOSSLOG=0 (the offline oracle / audit must never record).
"""
import collections
import datetime
import hashlib
import random
import json
import os
import threading
import platform
import sys

import numpy as np

WINDOW_SU = 72.0          # 2 min of live play at SIM_RATE 0.6
SAMPLE_SU = 0.05          # the coarse ship step; 1,440 samples per window
DIR = os.path.expanduser(os.environ.get("RINGBOX_LOSSLOG_DIR", "~/.cache/shader-backdrop/losses"))
ENABLED = os.environ.get("RINGBOX_LOSSLOG", "1") != "0"
NEAR_PAIR = 0.40          # KEPT windows (2026-10-28, "background, not only failures"): a pair pass closer than this
NEAR_EVERY = 30.0         # su between two kept windows of the same kind
KEPT_FARM_MAX = 1         # farm: kept windows per kind PER RUN (one farm process = one run), each taken with KEPT_FARM_P
KEPT_FARM_P = 0.5         # 08:12 measured: unthrottled the farm wrote 225 kept windows in 20 min (8 MB/min), 10x its losses
_CODE = None


def code_hash():
    """Short hash of sim.py + losslog.py (no git on the phone / farm hosts): which rules recorded the window."""
    global _CODE
    if _CODE is None:
        h = hashlib.md5()
        for fn in ("sim.py", "losslog.py"):
            try:
                h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn), "rb").read())
            except OSError:
                pass
        _CODE = h.hexdigest()[:10]
    return _CODE


REASONS = (("SWALLOWED", "swallowed"), ("TORN APART", "torn"), ("LEFT THE SYSTEM", "left"),
           ("SHATTERED", "shattered"), ("COLLISION", "collision"), ("MERGE", "merge"))   # nuke / collision shatter


def source():
    """desktop / phone / farm, or RINGBOX_SOURCE."""
    s = os.environ.get("RINGBOX_SOURCE")
    if s:
        return s
    if os.environ.get("RINGBOX_HEADLESS") == "1":
        return "farm"
    return "phone" if platform.machine() in ("aarch64", "arm64") else "desktop"


def _state(w):
    L = w.get("_loss")
    if L is None or L["sim"] is not w["sim"]:            # a fresh world (reset / reload) = a fresh buffer
        L = w["_loss"] = dict(sim=w["sim"], samples=collections.deque(), events=collections.deque(),
                              next_t=-1e9, moons=set(), n=0, sep_prev=None, sep_min=9.9, kept_t={}, kept_n={}, danger=set())
    return L


RULE_KEYS = ("mode_t0", "mode_seen", "coast", "mode_c_lo", "mode_c_hi", "form", "mode_resume", "mode_trim", "sys_req",
             "pair_entry", "pair_park",   # 2026-10-28 PAIR LANE ENTRY latch
             "resume_t", "team", "ships", "star", "retro", "overtake", "rosette", "farm", "feed", "refill_catch", "nukes",
             "heat", "tide", "race", "danger", "brain_job", "n_nuke", "n_wreck", "n_merge", "n_left", "n_det", "n_miss",
             "ring_frac", "ring_live", "ring_mass", "home", "mass0")   # the rules' own state, so a replay takes the same decisions


def _enc(o):
    """JSON for the rules' state: numpy arrays / scalars tagged so a replay gets them back as arrays."""
    if isinstance(o, np.ndarray):
        return {"__np__": o.tolist()}
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, dict):
        return {str(k): _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    return str(o)


def rules_state(w):
    return json.dumps({k: _enc(w.get(k)) for k in RULE_KEYS if k in w}, separators=(",", ":"))


def _sample(w, s, t, S):
    sim = w["sim"]
    rows = {}
    for k, nm in enumerate(w["ids"]):
        p = sim.particles[k]
        rows[nm] = (p.x, p.y, p.z, p.vx, p.vy, p.vz, p.m, p.r)
    tm = w.get("team") or {}
    ships = w.get("ships") or {}
    sh = []
    for sn in S.SHIPS:
        d = ships.get(sn) or {}
        a = d.get("a")
        sh.append((bool(d.get("laser")), [float(v) for v in (a if a is not None else (0.0, 0.0, 0.0))],
                   float(d.get("reload", 0.0) or 0.0)))
    g = s.get("grab") or {}
    held = ",".join(nm for nm, _ in g.get("held", ())) if g.get("on") else ""
    pm = S._PLAYER.get("mode", "off") if hasattr(S, "_PLAYER") else "off"
    st = w.get("star") or {}                              # the sling's state machine (needed to restore a replay)
    star = f"{st.get('phase', '')}:{float(st.get('sense', -1.0)):+.0f}:{float(st.get('tz', 1.0)):+.0f}:{st.get('exit_to') or ''}"
    return dict(t=t, rows=rows, mode=str(w.get("mode")), team_target=str(tm.get("target")),
                team_mode=str(tm.get("mode")), player_mode=str(pm), grab=held, ships=sh, star=star,
                retro=str(w.get("retro") or ""), team_t0=float(tm.get("t0", 0.0) or 0.0), rules=rules_state(w))


def tick(S, w, s):
    """Call once per sim.step after ships_step and BEFORE the log is drained (reads this step's w['log'])."""
    if not ENABLED or w.get("sim") is None:
        return
    L = _state(w)
    t = float(w["sim"].t)
    for line in w["log"]:
        L["events"].append((t, line))
    if t >= L["next_t"]:
        L["samples"].append(_sample(w, s, t, S))
        L["next_t"] = t + SAMPLE_SU
    t0 = t - WINDOW_SU
    while L["samples"] and L["samples"][0]["t"] < t0:
        L["samples"].popleft()
    while L["events"] and L["events"][0][0] < t0:
        L["events"].popleft()
    moons = {nm for nm in w["ids"] if S.kind(nm) == "moon"}
    lost = L["moons"] - moons
    L["moons"] = moons
    _kept(S, w, L, t)
    for nm in sorted(lost):
        lines = [ln for ln in w["log"] if nm in ln]
        if nm == getattr(S, "FEED_SLOT", "F"):
            continue                                      # the feed moon is ring food by design (never a design slot): not a loss
        reason = "gone"
        for key, tag in REASONS:
            if any(key in ln for ln in lines):
                reason = tag
                break
        try:
            path = dump(S, w, L, nm, reason, lines, t)
            w["log"].append(f"LOSS LOGGED {nm} ({reason}) -> {os.path.basename(path)}")
        except Exception as e:                            # never let the recorder take the sim down
            print(f"ringbox: losslog FAILED for {nm}: {e!r}", file=sys.stderr)


def _kept_ok(L, kind, t):
    """Rate limit of the KEPT windows: NEAR_EVERY su between two of a kind; on the farm at most KEPT_FARM_MAX per kind
    per run, each candidate taken with probability KEPT_FARM_P (so the background set stays about the size of the loss set)."""
    if t - L["kept_t"].get(kind, -1e9) <= NEAR_EVERY:
        return False
    if source() == "farm":
        if L["kept_n"].get(kind, 0) >= KEPT_FARM_MAX:
            return False
        if random.random() > KEPT_FARM_P:
            L["kept_t"][kind] = t
            return False
    L["kept_t"][kind] = t
    L["kept_n"][kind] = L["kept_n"].get(kind, 0) + 1
    return True


def _kept(S, w, L, t):
    """KEPT windows: the same 72 su dump when something went RIGHT -- a pair pass closer than NEAR_PAIR that opened up
    again, or a danger rescue that finished. Reason "kept-<kind>"; the oracle never solves them (nothing was lost)."""
    try:
        sep = S._pair_sep(w) if hasattr(S, "_pair_sep") else 9.9
        if sep < 9.0:
            L["sep_min"] = min(L["sep_min"], sep)
            if (L["sep_prev"] is not None and sep > L["sep_prev"] and L["sep_min"] < NEAR_PAIR
                    and _kept_ok(L, "pairpass", t)):
                path = dump(S, w, L, S.PAIR[0], "kept-pairpass", [f"pair pass at {L['sep_min']:.3f} and opening again"], t)
                w["log"].append(f"KEPT LOGGED pair pass {L['sep_min']:.3f} -> {os.path.basename(path)}")
            if sep > L["sep_prev"] if L["sep_prev"] is not None else False:
                if L["sep_min"] < sep - 0.2:
                    L["sep_min"] = 9.9                     # well past the minimum: arm the next pass
            L["sep_prev"] = sep
        for ln in w["log"]:
            if ln.startswith("TEAM takes ") and "(danger" in ln:
                L["danger"].add(ln.split()[2])
            elif ln.startswith("TEAM done: ") and "orbit is back" in ln:
                nm = ln.split()[2].rstrip("'s")
                if nm in L["danger"] and _kept_ok(L, "danger", t):
                    L["danger"].discard(nm)
                    path = dump(S, w, L, nm, "kept-danger", [ln], t)
                    w["log"].append(f"KEPT LOGGED danger rescue of {nm} -> {os.path.basename(path)}")
            elif ln.startswith("TEAM drops ") or ln.startswith("TEAM leaves "):
                L["danger"].discard(ln.split()[2].rstrip(":"))
    except Exception as e:
        print(f"ringbox: losslog kept FAILED: {e!r}", file=sys.stderr)


def dump(S, w, L, moon, reason, lines, t_loss):
    """2026-11-05: snapshot in the frame (cheap), pack + compress + write in a BACKGROUND THREAD -- the in-frame
    savez_compressed + code_hash made a ~100 ms hitch on every kept-pairpass dump (and 1.6 s once). -> the .npz path."""
    os.makedirs(DIR, exist_ok=True)
    samples = list(L["samples"])
    events = list(L["events"])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    src = source()
    base = os.path.join(DIR, f"{src}-{stamp}-{moon}-{reason}")
    L["n"] += 1
    kinds = {}
    for smp in samples:
        for nm in smp["rows"]:
            if nm not in kinds:
                kinds[nm] = S.kind(nm)
    n_ships = len(S.SHIPS)
    meta = dict(source=src, host=platform.node(), moon=moon, reason=reason, lines=lines, t_loss=t_loss,
                window_su=WINDOW_SU, sample_su=SAMPLE_SU, sim_rate=S.SIM_RATE, n_samples=len(samples),
                t_first=samples[0]["t"] if samples else None,
                mode=str(w.get("mode")), hand_in_window=any("HAND" in e[1] for e in events),
                player_in_window=any(smp["player_mode"] != "off" for smp in samples),
                grab_in_window=any(smp["grab"] for smp in samples),
                home={k: float(v) for k, v in (w.get("home") or {}).items()},
                mass0={k: float(v) for k, v in (w.get("mass0") or {}).items()},
                moons_design=[list(m[:3]) for m in S.MOONS], roche_r=S.ROCHE_R, r_exit=S.R_EXIT,
                argv=sys.argv[:2], cwd=os.getcwd(), utc=stamp, kept=reason.startswith("kept-"))

    def write():
        try:
            order = {"star": 0, "moon": 1, "ship": 2, "nuke": 3}
            names = sorted(kinds, key=lambda nm: (order.get(kinds[nm], 9), nm))
            idx = {nm: i for i, nm in enumerate(names)}
            T, N = len(samples), len(names)
            X = np.full((T, N, 8), np.nan, dtype=np.float64)
            for i, smp in enumerate(samples):
                for nm, row in smp["rows"].items():
                    X[i, idx[nm]] = row

            def col(key):
                return np.array([smp[key] for smp in samples], dtype=object)
            laser = np.array([[sh[0] for sh in smp["ships"]] for smp in samples], dtype=bool).reshape(T, n_ships)
            thrust = np.array([[sh[1] for sh in smp["ships"]] for smp in samples], dtype=np.float64).reshape(T, n_ships, 3)
            reload = np.array([[sh[2] for sh in smp["ships"]] for smp in samples], dtype=np.float64).reshape(T, n_ships)
            np.savez_compressed(base + ".npz", t=np.array([smp["t"] for smp in samples]),
                                names=np.array(names, dtype=object), X=X, mode=col("mode"),
                                team_target=col("team_target"), team_mode=col("team_mode"),
                                player_mode=col("player_mode"), grab=col("grab"), laser=laser, thrust=thrust,
                                reload=reload, star=col("star"), retro=col("retro"),
                                team_t0=np.array([smp["team_t0"] for smp in samples]), rules=col("rules"),
                                ev_t=np.array([e[0] for e in events]), ev=np.array([e[1] for e in events], dtype=object))
            meta["code"] = code_hash()
            with open(base + ".json", "w") as f:
                json.dump(meta, f, indent=1, default=str)
        except Exception as e:
            print(f"ringbox: losslog write FAILED ({base}): {e!r}", file=sys.stderr)

    threading.Thread(target=write, name="losslog-write", daemon=True).start()
    return base + ".npz"
