"""ctrl_ringbox_v2.mp -- REMOTE-ONLY copy of ringbox_v2.mp (scope 2026-10-22): the horseshoe MODES (normal / slingshot / coast / recover) and the 16M ring. The auto half (ringbox_v2.mp) stays pure.

Everything that moves anything is in the LEDGER in scope.md, and nowhere else. In this file:
  - star + moons: ONE REBOUND simulation (IAS15), G = 1, star mass 1, every body pulls on every other body.
  - moon/moon and moon/star contact: MERGE (masses add, momentum conserved, radius from combined volume);
    the impact energy 1/2 mu v_rel^2 becomes HEAT.
  - heat: one number per moon. Sources: merge energy, the star's light (equilibrium ~ r^-1/2, the real law).
    Cooling toward that equilibrium over COOL_TAU (a declared speed-up).
  - walls: a world-fixed cube of half-width BOX_W; a body moving out of it has its outward speed reversed x WALL_E
    (toy rule 1). Velocity only, no position is set.
  - ring: GRAINS on the GPU (ring.comp), each a massless test particle in the gravity of the star + the live moons.
    A grain touching a moon or the star is absorbed (gone). Walls reflect grains too.
  - your hand: boop (a velocity kick at the cursor), grab / throw (mouse mode 2). Reset = a fresh system.
STEP 2 (scope.md 2026-10-21 STEP 2 PLAN): two ships as one team push disturbed moons back toward their home orbits with
lasers and nukes. Every push is ABLATION: the moon loses mass J / V_EJ and that mass becomes ejecta grains (GPU pool).
"""
import json
import math
import os
import sys
import time
import importlib
from collections import deque

import moderngl
import numpy as np

try:
    import rebound
except ImportError:      # the renderer venv has it (5.2.2); without it nothing moves and the log says so
    rebound = None

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_lib"))
import hand  # noqa: E402
import kepler  # noqa: E402
importlib.reload(hand)
importlib.reload(kepler)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ringbrain  # noqa: E402  (2026-10-24 RL BRAIN, scope.md)
importlib.reload(ringbrain)
import losslog  # noqa: E402  (2026-10-28 LOSS LOG: lost-moon windows for the rescue clone, scope.md)
importlib.reload(losslog)
import gravskin  # noqa: E402  (2026-11-05 GRAVITY SKIN, scope.md)
importlib.reload(gravskin)

# 2026-11-05 LAG FIX (user: "a lag every minute or so"): see step() -- gc.freeze() of the long-lived objects
import gc as _gc  # noqa: E402
_GC_T = {}
GC_FREEZE_S = 120.0       # 2026-11-05 LAG FIX: re-freeze the long-lived objects every this many real seconds
_gc.callbacks[:] = [c for c in _gc.callbacks if getattr(c, "__name__", "") != "_gc_probe"]   # (the lag hunt's probe)


class _NS:
    """A live view of this module's globals for ringbrain (the renderer loads sim.py without sys.modules)."""
    def __init__(self, g):
        self.__dict__ = g


_SELF = _NS(globals())


def _cross(a, b):
    """3-vector cross product without numpy's generic overhead (np.cross was 60 % of a ship job's CPU, 2026-10-23)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])

# ---- units: G = 1, star mass = 1, length = the ring's inner edge. Orbit period at r: 2 pi r^1.5 sim units.
SIM_RATE = 0.6            # sim units per real second (inner ring edge: one orbit ~10 s)
DT_MAX = 0.05             # s: a longer frame slows the sim instead of jumping
# SIM SPEED (2026-11-05, scope.md): the whole world runs at SIM_SPEED x; above 1x as ceil(speed) sub-steps per frame,
# each no longer than the 1x step (the ships/nukes/rules keep the h they were tuned on). Remote: SPEED - / 1X / +.
SPEED_LADDER = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
SIM_SPEED = 1.0
SPEED_MAX = 5.0           # the phone brain lowers this (its GPU/CPU budget)
STAR_R = 0.22             # star radius (collision + drawn)
R_IN, R_OUT = 1.0, 2.4    # ring grains are born on circular orbits between these (2026-11-05: 0.75 tried, reverted: scope.md)
BOX_W = 3.0 * R_OUT       # box half-width (scope: walls at ~3x the ring's outer radius) -- 2026-10-24: walls gone,
WALL_E = 0.85             # toy rule 1: wall restitution (unused since 2026-10-24)
R_EXIT = BOX_W            # 2026-10-24 (user): farther than this from the star on an open orbit = left the system
RECENTER_EVERY = 1.0      # sim units between shifts to the star's frame (position + velocity)
HERD_ON = False           # 2026-10-24: the star is always home (star-centred frame) -> no herding
# the three moons: (name, orbit radius, GM, radius, inclination deg, start angle deg). Masses are unboosted and in the
# range of real moons vs their planet (Titan 2.4e-4, Moon/Earth 1.2e-2). Radii = drawn = collision radius: much bigger
# than a real moon of that mass (so you can hit them) -- declared in the ledger.
# 2026-10-22 (user): A + B = a HORSESHOE PAIR sharing one lane (like Janus / Epimetheus), masses x10 so a swap comes
# every ~5 min (x20 breaks the dance: tested). They start opposite each other, split around the lane PAIR_A by the
# horseshoe integral C = 1.86 (turnaround ~21 deg). C = the outer shepherd just outside the ring edge (2.55: stable
# with the pair; 2.62 = the pair's 2:1 resonance broke it).
PAIR = ("A", "B")
PAIR_A = 1.45
_mA, _mB = 2.0e-4, 5.0e-4
_DA = PAIR_A * math.sqrt(8.0 * (_mA + _mB) / 3.0 * (1.86 - 1.5))
MOONS = [
    ("A", PAIR_A + _DA * _mB / (_mA + _mB), _mA, 0.065, 0.0, 320.0),   # the pair: A outside B to start ...
    ("B", PAIR_A - _DA * _mA / (_mA + _mB), _mB, 0.085, 0.0, 140.0),   # ... opposite each other
    ("C", 2.55, 3.0e-5, 0.075, 0.0, 250.0),   # the outer shepherd, just outside the ring edge (2.4)
]
N_MOONS = len(MOONS)
# heat (dimensionless "temperature", 1.0 = melted). Light: T_eq(r) = T_STAR_EQ * sqrt(STAR_R / r) (the real r^-1/2
# law), scaled so a moon melts by light alone only when it nearly touches the star. Impacts: dT = E / (HEAT_C * m).
T_STAR_EQ = 1.15          # T_eq at the star's surface (> 1: skimming the star melts you)
HEAT_C = 0.02             # heat capacity per unit mass (sim energy units per unit T): a ~0.15 v_rel merge melts
COOL_TAU = 20.0           # s (REAL seconds): relax toward T_eq over this. Real: millions of years. Declared speed-up.
STAR_LUM = 1.0            # current stellar luminosity multiplier (slow activity cycle; image + ring + t_eq)
STAR_CYCLE = 180.0        # sim units per activity cycle (3 minutes at 0.6 sim/s): declared, not a physical period
SKIN_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_skin.txt")   # 2026-10-26: the chosen colour/skin survives reloads + brain restarts


def _load_skin():
    try:
        return max(0, min(len(STAR_MODES) - 1, int(open(SKIN_FILE).read().strip())))
    except (OSError, ValueError):
        return 0


def _save_skin(k):
    try:
        os.makedirs(os.path.dirname(SKIN_FILE), exist_ok=True)
        with open(SKIN_FILE + ".tmp", "w") as fh:
            fh.write(str(int(k)))
        os.replace(SKIN_FILE + ".tmp", SKIN_FILE)
    except OSError:
        pass


# DEBRIS ORIGIN TAGS (2026-10-26, scope.md SKINS): every debris queue carries which body it came from; the spawners
# write it into the grain's velocity.w, the splat packs it into a second accumulator (u_accTag) and the image pass
# tints ring material toward its parent's hue in a skin. Desktop only: the PHONE brain sets ORIGIN_TAGS = False.
ORIGIN_TAGS = True
TAG_OF = {"A": 1, "B": 2, "C": 3}


def _tag(nm):
    """1..3 = moons A B C, 4 = the feed moon (or any other moon), 5 = the star's own plasma."""
    if nm == "star":
        return 5
    return TAG_OF.get(nm, 4)


STAR_TAP_COLOUR = False   # 2026-10-26: the PHONE brain sets True (a tap on the star cycles the colour); the desktop has buttons + its own star poke
STAR_MODES = ("white/blue", "orange", "red", "phone", "laser", "radar", "gravity", "loud")   # live image palette (3, 4 = SKINS 2026-10-26); the sim physics does not change
# 2026-11-21 LOUD (scope.md): skin 7 here (image.glsl LOUD_SKIN 7), the phone brain moves it last (phone skin 8): purple star, gloom, ship cones
# ---- STELLAR WEATHER (2026-10-22): automatic flares/CMEs. These are declared toy intensities, not solar measured
# fluences. The star is a point mass; the flare is a directional radiation/plasma pulse + an image plume.
FLARE_FIRST = 8.0          # sim units until the first eruption after a fresh start
FLARE_GAP = 26.0           # nominal pause between eruptions (shorter when spots are high)
FLARE_SIM = 4.5            # image/physical pulse duration in sim units (long enough to see the loop rise)
FLARE_COS = math.cos(math.radians(36.0))   # CME cone half-angle
FLARE_J = 5.0e-6           # momentum delivered to a moon at the cone centre (light push: no mass loss)
FLARE_RING_ACC = 0.05      # ring-grain acceleration scale during the pulse (massless tracers; visual wave)
# the hand
BOOP_DV = 0.20            # sim speed units (a moon at r 1.65 moves at 0.78): a hard poke along the view ray
GRAB_FOLLOW_S = 0.08      # s: a grabbed moon catches up with the cursor this fast (velocity set by YOUR hand)
GRAB_THROW = 1.0          # x the cursor's own speed on release
# HAND ON THE RING (2026-10-22): a poke on empty ring = SPLASH, a hold on empty ring (grab mode) = PLOW
SPLASH_R, SPLASH_T, SPLASH_DV = 0.18, 0.3, 0.25   # radius, duration (sim units), total speed given at the centre
PLOW_R, PLOW_A = 0.12, 0.8                        # radius, push (accel at the centre) while held
PICK_SLACK = 0.12         # world units added to a moon's radius when picking under the cursor
# camera (image.glsl + ring.comp read the same uniforms; hand.ray uses the same maths)
CAM_EL = math.radians(28.0)
CAM_AZ = math.radians(0.0)
CAM_FOV = 0.20            # uv = (frag - res/2) / min(res) * 2 * FOV  (hand.ray's convention)
CAM_D = R_OUT * 1.08 / CAM_FOV   # the ring's outer edge just inside the square's sides
# 2026-10-22: second camera preset for the tall Pixel crop. One physical camera, toggled live by the pad's
# `Moon Shocks` switch (ON = portrait). Pull back enough that the ring's full width fits the 1280-wide portrait
# crop; a slightly higher elevation uses a little more of the tall frame. Both image and ring use this camera.
CAM_MODE = "normal"
PORTRAIT_EL = math.radians(32.0)
PORTRAIT_AZ = math.radians(0.0)
PORTRAIT_ROLL = math.radians(90.0)   # put the ring's long axis top-to-bottom in the tall crop
PORTRAIT_ZOOM = 1.20      # multiply CAM_D; 1.0 = the square/square-preset framing
# 2026-10-23 RIDE-ALONG CAM (scope.md; drawing only): cam_mode 2 = chase ship0, 3 = chase ship1, 4 = sit on C.
RIDE_BACK, RIDE_UP, RIDE_AHEAD = 0.30, 0.07, 0.6   # chase: behind along the smoothed velocity, up = ring normal
RIDE_FOV = 0.55           # wider than the orbit cam's 0.20
RIDE_TAU = 0.25           # s: easing of the camera position + look point
_RIDE = dict(ro=None, at=None, dir=None)   # eased state, reset when the mode changes / the target is lost
RIDEP_W = 5.0             # 2026-11-21 AUTOPILOT RIDE view: rad/s of the critically damped follow of the ship's orientation
_RIDEP = dict(fw=None, up=None, vf=None, vu=None)   # the RIDE view's own nose / up (+ rates); None = outside RIDE
RIDE_MODES = {2: "ship0", 3: "ship1", 4: "C"}   # (the phone brain's old hook; the desktop uses cam_list() since 10-24)
# 2026-10-24 (user: port the phone's cams): every live moon gets a SIT cam, + the SUN cam: behind ship B looking at the
# sun THROUGH the ship (position locked to the ship, look point eased), as on the phone.
SUNCAM_SHIP, SUNCAM_BACK, SUNCAM_UP = "ship1", 0.30, 0.10
# 2026-10-23 CAM STEERING (scope.md; drawing only): the pad's sticks fly a FREE camera. joystick = move, joystick2 = look.
FREE_MOVE, FREE_LOOK, FREE_DEAD, FREE_STEP = 2.5, 0.9, 0.10, 0.25   # units/s, rad/s, stick deadzone, dpad climb step
STICK_MOVE, STICK_LOOK = "joystick", "joystick2"
CAM_PRESETS = ("normal", "portrait", "RIDE ship A", "RIDE ship B", "SIT on C", "COCKPIT")   # cam_mode slider 0..5


def _is_moon(w, nm):
    return nm is not None and nm in w["ids"] and kind(nm) == "moon"    # (step() shadows kind() with a local)


def mass_target(nm):
    """2026-10-24: a slot's DESIGN mass (MOONS); a refilled / swollen moon is trimmed back to it."""
    return {m[0]: m[2] for m in MOONS}.get(nm)


def cam_list(w):
    """2026-10-24: the dpad's camera cycle -> [(label, ride target or None)]: normal, portrait, ship A, ship B, every
    live moon, the sun cam. A ride target is a body name, or "sun" for the sun cam."""
    out = [("normal", None), ("portrait", None), ("RIDE ship A", "ship0"), ("RIDE ship B", "ship1")]
    ids = w["ids"] if w.get("sim") is not None else []
    out += [(f"SIT on {nm}", nm) for nm in ids if kind(nm) == "moon"]
    out.append(("SUN through ship B", "sun"))
    out.append(("COCKPIT", "cockpit"))
    out.append(("RIDE", "pilot"))                         # 2026-11-21 AUTOPILOT: first person while the pilot flies
    return out
_FREE = dict(ro=None, yaw=0.0, pitch=0.0)


def _dz(v):
    return 0.0 if abs(v) < FREE_DEAD else float(v)


def free_engage(ro, fw):
    """Start the free camera from the pose the screen shows right now."""
    _FREE["ro"] = np.array(ro, dtype=float)
    _FREE["yaw"] = math.atan2(fw[1], fw[0])
    _FREE["pitch"] = math.asin(max(-1.0, min(1.0, fw[2])))


def free_update(mx, my, lx, ly, climb, dt):
    _FREE["yaw"] -= lx * FREE_LOOK * dt                     # stick right = look right (right = fw x z)
    _FREE["pitch"] = max(-1.5, min(1.5, _FREE["pitch"] + ly * FREE_LOOK * dt))
    fw, rt, _ = free_basis()
    ro = _FREE["ro"] + (fw * my + rt * mx) * FREE_MOVE * dt + np.array([0.0, 0.0, climb * FREE_STEP])
    _FREE["ro"] = np.clip(ro, -CAM_D * 1.5, CAM_D * 1.5)      # never lost: the orbit cam sits outside the box


def free_basis():
    y, p = _FREE["yaw"], _FREE["pitch"]
    fw = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    rt = _cross(fw, [0.0, 0.0, 1.0]); rt /= max(float(np.linalg.norm(rt)), 1e-9)
    return fw, rt, _cross(rt, fw)



def cam_fov():
    return COCKPIT_FOV if CAM_MODE in ("cockpit", "pilot") else RIDE_FOV if CAM_MODE in ("ride", "free") else CAM_FOV


# 2026-10-24 PLAYER SHIP (scope.md; user's binds): "shipP" = a third massless REBOUND ship, YOUR HAND. Cockpit view,
# Flight Assist OFF: thrust changes the velocity, the sticks change the SPIN (both persist). Xbox (xpad bridge):
# left stick x = roll, y = pitch (forward = nose down), right stick x = yaw, RT/LT = forward/back thrust, RB = twin
# wing lasers (laser_push, like the AI's), LB = boost. Wrecks on contact like any ship, back on the park orbit later.
PLAYER = "shipP"
PLAYER_A = 1.5            # thrust (sim units / su^2; gravity at A's lane ~0.5)
PLAYER_A_VERT = 0.9       # vertical thrusters (right stick up/down; user 2026-10-24), weaker than the main drive
PLAYER_BOOST = (3.0, 1.2, 3.0)   # boost: x thrust, seconds (real), cooldown seconds
PLAYER_ROT_ACC = 2.0      # rad/s^2 of spin per full stick (real time)
PLAYER_ROT_MAX = 4.0      # rad/s cap per axis
PLAYER_WING = (0.022, 0.012, 0.02)   # laser emitters: sideways, below, ahead of the cockpit (world units)
PLAYER_LASER_RANGE = 3.0
WAKE_R, WAKE_A = 0.012, 0.8      # the ship's wake through the ring (splash: 0.18)
COCKPIT_FOV = 0.60
# ---- MINIMAP HUD (2026-10-26, scope.md; drawing only): _lib/minimap_hud.glsl draws it from hud_uniforms(). The phone
# brain sets HUD_CORNER / HUD_PAD / HUD_SIZE for its screen (top right, below the status bar).
HUD_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_hud.txt")   # "1" / "0": survives reloads + restarts
HUD_CORNER = (0.0, 0.0)   # (x 0 left / 1 right, y 0 bottom / 1 top): desktop = bottom left (user)
HUD_PAD = None            # px inset from that corner; None = AUTO: the desktop renderer shows every head a CENTRED crop
                          # of the square canvas (portrait heads ~0.448 x the width, landscape 0.5625 x the height), so
                          # a canvas corner is cut off somewhere -- the HUD sits in the corner of the part EVERY head shows
HUD_SIZE = 0.10           # one map = this x min(canvas)
HUD_EXTENT = 3.3          # map half-extent in world units (C's eccentric apocentre 3.06 fits)
HUD_EVERY = 0.25          # s between text / goal-orbit refreshes
HUD_NAMES = dict(normal="NORMAL", star_sling="STAR SLING", star_farm="REFILL",   # (2026-11-05 MODE STRIP: removed
                 rosette="ROSETTE", weave="WEAVE", free="FREE", dual_ring="DUAL RING", polar_ring="POLAR RING",   # modes -> .get fallback)
                 **{"return": "RETURN"})
_SAVE_HUD = {"text": None}   # SAVE STATES: HUD line 2 while the remote picks a slot (api.inputs["savestate_hud"])
_HUD = dict(on=None, t=-1e9, u={}, pos=None, drag=None,   # pos = dragged block corner (canvas px, bottom left)
            menu=None, slots=[], cam=None, cam_cur=None, ring_src=None)   # 2026-11-21 MAP MENU + REAL RING (below)
# ---- 2026-11-21 MINIMAP REAL RING + MAP MENU (scope.md, user-decided). REAL RING: each ring drawn in its ACTUAL plane with
# its radial DENSITY -- the source is the ring's binned profile (desktop: pack_update's rad_d + the bins' planes rad_n =
# the summed unit angular momenta; phone: the brain hands in the shader's packd rows 2 + 4..6 via hud_ring_src). A bin
# is split between the equatorial and the POLAR ring by its tilt from the equatorial plane (_hud_ring); per ring: the
# weighted mean plane + HUD_RING_NB radius bins of the mean density.
HUD_RING_NB = 8           # radius bins per ring on the map (u_hrd*a = bins 0..3, u_hrd*b = 4..7, over RING_BAND)
HUD_RING_FLAT = 0.9       # bins with |n.z| >= this give the equatorial plane (fallback: >= HUD_RING_POLAR)
HUD_RING_POLAR = 0.5
HUD_RING_DEAD = math.radians(10.0)   # a bin tilted less than this from the equatorial plane is all equatorial (warps)
HUD_RING_ON = 0.03        # the polar ring is drawn once one of its bins holds this x a fresh ring's density
# MAP MENU (btop-style): a tap / click on the minimap opens it -- the map goes big (FREE's size) at the top of the visible
# area, a list of rows below it (u_hmenu + u_ht15..u_ht26: one row of HUD_MENU_COLS chars per vec4, 4 chars per float,
# 6 bits each = code - 32). A row with > opens a sub-list, < goes back, a tap outside closes it. In FREE (its big map open)
# the map + chip row stay the editor's: the chip MENU opens / closes the menu there.
HUD_MENU_ROWS = 12        # rows at most (u_ht15..u_ht26)
HUD_MENU_COLS = 16
HUD_MENU_ROW = 0.015      # row height x min(canvas) (desktop; the phone brain sets its own)
HUD_MENU_TOP = None       # px from the canvas top to the chip row over the big block while the menu is open; None = AUTO:
                          # the desktop's 1920x1080 head shows the canvas's centred band of 0.5625 x its height -> 20 px
                          # inside that band's top (the portrait heads show the full height)
HUD_MENU_MODES = ("normal", "star_sling", "rosette", "weave", "dual_ring", "polar_ring", "free")
HUD_MENU_CAMS = None      # the host's camera stops (phone brain: TOUCH / FLY / [RIDE] / MOON); None = cam_list (desktop)


def hud_on():
    if _HUD["on"] is None:
        try:
            f = open(HUD_FILE).read().split()            # "1" or "1 x y" (2026-10-26: dragged with MOUSE GRAB)
            _HUD["on"] = bool(f) and f[0] == "1"
            if len(f) >= 3:
                _HUD["pos"] = (float(f[1]), float(f[2]))
        except (OSError, ValueError):
            _HUD["on"] = False
    return _HUD["on"]


def _hud_write():
    try:
        os.makedirs(os.path.dirname(HUD_FILE), exist_ok=True)
        with open(HUD_FILE, "w") as fh:
            fh.write(("1" if _HUD["on"] else "0") + ("" if _HUD["pos"] is None else
                     f" {_HUD['pos'][0]:.0f} {_HUD['pos'][1]:.0f}") + "\n")
    except OSError:
        pass


HUD_SIZE_FREE = 0.20      # 2026-11-08 FREE MODE: the big map, centred (fits the portrait heads' strip, 0.448 x canvas)


def _hud_rect(canvas, big=False):
    """(x0, y0, W, H) of the HUD block in canvas px -- the same layout maths as minimap_hud.glsl."""
    cw, ch = float(canvas[0]), float(canvas[1])
    S = (HUD_SIZE_FREE if big else HUD_SIZE) * min(cw, ch)
    W = 2.0 * S + 0.04 * S
    H = S + 0.04 * S + 28.0 * W / 120.0
    if big:
        if _HUD["menu"] is not None:                     # 2026-11-21 MAP MENU: the block at the top, the list below it
            top = HUD_MENU_TOP if HUD_MENU_TOP is not None else 0.5 * (ch - 0.5625 * ch) + 20.0
            return 0.5 * (cw - W), ch - top - (FREE_CHIP_H + 1.0) * W / 120.0 - H, W, H
        return 0.5 * (cw - W), 0.5 * (ch - H), W, H
    if _HUD["pos"] is not None:
        return _HUD["pos"][0], _HUD["pos"][1], W, H
    px, py = _hud_pad(canvas)
    x0 = cw - px - W if HUD_CORNER[0] > 0.5 else px
    y0 = ch - py - H if HUD_CORNER[1] > 0.5 else py
    return x0, y0, W, H


def hud_drag(w, xy, held, canvas):
    """MOUSE GRAB on the HUD (2026-10-26, user): a press inside the block picks it up, it follows the cursor, release =
    saved. True while the HUD has the mouse (the grab of moons / the ring plow then stays out of it)."""
    d = _HUD["drag"]
    if not hud_on():
        _HUD["drag"] = None
        return False
    x0, y0, W, H = _hud_rect(canvas)
    if held and d is None:
        if x0 <= xy[0] <= x0 + W and y0 <= xy[1] <= y0 + H:
            _HUD["drag"] = (xy[0] - x0, xy[1] - y0)
            return True
        _HUD["drag"] = False                             # the press began elsewhere: not ours until released
        return False
    if held and d:
        cw, ch = float(canvas[0]), float(canvas[1])
        _HUD["pos"] = (min(max(xy[0] - d[0], 0.0), cw - W), min(max(xy[1] - d[1], 0.0), ch - H))
        return True
    if not held and d is not None:
        _HUD["drag"] = None
        if d:
            _hud_write()
            w["log"].append(f"HUD moved to ({_HUD['pos'][0]:.0f}, {_HUD['pos'][1]:.0f}) px")
            return True
    return False


def hud_toggle(w):
    _HUD["on"] = not hud_on()
    _HUD["t"] = -1e9
    _HUD["menu"] = None                                  # 2026-11-21 MAP MENU: the HUD button closes it too
    _hud_write()
    w["log"].append(f"HUD {'on' if _HUD['on'] else 'off'}")


def free_map_small(w, why):
    """2026-11-22 FREE MAP BACK (user: "I just need a way"): FREE's big map -> the small one, the goals stay held:
    free_map off, the menu closed, the HUD on (the small map IS the HUD; MAP MENU's HUD OFF may have left it off)."""
    w["free_map"] = False
    _HUD["menu"] = None
    if not hud_on():
        _HUD["on"] = True
        _hud_write()
    _HUD["t"] = -1e9
    w["log"].append(f"FREE: map small ({why}) -- goals still held")


def hud_button(w):
    """The HUD button (phone notification, desktop remote / pad "HUD"): FREE with its big map open -> the small map (the
    pre-menu "HUD = map open / closed", 2026-11-22: the HUD stays on); otherwise the HUD on / off. True = shrunk."""
    if w.get("sim") is not None and w.get("mode") == MODE_FREE and w.get("free_map", True):
        free_map_small(w, "HUD button")
        return True
    hud_toggle(w)
    return False


def _hud_text(w):
    """Three 20-char lines: mode + lock / phase; ring + the brain's job (or the phone's pending pick); moon masses."""
    md = w.get("mode", MODE_NORMAL)
    if md == MODE_FREE:                                  # 2026-11-08 FREE MODE: the editor's own three lines
        return _free_hud_text(w)
    l1 = HUD_NAMES.get(md, str(md).upper())
    f = w.get("form") or {}
    if md in TRACK_MODES and f.get("lock"):
        l1 += " LOCK"
    elif md in STAR_KINDS:
        st0 = w.get("star") or {}
        l1 += " " + str(st0.get("stage") if md in DUAL_KINDS and st0.get("phase") == "hold" and st0.get("stage")
                        else st0.get("phase", "")).upper()
    elif md == MODE_ROSETTE and (w.get("rosette") or {}).get("phase") == "lock":
        l1 += " LOCK"
    if w.get("mode_trim"):
        l1 += " TRIM"
    if SIM_SPEED != 1.0:                                 # SIM SPEED (2026-11-05)
        l1 = l1[:14] + f" {SIM_SPEED:g}X".replace("0.", ".")
    bj = w.get("brain_job")
    tm = w["team"]
    if w.get("hud_pick"):
        job = "PICK " + HUD_NAMES.get(w["hud_pick"], str(w["hud_pick"]).upper())
    elif ringbrain.active():
        job = "AI " + ("RULES" if bj is None else (bj[0] + (" " + bj[1] if bj[1] else "")).upper())
    else:
        job = ("TEAM " + str(tm.get("mode") or "").upper() + " " + str(tm["target"])) if tm.get("target") else "TEAM IDLE"
    if _SAVE_HUD.get("text"):                           # SAVE STATES (2026-11-04): the remote's pick / last save
        l2 = str(_SAVE_HUD["text"])[:20]
    elif md in DUAL_KINDS and not w.get("hud_pick"):     # DUAL RING: the two rings' shares instead of the job
        rf = float(w.get('ring_frac', 1.0))           # 2026-11-05 (user): RING = the whole ring (same target as
        l2 = (f"RING {100.0 * rf:.0f}% "              # always), RETRO = the share of it spinning backwards
              + (f"POLAR{'-' if w.get('polar_sense') == -1 else '+'} "   # 2026-11-21 POLAR SENSE: the dominant sense's share
                 f"{100.0 * float(w.get('ring_polar_dom', 0.0)) / max(rf, 1e-6):.0f}%" if md == MODE_POLAR else
                 f"RETRO {100.0 * float(w.get('ring_retro', 0.0)) / max(rf, 1e-6):.0f}%"))   # (POLAR RING 2026-11-06)
    else:
        l2 = f"RING {100.0 * float(w.get('ring_frac', 1.0)):.0f}% {job}"
    ms = []
    for m in MOONS:
        nm = m[0]
        if nm in w["ids"] and m[2]:
            ms.append(f"{nm}{_pp(w, nm).m / m[2] * 100.0:4.0f}")
        else:
            ms.append(f"{nm}   -")
    return [l1, l2, " ".join(ms)]


def _hud_goals(w):
    """Goal orbit per slot A/B/C as (a P, e), (b Q, on): the formation's conic, else the slot's target circle."""
    out = []
    md = w.get("mode", MODE_NORMAL)
    try:
        sheet = ringbrain.goal_sheet(_SELF, w)["slots"] if w["sim"] is not None else {}
    except Exception:
        sheet = {}
    for nm in ("A", "B", "C"):
        g = None
        if nm in w["ids"]:
            if md in TRACK_MODES:
                g = _form_goal(w, nm)[0]
            if g is None and sheet.get(nm, {}).get("a") and not (md in STAR_KINDS and nm == "C"):
                g = (float(sheet[nm]["a"]), 0.0, 0.0, 0.0, 0.0)
            if g is None and md in STAR_KINDS and nm == "C":   # 2026-11-21: C's star-hold orbit (in its plane)
                sg = _hud_star_goal(w)
                if sg is not None:
                    a, n_pl = sg
                    p, q = (_plane_basis(n_pl) if n_pl is not None else
                            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])))
                    out.append(((float(p[0] * a), float(p[1] * a), float(p[2] * a), 0.0),
                                (float(q[0] * a), float(q[1] * a), float(q[2] * a), 1.0)))
                    continue
        if g is None:
            out.append(((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
            continue
        p, q, _ = _form_frame(g)
        a, e = float(g[0]), float(g[1])
        aP, bQ = p * a, q * (a * math.sqrt(max(1.0 - e * e, 0.0)))
        out.append(((float(aP[0]), float(aP[1]), float(aP[2]), e), (float(bQ[0]), float(bQ[1]), float(bQ[2]), 1.0)))
    return out


def _hud_star_goal(w):
    """2026-11-21 (scope.md MINIMAP REAL RING): C's goal conic in STAR_KINDS = the orbit the star hold flies it to -- why the
    sheet's circle was skipped there: C is slung (brake / plunge: falling to the star, no goal conic) and then held
    RETROGRADE / POLAR, not on the sheet's prograde slot circle. CATCH / HOLD: a circle of the hold's size (the DUAL lane
    it is changing to (xfer), else a_hold / STAR_HOLD_A; a prograde exit catch goes home) in C's plane (_plane_n: the
    polar plane once the swing set it, else the ring plane). (a, plane normal or None), or None (no goal conic)."""
    st = w.get("star") or {}
    if st.get("phase") not in ("catch", "hold"):
        return None
    sense = float(st.get("sense", -1.0))
    xf = st.get("xfer") if st.get("dual") else None
    if xf is not None:
        a = float(xf)
    else:
        a = float((st.get("a_hold") or STAR_HOLD_A) if sense < 0.0 else w["home"].get("C", 2.55))
    return a, _plane_n(w, st.get("moon", "C"))


def hud_ring_src(rc, d, n):
    """The ring's binned profile for the map (REAL RING): bin centres rc, density d (x a fresh ring), the bins' plane
    normals n = (n_x row, n_y row, n_z row). Desktop: pack_update; phone: the brain (packd rows 2, 4, 5, 6)."""
    _HUD["ring_src"] = ([float(x) for x in rc], [float(x) for x in d], [[float(x) for x in row] for row in n])


def _hud_ring(w):
    """[((n_x, n_y, n_z, on), [HUD_RING_NB densities])] for ring 0 (equatorial) and ring 1 (polar). A bin's plane n is the
    MIX of the rings crossing it (the polar ring's lanes 2.05-2.25 lie inside the prograde ring): the equatorial plane n_eq
    = the weighted mean of the clearly flat bins (|n.z| >= HUD_RING_FLAT), then per bin its tilt theta from n_eq splits
    the density (polar share = sin t / (sin t + cos t) of t = theta past HUD_RING_DEAD, rescaled to 0..90 deg: unit
    angular momenta add up as a n_eq + b n_pol, a / b = cos / sin) and the part of n perpendicular to n_eq is the polar
    ring's plane. Plain loops (the Rust core repeats them line for line). No profile yet: the flat band R_IN..R_OUT at
    the ring gauge, no polar ring."""
    nb = HUD_RING_NB
    b0, b1 = RING_BAND
    src = _HUD["ring_src"]
    if src is None:
        rf = float(w.get("ring_frac", 1.0))
        dd = []
        for k in range(nb):
            r = b0 + (k + 0.5) * (b1 - b0) / nb
            dd.append(rf if R_IN <= r <= R_OUT else 0.0)
        return [((0.0, 0.0, 1.0, 1.0), dd), ((0.0, 0.0, 1.0, 0.0), [0.0] * nb)]
    rc, d, n = src
    m = len(rc)
    ex = ey = 0.0
    ez = 0.0
    for flat in (HUD_RING_FLAT, HUD_RING_POLAR):         # the clearly flat bins; none -> every flat-ish one
        for i in range(m):
            if d[i] > 0.0 and abs(n[2][i]) >= flat:
                s = d[i] * rc[i] if n[2][i] >= 0.0 else -d[i] * rc[i]
                ex += s * n[0][i]
                ey += s * n[1][i]
                ez += s * n[2][i]
        if ex * ex + ey * ey + ez * ez > 0.0:
            break
    L = math.sqrt(ex * ex + ey * ey + ez * ez)
    if L <= 0.0:
        ex, ey, ez, L = 0.0, 0.0, 1.0, 1.0
    ex, ey, ez = ex / L, ey / L, ez / L
    de, dp, cnt = [0.0] * nb, [0.0] * nb, [0] * nb
    qs = []                                              # (weight, q-hat) of every bin with a polar share
    for i in range(m):
        c = abs(n[0][i] * ex + n[1][i] * ey + n[2][i] * ez)
        sg = 1.0 if n[0][i] * ex + n[1][i] * ey + n[2][i] * ez >= 0.0 else -1.0
        qx, qy, qz = n[0][i] - sg * c * ex, n[1][i] - sg * c * ey, n[2][i] - sg * c * ez
        sq = math.sqrt(qx * qx + qy * qy + qz * qz)
        th = max(0.0, math.atan2(sq, c) - HUD_RING_DEAD) * (0.5 * math.pi) / (0.5 * math.pi - HUD_RING_DEAD)
        f = math.sin(th) / (math.sin(th) + math.cos(th))
        j = i * nb // m
        cnt[j] += 1
        de[j] += d[i] * (1.0 - f)
        dp[j] += d[i] * f
        if d[i] > 0.0 and f > 0.0 and sq > 1e-9:
            qs.append((d[i] * rc[i] * f, qx / sq, qy / sq, qz / sq))
    de = [de[j] / max(cnt[j], 1) for j in range(nb)]
    dp = [dp[j] / max(cnt[j], 1) for j in range(nb)]
    out = [((ex, ey, ez, 1.0), de)]
    px = py = pz = 0.0
    if qs:
        ref = qs[0]
        for q in qs:                                     # the heaviest bin's q sets the sign (q is an axis)
            if q[0] > ref[0]:
                ref = q
        for q in qs:
            s = q[0] if q[1] * ref[1] + q[2] * ref[2] + q[3] * ref[3] >= 0.0 else -q[0]
            px += s * q[1]
            py += s * q[2]
            pz += s * q[3]
    L = math.sqrt(px * px + py * py + pz * pz)
    if L <= 0.0:
        out.append(((0.0, 0.0, 1.0, 0.0), dp))
    else:
        out.append(((px / L, py / L, pz / L, 1.0 if max(dp) > HUD_RING_ON else 0.0), dp))
    return out


# ---- MAP MENU model (2026-11-21): rows, layout, taps. The world's actions (MODE, HUD off, the desktop's camera) are done
# here; the host does the phone's camera stops, SAVE and LOAD (hud_menu_tap returns them).
def hud_menu_lists(slots=None):
    """The host's save slots (names, newest first) for the SAVE / LOAD pages."""
    _HUD["slots"] = [str(s_) for s_ in (slots or [])]
    _HUD["t"] = -1e9


def _hud_menu_set(menu):
    _HUD["menu"] = menu
    _HUD["t"] = -1e9                                     # redraw the HUD now


def _hud_menu_row_text(label, sub):
    return (label[:HUD_MENU_COLS - 2].ljust(HUD_MENU_COLS - 1) + ">") if sub else label[:HUD_MENU_COLS]


def _hud_menu_rows(w):
    """The open page's rows [(text, action)]; action None = an inert row."""
    m = _HUD["menu"] or {}
    pg = m.get("page", "root")
    if pg == "root":
        return [(_hud_menu_row_text("MODE", True), ("page", "mode")), (_hud_menu_row_text("CAMERA", True), ("page", "cam")),
                (_hud_menu_row_text("SAVE", True), ("page", "save")), (_hud_menu_row_text("LOAD", True), ("page", "load")),
                ("HUD OFF", ("hud_off", ""))]
    rows = [("< " + dict(mode="MODE", cam="CAMERA", save="SAVE", load="LOAD").get(pg, ""), ("back", ""))]
    if pg == "mode":
        cur = w.get("mode", MODE_NORMAL)
        for md in HUD_MENU_MODES:
            rows.append((("> " if md == cur else "  ") + HUD_NAMES.get(md, md.upper()), ("mode", md)))
    elif pg == "cam":
        if HUD_MENU_CAMS is not None:
            labs = [str(c) for c in HUD_MENU_CAMS]
        else:
            labs = [c[0] for c in cam_list(w)] if w.get("sim") is not None else []
        for lb in labs:
            rows.append((("> " if lb == _HUD["cam_cur"] else "  ") + lb.upper().replace("THROUGH", "VIA"), ("cam", lb)))
    elif pg == "save":
        rows.append(("+ NEW SLOT", ("save", "")))
        for s_ in _HUD["slots"]:
            rows.append(("  " + s_, ("save", s_)))
    elif pg == "load":
        for s_ in _HUD["slots"]:
            rows.append(("  " + s_, ("load", s_)))
        if len(rows) == 1:
            rows.append(("  (NO SLOTS)", None))
    rows = [(t.upper()[:HUD_MENU_COLS], a) for t, a in rows[:HUD_MENU_ROWS]]
    k = m.get("sure")
    if k is not None and k < len(rows) and rows[k][1] is not None:
        rows[k] = (("SURE " + rows[k][1][1])[:HUD_MENU_COLS].upper(), rows[k][1])
    return rows


def _hud_menu_list(canvas, n):
    """(x0, top, row height, W) of the menu's list in canvas px: below the big block, as wide as it."""
    x0, y0, W, _ = _hud_rect(canvas, True)
    rh = min(HUD_MENU_ROW * min(float(canvas[0]), float(canvas[1])), 9.0 * W / (6.0 * HUD_MENU_COLS + 2.0))
    return x0, y0 - 0.5 * W / 120.0, rh, W


def hud_menu_toggle(w):
    """Open (the root page) / close the menu -- the FREE chip MENU, and a tap on the small map."""
    if _HUD["menu"] is None:
        _hud_menu_set(dict(page="root", sure=None))
        w["log"].append("MAP MENU open")
    else:
        _hud_menu_set(None)
        w["log"].append("MAP MENU closed")


def hud_menu_tap(w, canvas, xy, dry=False):
    """A tap (phone) / click (desktop) at canvas px xy (y up) -> (taken, action). Closed: a tap on the small map opens the
    menu (FREE with its big map open: never -- its chip MENU does). Open: a row acts, the map and chip row in FREE stay
    the editor's (not taken), any other tap closes the menu. FREE (2026-11-22 FREE MAP BACK): with its big map open a tap
    outside the map, its chips and the list shrinks it to the small map (+ closes the menu), goals held -> ("shrink", "");
    with its map small a tap on it opens the menu AND the editor's big map again. The world's actions happen here (MODE,
    HUD OFF, the desktop's camera); ("cam", stop) with HUD_MENU_CAMS set, ("save", slot / "" = a new one) and ("load", slot) are the
    host's. A SAVE over a slot and a LOAD act on the SECOND tap of their row. dry = only say what a tap would do."""
    free_big = w.get("mode") == MODE_FREE and w.get("free_map", True)
    if w.get("sim") is None or not (hud_on() or free_big):
        if _HUD["menu"] is not None and not dry:
            _hud_menu_set(None)
        return False, None
    x, y = float(xy[0]), float(xy[1])
    m = _HUD["menu"]
    if m is None:
        if free_big:
            x0, y0, W, H = _hud_rect(canvas, True)
            if x0 <= x <= x0 + W and y0 <= y <= y0 + H + (FREE_CHIP_H + 1.0) * W / 120.0:
                return False, None                       # the map + chip row: the editor's
            if not dry:
                free_map_small(w, "tap outside")
            return True, ("shrink", "")
        x0, y0, W, H = _hud_rect(canvas)
        if x0 <= x <= x0 + W and y0 <= y <= y0 + H:
            if not dry:
                if w.get("mode") == MODE_FREE:           # FREE with its map small: the editor's big map back too
                    w["free_map"] = True
                hud_menu_toggle(w)
            return True, ("open", "")
        return False, None
    rows = _hud_menu_rows(w)
    lx, top, rh, W = _hud_menu_list(canvas, len(rows))
    if lx <= x <= lx + W and top - len(rows) * rh <= y <= top:
        i = min(len(rows) - 1, int((top - y) / rh))
        if dry:
            return True, ("row", str(i))
        return True, _hud_menu_do(w, i, rows[i][1])
    if free_big:
        x0, y0, W, H = _hud_rect(canvas, True)
        if x0 <= x <= x0 + W and y0 <= y <= y0 + H + (FREE_CHIP_H + 1.0) * W / 120.0:
            return False, None
        if not dry:
            hud_menu_toggle(w)
            free_map_small(w, "tap outside")
        return True, ("shrink", "")
    if not dry:
        hud_menu_toggle(w)
    return True, ("close", "")


def _hud_menu_do(w, i, act):
    m = _HUD["menu"]
    if act is None:
        return ("none", "")
    k, arg = act
    if k == "page":
        _hud_menu_set(dict(page=arg, sure=None))
        return act
    if k == "back":
        _hud_menu_set(dict(page="root", sure=None))
        return act
    if k in ("save", "load") and arg and m.get("sure") != i:   # over a slot / a load: the second tap of the row
        _hud_menu_set(dict(m, sure=i))
        return ("sure", arg)
    _hud_menu_set(None)
    if k == "mode":
        if arg == w.get("mode", MODE_NORMAL):
            w["log"].append(f"MAP MENU: {HUD_NAMES.get(arg, arg)} is on already")
        else:
            w["log"].append(f"MAP MENU: MODE {HUD_NAMES.get(arg, arg)}")
            if arg == MODE_FREE:
                w["free_map"] = True
            mode_press(w, arg)
    elif k == "cam":
        w["log"].append(f"MAP MENU: CAMERA {arg}")
        if HUD_MENU_CAMS is None:                        # desktop: step's camera block takes it (cam_list label)
            _HUD["cam"] = arg
    elif k == "hud_off":
        w["log"].append("MAP MENU: HUD OFF")
        if hud_on():
            hud_toggle(w)
        if w.get("mode") == MODE_FREE:
            w["free_map"] = False                        # FREE: its map closes too (the goals stay held)
    else:
        w["log"].append(f"MAP MENU: {k.upper()} {arg or 'NEW SLOT'}")
    return act


def _hud_pack_row(text):
    """One menu row -> 4 floats of 4 chars each (6 bits per char = code - 32; exact in float32)."""
    t = text.upper()[:HUD_MENU_COLS].ljust(HUD_MENU_COLS)
    out = []
    for f in range(HUD_MENU_COLS // 4):
        v = 0
        for c in range(4):
            o = ord(t[4 * f + c])
            v += ((o - 32) if 32 <= o <= 95 else 0) << (6 * c)
        out.append(float(v))
    return tuple(out)


def _hud_pad(canvas):
    if HUD_PAD is not None:
        return float(HUD_PAD[0]), float(HUD_PAD[1])
    cw, ch = float(canvas[0]), float(canvas[1])
    # x: inside the portrait heads' strip; y: the canvas bottom (user 2026-10-26 "move it lower so it isn't in the middle")
    # -> on the two tall heads it sits at the bottom edge; the 1920x1080 head (middle band only) no longer shows it
    return max(0.0, 0.5 * (cw - ch * 0.4482)) + 20.0, 40.0


def hud_uniforms(api, w, names, canvas=(2410, 2410)):
    """Every frame: the HUD switch + geometry (cheap); text + goal orbits every HUD_EVERY s (cached)."""
    free_big = w.get("mode") == MODE_FREE and w.get("free_map", True)   # 2026-11-08 FREE MODE: map open = forced on, big, centred
    if w["sim"] is None or not (hud_on() or free_big):
        _HUD["menu"] = None                              # 2026-11-21 MAP MENU: nothing to tap any more = closed
    big = free_big or _HUD["menu"] is not None
    on = (hud_on() or big) and w["sim"] is not None and not HEADLESS   # (farm workers never draw)
    x0, y0, _, _ = _hud_rect(canvas, big)               # the dragged position, or the corner's
    api.render_uniform("u_hud", (1.0 if on else 0.0, 0.0, 0.0, float(HUD_SIZE_FREE if big else HUD_SIZE)))
    api.render_uniform("u_hpad", (float(x0), float(y0), 0.0, 0.0))
    sel = w.get("free_sel", "AB")                          # 2026-11-12 FREE touch v2: the chip row over the big map
    api.render_uniform("u_hchip", (1.0 if (on and free_big) else 0.0, float({"A": 0, "B": 1, "C": 2, "AB": 3}.get(sel, 3)),
                                   1.0 if _free_paired(w) else 0.0, 1.0 if _HUD["menu"] is not None else 0.0))
    if not on:
        return
    now = time.monotonic()
    if now - _HUD["t"] >= HUD_EVERY or not _HUD["u"]:
        _HUD["t"] = now
        u = {}
        u["u_hring"] = (float(RING_BAND[0]), float(RING_BAND[1]), float(w.get("ring_frac", 1.0)), float(HUD_EXTENT))
        for k, (nv, dd) in enumerate(_hud_ring(w)):     # 2026-11-21 REAL RING: plane + radius bins per ring
            u[f"u_hrn{k}"] = tuple(float(x) for x in nv)
            u[f"u_hrd{k}a"], u[f"u_hrd{k}b"] = tuple(dd[:4]), tuple(dd[4:8])
        rows = _hud_menu_rows(w) if _HUD["menu"] is not None else []   # 2026-11-21 MAP MENU: the list + its place
        if rows:
            lx, top, rh, _ = _hud_menu_list(canvas, len(rows))
            u["u_hmenu"] = (float(lx), float(top), float(rh), float(len(rows)))
        else:
            u["u_hmenu"] = (0.0, 0.0, 0.0, 0.0)
        for k in range(HUD_MENU_ROWS):
            u[f"u_ht{15 + k}"] = _hud_pack_row(rows[k][0]) if k < len(rows) else (0.0, 0.0, 0.0, 0.0)
        ids = ["ABCDEF".find(n) if n else -1 for n in (list(names) + [None] * 4)[:4]]
        u["u_hmid"] = tuple(float(x) for x in ids)
        for k, (gp, gq) in enumerate(_hud_goals(w)):
            u[f"u_hgp{k}"], u[f"u_hgq{k}"] = gp, gq
        chars = "".join(line.upper()[:20].ljust(20) for line in _hud_text(w))
        codes = [float(ord(c)) if 32 <= ord(c) <= 95 else 32.0 for c in chars]
        for k in range(15):
            u[f"u_ht{k}"] = tuple(codes[4 * k:4 * k + 4])
        _HUD["u"] = u
    for nm, val in _HUD["u"].items():
        api.render_uniform(nm, val)


HUD_KMS = 204.8           # 1 sim speed unit in km/s IF the star is the Sun (radius 0.22 = 696,000 km): declared, display only
XB_DZ = 0.12
# 2026-10-25 FLIGHT MODES (scope.md "PLAYER SHIP FLIGHT MODES", user's binds). A = STAR ORBIT burn (circular, prograde in
# a horizontal direction, through the current point = your height kept), B = MOON FORMATION (match the crosshair moon's velocity; inside its Hill
# sphere a circular orbit around it), X = PARK toggle (zero velocity rel. the star, continuously; thrust against gravity
# 1/r^2 holds for r > ~0.82). All three are continuous HOLDS and toggles (user): sticks turn you, manual thrust nudges,
# release -> the hold settles you again (A: onto the orbit through the new point); A catches up at boost. All kill
# the spin. The HUD gets u_pmode = (mode, can't-hold, burning).
PLAYER_MODES = ("off", "orbit", "moon", "park")
PLAYER_MATCH_DV = 0.005   # a burn is done below this speed difference
PLAYER_SPIN_TAU = 0.15    # real s: spin kill while a mode holds the ship
PLAYER_FORM_R = 0.6       # B works within this distance of the moon (~7 Hill radii of A/B); further = "fly closer"
_PLAYER = dict(fw=np.array([1.0, 0.0, 0.0]), rt=np.array([0.0, -1.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
               om=np.zeros(3), beam=None, boost_t=-1e9, boost_until=-1e9, ro=None,
               mode="off", target=None, prs={}, cant_hold=False, burning=False)


def _rot(v, axis, ang):
    c, sn = math.cos(ang), math.sin(ang)
    return v * c + _cross(axis, v) * sn + axis * float(axis @ v) * (1.0 - c)


# ---- 2026-11-06 POLAR RING: a moon's target orbital plane (None = the equator, every old code path untouched)
def _plane_n(w, nm):
    """The unit normal of the plane moon nm is flown in, or None (the ring plane, old maths)."""
    pl = w.get("plane")
    return None if not pl else pl.get(nm)


def _plane_set(w, nm, n):
    """Fly nm in the plane with normal n (None = back to the equator paths)."""
    pl = w.setdefault("plane", {})
    if n is None:
        pl.pop(nm, None)
    else:
        pl[nm] = np.asarray(n, dtype=float)


def _plane_n_mass(w, m_self):
    """_plane_n by the moon's current mass (orbit_err gets a mass, not a name -- the _is_retro identity trick)."""
    pl = w.get("plane")
    if not pl:
        return None
    for nm, n in pl.items():
        if nm in w["ids"] and abs(_pp(w, nm).m - m_self) < 1e-12:
            return n
    return None


def _polar_n(w):
    """2026-11-21 POLAR SENSE: the polar plane's normal in the mode's sense (POLAR_N while none is set)."""
    return POLAR_N * (-1.0 if w.get("polar_sense") == -1 else 1.0)


def _polar_word(w):
    """2026-11-21 POLAR SENSE: the log word for the polar ring's sense."""
    return "RETROGRADE (polar)" if w.get("polar_sense") == -1 else "PROGRADE (polar)"


def _dual_word(w):
    """2026-11-21 POLAR SENSE: how the DUAL-kind feed / refill moons fly, for the log (DUAL RING: RETROGRADE as before)."""
    return _polar_word(w) if w.get("mode") == MODE_POLAR else "RETROGRADE"


def _feed_tag(w):
    """2026-11-21 POLAR SENSE: the log tag of the DUAL-kind feed (DUAL RING: as before)."""
    return (f"RING FEED (polar{'-' if w.get('polar_sense') == -1 else '+'})" if w.get("mode") == MODE_POLAR
            else "RING FEED (retro)")


def _polar_src(w, rc, d, nx, ny, nz, sn):
    """2026-11-21 POLAR SENSE: the ring's binned profile (bin centres rc, density d x a fresh ring, the bins' plane axes
    n, their flow senses sn = 1 - 2 x the share against n) -> w["polar_prof"] = (rc, polar density PROGRADE, polar
    density RETROGRADE) per bin and w["polar_split"] = (prograde, retrograde) polar share of the profile's mass (bin
    weight d x rc = its grains). Desktop: pack_update; phone: the brain (packd rows 2..6). Plain loops (the Rust core
    repeats them line for line)."""
    m = len(rc)
    dp, dq = [0.0] * m, [0.0] * m
    tot = pro = ret = 0.0
    for i in range(m):
        a = float(sn[i]) * float(nz[i])
        b = float(sn[i]) * (float(nx[i]) * POLAR_N[0] + float(ny[i]) * POLAR_N[1] + float(nz[i]) * POLAR_N[2])
        den = abs(a) + abs(b)
        f = abs(b) / den if den > 1e-9 else 0.0
        wt = max(float(d[i]), 0.0) * float(rc[i])
        tot += wt
        if b > 0.0:
            dp[i] = max(float(d[i]), 0.0) * f
            pro += wt * f
        elif b < 0.0:
            dq[i] = max(float(d[i]), 0.0) * f
            ret += wt * f
    w["polar_prof"] = ([float(x) for x in rc], dp, dq)
    w["polar_split"] = (pro / tot, ret / tot) if tot > 0.0 else (0.0, 0.0)


def _polar_sense_update(w):
    """2026-11-21 POLAR SENSE: the polar ring's shares (of N_RING0) per sense -> w["ring_polar_pro"] / ["ring_polar_ret"],
    the mode's sense (hysteresis) and w["ring_polar_dom"] = the share in that sense (the HUD's POLAR %). POLAR RING only."""
    rf = float(w.get("ring_frac", 1.0))
    sp = w.get("polar_split") or (0.0, 0.0)
    pro, ret = rf * float(sp[0]), rf * float(sp[1])
    w["ring_polar_pro"], w["ring_polar_ret"] = pro, ret
    cur = w.get("polar_sense")
    if pro + ret >= POLAR_SENSE_MIN:
        if cur is None:
            w["polar_sense"] = 1 if pro >= ret else -1
            w["log"].append(f"POLAR RING: the polar ring is {_polar_word(w)} (prograde {100.0 * pro:.0f} %, "
                            f"retrograde {100.0 * ret:.0f} %)")
        elif (ret if cur == 1 else pro) >= POLAR_SENSE_SWITCH * (pro + ret):
            w["polar_sense"] = -cur
            w["log"].append(f"POLAR RING: the other sense dominates now -- the polar ring is {_polar_word(w)} "
                            f"(prograde {100.0 * pro:.0f} %, retrograde {100.0 * ret:.0f} %); feeds follow it")
    sg = w.get("polar_sense")
    w["ring_polar_dom"] = (ret if sg == -1 else pro) if sg is not None else max(pro, ret)


def _plane_basis(n):
    """(e1, e2) spanning the plane with normal n: e1 = the node axis (x, or the equator's x projected), e2 = n x e1,
    so a position cos(phi) e1 + sin(phi) e2 with velocity -sin(phi) e1 + cos(phi) e2 circles in the sense of n."""
    e1 = np.array([1.0, 0.0, 0.0])
    e1 = e1 - n * float(n @ e1)
    if float(np.linalg.norm(e1)) < 1e-6:
        e1 = np.array([0.0, 1.0, 0.0]) - n * float(n @ np.array([0.0, 1.0, 0.0]))
    e1 /= float(np.linalg.norm(e1))
    return e1, _cross(n, e1)


def _plane_tangent(n, r):
    """The circular direction at r in the plane with normal n (n x r-hat; for n = +z the old (-y, x, 0) tangent)."""
    th = _cross(n, r)
    return th / max(float(np.linalg.norm(th)), 1e-9)


def _plane_align(n, r, v):
    """cos of the angle between the orbit normal of (r, v) and n: 1 = in the plane, in its sense."""
    hv = _cross(r, v)
    return float(hv @ n) / max(float(np.linalg.norm(hv)), 1e-12)


def player_spawn(w):
    """Park orbit just outside the AI's, facing along the orbit, ring normal up."""
    sim = w["sim"]
    if sim is None or PLAYER in w["ids"]:
        return
    st = sim.particles[0]
    rp = R_PARK + 2.0 * R_PARK_STEP
    vc = math.sqrt(st.m / rp)
    sim.add(m=SHIP_M, r=SHIP_R, x=st.x + rp, y=st.y, z=st.z, vx=st.vx, vy=st.vy + vc, vz=st.vz)
    w["ids"].append(PLAYER)
    w["ships"][PLAYER] = dict(reload=0.0, laser=False, a=np.zeros(3), beam=None, dead_until=None)
    _PLAYER.update(fw=np.array([0.0, 1.0, 0.0]), rt=np.array([1.0, 0.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
                   om=np.zeros(3), beam=None)
    _PLAYER["rt"] = _cross(_PLAYER["fw"], _PLAYER["up"])
    _PLAYER.update(mode="off", target=None, cant_hold=False, burning=False)
    w["log"].append("PLAYER: your ship is on the park orbit -- flight assist OFF")


def _xbdz(v):
    return 0.0 if abs(v) < XB_DZ else float(v)


def _xb_edges(s, xb):
    """2026-11-08 FREE MODE: Xbox buttons pressed since the last frame (press counters) + hat clicks (hat_up/...)."""
    prs = xb.get("press") or {}
    old = s.get("xb_free_prev")
    cur = {k: int(v) for k, v in prs.items()}
    hat = tuple(int(round(float(x))) for x in (xb.get("hat") or [0, 0])[:2])
    edges = set()
    if old is not None:
        edges = {k for k, c in cur.items() if c != old[0].get(k, c)}
        if hat != old[1]:
            if hat[0] > 0: edges.add("hat_right")
            if hat[0] < 0: edges.add("hat_left")
            if hat[1] < 0: edges.add("hat_up")           # (evdev ABS_HAT0Y: up = -1)
            if hat[1] > 0: edges.add("hat_down")
    s["xb_free_prev"] = (cur, hat)
    return edges


def _player_aim(w, x, fw, kinds=("moon", "star"), rng=None):
    """What the crosshair (the nose ray) hits first within rng: (distance, name) or (rng, None)."""
    tbest, hit = PLAYER_LASER_RANGE if rng is None else rng, None
    for bn, c, r, m, _, _ in bodies(w):
        if bn == PLAYER or kind(bn) not in kinds:
            continue
        oc = x - np.asarray(c)
        b = float(oc @ fw)
        disc = b * b - (float(oc @ oc) - r * r)
        if disc >= 0.0:
            t = -b - math.sqrt(disc)
            if 0.0 < t < tbest:
                tbest, hit = t, bn
    return tbest, hit


def _player_want(w, x, v):
    """The velocity the current flight mode wants (world frame), or None. Sets _PLAYER['target'] = None when it is gone."""
    st = w["sim"].particles[0]
    sx, sv = np.array(st.xyz), np.array(st.vxyz)
    md = _PLAYER["mode"]
    if md == "park":
        return sv
    if md == "orbit":                                     # user 2026-10-25: keep my height -- the circular orbit THROUGH
        r = x - sx                                        # this point: prograde, horizontal, speed for the full 3D
        rn = max(float(np.linalg.norm(r)), 1e-6)          # distance (a tilted circle whose top is where you are)
        rp = max(math.hypot(float(r[0]), float(r[1])), 1e-6)
        tang = np.array([-r[1], r[0], 0.0]) / rp          # prograde = the moons' sense (counter-clockwise)
        return sv + tang * math.sqrt(st.m / rn)
    if md == "moon":
        T = _PLAYER["target"]
        if T is None or T not in w["ids"] or kind(T) != "moon":
            _PLAYER["target"] = None
            return None
        q = _pp(w, T)
        qx, qv = np.array(q.xyz), np.array(q.vxyz)
        d = x - qx
        dn = max(float(np.linalg.norm(d)), 1e-6)
        a_m = max(float(np.linalg.norm(qx - sx)), 1e-6)
        hill = a_m * (q.m / (3.0 * st.m)) ** (1.0 / 3.0)
        if dn < hill and dn > q.r:                        # inside the Hill sphere: a real orbit around the moon
            dp = np.array([d[0], d[1], 0.0]); dpn = max(float(np.linalg.norm(dp)), 1e-6)
            return qv + np.array([-dp[1], dp[0], 0.0]) / dpn * math.sqrt(q.m / dn)
        return qv                                         # outside: formation (co-orbit the star beside it)
    return None


def player_step(w, xb, dt, h, now):
    """Spin, thrust, lasers for shipP from the Xbox pad (cockpit only). dt = real s, h = sim units."""
    sim = w["sim"]
    s = w["ships"].get(PLAYER)
    if s is None or PLAYER not in w["ids"]:
        if s is None or (s.get("dead_until") is not None and sim.t >= s["dead_until"]):
            player_spawn(w)
        return
    p = _pp(w, PLAYER)
    x = np.array(p.xyz)
    ls, rs = (xb.get("ls") or [0.0, 0.0]), (xb.get("rs") or [0.0, 0.0])
    btn = xb.get("btn") or {}
    # FLIGHT MODE BUTTONS (2026-10-25): press counters -> edges (the first frame only records them)
    prs = xb.get("press") or {}
    edges = set()
    for k in ("a", "b", "x"):
        c = int(prs.get(k, 0))
        if k in _PLAYER["prs"] and c != _PLAYER["prs"][k]:
            edges.add(k)
        _PLAYER["prs"][k] = c
    if "a" in edges:                                      # user 2026-10-25: a TOGGLE hold, like B and X (looking around
        if _PLAYER["mode"] == "orbit":                    # with the right stick fired the vertical thruster and popped
            _PLAYER.update(mode="off", target=None)       # the one-shot burn)
            w["log"].append("FLIGHT: star orbit hold OFF")
        else:
            _PLAYER.update(mode="orbit", target=None, om=np.zeros(3), cant_hold=False)
            w["log"].append("FLIGHT: star orbit hold ON -- the circular orbit through wherever you are")
    if "b" in edges:
        _, hit = _player_aim(w, x, _PLAYER["fw"], kinds=("moon",), rng=R_EXIT)
        dh = float(np.linalg.norm(np.array(_pp(w, hit).xyz) - x)) if hit is not None else 0.0
        if hit is None:
            w["log"].append("FLIGHT: formation -- no moon in the crosshair")
        elif dh > PLAYER_FORM_R:                          # matching a far moon's velocity is not formation, it is a
            w["log"].append(f"FLIGHT: {hit} is too far for formation ({dh:.2f} > {PLAYER_FORM_R}) -- fly closer")   # transfer
        elif _PLAYER["mode"] == "moon":                   # B again = off (a toggle, like PARK)
            _PLAYER.update(mode="off", target=None)
            w["log"].append("FLIGHT: formation OFF")
        else:                                             # continuous: one-shot matching drifts off within a few su
            _PLAYER.update(mode="moon", target=hit, om=np.zeros(3), cant_hold=False)   # (Kepler shear), measured
            w["log"].append(f"FLIGHT: formation with {hit} -- riding along at this offset")
    if "x" in edges:
        on = _PLAYER["mode"] != "park"
        _PLAYER.update(mode="park" if on else "off", target=None, om=np.zeros(3), cant_hold=False)
        w["log"].append("FLIGHT: park ON (holding still relative to the star)" if on else "FLIGHT: park OFF")
    # SPIN (inertial): body rates om = (pitch, yaw, roll); nose up / nose left / right wing down positive.
    # In a mode the spin is killed (PLAYER_SPIN_TAU); in PARK the sticks still turn you, release -> stops.
    acc = np.array([_xbdz(float(ls[1])), -_xbdz(float(rs[0])), _xbdz(float(ls[0]))]) * PLAYER_ROT_ACC
    om = np.clip(_PLAYER["om"] + acc * dt, -PLAYER_ROT_MAX, PLAYER_ROT_MAX)
    if _PLAYER["mode"] != "off" and not np.any(acc):
        om = om * math.exp(-dt / PLAYER_SPIN_TAU)
    _PLAYER["om"] = om
    fw, rt, up = _PLAYER["fw"], _PLAYER["rt"], _PLAYER["up"]
    if om[0]:
        fw, up = _rot(fw, rt, om[0] * dt), _rot(up, rt, om[0] * dt)
    if om[1]:
        fw, rt = _rot(fw, up, om[1] * dt), _rot(rt, up, om[1] * dt)
    if om[2]:
        rt, up = _rot(rt, fw, om[2] * dt), _rot(up, fw, om[2] * dt)
    fw = fw / max(float(np.linalg.norm(fw)), 1e-9)
    rt = rt - fw * float(rt @ fw); rt = rt / max(float(np.linalg.norm(rt)), 1e-9)
    up = _cross(rt, fw)
    _PLAYER.update(fw=fw, rt=rt, up=up)
    # THRUST (Newtonian): RT forward, LT back, LB = boost
    if int(btn.get("lb", 0)) and now - _PLAYER["boost_t"] > PLAYER_BOOST[2]:
        _PLAYER["boost_t"], _PLAYER["boost_until"] = now, now + PLAYER_BOOST[1]
    boost = now < _PLAYER["boost_until"]
    thr = float(xb.get("rt", 0.0)) - float(xb.get("lt", 0.0))
    if boost:
        thr = max(thr, 1.0) * PLAYER_BOOST[0]
    vert = -_xbdz(float(rs[1]))
    a = fw * (thr * PLAYER_A) + up * (vert * PLAYER_A_VERT)   # + VERTICAL thrusters: right stick y
    # FLIGHT MODE (2026-10-25): every mode is a HOLD -- manual thrust nudges, release -> the hold settles you again
    # (orbit: onto the circular orbit through the NEW point, so a nudge moves your orbit, it never fights you back)
    _PLAYER["burning"], _PLAYER["cant_hold"] = False, False
    want = _player_want(w, x, np.array(p.vxyz)) if _PLAYER["mode"] != "off" else None
    if _PLAYER["mode"] == "moon" and _PLAYER["target"] is None:
        _PLAYER["mode"] = "off"
        w["log"].append("FLIGHT: formation target gone")
    if want is not None:
        dv = want - np.array(p.vxyz)
        dvn = float(np.linalg.norm(dv))
        if True:
            cap = PLAYER_A * (PLAYER_BOOST[0] if _PLAYER["mode"] == "orbit" and dvn > 0.05 else 1.0)   # big catch-up: boost
            need = dv / max(h, 1e-9)                      # the acceleration that would match this frame
            nn = float(np.linalg.norm(need))
            hold = need if nn <= cap else need * (cap / nn)
            _PLAYER["burning"] = _PLAYER["mode"] == "orbit" and dvn > PLAYER_MATCH_DV
            if _PLAYER["mode"] == "park":                 # can't hold = gravity itself beats the drive (r < ~0.82)
                rs_ = max(float(np.linalg.norm(x - np.array(w["sim"].particles[0].xyz))), 1e-6)
                _PLAYER["cant_hold"] = w["sim"].particles[0].m / (rs_ * rs_) > cap
            elif _PLAYER["mode"] == "moon":               # can't hold = the hold needs more than the drive, sustained
                _PLAYER["cant_hold"] = nn > cap and dvn > 0.05
            a = a + hold
    p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h
    s["a"] = a
    # TWIN LASERS (RB): both converge on what the crosshair (the nose) sees
    _PLAYER["beam"] = None
    s["laser"] = bool(int(btn.get("rb", 0)))
    if s["laser"]:
        tbest, hit = _player_aim(w, x, fw)
        P = x + fw * tbest
        _PLAYER["beam"] = P
        if hit is not None and kind(hit) == "moon":
            e0 = energy(w)
            for side in (-1.0, 1.0):
                wing = x + rt * (side * PLAYER_WING[0]) - up * PLAYER_WING[1] + fw * PLAYER_WING[2]
                d = P - wing
                laser_push(w, hit, d / max(float(np.linalg.norm(d)), 1e-9) * (F_LASER * h))
            w["E_ext"] += energy(w) - e0
            if hit not in w["ids"]:
                _PLAYER["beam"] = None


def autopilot_step(w, xa, dt, h, now):
    """2026-11-21 AUTOPILOT (scope.md): outside the manual cockpit the host's virtual pad (inputs["xb_auto"], the same
    keys as the Xbox pad) flies shipP through player_step. Its press counters are masked (no A / B / X edges, and the
    real pad's counters are left exactly as they were); a flight hold left on in the cockpit is switched off once."""
    if _PLAYER["mode"] != "off":
        _PLAYER.update(mode="off", target=None)
        w["log"].append("AUTOPILOT: flight hold off -- the pilot flies")
    prs0 = dict(_PLAYER["prs"])
    xa = dict(xa)
    xa["press"] = dict(prs0)
    player_step(w, xa, dt, h, now)
    _PLAYER["prs"] = prs0


# 2026-11-03 GYRO FLIGHT (phone-ringbox scope.md, user's design): the phone flies shipP by TILT, no pad. inp["fly"] =
# dict(tilt=(fwd, right) in -1..1, dz=climb (world units, from the edge swipe), fire=bool, tap=bool for a lock tap).
# Neutral = the phone LEVEL: the ship holds the LOCAL CIRCULAR ORBIT (drifts with the ring = "standing still"), locked to
# the ring plane at a height you set. Tilt = velocity relative to that drift (hovercraft over the ring; the assist does
# the orbital maths). AUTO-TURN only inside a forward cone: a tilt within FLY_CONE of the nose turns the nose toward it,
# outside (sideways / back) it strafes / reverses without turning. LOCK: a tap on a moon / the star = nose stays on it,
# every tilt strafes round it, the lasers aim at it; tap the locked moon again = FORMATION (ride along / orbit it inside
# its Hill sphere); tap empty space = unlock. Desktop pad flight (player_step) is untouched.
FLY_V = 0.20              # sim units / su: relative speed at full tilt (orbit speed at r 1.7 ~0.77)
FLY_TAU = 0.25            # real s: the tilt command is eased (no twitch from a shaky hand)
FLY_YAW = 1.6             # rad/s nose turn at the cone's edge (proportional inside)
FLY_CONE = math.radians(60.0)
FLY_LOCK_YAW = 3.0        # rad/s cap while the nose tracks a locked target
FLY_Z_TAU = 0.6           # su: height hold time constant
FLY_Z_MAX = 0.6           # |height| above / below the ring plane the swipe may set
_FLY = dict(cmd=np.zeros(2), z=0.0, lock=None, form=False, on=False)


def fly_tap(w, ro, rd):
    """A tap while flying: lock / formation / unlock (see above)."""
    k = _pick(w, ro, rd)
    nm = w["ids"][k] if k is not None else ("star" if _ray_hits_star(w, ro, rd) else None)
    if nm is not None and nm == _FLY["lock"] and kind(nm) == "moon":
        _FLY["form"] = not _FLY["form"]
        w["log"].append(f"FLY: formation with {nm} {'ON' if _FLY['form'] else 'OFF'}")
    elif nm is not None and nm != PLAYER:
        _FLY.update(lock=nm, form=False)
        w["log"].append(f"FLY: locked on {nm}")
    elif _FLY["lock"] is not None:
        _FLY.update(lock=None, form=False)
        w["log"].append("FLY: lock off")


def _yaw(fw, ang):
    return _rot(fw, np.array([0.0, 0.0, 1.0]), ang)


def player_fly_step(w, fly, dt, h, now):
    sim = w["sim"]
    s = w["ships"].get(PLAYER)
    if s is None or PLAYER not in w["ids"]:
        if s is None or (s.get("dead_until") is not None and sim.t >= s["dead_until"]):
            player_spawn(w)
            _FLY.update(on=False)
        return
    p = _pp(w, PLAYER)
    st = sim.particles[0]
    x, v = np.array(p.xyz), np.array(p.vxyz)
    sx, sv = np.array(st.xyz), np.array(st.vxyz)
    zr = float(x[2] - sx[2])
    if not _FLY["on"]:                                    # entering: keep the height, nose level AT THE SUN, no lock
        _FLY.update(on=True, cmd=np.zeros(2), z=max(-FLY_Z_MAX, min(FLY_Z_MAX, zr)), lock=None, form=False)
        tos = sx - x; tos[2] = 0.0                        # (user 2026-11-03: it started facing away from the sun)
        if float(np.linalg.norm(tos)) > 1e-6:
            _PLAYER["fw"] = tos / float(np.linalg.norm(tos))
        w["log"].append("FLY: tilt to move, level = drift with the ring; tap a body = lock")
    if _FLY["lock"] is not None and (_FLY["lock"] not in w["ids"]):
        w["log"].append(f"FLY: {_FLY['lock']} is gone -- lock off")
        _FLY.update(lock=None, form=False)
    # the tilt command, eased
    tf, tr = (float(c) for c in (fly.get("tilt") or (0.0, 0.0)))
    k = 1.0 - math.exp(-dt / FLY_TAU)
    _FLY["cmd"] = _FLY["cmd"] + (np.array([tf, tr]) - _FLY["cmd"]) * k
    cf, cr = float(_FLY["cmd"][0]), float(_FLY["cmd"][1])
    mag = min(1.0, math.hypot(cf, cr))
    # the nose: level, then turned (lock: toward the target; else auto-turn inside the forward cone)
    fw = np.array(_PLAYER["fw"], dtype=float); fw[2] = 0.0
    if float(np.linalg.norm(fw)) < 1e-6:
        fw = _cross(np.array([0.0, 0.0, 1.0]), x - sx)
    fw = fw / max(float(np.linalg.norm(fw)), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    rt = _cross(fw, up)
    if _FLY["lock"] is not None:
        d = np.array(_pp(w, _FLY["lock"]).xyz) - x; d[2] = 0.0
        if float(np.linalg.norm(d)) > 1e-6:
            err = math.atan2(float(_cross(fw, d)[2]), float(fw @ d))
            fw = _yaw(fw, max(-FLY_LOCK_YAW * dt, min(FLY_LOCK_YAW * dt, err * 4.0 * dt)))
    elif mag > 0.05:
        ang = math.atan2(cr, cf)                          # 0 = straight ahead, + = to the right
        # 2026-11-12 (Fable review, user OK): the turn rate peaked AT the cone's edge and cut to 0 one degree later -> a
        # hand near 60 deg flickered between turning and strafing. Now proportional, faded out smoothly over the cone's
        # outer third (0 at the edge, no step).
        aa = abs(ang)
        if aa < FLY_CONE:
            fade = 1.0 - max(0.0, min(1.0, (aa - (2.0 / 3.0) * FLY_CONE) / (FLY_CONE / 3.0))) ** 2
            fw = _yaw(fw, -FLY_YAW * (ang / FLY_CONE) * fade * mag * dt)   # +z yaw turns left: right tilt = negative
    fw = fw / max(float(np.linalg.norm(fw)), 1e-9)
    rt = _cross(fw, up)
    _PLAYER.update(fw=fw, rt=rt, up=_cross(rt, fw), om=np.zeros(3))
    # height: the edge swipe moves the hold, the assist flies there
    _FLY["z"] = max(-FLY_Z_MAX, min(FLY_Z_MAX, _FLY["z"] + float(fly.get("dz", 0.0))))
    vz = max(-FLY_V, min(FLY_V, (_FLY["z"] - zr) / FLY_Z_TAU))
    # the base velocity: formation with the locked moon, else the circular orbit through this point (in the plane)
    base = None
    if _FLY["form"] and _FLY["lock"] is not None and kind(_FLY["lock"]) == "moon":
        _PLAYER.update(mode="moon", target=_FLY["lock"])
        base = _player_want(w, x, v)
    if base is None:
        _PLAYER.update(mode="orbit", target=None)
        r = x - sx
        rp = max(math.hypot(float(r[0]), float(r[1])), 1e-6)
        tang = np.array([-r[1], r[0], 0.0]) / rp
        base = sv + tang * math.sqrt(st.m / rp)
    want = base + (fw * cf + rt * cr) * FLY_V
    want[2] = sv[2] + vz
    dv = want - v
    need = dv / max(h, 1e-9)
    nn = float(np.linalg.norm(need))
    cap = PLAYER_A * (PLAYER_BOOST[0] if float(np.linalg.norm(dv)) > 0.05 else 1.0)
    a = need if nn <= cap else need * (cap / nn)
    _PLAYER["cant_hold"] = nn > cap and float(np.linalg.norm(dv)) > 0.05
    _PLAYER["burning"] = float(np.linalg.norm(dv)) > PLAYER_MATCH_DV
    p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h
    s["a"] = a
    # lasers: hold the fire zone; with a lock they aim at the target
    _PLAYER["beam"] = None
    s["laser"] = bool(fly.get("fire"))
    if s["laser"]:
        aim = fw
        if _FLY["lock"] is not None:
            d = np.array(_pp(w, _FLY["lock"]).xyz) - x
            aim = d / max(float(np.linalg.norm(d)), 1e-9)
        tbest, hit = _player_aim(w, x, aim)
        P = x + aim * tbest
        _PLAYER["beam"] = P
        if hit is not None and kind(hit) == "moon":
            e0 = energy(w)
            for side in (-1.0, 1.0):
                wing = x + rt * (side * PLAYER_WING[0]) - _PLAYER["up"] * PLAYER_WING[1] + fw * PLAYER_WING[2]
                d = P - wing
                laser_push(w, hit, d / max(float(np.linalg.norm(d)), 1e-9) * (F_LASER * h))
            w["E_ext"] += energy(w) - e0
            if hit not in w["ids"]:
                _PLAYER["beam"] = None


def _ease(prev, want, dt, tau=RIDE_TAU):
    if prev is None:
        return np.array(want, dtype=float)
    k = 1.0 - math.exp(-dt / tau)
    return prev + (np.array(want, dtype=float) - prev) * k


def ride_update(w, nm, dt):
    """Per frame: aim the ride cam at the chosen body (or "sun"). Returns False when the target is missing (-> normal)."""
    if nm == "sun":
        at0 = _RIDE["at"]
        if not ride_update(w, SUNCAM_SHIP, dt):          # its checks: the ship exists and is not a wreck
            return False
        x = np.array(_pp(w, SUNCAM_SHIP).xyz)
        sun = np.array(w["sim"].particles[0].xyz)
        out = x - sun
        out /= max(float(np.linalg.norm(out)), 1e-9)
        _RIDE["ro"] = x + out * SUNCAM_BACK + np.array([0.0, 0.0, SUNCAM_UP])   # locked: an eased one lags a fast ship
        _RIDE["at"] = _ease(at0, sun, dt)
        return True
    if nm is None or w.get("sim") is None or nm not in w["ids"]:
        _RIDE.update(ro=None, at=None, dir=None)
        return False
    if nm in SHIPS and w["ships"][nm].get("dead_until") is not None:
        _RIDE.update(ro=None, at=None, dir=None)
        return False
    p = _pp(w, nm)
    st = w["sim"].particles[0]
    x = np.array(p.xyz); v = np.array(p.vxyz) - np.array(st.vxyz)
    zup = np.array([0.0, 0.0, 1.0])
    if nm in SHIPS:
        sp = float(np.linalg.norm(v))
        want_dir = v / sp if sp > 1e-6 else (_RIDE["dir"] if _RIDE["dir"] is not None else np.array([1.0, 0.0, 0.0]))
        d = _ease(_RIDE["dir"], want_dir, dt); d /= max(float(np.linalg.norm(d)), 1e-9)
        _RIDE["dir"] = d
        ro_want = x - d * RIDE_BACK + zup * RIDE_UP
        at_want = x + d * RIDE_AHEAD
    else:
        rC = float(p.r)
        out = x - np.array(st.xyz); out /= max(float(np.linalg.norm(out)), 1e-9)
        ro_want = x + out * (2.0 * rC) + zup * (2.5 * rC)
        at_want = np.array(st.xyz)
    _RIDE["ro"] = _ease(_RIDE["ro"], ro_want, dt)
    _RIDE["at"] = _ease(_RIDE["at"], at_want, dt)
    return True

# grains
GRAINS_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_grains.txt")   # 2026-10-28 (user): the pool size is a
                          # SETTING: `ringbox-grains 51M` (or a side length) writes it and reloads the wallpaper; absent =
                          # GRAINS_DEFAULT. The farm's RINGBOX_GW (below) wins. Read at every reload (fresh world).
GRAINS_DEFAULT = 7168     # 7168^2 = 51,380,224 grains (2026-10-28, user: max out the AMD): x3 the 4096^2 = 16.8M pool of
                          # 10-22. Measured live with 5 farm slots on the card: 30.0 fps, frame 33.2 ms, swap wait 0.4-1.0 ms,
                          # VRAM 6.8 GB; 8192^2 = 67M fell to 28 fps (frames to 64 ms, GPU 92 %). Brightness and grain
                          # mass scale with GW x GH (SPLAT_K_RING, RING_GRAIN_M).


def _grains_setting(default):
    """The pool side from GRAINS_FILE: '51M' = grains, a bare number <= 16384 = side; rounded to the 16-wide workgroup."""
    try:
        txt = open(GRAINS_FILE).read().strip().upper().replace(" ", "")
        n = float(txt[:-1]) * 1e6 if txt.endswith("M") else float(txt)
        side = n if n <= 16384 else math.sqrt(n)
        return max(256, min(8192, int(round(side / 16.0)) * 16))
    except Exception:
        return default


GW = GH = _grains_setting(GRAINS_DEFAULT)
# 2026-10-24 HEADLESS sim farm (tools/ringbox_farm.py): RINGBOX_HEADLESS=1 skips all drawing, RINGBOX_GW sets the grain
# grid side (1024 = 1M grains). The live renderer sets neither.
HEADLESS = os.environ.get("RINGBOX_HEADLESS") == "1"
GW = GH = int(os.environ.get("RINGBOX_GW", GW))
SPLAT_K = 64.0            # fixed point per ejecta grain (image.glsl divides back)
# The ring has 16x the grains, so each ring grain must carry 1/16 the fixed-point weight to keep the ring's
# brightness exactly where it was. Ejecta stays at SPLAT_K (its pool is still 1M grains), and image.glsl
# keeps dividing by SPLAT_K, so ejected material does not get dimmed by the ring's extra particles.
# ring.comp uses unbiased stochastic rounding at this low weight (4): the expected value is exact.
# 2026-11-02 ROOM TO OVERFILL (scope.md, LEDGER; user): the fresh ring = 100 % uses only RING_FILL0 of the pool --
# N_RING0 grains, each proportionally heavier and brighter (same look, same M_RING0); the rest of the pool starts as
# free slots, so debris / refills can fill the ring PAST 100 % instead of being booked as dust.
RING_FILL0 = 0.5
N_RING0 = int(GW * GH * RING_FILL0)
SPLAT_K_RING = SPLAT_K * (1024 * 1024) / N_RING0
# RING KEEPING (2026-10-22, scope.md): Poynting-Robertson drag on every grain, always on. A circular grain spirals
# from r to the star in r^2 / (4 k): k set so the ring's OUTER edge (2.4) takes 90 real minutes (inner edge 1.0:
# ~16 min). Real PR drag takes millions of years: DECLARED speed-up, like the cooling.
# 2026-10-24 22:50 OFF (user: "turn that all the way down or off even" -- it was set high to keep idle ships busy; the
# ring economy measured: PR off holds ~60 % with the demolition feed, 10x slower still sank to 42 %). Was:
# R_OUT ** 2 / (4.0 * 90.0 * 60.0 * SIM_RATE). The feed now goes to the EMPTIEST lane (_feed_lane): no drift spreads it.
PR_K = 0.0
M_RING0 = 1.5e-3          # DECLARED mass of the full ring (~two lifted moons); each ring grain carries an equal share
RING_GRAIN_M = M_RING0 / N_RING0          # 2026-11-02: per grain of the fresh ring (N_RING0), not the pool
# 2026-10-23 RING PULLS BACK (scope.md, LEDGER): the ring's sampled density grid pulls on the star + moons.
RING_PULL = True
RING_GRID_N, RING_GRID_HALF, RING_GRID_SAMPLE, RING_GRID_EVERY = 48, 3.0, 16, 0.2   # cells, half-width, 1 in N, s
RING_EPS2 = (2.0 * RING_GRID_HALF / RING_GRID_N) ** 2                              # Plummer softening = one cell
# 2026-10-24 RING CATCH (scope.md): debris crossing the ring plane faster than CATCH_VZ (vertically) is caught with
# CATCH_P x local ring density / a full fresh ring (its vertical speed is gone)
CATCH_P = 0.5
CATCH_VZ = 0.01


def pack_update(s, w):
    """RING PACKING (2026-11-02): last count frame's radial profile -> push table + viscosity scale for ring.comp."""
    raw2 = np.frombuffer(s["rad"].read(), dtype=np.uint32).astype(np.float64).reshape(RAD_ROWS, RAD_NB)
    s["rad"].write(np.zeros(RAD_ROWS * RAD_NB, dtype=np.uint32).tobytes())
    raw = raw2[0]
    r0, r1 = RING_BAND
    edges = np.linspace(r0, r1, RAD_NB + 1)
    rc = 0.5 * (edges[1:] + edges[:-1])
    dr = edges[1] - edges[0]
    sigma0 = N_RING0 / (math.pi * (R_OUT ** 2 - R_IN ** 2))          # a fresh ring (born uniform in area)
    d = raw * CNT_SAMPLE / (math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)) / sigma0
    d = np.convolve(np.pad(d, 2, mode="edge"), np.array([1, 4, 6, 4, 1]) / 16.0, mode="valid")
    s["rad_d"] = d if s.get("rad_d") is None else (1.0 - PACK_EMA) * s["rad_d"] + PACK_EMA * d
    ds = s["rad_d"]
    c2 = PACK_C ** 2 * np.maximum(ds - 1.0, 0.0) / (PACK_DMAX - 1.0)
    a = np.clip(-c2 / np.maximum(ds, 0.05) * np.gradient(ds, dr), -PACK_AMAX, PACK_AMAX)
    vs = np.clip(ds, PACK_VISC_MIN, 1.0)
    # DUAL RING (2026-11-04): the bin's FLOW SENSE s = 1 - 2 x retrograde share (EMA as the density); ring.comp relaxes
    # grains toward s x v_circ. Empty bins: s = 1 (prograde, the old rule).
    # 2026-11-06 POLAR RING (phone-ringbox scope.md; = the phone's packd pass): row 1 is now the share AGAINST THE BIN'S
    # PLANE (the flow sense), row 7 the retrograde share (equatorial, L_z < 0: the retro feed's lane choice), row 2 the
    # polar share (the polar feed's), rows 3..5 the sum of unit angular momenta -> the bin's plane n (kept while none
    # dominates; n is an axis: its sign follows the last one so the EMA never averages through zero), row 6 the mean
    # |r-hat . n| = the bin's thickness (the viscosity gate in ring.comp).
    have = raw > 0.0
    fa = np.where(have, raw2[1] / np.maximum(raw, 1.0), 0.0)
    s["rad_fa"] = fa if s.get("rad_fa") is None else (1.0 - PACK_EMA) * s["rad_fa"] + PACK_EMA * fa
    fr = np.where(have, raw2[7] / np.maximum(raw, 1.0), 0.0)
    s["rad_f"] = fr if s.get("rad_f") is None else (1.0 - PACK_EMA) * s["rad_f"] + PACK_EMA * fr
    fp = np.where(have, raw2[2] / np.maximum(raw, 1.0), 0.0)
    s["rad_p"] = fp if s.get("rad_p") is None else (1.0 - PACK_EMA) * s["rad_p"] + PACK_EMA * fp
    n0 = s.get("rad_n")
    if n0 is None:
        n0 = np.zeros((3, RAD_NB)); n0[2, :] = 1.0
    t0 = s.get("rad_t")
    if t0 is None:
        t0 = np.full(RAD_NB, PLANE_T0)
    cnt_ = np.maximum(raw, 1.0)
    Ls = (raw2[3:6] - PLANE_FIX * raw) / (PLANE_FIX * cnt_)
    Ln = np.linalg.norm(Ls, axis=0)
    dom = have & (Ln > PLANE_DOM)
    n1 = np.where(dom, Ls / np.maximum(Ln, 1e-12), n0)
    n1 = np.where(np.sum(n1 * n0, axis=0) < 0.0, -n1, n1)
    nn = np.where(have, (1.0 - PACK_EMA) * n0 + PACK_EMA * n1, n0)
    nn[2, :] += 1e-6
    nn /= np.maximum(np.linalg.norm(nn, axis=0), 1e-12)
    t1 = raw2[6] / (PLANE_FIX * cnt_)
    s["rad_n"] = nn
    s["rad_t"] = np.where(have, (1.0 - PACK_EMA) * t0 + PACK_EMA * t1, t0)
    w["rad_prof"] = (rc, s["rad_d"], s["rad_f"], s["rad_p"])   # 2026-11-05 RETRO FEED (scope.md): _feed_lane_retro reads it
    hud_ring_src(rc, s["rad_d"], nn)                    # 2026-11-21 MINIMAP REAL RING: the map's ring planes + densities
    sense = 1.0 - 2.0 * s["rad_fa"]
    _polar_src(w, rc, s["rad_d"], nn[0], nn[1], nn[2], sense)   # 2026-11-21 POLAR SENSE: both senses of the polar ring
    s["pack"].write(np.concatenate([a, vs, sense, nn[0], nn[1], nn[2], s["rad_t"]]).astype(np.float32).tobytes())
    inb = (rc > R_IN) & (rc < R_OUT)
    w["ring_cover"] = float(np.mean(ds[inb] > 0.3))
    w["ring_dpeak"] = float(ds.max())
    now = time.time()
    if now - s.get("pack_t_log", 0.0) > 30.0:
        s["pack_t_log"] = now
        print(f"ringbox: PACKING peak density x{ds.max():.2f} of a fresh ring | cover {100 * w['ring_cover']:.0f} % "
              f"(bins {R_IN}-{R_OUT} above 0.3) | push max {np.abs(a).max():.4f} | INNER r<1.35 mean x{ds[rc < 1.35].mean():.2f} "
              f"edge {rc[np.argmax(ds > 0.3)]:.2f}, OUTER 1.6-2.4 mean x{ds[(rc > 1.6) & (rc < 2.4)].mean():.2f}",
              file=sys.stderr, flush=True)
        prof = " ".join(f"{e0:.1f}:{ds[(rc >= e0) & (rc < e0 + 0.1)].mean():.2f}" for e0 in np.arange(0.6, 2.6, 0.1))
        print(f"ringbox: PROFILE (x fresh, 0.1 bins) {prof}", file=sys.stderr, flush=True)   # TEMP 2026-11-05 inner ring


def ring_cells_from_counts(counts):
    """(K, 3) cell centres + (K,) masses for the non-empty cells of a RING_GRID_N^2 count array [iy, ix]."""
    iy, ix = np.nonzero(counts)
    if len(ix) == 0:
        return None
    cell = 2.0 * RING_GRID_HALF / RING_GRID_N
    P = np.stack([-RING_GRID_HALF + (ix + 0.5) * cell, -RING_GRID_HALF + (iy + 0.5) * cell, np.zeros(len(ix))], 1)
    return P, counts[iy, ix].astype(np.float64) * RING_GRID_SAMPLE * RING_GRAIN_M


def ring_acc(w, x):
    """The ring's pull at x (G = 1), from the last read grid; zero until the first read / with RING_PULL off."""
    cells = w.get("ring_cells")
    if not RING_PULL or cells is None:
        return np.zeros(3)
    P, M = cells
    d = P - np.asarray(x, dtype=float)
    r2 = (d * d).sum(1) + RING_EPS2
    return (M / (r2 * np.sqrt(r2))) @ d


def ring_kick(w, h):
    """RING PULLS BACK (ledger): one velocity kick per step on the star + moons (same splitting as THE ENGINE); the
    kinetic energy it adds/removes is booked in E_ext (the ring is an external, time-varying field: no reaction)."""
    sim = w["sim"]
    if not RING_PULL or sim is None or w.get("ring_cells") is None:
        return
    dKE = 0.0
    for nm, c, r, m, _, k in bodies(w):
        p = sim.particles[k]
        dv = ring_acc(w, c) * h
        v0 = np.array(p.vxyz)
        p.vx += float(dv[0]); p.vy += float(dv[1]); p.vz += float(dv[2])        # RING PULL (ledger 2026-10-23)
        v1 = v0 + dv
        dKE += 0.5 * m * (float(v1 @ v1) - float(v0 @ v0))
    w["E_ext"] += dKE

CNT_SAMPLE = 256          # the GPU counts 1 grain in 256 (x & 15, y & 15 == 0)
CNT_EVERY = 1.0           # real seconds between gauge readbacks
# RING FARMING (user 2026-10-22): ON by default (the pad's RING FARM OFF switch "ring_farm_off" turns it off).
RING_LOW = 1.0            # gauge below this -> the team feeds the ring (2026-11-02: 0.6 -> 1.0, the ring may overfill now; a feed adds ~50 %)
FEED_PAIR = ("A", "B")    # the crash pair (one lane); missing ones are lifted off the star first (auto refill)
FEED_TIMEOUT = 150.0      # sim units from the start of the flip to give up (no crash)
FEED_COOL = 60.0          # sim units after a feed before the next one may start
# STAR-DIVE CRASH (2026-10-22, scope.md): wait backwards just outside the target's lane, plan, brake, dive, burn at
# the star (Oberth) with both ships riding along, cross the lane at ~1.75-1.95. Fallback: the plain head-on AIM.
DIVE_DR = 0.3             # waiting orbit: this far outside the target's distance (they cannot touch while waiting)
# 2026-10-24 (user: "calculating trajectories, not simulating the future"): the dive is a LAMBERT INTERCEPT -- the
# backwards orbit from the impactor NOW to where the target will be after tof (its orbit, by Kepler), re-solved every
# DIVE_GUIDE_EVERY until the hit (explicit guidance). No dry runs.
FLIP_R_FAR = 4.5          # 2026-10-24 FAR TURN: the flip happens out here, where the impactor is slow (walls at 7.2)
DIVE_QMIN = 0.40          # a dive must stay outside this (Roche 0.35 + margin)
# 2026-10-24 PLUNGE + OBERTH SIDE ATTACK (scope.md; user idea): brake the heavier moon into a star dive, both ships nuke
# at periapsis, forward lasers out, Lambert-guided side hit on the other moon. FEED_STYLE "far_turn" = the old feed.
# 2026-10-24 ~22:00 DEMOLITION FEED (user: "if the demolition test works go with that"; scope.md RING ECONOMY): the
# plunge feed's debris is born on the impactor's star-diving orbit (periapsis 0.17-0.78) and is gone within ~10 su.
# "demolish": a FEED MOON (LIFT_M) is lifted off the star into FEED_LANE on the outer ring, caught there by the team and
# broken up in place by the demolition nuke -> its fragments keep a circular centre of mass; PR drag then carries them
# in across the whole ring (~1500 su from 2.15). Measured (in-place demolition of B at 1.45): 59 % of the debris still in
# the band after 50 su, 28 % after 200 (plunge feed: ~0 after 10 su).
FEED_STYLE = "demolish"
FEED_SLOT = "F"           # the feed moon's name (not a design slot: never refilled, trimmed or kept by the goals)
FEED_LANE = 2.15          # its catch lane when the ring has no density map yet (outer ring, clear of C at 2.55)
FEED_LANES = tuple(round(1.1 + 0.1 * i, 2) for i in range(13))   # 1.1 .. 2.3: candidate lanes inside the ring
FEED_LANE_CLEAR = 0.25    # a lane this close to a moon's orbit size is not used (the moon would sweep the debris up)
# 2026-11-05 FEED SPRAY GEOMETRY (user: "they just need to reposition themselves slightly"; scope.md): the blast's yield,
# fragment count and speeds stay; only WHERE and FROM WHICH SIDE change. The demolition shove (J / m ~0.14) used to come
# from behind (along the orbit): it raised the whole cloud's orbit (prograde lane 1.96 -> median a 2.99, 85 % reaching
# the outer retro zone). Now the ships stand BESIDE the feed moon (radial blast: the orbit size changes only to second
# order), on the side with more room from the moons' orbits; and a feed lane keeps FEED_SENSE_CLEAR from the
# other-sense ring's edge (packing profile: density >= FEED_EDGE_D x a fresh ring) when there is one.
FEED_SENSE_CLEAR = 0.5    # lane <-> the other-sense ring's edge (the cloud's radial swing at e ~0.2 is ~0.4)
FEED_EDGE_D = 0.3         # a ring's edge: the last bin at least this dense (x a fresh ring) in that sense
FEED_BLAST_BACK = 0.3     # the radial shove tilted this much toward -v (ships a little AHEAD of beside): the contact blast
                          # landed behind the moon's centre every time (headless: J +0.23..+0.42 along v, 5 of 5)
FEED_PAIR_CLEAR = 0.40    # (user 10-24: "exclude the lane A and B clear") never within this of PAIR_A: the pair's own gap
                          # (horseshoe, the overtake's 1.26-1.64 swing, their radii) is empty BECAUSE they sweep it
FEED_DEMO_TIMEOUT = 400.0 # sim units from the lift to the break-up before the feed gives up
FEED_DEMO_E = 1.05        # the feed nuke's yield is dialled at the blast (SMART FUSE) to this x Q*: fragments ~0.14
FEED_DEMO_OVER = 0.85     # the feed moon's nuke is sized for this x its strength: the contact blast delivered 1.2-1.5x
                          # the plan (measured: "took 0.29 / 0.37" for a 0.24 plan) and fragment speed = sqrt(2 (e - Q*))
                          # -- 0.43-0.59 threw the debris off the ring; just past Q* keeps it slow. Short = a 2nd nuke.
PLUNGE_QS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)   # periapsis choices (the timing knob)
PLUNGE_WIN = 0.30         # rad: predicted crossing this close to the target -> brake now
PLUNGE_WAIT_MAX = 300.0   # sim units of waiting for a window before the feed gives up
FEED_OPP = 0.95           # 2026-10-24 (user): ring below this + a GOOD window -> feed now (knob); RING_LOW = emergency
FEED_OPP_Q = 0.50         # a GOOD window: periapsis at most this (deep dive, big shatter)
FEED_OPP_EVERY = 0.5      # sim units between window checks while no feed runs
REFILL_COOL = 10.0        # 2026-10-24 (user): an empty slot is refilled on its own when the team is free, this often
PLUNGE_LEAD = 0.30        # sim units before periapsis: the nukes go (flight ~0.25 su from the tail station)
PLUNGE_PREP = 1.5         # sim units before periapsis: the nukes are aimed (re-aimed every 0.1) so the ships get placed
PLUNGE_NUKES = 2          # one per ship, at once (feed only)
PLUNGE_TOF = np.arange(0.2, 3.01, 0.05)
PLUNGE_EFF = 0.8          # the lasers' real push vs the model on the way out
DIVE_TOF = np.arange(3.0, 12.01, 0.25)   # flight times tried when picking the dive (sim units)
DIVE_DV_SHARE = 0.35      # the speed change must fit in this share of the flight (after the setup) at the ships' push
DIVE_SETUP = 1.5          # sim units for the ships to fly round to the pushing side before the beams can work
DIVE_DV_MAX = 0.6         # never plan a bigger speed change than this (a light impactor makes the beams look strong)
DIVE_GUIDE_EVERY = 0.1    # re-solve the intercept this often (sim units)
DIVE_COAST_T = 0.25       # closer than this to the hit: coast (Lambert is singular at zero time)
DIVE_LATE = 1.5           # no hit this long after the planned time -> head-on
DIVE_PLAN_EVERY = 0.5
DIVE_WAIT_MAX = 40.0      # no dive by then -> head-on
DIVE_EFF = 0.9            # the ships' real push vs the model (beam angles)
LOG_S = 10.0
# ---- STEP 2: the ship pair (scope.md 2026-10-21 STEP 2 PLAN). Declared choices, all in the ledger.
SHIP_M, SHIP_R = 0.0, 0.006     # real REBOUND bodies that feel all gravity; their own pull DROPPED (was 1e-10: two
NUKE_M, NUKE_R = 0.0, 0.004     # ships at one point made IAS15 crawl, 2026-10-22)
R_PARK = 3.2              # idle ships: circular park orbits just outside C, one each (+ R_PARK_STEP per ship)
R_PARK_STEP = 0.15
PARK_DEAD = 0.01          # an idle ship thrusts only when its park orbit is off by more than this (speed units)
A_SHIP = 6.0              # max thrust acceleration (gravity next to moon A's inner side is ~4)
# 2026-10-23 LEARNED PILOT (scope.md "SHIPS: LEARNED PILOT"): a small MLP flies a ship to its station instead of the
# spring below; trained offline by tools/ship_pilot_train.py (evolution strategies, same physics). The live sim loads
# ~/.cache/shader-backdrop/ship_pilot.npz only while ~/.cache/shader-backdrop/ship_pilot_on exists (else: the spring).
# Thrust is still capped at A_SHIP and still goes through _avoid + the fall guard: the ledger is untouched.
PILOT_FILE = os.path.expanduser("~/.cache/shader-backdrop/ship_pilot.npz")
PILOT_ON = os.path.expanduser("~/.cache/shader-backdrop/ship_pilot_on")
PILOT_OBS, PILOT_H, PILOT_OUT = 39, 48, 9
# outputs: 0-2 thrust RESIDUAL added to the spring (tanh x A_SHIP); 3 laser gate, 4 nuke gate (> 0.5 force on, < -0.5 force off, else the rules);
# 5-7 aim correction (moon frame, x PILOT_AIM, added to the straight-line lead); 8 yield scale (exp(0.5 x))
PILOT_SHAPES = [(PILOT_OBS, PILOT_H), (PILOT_H,), (PILOT_H, PILOT_H), (PILOT_H,), (PILOT_H, PILOT_OUT), (PILOT_OUT,)]
PILOT_AIM = 0.15
PILOT_N = sum(int(np.prod(sh)) for sh in PILOT_SHAPES)
_PILOT = None                 # None = the spring; else a list of arrays [W1, b1, W2, b2, W3, b3]
_PILOT_T = {"t": -1e9, "mtime": None}


def pilot_unpack(theta):
    out, k = [], 0
    for sh in PILOT_SHAPES:
        n = int(np.prod(sh))
        out.append(np.asarray(theta[k:k + n], dtype=float).reshape(sh))
        k += n
    return out


def pilot_set(theta):
    """The trainer (and the live poller) install a policy; None = back to the spring."""
    global _PILOT
    _PILOT = None if theta is None else pilot_unpack(theta)


def pilot_poll(now):
    """Live: re-read the policy file when it changes; only while PILOT_ON exists."""
    if now - _PILOT_T["t"] < 2.0:
        return
    _PILOT_T["t"] = now
    try:
        if not os.path.exists(PILOT_ON):
            if _PILOT is not None:
                pilot_set(None); _PILOT_T["mtime"] = None
                print("ringbox: PILOT off (spring)", file=sys.stderr)
            return
        mt = os.path.getmtime(PILOT_FILE)
        if mt != _PILOT_T["mtime"]:
            pilot_set(np.load(PILOT_FILE)["theta"]); _PILOT_T["mtime"] = mt
            print("ringbox: PILOT loaded (learned flight)", file=sys.stderr)
    except (OSError, KeyError, ValueError) as e:
        if _PILOT is not None:
            pilot_set(None)
        print(f"ringbox: PILOT load failed: {e}", file=sys.stderr)


def pilot_obs(w, sn, x, v, S, vS, aS, T, need, gate, a_spring):
    """The ship's view, in the target moon's orbital frame (radial / prograde / normal round the star): everything
    relative, so one policy serves any moon, any side, any phase of the orbit."""
    st = w["sim"].particles[0]
    xs, vs = _xv(st)
    pT = _pp(w, T)
    xT, vT = _xv(pT)
    r = xT - xs
    er = r / max(float(np.linalg.norm(r)), 1e-9)
    ez = _cross(r, vT - vs); ez /= max(float(np.linalg.norm(ez)), 1e-9)
    et = _cross(ez, er)
    R = np.stack([er, et, ez])                            # world -> frame
    other = [o for o in SHIPS if o != sn and o in w["ids"]]
    xo = (np.array(_pp(w, other[0]).xyz) - x) if other else np.zeros(3)
    g = grav(w, x)
    o = np.concatenate([
        R @ (x - xT) / D_STAND,                           # 3 where I am round the moon (station distances = 1)
        R @ (v - vT),                                     # 3 my motion relative to the moon
        R @ (S - x) / D_STAND,                            # 3 the station from me
        R @ (vS - v),                                     # 3 the station's motion relative to mine
        R @ (x - xs) / 2.0,                               # 3 me from the star
        R @ (v - vs),                                     # 3 my motion relative to the star
        R @ g / A_SHIP,                                   # 3 gravity here, in thrust units
        R @ aS / A_SHIP,                                  # 3 the station's acceleration (the moon's)
        R @ xo / 2.0,                                     # 3 the other ship
        R @ need / 0.2,                                   # 3 the push the moon needs
        R @ a_spring / A_SHIP,                            # 3 what the spring wants to do (the net adds to it)
        [pT.r / 0.1, float(np.linalg.norm(x - xs)) / 2.0, 1.0 if gate == "eff" else 0.0,
         1.0 if w["ships"][sn]["laser"] else 0.0, float(np.linalg.norm(S - x)) / D_STAND, 1.0],   # 6 scalars (+ bias)
    ])
    return np.clip(o, -5.0, 5.0), R


def pilot_act(obs):
    """-> dict(a=thrust vector, laser=gate, nuke=gate, aim=correction (moon frame), yscale=yield multiplier)."""
    W1, b1, W2, b2, W3, b3 = _PILOT
    h = np.tanh(obs @ W1 + b1)
    h = np.tanh(h @ W2 + b2)
    o = np.tanh(h @ W3 + b3)
    return dict(a=o[:3] * A_SHIP, laser=float(o[3]), nuke=float(o[4]), aim=o[5:8] * PILOT_AIM,
                yscale=math.exp(0.5 * float(o[8])))


def _gate(rule, g):
    """A net gate overrides a rule only when it is decided (|g| > 0.5); near 0 the rule stands (warm start)."""
    return True if g > 0.5 else False if g < -0.5 else rule

# 2026-10-24 KNOB PILOT (scope.md "KNOB PILOT TRAINING ON THE FARM"): the ships calculate their own manoeuvres; a small
# LINEAR policy re-sets 8 rule knobs once per sim unit, knob = base nudged by tanh(obs @ W) inside a fixed range (zero
# weights = exactly the rules). Trained on the farm by tools/ringbox_knob_train.py; the live sim loads
# ~/.cache/shader-backdrop/knob_pilot.npz only while ~/.cache/shader-backdrop/knob_pilot_on exists.
KNOB_FILE = os.path.expanduser("~/.cache/shader-backdrop/knob_pilot.npz")
KNOB_ON = os.path.expanduser("~/.cache/shader-backdrop/knob_pilot_on")
# (global, how: "add" -> base + span x t, "mul" -> base x exp(span x t), clamp lo, clamp hi)
KNOBS = [("RING_LOW", "add", 0.25, 0.75, 1.30),   # 2026-11-02: was clamped 0.30-0.90 -> the RL brain held the feed under 90 % ("FEED_COOL", "mul", 1.0, 15.0, 200.0),
         ("DIVE_DV_MAX", "mul", 0.5, 0.25, 1.2), ("DIVE_DV_SHARE", "mul", 0.5, 0.12, 0.8),
         ("TRIM_HI", "add", 0.4, 1.05, 2.0), ("TRIM_LO", "add", 0.15, 0.85, 1.3),
         ("NUKE_DV", "mul", 0.8, 0.04, 0.4), ("NUKE_SHARE", "add", 0.3, 0.25, 0.95),
         ("LIFT_X", "add", 2.0, 1.0, 3.0),   # 2026-10-24: lift size (1 = exact, >1 = star mining for the ring)
         ("FEED_OPP", "add", 0.15, 0.6, 1.1),   # 2026-10-24: opportunistic feed below this ring level (good window)
         # 2026-10-24 ~20:00 MODE CONTROLLERS on the knobs (user: train the modes too): overtake loop, rosette spring,
         # star-sling brake. The GOALS stay on the base values (knob_base), so a knob can't move the goal it is scored on.
         ("OVT_LEAD", "add", 0.06, 0.02, 0.20), ("OVT_TAU", "mul", 0.7, 0.5, 4.0),
         ("OVT_DAMP", "add", 0.25, 0.0, 0.8), ("OVT_GAP", "add", 0.05, 0.21, 0.34),
         ("ROSETTE_KP", "mul", 0.6, 0.8, 5.0), ("ROSETTE_KD", "mul", 0.6, 1.0, 6.0),
         ("STAR_F", "add", 0.08, 0.45, 0.70),
         ("RING_PAUSE", "add", 0.15, 0.0, 0.6),   # ~20:50: ring level that pauses a mode for a feed (0 = never)
         ("FORM_TAU", "mul", 0.7, 0.5, 4.0), ("FORM_SWAP", "add", 0.5, 1.0, 3.0)]   # 2026-10-26 formation tracker   # ~20:50: ring level that pauses a mode for a feed (0 = never)
KNOB_OBS = 13                 # 1, ring - 0.6, A/B/C mass vs design - 1 (missing = -1), reload ready, feed, trim, orbit err,
                              # mode flags: slingshot, rosette, star sling, refill
KNOB_N = KNOB_OBS * len(KNOBS)
KNOB_EVERY = 1.0              # sim units between re-sets
_KNOB = dict(W=None, base=None, t=-1e9, poll=-1e9, mtime=None)


def knob_set(theta):
    """None = the plain rules (bases restored); else the flat weight vector (KNOB_OBS x len(KNOBS))."""
    if _KNOB["base"] is None:
        _KNOB["base"] = {k[0]: globals()[k[0]] for k in KNOBS}
    _KNOB["W"] = None if theta is None else np.asarray(theta, dtype=np.float64).reshape(KNOB_OBS, len(KNOBS))
    _KNOB["t"] = -1e9
    if theta is None:
        globals().update(_KNOB["base"])


def knob_obs(w):
    sim = w["sim"]
    tm = w["team"]
    o = [1.0, float(w.get("ring_frac", 1.0)) - 0.6]
    errs = []
    for m in MOONS:
        nm = m[0]
        if nm in w["ids"]:
            p = _pp(w, nm)
            o.append(min(max(p.m / m[2] - 1.0, -1.0), 3.0))
            errs.append(orbit_err(w, *_xv(p), p.m, target_a(w, nm)))
        else:
            o.append(-1.0)
    o.append(1.0 if tm.get("reload", 0.0) <= sim.t else 0.0)
    o.append(1.0 if tm.get("mode") == "feed" or w.get("feed") is not None else 0.0)
    o.append(1.0 if tm.get("mode") == "trim" else 0.0)
    o.append(min(float(np.mean(errs)) / 0.05, 3.0) if errs else 3.0)
    md = w.get("mode", MODE_NORMAL)
    o += [1.0 if md == m else 0.0 for m in (MODE_SLING, MODE_ROSETTE, MODE_STAR, MODE_FARM)]
    return np.array(o)


def knob_base(nm):
    """A knob's RULE value (what the goals are measured against), whatever a policy has set it to now."""
    b = _KNOB["base"]
    return b[nm] if b is not None and nm in b else globals()[nm]


def knob_apply(w):
    """Once per KNOB_EVERY sim units: knobs from the policy (no-op while the rules run plain)."""
    if _KNOB["W"] is None or w["sim"] is None or w["sim"].t - _KNOB["t"] < KNOB_EVERY:
        return
    _KNOB["t"] = w["sim"].t
    vals = knob_values(np.tanh(knob_obs(w) @ _KNOB["W"]))
    knob_globals(vals)
    w["knobs"] = vals


def knob_values(out):
    """tanh outputs (-1..1, one per KNOBS entry) -> {global: value}; 0 = the rule's base value. (RL brain shares it.)"""
    if _KNOB["base"] is None:
        _KNOB["base"] = {k[0]: globals()[k[0]] for k in KNOBS}
    vals = {}
    for (nm, how, span, lo, hi), t in zip(KNOBS, out):
        b = _KNOB["base"][nm]
        v = b + span * float(t) if how == "add" else b * math.exp(span * float(t))
        vals[nm] = min(max(v, lo), hi)
    vals["TRIM_LO"] = min(vals["TRIM_LO"], vals["TRIM_HI"] - 0.05)
    return vals


def knob_globals(vals):
    globals().update(vals)


def knob_poll(now):
    """Live: re-read the knob policy when it changes; only while KNOB_ON exists."""
    if now - _KNOB["poll"] < 2.0:
        return
    _KNOB["poll"] = now
    try:
        if not os.path.exists(KNOB_ON):
            if _KNOB["W"] is not None:
                knob_set(None); _KNOB["mtime"] = None
                print("ringbox: KNOB PILOT off (plain rules)", file=sys.stderr)
            return
        mt = os.path.getmtime(KNOB_FILE)
        if mt != _KNOB["mtime"]:
            knob_set(np.load(KNOB_FILE)["theta"]); _KNOB["mtime"] = mt
            print("ringbox: KNOB PILOT loaded", file=sys.stderr)
    except Exception as e:
        if _KNOB["W"] is not None:
            knob_set(None)
        print(f"ringbox: KNOB PILOT load failed: {e}", file=sys.stderr)


V_CLOSE = 1.2             # max closing speed toward a station
K_POS, TAU_V = 2.0, 0.25  # station keeping: speed toward the station per unit distance; speed-matching time
D_STAND = 0.30            # station distance from the moon's centre
TEAM_ANG = math.radians(25.0)   # one ship tilted above the ring plane, one below
FIRE_TOL = 0.06           # a laser fires only while its ship is this close to its station (off again at 2x)
FIRE_COS = math.cos(math.radians(65.0))   # ... and its beam points within 65 deg of the needed push (any angle
                                          # under 90 deg still brings the orbit closer to home)
FIRE_COS_NOW = math.cos(math.radians(32.0))   # TRIM pushes must go where asked (the team tilt is 25 deg)
AVOID, AVOID_STAR = 0.12, 0.20   # ships keep this far off a moon's / the star's surface
# 2026-10-25 EXTENSION HOOKS (ctrl_ringhole.mp/scope.md "CATCH UP, THEN DIVERGE"): ctrl_ringhole.mp loads this module
# as its base and replaces entries here; every hook defaults to the ringbox behaviour (None = not used). A variant adds
# a hook, never a second copy of a function.
EXT = dict(
    star_r=None,          # (m) -> the star's REBOUND collision radius for mass m        (None: STAR_R)
    keepout=None,         # (w) -> the ships' no-fly radius about the star               (None: st.r + STAR_ROUTE)
    grains_init=None,     # (n) -> (P, V) the ring's grains                              (None: _grains_init)
    setup=None,           # (api, s)             after the ringbox textures / kernels exist
    pre_frame=None,       # (api, s, w, star_m)  top of the frame work -> star_r or None
    pre_grains=None,      # (api, s, w)          before the grain kernel (extra clears)
    grain_images=None,    # (s, images) -> images for the grain kernel
    grain_uniforms=None,  # (s, w, gu) -> gu for the grain kernel
    post_grains=None,     # (api, s, w, h, gu)   after the grain kernel
    render=None,          # (api, s, w)          extra render uniforms
)
STAR_ROUTE = 0.25         # a straight flight that would pass closer than this to the star's surface goes round it
STAR_SAFE = 0.03          # a ship whose own free fall would hit the star (with this margin) turns away first
K_HOME, VR_MAX = 0.5, 0.15       # the wanted velocity: radial + vertical pull home (per unit distance, capped)
V_EJ = 3.0                # the PUSH EXCHANGE RATE: a push J costs the body J / V_EJ of mass (unchanged 2026-10-26)
# TRIM (2026-10-26 ~19:20, user: "put the mirrored pincer live for all moons", "remove the rules ... that actively push
# the horseshoe pair"): the V trims (and their pair-pumping) and the old full-recoil pincer are GONE. One trim for every
# moon = the TRIM DRILL winner: two ships exactly opposite on the radial axis, beams through the centre, REAL recoil,
# a TRIM_CONE jet. (History: V 03:40-19:20 today; scope "TRIM DRILL RESULT".)
TRIM_CONE = math.cos(math.radians(15.0))   # 05:45 (user): trims spray a 15 deg JET along the disk, not the 60 deg fan
EJ_SPEED = 0.1            # 2026-10-28 RING RETURN (user: debris must settle NEATLY back into the ring): 0.5 -> 0.1. At 0.5
                          # (80 % of C's orbital speed) no hit point keeps the plume near the ring: two-body fate of the
                          # radial C trim was 45 % out of the box, of a prograde C fix 28 % into the star (the spray line
                          # from the hit to the star and round it). Backward plume at 0.1 + RING_VISC_TAU: 69 % settles
                          # at r ~2.2, 6 % star, 0 % out (tools-free numbers: jobs tmp/ejecta_neat.py). History: 2026-10-26
                          # (user) 0.5 = the speed ablation ejecta actually LEAVES at (mean ~0.67 after the cone
                          # factor; escape at r 1.45 is 1.17) -- decoupled from V_EJ so pushes cost what they cost
                          # and the debris stays in the system instead of 80 % flying off to deep space
# (VEE_RECOIL removed 10-26 ~19:20 with the V; trims use TRIM_RECOIL below.) V_EJ history:
                          # 2026-10-24 ~23:10 1.0 -> 3.0 (user OK, scope.md RING ECONOMY): a shatter (e_spec = 0.5 J V_EJ
                          # / m > Q*) kicked its debris cloud by >= 2 Q* / V_EJ = 0.4 at 1.0 -> the cloud escaped; 0.13 now.
                          # Pushes cost 1/3 of the mass; one blast may push at most NUKE_SAFE x 2 Q* / V_EJ (no shatter)
NUKE_SAFE = 0.8           # a push nuke stays below this share of the shatter energy (the team nukes again if short)
F_LASER = 5.0e-5          # laser push (force) per beam (moon B: 0.1 speed per sim unit per beam; x10 with the
                          # x10 moons, 2026-10-22)
# a job starts when a moon is clearly out (orbit error > 2 x D_SHAPE, or its size > 3 x SIZE_TOL off) -- well apart
# from the done line below, so the team does not flap. No slots since 2026-10-22: orbit shape only.
D_SHAPE = 0.015           # SHAPE is done when the orbit error is below this (speed units)
GUIDANCE = "greedy"       # 2026-10-26 NASA-STYLE (A/B: greedy 89 % vs planned 63 % of the time in tolerance -> greedy stays) (scope "NASA-STYLE GUIDANCE"): "planned" = the orbit fix burns at its
                          # node / apsides, re-solved from the real state every frame; "greedy" = the old moon_dv push
QL_ETA_R = 0.3            # Q-LAW: push only where the relative effectivity over the orbit is at least this
QL_W = (1.0, 1.0, 1.0)    # Q-LAW weights on size a, roundness e, tilt i (pyqlaw default 1)
QL_M, QL_N, QL_R = 3.0, 4.0, 2.0   # Q-LAW size scaling S_a (Petropoulos; pyqlaw defaults)
QL_WP, QL_K, QL_RPMIN = 1.0, 1.0, 0.5   # Q-LAW periapsis penalty: weight, steepness, min periapsis (x home radius)
GUIDE_E_MAX = 0.6         # planned only below this eccentricity (and bound, periapsis clear): else the greedy push
GUIDE_TILT = 0.5          # a tilt is "done" when its cost (v * angle) is below this share of D_SHAPE
GUIDE_LATE = 0.25         # a burn may still start this share of an orbit after its point (ships arriving late)
GUIDE_NOW = 1e9           # burn at once instead of waiting for the apsis when that costs <= this x the apsis burn
                          # (10-26 A/B: waiting costs more than push -- a moon off its lane sweeps the ring and
                          # fattens -- so the first burn is always NOW; only the circularisation waits)
# TRIM DRILL (2026-10-26, scope "TRIM DRILL"): the trim geometry as NUMBERS (TRIM_P), filled in by the
# drill's search (tools/ringbox_trim_drill.py). Per ship i: station direction round the moon (phi from radial-out
# toward along-orbit, theta toward the ring normal, deg), distance (x D_STAND), aim point across the moon's disk as the
# ship sees it (ox sideways, oy up, x radius); share = ship 0's part of the two beams' power. The V and the pincer
# are two settings of these. TRIM_RECOIL: one push rule for EVERY geometry = REAL recoil (the ejecta's momentum,
# EJ_SPEED / V_EJ of the exchange-rate push; user 10-26 ~20:00 on the live V's 0: "since when do we have a zero recoil
# mode"): a geometry wins only if its recoils truly cancel; the drill's score charges the orbit knock.
# 2026-10-28 RING RETURN: both plumes now fly BACKWARDS (PLUME AIM, _plume_hit), so the pair's recoils no longer cancel:
# the moon gets a small prograde kick, TRIM_RECOIL x J / m (0.033 at EJ_SPEED 0.1, five times less than the old mirrored
# 0.167 each). The upkeep's size fix absorbs it; TRIM_ORBIT_MAX drops a trim that drifts too far.
TRIM_P = dict(phi=(0.0, 180.0), theta=(0.0, 0.0), dist=(1.0, 1.0), ox=(0.0, 0.0), oy=(0.0, 0.0), share=0.5)   # LIVE: the
                          # mirrored radial pincer (drill 10-26: mirror symmetry is what counts; axis within noise)
TRIM_RECOIL = EJ_SPEED / V_EJ
TRIM_RETRY = 30.0         # sim units before upkeep tries a dropped trim on the same moon again
TRIM_TIMEOUT = 20.0       # sim units: a trim whose moon lost < 2 % of its mass in this long is dropped (watchdog,
                          # 2026-10-24; progress-based: a star-sling C at 800-1400 % needs ~50 su of trimming)
TRIM_ORBIT_MAX = 4.0 * D_SHAPE   # a trim whose moon's orbit drifts this far off is dropped: the orbit fix comes first
SIZE_TOL = 0.002          # ... and its orbit's size within 0.2 % of its target (the pair's dance needs it)
PAIR_C_LO, PAIR_C_HI = 1.6, 2.3   # the horseshoe integral C kept in here (1.5 = the edge to a tadpole that never
                                  # swaps; 2.3 = turnaround ~17.5 deg, closest ~0.44; start 1.86 = ~21 deg; natural
                                  # wobble of the untouched dance 1.82-2.04)
PAIR_AIM = 0.1            # outside [PAIR_C_LO, PAIR_C_HI] the team re-sizes A (the lighter) aiming this far inside
# 2026-10-28 PAIR GATE + PAIR BUDGET (scope.md; the generator's first hour: 18 of 23 collisions were A+B touching with
# a trim or fix running on a pair member at the close pass, B at 147-185 % of design)
PAIR_GATE_DEG = 60.0      # no laser pushes (fix / trim) on A or B while they are closer than this in their lane
PAIR_BUDGET = 8.5e-4      # A + B heavier than this (design 7.0e-4, horseshoe breaks ~1e-3): trim the fatter one first
LANE_TOL = 0.03           # the pair's mean distance kept within this of PAIR_A
# 2026-10-28 PAIR LANE ENTRY (scope.md "pair gate verdict"): the farm's A+B collisions are DEATH-BAND flybys -- a pair
# member on a lane 0.06-0.25 off its partner's laps it and hits at 0.06-0.38 of speed (a horseshoe pass: ~0.03). A
# member that far off its lane first PARKS PAIR_PARK inside / outside, and crosses into the horseshoe lane only when
# its partner is more than PAIR_INSERT_DEG away and opening; the crossing (a few su) is never paused by the gate.
PAIR_PARK = 0.30          # the parking lane's distance from the horseshoe lane (outside the death band)
PAIR_FAR_SIZE = 0.10      # size error (|a / a_target - 1|) beyond which a pair member parks / crosses (0.145 at 1.45)
PAIR_BAND_SIZE = 0.03     # ... and from this on it is in the death band: its fix is never paused by the gate (it must
                          # get out of the band, in or out; a flyby at 0.04-0.25 lane gap is the collision)
PAIR_INSERT_DEG = 120.0   # the crossing starts with the partner at least this far round the star, and opening
PAIR_ENTRY_MAX = 30.0     # su: a crossing that has not arrived by then is re-decided
PAIR_ENTRY_E = 0.05       # the crossing starts from a ROUND parking orbit (e below this; the pair's natural wobble is
                          # 0.02-0.04, the collisions came in at 0.1-0.5): an eccentric arrival crosses
                          # the partner's lane twice an orbit at e x speed (the replays: collisions at 0.14-0.19)
# ---- REMOTE MODES (ctrl_ringbox_v2 only, 2026-10-22). A mode changes the TARGET BAND; it does not reset the world.
MODE_NORMAL = "normal"
MODE_STAR = "star_sling"  # two-ship C maneuver: brake C, let the star sling it, catch it retrograde
MODE_FARM = "star_farm"   # MANUAL refill (2026-10-22): one heavy charge at the star, then the team catches the blob
MODE_ROSETTE = "rosette"  # 2026-10-22: C drops into the A/B lane; A is lead; ships hold B/C at 120/240 degrees
# 2026-10-26 NEW FORMATIONS FOR THE BOTS (scope.md): goal conics held by ONE orbit tracker
MODE_WEAVE = "weave"          # all three on r 1.8 in different planes, C retrograde: the paths cross, the moons near-miss
MODE_FREE = "free"            # 2026-11-08 FREE MODE (scope.md): the user edits each moon's goal orbit on the big map
FORM_MODES = (MODE_WEAVE, MODE_FREE)
MODE_RETURN = "return"        # internal (no button): leaving a formation, the tracker flies the moons home first
TRACK_MODES = FORM_MODES + (MODE_RETURN,)
MODE_DUAL = "dual_ring"       # 2026-11-04 DUAL RING (outer retrograde ring; constants + story below)
MODE_POLAR = "polar_ring"     # 2026-11-06 POLAR RING (phone-ringbox scope.md): DUAL RING whose burn / keep lift C into the
                              # POLAR plane -- the ablated mass makes a polar outer ring over the prograde inner one
DUAL_KINDS = (MODE_DUAL, MODE_POLAR)   # the DUAL RING machinery (sling, plow, burn, keep, the flipped feed) serves both
STAR_KINDS = (MODE_STAR,) + DUAL_KINDS   # + DUAL RING 2026-11-04, POLAR RING 2026-11-06
# 2026-11-06 POLAR RING: the target plane of a moon flown out of the equator, w["plane"][name] = unit normal (None /
# missing = the old in-plane code paths, byte-identical). The polar plane is FIXED (user): x-z, node axis = x, normal
# POLAR_N = +z rotated pi/2 about x. C swings into it at the NODE (a pure turn of v about r-hat, same dv as anywhere else).
POLAR_N = np.array([0.0, -1.0, 0.0])
POLAR_SWING_STEP = 0.25   # rad: during the swing the hold's wanted velocity leads v by this much at CONSTANT speed (a
                          # straight target - v would go through 0.7 x speed = a plunge to r ~0.7, inside A/B)
POLAR_SWING_MIN = math.radians(6.0)    # below this angle the hold aims straight at the plane's circular velocity
POLAR_ALIGN = math.radians(5.0)        # C's orbit normal within this of POLAR_N = in the plane (the swing is done)
POLAR_PLANE_TAU = 3.0     # su: the plane hold closes a height above the plane over this (orbit period at 2.0: ~18 su)
POLAR_UNSWING = np.array([0.0, 0.0, -1.0])   # leaving POLAR: C swings back to retrograde-equatorial first, then the
                                             # normal exit sling (its brake / dunk maths is 2D)
# 2026-11-21 POLAR SENSE (user): the polar ring's sense in the polar plane -- PROGRADE (+1: unit L along POLAR_N, the
# prograde ring tilted over the x axis) or RETROGRADE (-1: along -POLAR_N) -- is MEASURED, both senses, from the ring's
# binned profile (_polar_src: each bin's signed mean unit angular momentum s x n split into its equatorial part a = m.z
# and its polar-plane part b = m.POLAR_N, polar share |b| / (|a| + |b|), to the sense of b; the old |L-hat.z| < 0.5
# count missed a ring tilted 55 deg, phone 2026-11-21 22:35) and the DOMINANT one is the mode's sense
# (w["polar_sense"]): C's swing, the feed / refill planes, the feed lane, the POLAR % on the HUD. None measured yet ->
# the sense C flies after its swing. It switches only when the other sense holds POLAR_SENSE_SWITCH of the polar-plane
# ring (hysteresis) and only with at least POLAR_SENSE_MIN (of N_RING0) of it.
POLAR_SENSE_SWITCH = 0.6
POLAR_SENSE_MIN = 0.02
# 2026-11-05 MODE STRIP (scope.md): SLINGSHOT, PING-PONG, ECCENTRIC, SHEPHERD, RESONANCE, SWAP SHOE and RECOVER deleted
# (code + buttons; the manual REFILL button too -- MODE_FARM stays for AUTO REFILL / the demolition feed). Their names
# stay as plain labels only: the knob pilot's observation one-hot keeps its MODE_SLING slot (reads 0 forever), ringbrain
# and tools/ringbox_farm.py still import them, and a world / save / request in one goes to NORMAL once (logged).
MODE_SLING = "slingshot"
MODE_RECOVER = "recover"
MODE_PING = "star_pingpong"
MODE_ECC = "eccentric"
MODE_SHEP = "shepherd"
MODE_RES = "resonance"
MODE_SWAP = "swap_shoe"
REMOVED_MODES = (MODE_SLING, MODE_RECOVER, MODE_PING, MODE_ECC, MODE_SHEP, MODE_RES, MODE_SWAP)
# 2026-11-04 DUAL RING (user, from an accident on the phone -- scope.md): the star sling, then C GRAZES the ring edge
# head-on (retrograde at 2.55 feeds fast), is LIFTED to the outer lane and BURNED there (the existing two-sided trim):
# the ablated mass leaves with C's retrograde velocity = an outer RETROGRADE ring, kept up over the inner prograde one.
DUAL_PLOW_LANES = (2.3, 2.15, 2.0)   # 2026-11-04 (user): "shove C right through the middle of it so it scoops up as
                          # much as humanly possible in retrograde" -- C plows the ring body HEAD-ON on these lanes, outer
                          # first, inward when a lane stops feeding; 2.0 = the last lane clear of A (1.48 + 0.065) with C
                          # at 40 x (radius 0.26): gap 0.19. The inner ring round A/B (< 1.7) stays prograde.
DUAL_FAT = 40.0           # plow cap: C at this x its design mass (1.2e-3 = 80 % of M_RING0 -- the accident's 4033 %)
DUAL_STALL_T = 15.0       # su between plow growth checks ...
DUAL_STALL_DM = 0.3       # ... a lane that fed C less than this x its design mass in that time is swept -> next lane in
DUAL_INNER_MIN = 0.12     # plow done early when the prograde share is down to this ("devoured almost the entire outer ring")
DUAL_BURN_A = 2.0         # burn lane: clear of the prograde edge (2.4) by 0.5, inside RING_BAND (3.24) so it is packed
# 2026-11-05 BURN HOLD (user: "more aggressive burn", scope.md): the burn no longer pauses + re-lifts at every drift (headless:
# 89 / 103 pauses, no KEEP in 1300 su): C off the burn lane by DUAL_BURN_HOLD_HI -> the trim stops, the team HOLDS C (the
# star sling's hold pushes it back onto the lane; its lasers ablate too) until within DUAL_BURN_HOLD_LO, then trims again.
# DUAL_BURN_DRIFT stays as the backstop (a re-lift). Burns fire DUAL_BURN_POWER x the trim beams on C.
DUAL_BURN_HOLD_HI = 0.05
DUAL_BURN_HOLD_LO = 0.015
DUAL_BURN_POWER = 1.0
DUAL_BURN_PHI = (90.0, 270.0)   # BURN SERVO: the burn's trim stations AHEAD / BEHIND C (beams along the orbit, not radial)
DUAL_BURN_TAU = 5.0       # ... and the two beams' share is servoed so their net recoil holds C's orbit size (su to close
                          # the hold error); share kept within DUAL_BURN_SHR of 0.5 (both beams always ablate)
DUAL_BURN_SHR = 0.45
DUAL_BURN_DRIFT = 0.15    # burn: the trim's recoil walks C off the lane (test: a 2.9 -> 2.08 in 22 su) -> past this the
                          # trim pauses, the hold re-lifts, the trim resumes
DUAL_SHARE = 0.30         # (unused since 2026-11-05: KEEP no longer re-plows)
DUAL_C_MIN = 0.5          # 2026-11-05 (user: "they still drop it each time"): in DUAL RING C's demolition line is 50 %, not
                          # MIN_MASS 90 % -- the KEEP hold's laser corrections ablate it below 90 % within minutes, which ended
                          # the mode, blew C apart and lifted a new PROGRADE moon; in KEEP C re-grows from the retrograde ring
DUAL_RESCUE_SHARE = 0.4  # 2026-11-05 RESCUE: entering DUAL RING with C retrograde and this share of the ring retrograde = KEEP
DUAL_KEEP_A = 2.55        # 2026-11-05 (user): KEEP = C back on its old orbit (MOONS: C at 2.55), retrograde
# 2026-11-05 KEEP TRIM (user: C sat at 5600 % live in KEEP): C above DUAL_KEEP_TRIM_HI x its design mass is trimmed back
# to TRIM_LO while it holds 2.55: the burn's servoed trim with the ships just INSIDE C, ahead / behind (DUAL_KEEP_PHI), the
# beams aimed at C's inner limb (DUAL_KEEP_AIM x its radius toward the star) -> the plume leaves INWARD, into the retro ring.
DUAL_KEEP_TRIM_HI = 1.3
DUAL_KEEP_PHI = (100.0, 260.0)
DUAL_KEEP_AIM = 0.9
# 2026-11-05 RETRO LIFTS vs THE PAIR (user: "lost B in ring mode" twice; live: COLLISION F + B at 1.519): a RETROGRADE lift
# climbs head-on through the horseshoe lane. It is launched only when its predicted crossings (each moon's distance
# +-RETRO_LIFT_DR, timing +-RETRO_LIFT_DT su) clear every moon by RETRO_LIFT_CLEAR; else the lifter waits (re-checked every
# RETRO_LIFT_EVERY su). Retro feed lanes keep DUAL_RETRO_PAIR_CLEAR from PAIR_A (F is caught ~0.15 below its lane).
RETRO_LIFT_CLEAR = 0.15
RETRO_LIFT_DT = 0.6
RETRO_LIFT_DR = 0.08
RETRO_LIFT_EVERY = 0.5
DUAL_RETRO_PAIR_CLEAR = 0.6
# 2026-11-05 RETRO FEED (scope.md): in KEEP the RING FEED runs inside DUAL RING, flipped (F caught + blasted RETROGRADE).
# The team leaves C's hold for the feed while C sits on its lane; C's hold error above DUAL_FEED_C_HI takes the team back
# to C (the feed waits), below DUAL_FEED_C_LO it goes back to the feed.
DUAL_FEED_C_HI = 0.03     # speed units (= STAR_CATCH_TOL)
DUAL_FEED_C_LO = 0.01
DUAL_FEED_LANE = DUAL_BURN_A   # the retro catch lane while there is no packing profile yet
DUAL_FEED_C_CLEAR = 0.3   # (2026-11-05 ~08:35: 0.45 -> 0.3 so inner lanes up to 2.25 exist) retro feed lane <-> C (its KEEP lane and its orbit): F is caught ~0.15 below the lane (the catch's
                          # 0.02 speed tolerance) and C + F radii are ~0.15 -- at 0.25 an abandoned F merged with C (headless 11-05)
DUAL_FEED_MIN = 0.05      # retro density (x a fresh ring) a lane needs to count as "the retro ring" (stray retro grains
                          # inside the prograde ring read ~1e-3 and must not win: headless test 11-05 picked r 1.00)
DUAL_CHECK = 20.0         # su between keep checks
DUAL_LIFT_TOL = 0.05      # a lane change (Hohmann half-ellipse, radial speed left alone) arrives within this of the lane
DUAL_XFER_MAX = 80.0      # su: a lane change that has not arrived by then is re-issued from where C is
DUAL_CIRC_VR = 0.02       # circ done: radial speed below this (the lane's circular speed is 0.59)
# 2026-11-05 SCOOP (scope.md; user: "make the retrograde lift farming scoop up outer debris -- scoop and deflect"): the
# retro feed lifts F to a SWEEP lane just outside the stray retrograde material beyond RING_BAND, holds it there
# retrograde for some orbits (grains it touches are absorbed = scoop; its gravity shepherds the rest = deflect; real
# physics, nothing scripted), then drops it (Hohmann) to _feed_lane_retro's lane for the usual aimed demolition.
DUAL_SCOOP_EDGES = (3.6, 4.0, 4.6)   # = ring.comp: shells [RING_BAND out, 3.6) [3.6, 4.0) [4.0, 4.6) [4.6, R_EXIT) of the
                                     # retrograde grains beyond the band -> cnt 10..13 (w["ring_retro_out"], of N_RING0)
DUAL_SCOOP_MIN = 0.01     # stray retro material (of N_RING0) below which there is nothing to scoop: no sweep
DUAL_SCOOP_Q = 0.6        # the material's outer edge = the radius holding this share of it (linear inside a shell)
DUAL_SCOOP_OUT = 0.05     # sweep lane = that edge + this (F's radius ~0.1 + a margin): F grazes the outside of the disk
DUAL_SCOOP_MAX_SWEEPS = 2  # 2026-11-05 (user): scoop sweeps per DUAL RING session (then feeds go straight to the lane)
DUAL_SCOOP_AMAX = 4.2     # sweep lanes are capped here (the top shell runs to R_EXIT)
DUAL_SCOOP_ORB_MIN = 2    # F's orbits on the sweep lane, at least ...
DUAL_SCOOP_ORB_MAX = 4    # ... and at most; in between the sweep ends at the first orbit the stray material fell less
DUAL_SCOOP_STALL = 0.1    # than this share of what it was an orbit before (it stopped falling)
DUAL_SCOOP_EMA = 0.3      # smoothing of the shell counts per count frame (1 grain in 256: a few per shell at small pools)
DUAL_SCOOP_CIRC = 0.006   # the drop is done when F's velocity is this close to circular at the lane (orbit a within ~0.06)
DUAL_SCOOP_SETTLE = 5.0   # su F is held round on the lane before the blast: blasted at once, the ships still carried the
                          # drop's motion and the shove landed far behind (J along v -0.42..-0.51 -> 0.12-0.15 of the spray
                          # on the lane; settled: -0.03..-0.21 -> 0.27-0.29, as the old catch-and-blast; headless 11-05)
DUAL_SCOOP_ROUND_T = 35.0 # su: rounding + settling at the lane taking longer -> blast it where it is
DUAL_SCOOP_XFER_MAX = 1.5 # the drop (a Hohmann half-ellipse) is re-issued from where F is after this many half-periods
# (coast is not a mode the pad selects; it is the internal "hold fire through the encounter" flag.)
# REFILL is deliberately a BUTTON, never an automatic job: if the user never presses it, the system stays empty.
REFILL_ORDER = ("C", "A", "B")   # first missing slot gets the new moon; C first because it is the shepherd
LIFT_M = 7.6e-4            # mass lifted per heavy charge (15 % bigger radius than B: 0.085 -> 0.098) -- since 2026-10-24
                           # only for a slot without a design mass; slots lift LIFT_X x their design mass
LIFT_X = 1.0               # 2026-10-24 (user): lift size vs the slot's design mass -- a ship decision (knob): >1 = mining
LIFT_R = 0.098             # drawn / collision radius of the lifted moon (declared, like every moon radius)
LIFT_R0 = 0.40             # spawn distance: outside the star's surface (0.22) and outside ROCHE_R (0.35)
STAR_LIFT_J = 2.0e-3       # heavy-charge yield: 20 x J_NUKE_MAX; only the REFILL shot uses it
FARM_STATION_R = 0.55      # the launcher hovers here, radially outside the spawn point, to shoot inward
FARM_TIMEOUT = 90.0        # sim units before an unfired/failed refill returns to normal
ROSETTE_A = PAIR_A         # common lane for the three moons
ROSETTE_ANG = 2.0 * math.pi / 3.0
# 2026-10-25 POLAR controller (the Cartesian spring toward a point across the star killed moons on the farm: C from
# 2.5 into the star in 6 su). Phasing goes by RADIUS: a follower ahead of its slot is parked a little higher (slower),
# behind -> lower (faster); the beam only tracks a radial speed toward that lane and the LOCAL circular speed.
ROSETTE_K_PHASE_R = 0.30   # lane radius offset per rad of phase error (dw/w = -1.5 dr/r: full offset ~0.13 rad/su)
ROSETTE_R_OFF = 0.15       # max relative radius offset used for phasing
ROSETTE_K_RAD = 0.55       # wanted radial speed per unit of radius error
ROSETTE_VR_MAX = 0.15      # max radial speed of the guided drop / phasing (lane circular speed 0.82)
ROSETTE_KP = 2.20          # velocity-tracking gain (1/su): beam acc = KP x (wanted - actual in-plane speed)
ROSETTE_KD = 2.60          # vertical damping (KP x z flattens the orbit onto the ring plane)
ROSETTE_DV_LIMIT = 0.01    # max per-FRAME dv from the beam = 0.33 per su (was 0.15 per frame = 5 per su)
ROSETTE_PHASE_TOL = 0.06   # rad
ROSETTE_R_TOL = 0.06       # lane units
ROSETTE_TIMEOUT = 320.0    # sim units before the mode gives up and returns to normal
# (Normal nukes stay at J_NUKE_MAX: the steroids yield exists only for this manual refill shot.)
STAR_F = 0.55             # leave this fraction of C's circular tangential speed -> periapsis ~0.45
# 2026-10-24 THE DUNK (user: "make them dunk on the moon a bit so it dives below or above the ring for the transfer"):
# the brake leaves C's sideways speed STAR_F x circular but tilted STAR_TILT out of the ring plane (same size -> same dive
# depth). The tilt is applied AT the brake point (2.55, outside the ring edge 2.4), so the orbit crosses the ring plane
# only there and at its periapsis (~0.45, inside the ring's hole): C passes over / under the whole disc (~0.2 clear at
# the outer edge for 25 deg). The catch reverses only C's in-plane motion while it is inside STAR_FLAT_R (it stays off the
# plane) and levels it out past the ring.
STAR_TILT = math.radians(25.0)
STAR_HOLD_A = 2.8         # the retrograde C is caught / held on this orbit size, clear of the ring edge (2.4): head-on
                          # at 2.55 (C's home) it grazed the outer ring at double speed (ring 86 -> 39 % in 500 su)
STAR_FLAT_R = 2.3         # the catch / hold flatten C's vertical motion only this far out (past the ring edge)
# (0.50 is the probe's deeper pass, but the real laser brake overshoots by ~0.04; 0.55 keeps a real margin.)
STAR_MIN_R = 0.33         # path-check floor: inside this, the star/tide has C
STAR_ARM_EVERY = 2.0      # sim units between path-clear checks while the brake ships are taking station
STAR_BRAKE_TOL = 0.03     # velocity error that ends the brake phase
STAR_CATCH_TOL = 0.03     # velocity error that ends the catch phase (Lz must also be negative)
# ---- NEW FORMATIONS (2026-10-26, scope.md "NEW FORMATIONS FOR THE BOTS"). Goal conic per moon: (a, e, inclination deg,
# node deg, periapsis deg). A moon without a goal is free.
FORMS = {
    MODE_WEAVE: dict(A=(1.80, 0.0, 30.0, 0.0, 0.0), B=(1.80, 0.0, 30.0, 120.0, 0.0), C=(1.80, 0.0, 150.0, 240.0, 0.0)),
}
WEAVE_PHASE = dict(B=340.0, C=75.0)   # deg of mean anomaly ahead of A (each in its own plane): near misses >= 0.55
FORM_TAU = 1.5            # (knob) sim units: velocity-error time constant of the tracker's beams
FORM_SWAP = 1.5           # (knob) a ship leaves its moon for an unserved one only if that one is off by this x more
FORM_K_POS, FORM_VR_MAX = 0.5, 0.15   # pull onto the goal conic: per unit distance, capped (as K_HOME / VR_MAX)
FORM_DV_LIMIT = 0.02      # max speed change per frame from one beam (= the overtake's)
FORM_K_PH, FORM_R_OFF = 0.30, 0.10    # phase by orbit size: relative a offset per rad of phase error, clamp
FORM_LOCK_V, FORM_LOCK_PH = 0.02, 0.10   # LOCK = every goaled moon within this speed error / phase error (rad)
FORM_TURN_COS = math.cos(math.radians(45.0))   # a wanted velocity further round than this: SWING the velocity at
                          # constant speed (a straight push through zero speed dropped C into the star, first chain test)
FORMS[MODE_RETURN] = dict(A="home", B="home", C="home")
RETURN_PH, RETURN_MAX = 0.7, 250.0   # return done: speed errors < 1.5 x FORM_LOCK_V and B within 40 deg of opposite A
# SHIP-ASSISTED OVERTAKE (2026-10-24; the SLINGSHOT mode, deleted 2026-11-05 MODE STRIP). Kept: the four OVT knobs
# (slots of the trained knob vector, KNOBS) and the beam hysteresis the formation tracker fires with.
OVT_GAP = 0.26            # lane gap at the pass: radial separation side by side (> contact 0.15 + margin)
OVT_LEAD = 0.08            # rad: lanes set this much further round the loop (0 = the loop's own pace, cheapest)
OVT_TAU = 1.5             # sim units: velocity-error time constant of the ship beams
OVT_DAMP = 0.3            # share of the radial / vertical speed (eccentricity, tilt) the beam takes out
OVT_FIRE_ON, OVT_FIRE_OFF = 0.004, 0.0015   # speed error that lights / ends a beam (hysteresis: no flicker)
# 2026-11-02 MOONS ON TARGET (scope.md, user: use the overfill room to keep every moon at its design mass): was MIN_MASS
# 0.3, TRIM 1.15 / 1.02, DEMO_COOL 300. A moon below 90 % is demolished into the ring and its slot refilled with a fresh
# lift; trims start at 105 %. DEMO_ROOM: no demolition while the ring is this full (its debris would only be dust).
MIN_MASS = 0.0            # below this share of its start mass a moon is DEMOLISHED (user 2026-10-21) -- 2026-11-05 OFF (user:
                          # "remove the under x % throw-away rules, they seem counterproductive"; moons re-grow from the ring)
DEMO_ROOM = 1.8           # 2026-11-02: demolitions wait while the ring gauge is above this
TRIM_HI, TRIM_LO = 1.05, 1.01   # 2026-10-24 TRIM (user): a moon above TRIM_HI x its slot's DESIGN mass is lasered
PAIR_FEED_WAIT = 1.3       # 2026-11-05: DUAL RING's retro feed does not start while a pair member is above this x its
                           # design mass (the feed blocked every pair trim: A/B swelled to 3-8x and collided)
                          # from both sides at once (pushes cancel, only the ablation stays) down to TRIM_LO x it
DEMO_COOL = 120.0         # 2026-10-24 (user): no demolition until this long after the start, the last demolition or the
                          # last refill -- the cooldown starts FULL; meanwhile a light moon is repaired like any other
Q_STAR = 0.2              # STRENGTH: a body shatters when a blast gives it more than this energy per unit mass
DEMO_OVER = 1.2           # demolition nuke: sized for 1.2 x the strength (just enough: slow fragments stay in the
DEMO_FRAC = 0.32          # ring); a contact blast reaches ~1/3 of the yield onto the moon (measured)
EFF_MIN = 0.6             # SHAPE: fire only where a push removes >= this share of the best possible (per unit push)
EFF_NUKE = 0.85           # SHAPE: a nuke waits for a better spot; lasers hold fire while one is due
EFF_EVERY = 0.2           # sim units between re-sampling the best spot on the orbit
COAST_DV = 0.004          # below this the team coasts (no burn)
MIN_BURN = 0.3            # sim units: shortest laser burn
NUKE_DV = 0.12            # dv above which the team opens with a nuke (lasers, now free, do the rest)
NUKE_V = 0.8              # nuke launch speed relative to the ship
FUSE = 0.04               # nuke goes off this far above the target's surface ...
FUSE_NEAR = 0.16          # ... or at its closest approach if that is within this
NUKE_LIFE = 3.0           # ... or after this long (a miss)
# 2026-11-02 DEFLECTOR (scope.md, LEDGER; user: "explode it and then explode a bomb next to the just forming cloud to
# deflect the half that would fly away"). When the team nukes a FEED moon, the OTHER ship fires a second charge at the
# point just AHEAD of the moon along the first blast's shove (where the cloud drifts to), timed to arrive with it. It
# goes off the frame after the shatter, wherever it really is: a one-frame BLAST WAVE on the grains (declared rule:
# push away from the blast, gaussian falloff) brakes the leading half of the fresh cloud back toward the feed lane.
DEFLECT = True
DEFLECT_AHEAD = 1.0       # the charge's aim point: this x the moon's radius past its surface (+ FUSE), along the shove
DEFLECT_R = 1.5           # blast wave radius: this x the moon's radius
DEFLECT_K = 1.5           # peak push on a grain = this x (the cloud's drift + its fragment speed)
DEFLECT_J = 0.25          # its push on BODIES: this x the demolition charge (it is a smaller charge)
NUKE_RELOAD = 4.0
NUKE_SHARE = 0.6          # a nuke's yield is set for this share of the needed dv (lasers finish: no overshoot)
J_NUKE_MAX = 1.0e-4       # yield cap (as delivered at the planned distance; = dv 0.2 on moon B; x10 2026-10-22)
HEAT_FRAC = 0.05          # share of the ejecta's energy that heats the moon
GRAIN_MASS = 2.0e-9       # one ejecta grain per this much lost mass (x10 with the x10 moons, 2026-10-22)
EJ_COS = 0.5              # ejecta cone: half-angle 60 deg (= ring.comp)
SHIP_REBUILD = 10.0       # toy rule 2: a wrecked ship is replaced on the park orbit after this long
# ---- 2026-10-21 evening (scope.md): collisions break moons, the Roche limit, the team's priorities
ROCHE_R = 0.35            # DECLARED Roche distance (moon centre to star centre): inside it a moon is torn into grains
TIDAL_SWEEP = 0.5         # rad: the tide tears a moon apart once it has swept this far round the star inside ROCHE_R
                          # (integral of the local angular rate; declared). A fast dive hits the surface first.
DANGER_Q = ROCHE_R + 0.15 # a moon whose orbit dips below this (periapsis) is in DANGER: the team drops everything
LS_SUPER = 1.8            # Leinhardt & Stewart 2012: Q_R >= 1.8 Q* is super-catastrophic
EJ_FRAC_V = 0.3           # collision ejecta: mean speed = this x the impact speed (declared)
REMNANT_MIN = 0.01 * 2.0e-4   # a collision remnant below 1 % of moon A's start mass is not kept (all grains)
FLASH_SIM = 0.4           # blast flash lifetime (drawing only)
EW = 1024                 # ejecta pool: EW x EW grains
SHIPS = ("ship0", "ship1")
# IDLE RACE (2026-10-22, user: "couldnt we have them fly a race if nothings up"): gates fixed in the star's frame
RACE_GATES = [(3.0, 0.0, 0.0), (2.0, 70.0, 0.6), (0.75, 150.0, 0.0), (1.9, 230.0, -0.6), (3.0, 300.0, 0.0)]  # r, deg, z
RACE_GATE_R = 0.30        # a gate counts at the ship's closest pass, if that is within this (fly THROUGH it)
RACE_GRID_R = 0.25        # both ships this close to their grid spots -> lights out
RACE_TAU = 0.35           # how hard a pilot matches the speed it wants (thrust still capped at A_SHIP)
RACE_LEAD_D = 0.6         # inside this of a gate, the aim slides toward the next gate (the racing line)
RACE_PILOTS = (dict(name="late braker", v=2.2, lead=0.2), dict(name="smooth line", v=2.05, lead=0.9))
PAIR_HYST = 0.05          # a C-band job only STARTS when C is this far outside the band (no chatter at the edge)
# STAR HERDING (2026-10-22, user: "when the sun gets too far out, they could nuke it back"): scope.md
HERD_START = 0.4          # star this far from home (box centre) -> both ships herd it
HERD_DONE_R, HERD_DONE_V = 0.12, 2.5e-4   # ... until it is this close and this slow (2026-10-24: the system's centre of
#                                            mass now, which holds still -- 1e-3 let it drift back out in ~400 su)
HERD_TIMEOUT = 300.0      # sim units before the herd gives up (then HERD_COOL before it tries again)
HERD_COOL = 60.0
HERD_ROSETTE_LOSE = 0.65  # in ROSETTE the ships lob charges from the formation; past this the formation is given up
HERD_K, HERD_VMAX = 0.012, 0.004   # wanted star velocity: toward home at K x distance, at most VMAX
HERD_DV_MIN = 1.0e-3      # a shot is due when the star's velocity is off by more than this
HERD_SHARE = 0.8          # a shot is sized for this share of the need (no overshoot)
HERD_STATION_R = 0.6      # circular station orbits round the star (a hover there fights the fall guard)
HERD_FIRE_COS = math.cos(math.radians(30.0))   # fire only from the side opposite the needed push
# 2026-10-24 SUBLIMATION + RING-BAND GAUGE (scope.md, LEDGER): grains closer than R_SUB0 x sqrt(L) to the star evaporate
# into it unless still flying outward (fresh plasma); from R_GLOW_K x R_SUB inward they glow by their own heat (look).
R_SUB0 = 0.60
R_GLOW_K = 1.5
RING_BAND = (0.8 * R_IN, 1.35 * R_OUT)  # the gauge counts grains this far from the star only (1.2 -> 1.35 = 3.24 on
                                        # 2026-11-04: DUAL RING's outer retrograde ring at 2.9 is counted + packed)
RING_VISC_TAU = 60.0      # RING VISCOSITY (2026-10-28 RING RETURN, LEDGER): in-band grains relax toward the local prograde
                          # circular velocity over this many sim units (~3 outer-ring orbits; ring.comp, flat, no density
                          # lookup). Why: a plume launched from a moon's lane always returns to that lane (apoapsis >=
                          # launch radius) -- only collisions, as in a real ring, settle debris on a round orbit. 0 = off.
# RING PACKING (2026-11-02, LEDGER; user: "51M particles can't fit in two curved rods"). Grains are points, so the flat
# viscosity above squeezed the ring into hairline ringlets over hours (gauge still 100 %: it only counts grains in the
# band). Declared stand-in for grain size: a radial surface-density profile d (/ a fresh ring's, RAD_NB bins over
# RING_BAND, 1 grain in 256, every other frame, smoothed) drives a PACKING PRESSURE push a = -(c(d)^2 / d) dd/dr with
# c(d)^2 = PACK_C^2 (d - 1) / (PACK_DMAX - 1) above a fresh ring's density, 0 below; grains move down the slope and the
# viscosity (scaled by clip(d, PACK_VISC_MIN, 1): collisions follow density) settles them at the new radius. Massless
# tracers, no mass moves; the ring's pull on the bodies is the 48x48 grid as before. PACK_C = 0 -> off.
RAD_NB = 256              # = ring.comp RAD_NB
RAD_ROWS = 8              # 2026-11-06 POLAR RING: radImg rows (count, against-plane, polar, sum L x3, thickness, retro)
PACK_ROWS = 7             # packImg rows (push, visc scale, sense, n x3, thickness)
PLANE_FIX = 1024.0        # = ring.comp PLANE_FIX (fixed point of the summed unit angular momenta / thickness)
PLANE_DOM = 0.3           # |mean unit L| below this: no dominant plane, the bin keeps its last n
PLANE_T0 = 0.05           # thickness before the first count frame (generous: nothing gated)
PACK_C = 0.05             # push "sound speed" at PACK_DMAX; a ringlet then settles ~c/Omega wide (~0.1 at r 1.7)
PACK_DMAX = 3.0           # the declared packing scale: x a fresh ring's surface density
PACK_AMAX = 0.02          # cap on the push (gravity at r 1.7 is 0.35)
PACK_VISC_MIN = 0.0       # viscosity floor in near-empty lanes (2026-11-02: 0 = gaps undamped, so moon-kicked arms can bridge them)
PACK_EMA = 0.3            # profile smoothing in time (per count frame)
V_EJ_STAR = 3.0           # DECLARED: star plasma is blown off at ~its surface escape speed (sqrt(2 M / R) = 3.0)
STAR_EJ_MAX = 40000       # drawn ejecta grains per star blast (the full mass goes into the ring-mass book)


# GRAIN SIZES (2026-11-05, scope.md; drawing only): (max size, 2x2 above, 1 / mean drawn weight) -> ring.comp
GRAIN_SIZES = (100.0, 20.0, 2)     # max size, drawn as a dot above this size, dot side (2 or 3); the norm is computed
SIZES_TEST_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_sizes.json")   # TEST: {"max", "big", "dot"} override
_SIZES = {"m": None, "p": None}


def _size_norm(smax, big, dot):
    """1 / mean drawn weight for these settings (a big grain = dot^2 pixels at half weight): the ring's mean brightness
    stays where it was without sizes. Exact integral of s^2 x n(s), n ~ s^-3 on [1, smax]."""
    c = 2.0 / (1.0 - smax ** -2)                          # n(s) = c s^-3
    lo = c * math.log(min(big, smax))                     # mean s^2 over the 1-pixel grains
    hi = c * math.log(smax / big) if big < smax else 0.0  # ... over the big ones
    return 1.0 / (lo + hi * 0.5 * dot * dot)


def size_params():
    """(max, big, norm, dot) for ring.comp, from GRAIN_SIZES or the test override file."""
    try:
        m = os.stat(SIZES_TEST_FILE).st_mtime
    except OSError:
        m = None
    if m != _SIZES["m"] or _SIZES["p"] is None:
        smax, big, dot = GRAIN_SIZES
        if m is not None:
            try:
                d = json.load(open(SIZES_TEST_FILE))
                smax, big, dot = float(d["max"]), float(d["big"]), int(d["dot"])
            except Exception:
                pass
        _SIZES.update(m=m, p=(smax, big, _size_norm(smax, big, dot), dot))
    return _SIZES["p"]
# TEST HOOKS (2026-11-05 grain-size A/B, user's idea: same view, measure): SIZES_OFF_FILE present = every grain size 1;
# CAM_TEST_FILE = {"k": f} -> the standard camera at CAM_D x f (any mode), exact and repeatable. Delete = normal.
SIZES_OFF_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_sizes_off")
CAM_TEST_FILE = os.path.expanduser("~/.cache/shader-backdrop/ringbox_camtest.json")
_CAMTEST = {"m": None, "k": None}


def _cam_test():
    try:
        m = os.stat(CAM_TEST_FILE).st_mtime
    except OSError:
        _CAMTEST.update(m=None, k=None)
        return None
    if m != _CAMTEST["m"]:
        try:
            _CAMTEST.update(m=m, k=float(json.load(open(CAM_TEST_FILE))["k"]))
        except Exception:
            _CAMTEST.update(m=m, k=None)
    return _CAMTEST["k"]


def ridep_update(dt):
    """2026-11-21 RIDE (scope.md): the view follows the cockpit orientation through a critically damped spring (small
    lag): the ship may be lively, the viewer is not whipped. Once per frame, only in RIDE; the manual cockpit = raw pose."""
    tf, tu = np.array(_PLAYER["fw"], dtype=float), np.array(_PLAYER["up"], dtype=float)
    if _RIDEP["fw"] is None:
        _RIDEP.update(fw=tf, up=tu, vf=np.zeros(3), vu=np.zeros(3))
        return
    w2, w = RIDEP_W * RIDEP_W, 2.0 * RIDEP_W
    for k, kv, t in (("fw", "vf", tf), ("up", "vu", tu)):
        v = _RIDEP[kv] + (w2 * (t - _RIDEP[k]) - w * _RIDEP[kv]) * dt
        x = _RIDEP[k] + v * dt
        _RIDEP[kv] = v
        _RIDEP[k] = x / max(float(np.linalg.norm(x)), 1e-9)


def camera():
    k_test = _cam_test()
    if k_test is not None:                               # TEST HOOK: the standard view at CAM_D x k
        el, az, dist = CAM_EL, CAM_AZ, CAM_D * k_test
        ce, se = math.cos(el), math.sin(el)
        ca, sa = math.cos(az), math.sin(az)
        ro = np.array([dist * ce * sa, -dist * ce * ca, dist * se])
        fw = -ro / np.linalg.norm(ro)
        rt = _cross(fw, [0.0, 0.0, 1.0]); rt /= np.linalg.norm(rt)
        return ro, fw, rt, _cross(rt, fw)
    if CAM_MODE == "pilot" and _PLAYER["ro"] is not None and _RIDEP["fw"] is not None:   # RIDE: the smoothed view
        fw = _RIDEP["fw"]
        rt = _cross(fw, _RIDEP["up"])
        rt = rt / max(float(np.linalg.norm(rt)), 1e-9)
        return np.array(_PLAYER["ro"]), fw, rt, _cross(rt, fw)
    if CAM_MODE in ("cockpit", "pilot") and _PLAYER["ro"] is not None:
        return np.array(_PLAYER["ro"]), _PLAYER["fw"], _PLAYER["rt"], _PLAYER["up"]
    if CAM_MODE == "free" and _FREE["ro"] is not None:
        fw, rt, up = free_basis()
        return np.array(_FREE["ro"]), fw, rt, up
    if CAM_MODE == "ride" and _RIDE["ro"] is not None:
        ro = np.array(_RIDE["ro"])
        fw = np.array(_RIDE["at"]) - ro; fw /= max(float(np.linalg.norm(fw)), 1e-9)
        rt = _cross(fw, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(rt)) < 1e-6:
            rt = _cross(fw, [0.0, 1.0, 0.0])
        rt /= np.linalg.norm(rt)
        up = _cross(rt, fw)
        return ro, fw, rt, up
    if CAM_MODE == "portrait":
        el, az, dist = PORTRAIT_EL, PORTRAIT_AZ, CAM_D * PORTRAIT_ZOOM
    else:
        el, az, dist = CAM_EL, CAM_AZ, CAM_D
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    ro = np.array([dist * ce * sa, -dist * ce * ca, dist * se])      # z up; the ring lies in z = 0
    fw = -ro / np.linalg.norm(ro)
    rt = _cross(fw, [0.0, 0.0, 1.0]); rt /= np.linalg.norm(rt)
    up = _cross(rt, fw)
    if CAM_MODE == "portrait":
        # roll the whole image basis about the view axis; ring.comp and image.glsl share it, so the
        # splat and the bodies stay locked together.
        cr, sr = math.cos(PORTRAIT_ROLL), math.sin(PORTRAIT_ROLL)
        rt, up = cr * rt + sr * up, -sr * rt + cr * up
    return ro, fw, rt, up


# ============================================================================== THE PHYSICS (no GL in here: the
# audit tool imports these functions and runs them offline)

def new_world():
    """A fresh system: the star at rest at the centre, three moons on circular two-body orbits."""
    global STAR_LUM
    STAR_LUM = 1.0
    w = dict(sim=None, ids=[], heat={}, n_wall=0, n_merge=0, log=[], E_heat=0.0, E_self=0.0, E_ext=0.0, E_grain=0.0,
             home={m[0]: (PAIR_A if m[0] in PAIR else m[1]) for m in MOONS}, mass0={m[0]: m[2] for m in MOONS}, contacts={}, nukes={}, n_nuke=0,
             ships={s: dict(reload=0.0, laser=False, a=np.zeros(3), beam=None, dead_until=None) for s in SHIPS},
             team=dict(target=None, dir=None, t0=0.0, J=0.0, dm=0.0), emit=[], carry={}, flash=[],
             mode=MODE_NORMAL, mode_c_lo=PAIR_C_LO, mode_c_hi=PAIR_C_HI,
             mode_t0=0.0, mode_seen=False, coast=False, retro=None, farm=None, refill_catch=None,
             star=dict(phase="brake", allow=False, last_check=-1e9, plan=None, t0=0.0),
             star_lum=1.0, star_spot=0.0, star_mode=_load_skin(), flare=None, flare_next=FLARE_FIRST, n_flare=0,
             rosette=None, ring_mass=0.0, n_refill=0, L_ext=np.zeros(3),
             n_det=0, n_miss=0, n_wreck=0, dm_total=0.0)
    w["mass_total0"] = 1.0 + sum(m[2] for m in MOONS)
    w.update(ring_live=N_RING0, ring_frac=1.0, ring_in=0.0, ring_in_star=0.0, ring_stir=0.0, ring_retro=0.0, ring_polar=0.0)   # ring gauge + ring mass moved into bodies; stir = 2026-10-25
    # energy books: E_heat = impact energy turned to heat; E_self = the merged pair's mutual gravity energy (it becomes
    # the new body's own binding, no longer an orbit term); E_ext = energy YOUR HAND and the WALLS added/removed;
    # E_grain = energy carried out of REBOUND by mass that became grains in a collision or a tidal disruption.
    # sim.energy() + E_heat - E_self - E_ext + E_grain - E0 = integrator error only.
    if rebound is None:
        return w
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    sim.collision = "line"     # 2026-10-24: swept check (fast side attacks tunnelled through "direct" between steps)
    sim.add(m=1.0, r=EXT["star_r"](1.0) if EXT["star_r"] else STAR_R)
    for name, a, gm, rad, inc, ph in MOONS:
        i, p = math.radians(inc), math.radians(ph)
        v = math.sqrt((1.0 + gm) / a)
        x = (a * math.cos(p), a * math.sin(p) * math.cos(i), a * math.sin(p) * math.sin(i))
        vv = (-v * math.sin(p), v * math.cos(p) * math.cos(i), v * math.cos(p) * math.sin(i))
        sim.add(m=gm, r=rad, x=x[0], y=x[1], z=x[2], vx=vv[0], vy=vv[1], vz=vv[2])
        w["heat"][name] = t_eq(a)
    for i, sn in enumerate(SHIPS):                     # the ships start on their park orbit, opposite each other
        _add_ship(sim, i)
    sim.move_to_com()
    w["ids"] = ["star"] + [m[0] for m in MOONS] + list(SHIPS)
    w["sim"] = sim
    sim.collision_resolve = _merge_resolver(w)
    w["E0"] = energy(w)
    w["L0"] = ang_mom(w)
    return w


def _add_ship(sim, i):
    ph = math.radians(60.0 + 180.0 * i)
    rp = R_PARK + R_PARK_STEP * i
    v = math.sqrt(sim.particles[0].m / rp)
    st = sim.particles[0]
    sim.add(m=SHIP_M, r=SHIP_R, x=st.x + rp * math.cos(ph), y=st.y + rp * math.sin(ph), z=st.z,
            vx=st.vx - v * math.sin(ph), vy=st.vy + v * math.cos(ph), vz=st.vz)


def kind(nm):
    return ("star" if nm == "star" else "ship" if nm.startswith("ship") else "nuke" if nm.startswith("nuke")
            else "moon")


def t_eq(r):
    return T_STAR_EQ * math.sqrt(STAR_R / max(r, STAR_R)) * (STAR_LUM ** 0.25)


def _merge_resolver(w):
    def resolve(simp, c):
        sim = simp.contents
        i, j = int(c.p1), int(c.p2)
        if i >= len(w["ids"]) or j >= len(w["ids"]):
            return 0
        ki, kj = kind(w["ids"][i]), kind(w["ids"][j])
        small_i, small_j = ki in ("ship", "nuke"), kj in ("ship", "nuke")
        if small_i or small_j:                     # a ship / nuke touched something: never a merge
            if small_i and small_j:
                return 0                           # ship-ship, ship-nuke (launch), nuke-nuke: they pass
            s, o = (i, j) if small_i else (j, i)
            ps = sim.particles[s]
            w["contacts"].setdefault(w["ids"][s], (w["ids"][o], np.array(ps.xyz)))
            return 0
        pi, pj = sim.particles[i], sim.particles[j]
        w["n_coll"] = w.get("n_coll", 0) + 1           # (phys_step books the crash's leftover as heat)
        # keep the heavier one (the star always wins); it takes the sum
        k, d = (i, j) if pi.m >= pj.m else (j, i)
        pk, pd = sim.particles[k], sim.particles[d]
        mk, md = pk.m, pd.m
        M = mk + md
        mu = mk * md / M
        vrel2 = (pk.vx - pd.vx) ** 2 + (pk.vy - pd.vy) ** 2 + (pk.vz - pd.vz) ** 2
        E = 0.5 * mu * vrel2                                        # the kinetic energy a perfect merge turns to heat
        dr = math.sqrt((pk.x - pd.x) ** 2 + (pk.y - pd.y) ** 2 + (pk.z - pd.z) ** 2)
        w["E_self"] += sim.G * mk * md / max(dr, 1e-9)
        nk, nd = w["ids"][k], w["ids"][d]
        xc = np.array([(mk * pk.x + md * pd.x) / M, (mk * pk.y + md * pd.y) / M, (mk * pk.z + md * pd.z) / M])
        vc = np.array([(mk * pk.vx + md * pd.vx) / M, (mk * pk.vy + md * pd.vy) / M, (mk * pk.vz + md * pd.vz) / M])
        R = (pk.r ** 3 + pd.r ** 3) ** (1.0 / 3.0)
        # moon-moon: the catastrophic-disruption scaling (scope 2026-10-21 evening, Leinhardt & Stewart 2012). The
        # star always swallows whole.
        m_lr = M
        Q_R = E / M
        if nk != "star":
            if Q_R < LS_SUPER * Q_STAR:
                m_lr = M * (1.0 - Q_R / (2.0 * Q_STAR))
            else:
                m_lr = M * 0.1 * (Q_R / (LS_SUPER * Q_STAR)) ** -1.5
            if m_lr < REMNANT_MIN:
                m_lr = 0.0
        m_ej = M - m_lr
        n_gr = int(m_ej / GRAIN_MASS)
        if n_gr < 1:
            m_lr, m_ej, n_gr = M, 0.0, 0
        KE_ej = 0.0
        if m_ej > 0.0:
            s_ej = EJ_FRAC_V * math.sqrt(vrel2)
            if m_ej * s_ej * s_ej > 0.5 * E:           # exponential speeds: <v^2> = 2 s^2 -> KE = m s^2
                s_ej = math.sqrt(0.5 * E / m_ej)
            KE_ej = m_ej * s_ej * s_ej
            phi = 0.0
            for q in range(sim.N):
                if q in (k, d):
                    continue
                po = sim.particles[q]
                phi -= sim.G * po.m / max(math.sqrt((po.x - xc[0]) ** 2 + (po.y - xc[1]) ** 2 + (po.z - xc[2]) ** 2), 1e-9)
            w["E_grain"] += m_ej * (0.5 * float(vc @ vc) + phi) + KE_ej
            r_b = R * (m_lr / M) ** (1.0 / 3.0) if m_lr > 0.0 else R
            w["emit"].append((xc, vc, np.array([0.0, 0.0, 1.0]), r_b, n_gr, -1.0, s_ej, _tag(nd)))   # the losing body's material
            w["dm_total"] += m_ej
            w["ring_mass"] += m_ej                         # collision debris is ring mass (same book as ablation)
            if m_ej > 0.02 * M:
                w["flash"].append((xc, sim.t, 3.0 * J_NUKE_MAX if m_ej > 0.3 * M else 0.5 * J_NUKE_MAX))
                w["flash"] = w["flash"][-4:]
        w["E_heat"] += E - KE_ej
        w["n_merge"] += 1
        rm = w.setdefault("pending_remove", [])
        if m_lr <= 0.0:                                # nothing big enough survives: both leave REBOUND
            for nm in (nk, nd):
                w["heat"].pop(nm, None)
            rm.extend([nk, nd])
            w["log"].append(f"COLLISION {nd} + {nk} at {math.sqrt(vrel2):.3f}: Q_R {Q_R:.3f} >= {LS_SUPER} x strength "
                            f"{Q_STAR} -> BOTH SHATTERED, {n_gr} grains (fragments ~{s_ej:.2f})")
            return 3
        pk.x, pk.y, pk.z = float(xc[0]), float(xc[1]), float(xc[2])
        pk.vx, pk.vy, pk.vz = float(vc[0]), float(vc[1]), float(vc[2])
        pk.m = m_lr
        pk.r = R * (m_lr / M) ** (1.0 / 3.0)
        if nk != "star":
            tk, td = w["heat"].get(nk, 0.0), w["heat"].get(nd, 0.0)
            w["heat"][nk] = (mk * tk + md * td) / M + (E - KE_ej) / (HEAT_C * m_lr)
        w["heat"].pop(nd, None)
        if nk == "star":
            w["log"].append(f"SWALLOWED: moon {nd} hit the star at {math.sqrt(vrel2):.3f}")
        elif m_ej > 0.0:
            w["log"].append(f"COLLISION {nd} + {nk} at {math.sqrt(vrel2):.3f}: Q_R {Q_R:.4f} (strength {Q_STAR}) -> "
                            f"{nk} keeps {m_lr / M * 100:.1f} % of the pair, {n_gr} grains (~{s_ej:.2f}), heat "
                            f"+{(E - KE_ej) / (HEAT_C * m_lr):.2f}")
        else:
            w["log"].append(f"MERGE {nd} -> {nk} (v_rel {math.sqrt(vrel2):.3f}, heat +{E / (HEAT_C * M):.2f})")
        rm.append(nd)
        return 1 if d == i else 2
    return resolve


def tidal(w, nm):
    """ROCHE (scope 2026-10-21 evening): a moon whose centre is inside ROCHE_R of the star is torn apart. All its mass
    becomes grains on its surface with its own velocity (no added spread: the star's tide shears them by itself)."""
    sim = w["sim"]
    k = w["ids"].index(nm)
    p = sim.particles[k]
    m = p.m
    x, v = _xv(p)
    phi = 0.0
    for q in range(sim.N):
        if q != k:
            po = sim.particles[q]
            phi -= sim.G * po.m / max(float(np.linalg.norm(np.array(po.xyz) - x)), 1e-9)
    w["E_grain"] += m * (0.5 * float(v @ v) + phi)
    n = int(m / GRAIN_MASS)
    w["emit"].append((x, v, np.array([0.0, 0.0, 1.0]), p.r, n, -1.0, 1e-6, _tag(nm)))
    sim.remove(k)
    w["ids"].remove(nm)
    w["heat"].pop(nm, None)
    w["dm_total"] += m
    w["ring_mass"] += m
    w["flash"].append((x, sim.t, 0.5 * J_NUKE_MAX))
    w["flash"] = w["flash"][-4:]
    st = sim.particles[0]
    w["log"].append(f"TORN APART: {nm} came within {float(np.linalg.norm(x - np.array(st.xyz))):.3f} of the star "
                    f"(Roche limit {ROCHE_R}) -> {n} grains")


def peri(w, nm):
    """Closest approach to the star on the moon's current two-body orbit (inf if it is leaving on an open orbit)."""
    sim = w["sim"]
    st, p = sim.particles[0], _pp(w, nm)
    r = np.array(p.xyz) - np.array(st.xyz)
    u = np.array(p.vxyz) - np.array(st.vxyz)
    mu = st.m + p.m
    rn = float(np.linalg.norm(r))
    hv = _cross(r, u)
    h2 = float(hv @ hv)
    E = 0.5 * float(u @ u) - mu / rn
    if E >= 0.0 and float(r @ u) > 0.0:
        return math.inf
    e = math.sqrt(max(0.0, 1.0 + 2.0 * E * h2 / (mu * mu)))
    return h2 / (mu * (1.0 + e))


def _books(w):
    """Everything the energy check adds up (sim energy + heat - pair binding - external + grains)."""
    return energy(w) + w["E_heat"] - w["E_self"] - w["E_ext"] + w["E_grain"]


def phys_step(w, h):
    """Advance the world by h sim units: gravity + collisions (REBOUND: merge / chip / shatter), then the Roche limit,
    then the walls (toy rule 1)."""
    sim = w["sim"]
    if sim is None or h <= 0.0:
        return
    ring_kick(w, h)                                      # RING PULLS BACK (2026-10-23), booked in E_ext
    coll0 = w.get("n_coll", 0)
    b0 = _books(w)
    sim.integrate(sim.t + h)
    for nd in w.pop("pending_remove", []):             # REBOUND removed the merged particle: drop its id
        if nd in w["ids"]:
            w["ids"].remove(nd)
    if w.get("n_coll", 0) != coll0:                    # CRASH BOOK (2026-10-24): a step with a moon crash -> whatever the
        d = _books(w) - b0                             # crash's own books missed (remnant + debris placed at the pair's
        w["E_heat"] -= d                               # centre of mass) is heat too; E_geom keeps the total for the log
        w["E_geom"] = w.get("E_geom", 0.0) + d
    st = sim.particles[0]
    tide = w.setdefault("tide", {})
    torn = []
    for k, nm in enumerate(w["ids"]):                  # ROCHE: the tide needs TIDAL_SWEEP of sweep inside the limit
        if kind(nm) != "moon":
            continue
        p = sim.particles[k]
        r2 = (p.x - st.x) ** 2 + (p.y - st.y) ** 2 + (p.z - st.z) ** 2
        if r2 < ROCHE_R * ROCHE_R:
            tide[nm] = tide.get(nm, 0.0) + math.sqrt(st.m / (r2 * math.sqrt(r2))) * h
            if tide[nm] >= TIDAL_SWEEP:
                torn.append(nm)
        else:
            tide.pop(nm, None)
    for nm in torn:
        tide.pop(nm, None)
        tidal(w, nm)
    gone = []                                          # THE EXIT (2026-10-24, replaces the walls)
    for k in range(1, sim.N):
        p = sim.particles[k]
        dx, dy, dz = p.x - st.x, p.y - st.y, p.z - st.z
        r2 = dx * dx + dy * dy + dz * dz
        nm_k = w["ids"][k]
        powered = nm_k in SHIPS or nm_k == PLAYER         # ships have engines: they fly home (lost only past 2 x R_EXIT)
        if r2 > (2.0 * R_EXIT if powered else R_EXIT) ** 2:
            ux, uy, uz = p.vx - st.vx, p.vy - st.vy, p.vz - st.vz
            # 2026-10-24 16:50: past R_EXIT a moon is gone even on a wide BOUND orbit (it blocked its slot for hundreds
            # of su); ships (powered) only when they are on an open orbit past 2 x R_EXIT
            if not powered or (0.5 * (ux * ux + uy * uy + uz * uz) >= (st.m + p.m) / math.sqrt(r2)
                               and dx * ux + dy * uy + dz * uz > 0.0):
                gone.append(w["ids"][k])
    for nm in gone:
        leave(w, nm)


def leave(w, nm):
    """THE EXIT (2026-10-24): a body on an open orbit beyond R_EXIT leaves the system. Mass -> mass_out; the energy and
    angular momentum it carries away -> E_ext / L_ext (booked). A ship leaving = a wreck (rebuilt on the park orbit)."""
    sim = w["sim"]
    if nm not in w["ids"]:
        return
    if nm in SHIPS or nm == PLAYER:
        wreck(w, nm, "nothing -- it flew out of the system")
        return
    e0, L0 = energy(w), ang_mom(w)
    k = w["ids"].index(nm)
    m = sim.particles[k].m
    r = float(np.linalg.norm(np.array(sim.particles[k].xyz) - np.array(sim.particles[0].xyz)))
    sim.remove(k)
    w["ids"].remove(nm)
    w["heat"].pop(nm, None)
    w["nukes"].pop(nm, None)
    w["E_ext"] += energy(w) - e0
    w["L_ext"] = w.get("L_ext", np.zeros(3)) + (ang_mom(w) - L0)
    w["mass_out"] = w.get("mass_out", 0.0) + m
    w["n_left"] = w.get("n_left", 0) + 1
    if kind(nm) == "moon":
        w["log"].append(f"LEFT THE SYSTEM: {nm} ({m:.1e}) at {r:.1f} from the star -- its slot is free")


def recenter(api, w):
    """STAR-CENTRED FRAME (2026-10-24): shift every body and every grain by minus the star's position and velocity.
    Gravity sees only relative positions, so nothing feels it; the frame-dependent books are booked (E_ext, L_ext)."""
    sim = w["sim"]
    if sim is None:
        return
    st = sim.particles[0]
    dx = np.array(st.xyz)
    dv = np.array(st.vxyz)
    if float(np.linalg.norm(dx)) < 1e-9 and float(np.linalg.norm(dv)) < 1e-12:
        return
    e0, L0 = energy(w), ang_mom(w)
    for p in sim.particles:
        p.x -= dx[0]; p.y -= dx[1]; p.z -= dx[2]
        p.vx -= dv[0]; p.vy -= dv[1]; p.vz -= dv[2]
    w["E_ext"] += energy(w) - e0
    w["L_ext"] = w.get("L_ext", np.zeros(3)) + (ang_mom(w) - L0)
    s = api.state
    if s.get("k_shift") is not None:
        for P, V, n in ((s["gpos"], s["gvel"], GW), (s["epos"], s["evel"], EW)):
            api.run(s["k_shift"], ((n + 15) // 16, (n + 15) // 16, 1), images={0: P, 1: V},
                    uniforms={"u_shX": tuple(map(float, dx)), "u_shV": tuple(map(float, dv)), "u_shN": (n, n)})
    return dx


def cool(w, dt_real):
    """Heat relaxes toward the star-light equilibrium (COOL_TAU real seconds; declared speed-up)."""
    sim = w["sim"]
    if sim is None:
        return
    st = sim.particles[0]
    a = 1.0 - math.exp(-dt_real / COOL_TAU)
    for k in range(1, sim.N):
        p = sim.particles[k]
        r = math.sqrt((p.x - st.x) ** 2 + (p.y - st.y) ** 2 + (p.z - st.z) ** 2)
        nm = w["ids"][k]
        if kind(nm) != "moon":
            continue
        T = w["heat"].get(nm, t_eq(r))
        w["heat"][nm] = T + (t_eq(r) - T) * a


def energy(w):
    sim = w["sim"]
    return sim.energy() if sim is not None else 0.0


def ang_mom(w):
    sim = w["sim"]
    return np.array(sim.angular_momentum()) if sim is not None else np.zeros(3)


def hand_kick(w, k, dv):
    """YOUR HAND (boop): add dv to body k's velocity. Logged."""
    p = w["sim"].particles[k]
    e0 = 0.5 * p.m * (p.vx ** 2 + p.vy ** 2 + p.vz ** 2)
    p.vx += float(dv[0]); p.vy += float(dv[1]); p.vz += float(dv[2])
    w["E_ext"] += 0.5 * p.m * (p.vx ** 2 + p.vy ** 2 + p.vz ** 2) - e0
    w["log"].append(f"HAND boop {w['ids'][k]} dv {float(np.linalg.norm(dv)):.3f}")


def hand_set_vel(w, k, v):
    """YOUR HAND (grab drag / throw): set body k's velocity. Logged by the caller."""
    p = w["sim"].particles[k]
    e0 = 0.5 * p.m * (p.vx ** 2 + p.vy ** 2 + p.vz ** 2)
    p.vx, p.vy, p.vz = float(v[0]), float(v[1]), float(v[2])
    w["E_ext"] += 0.5 * p.m * (p.vx ** 2 + p.vy ** 2 + p.vz ** 2) - e0


def bodies(w):
    """[(id, xyz, radius, mass, heat, particle index)] for the star (first) and the moons; ships / nukes left out."""
    sim = w["sim"]
    out = []
    if sim is None:
        return out
    for k in range(sim.N):
        nm = w["ids"][k]
        if kind(nm) not in ("star", "moon"):
            continue
        p = sim.particles[k]
        out.append((nm, np.array(p.xyz), p.r, p.m, w["heat"].get(nm, 0.0), k))
    return out


# ---- MANUAL REFILL (2026-10-22): a heavy charge lifted from the star, caught by the normal team.
def refill_slot(w):
    """The first missing moon slot, or None when A/B/C are all alive. The user can keep the system empty."""
    for nm in REFILL_ORDER:
        if nm not in w["ids"]:
            return nm
    return None


def _lift_phase(w, target=None, sense=1.0, with_clear=False, n_pl=None):
    """Pick the spawn angle. 2026-10-24 (user: calculate, never simulate): the transfer is a known half ellipse
    (periapsis r0 at the spawn angle, apocenter = the slot). For each angle: when it crosses each moon's distance
    (Kepler's equation) and where that moon is then on its own orbit (+- a short window, by formula) -> the clearance;
    keep the first angle with room, else the most room."""
    sim = w["sim"]
    st = sim.particles[0]
    M0 = max(float(st.m), 1e-9)
    target = 2.55 if target is None else target
    r0 = max(LIFT_R0, st.r + 0.12)
    a_mid = 0.5 * (r0 + target)
    v0 = math.sqrt(M0 * max(2.0 / r0 - 1.0 / a_mid, 0.0))
    t_end = math.pi * math.sqrt(max(a_mid, 1e-6) ** 3 / M0) * 1.12 + 0.2
    moons = [(nm, *_rel(w, nm), _pp(w, nm).r) for nm in w["ids"] if kind(nm) == "moon"]
    retro = sense < 0.0 or n_pl is not None              # 2026-11-05 RETRO LIFTS vs THE PAIR: head-on crossings -> a wider
    e1, e2 = (None, None) if n_pl is None else _plane_basis(n_pl)   # (2026-11-06 POLAR RING: the transfer in that plane)
    dts = ((-RETRO_LIFT_DT, -0.3, -0.15, 0.0, 0.15, 0.3, RETRO_LIFT_DT) if retro else (-0.3, -0.15, 0.0, 0.15, 0.3))
    drs = (-RETRO_LIFT_DR, 0.0, RETRO_LIFT_DR) if retro else (0.0,)   # timing window and a band of crossing radii;
    need = RETRO_LIFT_CLEAR if retro else 0.12                        # with_clear: (angle, its clearance)
    best, best_clear = 0.0, -9.9
    for i in range(24):
        a = 2.0 * math.pi * i / 24.0
        if n_pl is None:
            x = r0 * np.array([math.cos(a), math.sin(a), 0.0])
            v = sense * v0 * np.array([-math.sin(a), math.cos(a), 0.0])   # (sense -1: 2026-11-05 RETRO FEED)
        else:
            x = r0 * (math.cos(a) * e1 + math.sin(a) * e2)
            v = v0 * (-math.sin(a) * e1 + math.cos(a) * e2)
        clear = 9.9
        for nm, xm, vm, rm in moons:
            R = float(np.linalg.norm(xm))
            for dr in drs:
                for tc in kepler.crossing_times(x, v, M0, R + dr, t_end):
                    for dt in dts:
                        t = max(tc + dt, 0.0)
                        xl, _ = kepler.propagate(x, v, t, M0)
                        xo, _ = kepler.propagate(xm, vm, t, M0)
                        clear = min(clear, float(np.linalg.norm(xl - xo)) - rm - LIFT_R)
        if clear > best_clear:
            best, best_clear = a, clear
        if clear > need:
            return (a, clear) if with_clear else a
    return (best, best_clear) if with_clear else best


def lift_star(w, slot=None, pos=None):
    """REFILL SHOT: take LIFT_M from the star and put it on the transfer orbit (periapsis LIFT_R0, apocenter = the
    missing slot's home). Momentum is conserved by the star's tiny recoil; the angular momentum the new orbit carries
    is booked in L_ext (a point star has no spin to absorb it). The normal team then catches it at apocenter.
    Energy is booked by ships_step's existing E_ext bracket around the nuke fuse (the blast is the source)."""
    sim = w["sim"]
    if sim is None:
        return None
    slot = refill_slot(w) if slot is None else slot
    if slot is None or slot in w["ids"]:
        return None
    st = sim.particles[0]
    M0 = float(st.m)
    m_d = mass_target(slot) or LIFT_M
    m = min(LIFT_X * m_d, 0.25 * M0)
    if slot == FEED_SLOT:                             # DEMOLITION FEED (10-24): only what the ring has room for -- the
        room = 0.9 * max(GW * GH - float(w.get("ring_alive", GW * GH)), 0.0) * RING_GRAIN_M   # grain pool is its capacity,
        m = min(m, room)                              # debris that finds no free slot is lost as dust
        if m < 0.2 * LIFT_M:
            w["log"].append(f"RING FEED: no room in the ring for a feed moon ({room:.1e}) -- no lift")
            return None
        m_d = m
    if m < 0.5 * m_d:
        w["log"].append("REFILL: the star is too light for another lift")
        return None
    home = w["home"].get(slot, 2.55)
    target = lift_target(w, slot)
    r0 = max(LIFT_R0, st.r + 0.12)
    a_mid = 0.5 * (r0 + target)                       # transfer ellipse: periapsis r0 -> apocenter target
    v0 = math.sqrt(M0 * max(2.0 / r0 - 1.0 / a_mid, 0.0))
    # 2026-11-05 RETRO FEED (scope.md): the feed moon of a DUAL RING feed leaves the star RETROGRADE (the apocenter catch
    # circularises it in the sense it flies)
    sense = -1.0 if ((slot == FEED_SLOT and (w.get("feed") or {}).get("retro"))
                     or ((w.get("farm") or {}).get("retro") and (w.get("farm") or {}).get("slot") == slot)) else 1.0
    n_pl = _plane_n(w, slot)                             # 2026-11-06 POLAR RING: a lift into the slot's own plane
    phi, clr = _lift_phase(w, target, sense, with_clear=True, n_pl=n_pl)
    if sense < 0.0 and clr < RETRO_LIFT_CLEAR:          # 2026-11-05 RETRO LIFTS vs THE PAIR: the window closed in flight
        w["log"].append(f"RETRO LIFT of {slot}: no safe crossing of the moons' lanes at the blast (clear {clr:+.2f}) -- no lift")
        return None
    xs, vs = np.array(st.xyz), np.array(st.vxyz)
    if n_pl is None:
        x = xs + r0 * np.array([math.cos(phi), math.sin(phi), 0.0])
        v = vs + sense * v0 * np.array([-math.sin(phi), math.cos(phi), 0.0])
    else:
        e1, e2 = _plane_basis(n_pl)
        x = xs + r0 * (math.cos(phi) * e1 + math.sin(phi) * e2)
        v = vs + v0 * (-math.sin(phi) * e1 + math.cos(phi) * e2)
    L0 = ang_mom(w)
    # star recoil: (M0-m) v' + m v = M0 vs. The star stays a point mass; only its m and v change.
    vst = (M0 * vs - m * v) / (M0 - m)
    st.m = M0 - m
    st.vx, st.vy, st.vz = float(vst[0]), float(vst[1]), float(vst[2])
    r_d = {mm[0]: mm[3] for mm in MOONS}.get(slot)
    r_l = LIFT_R if r_d is None else r_d * (m / m_d) ** (1.0 / 3.0)
    sim.add(m=m, r=r_l, x=float(x[0]), y=float(x[1]), z=float(x[2]),
            vx=float(v[0]), vy=float(v[1]), vz=float(v[2]))
    w["ids"].append(slot)
    w["heat"][slot] = t_eq(r0)
    w["home"][slot] = home
    w["mass0"][slot] = mass_target(slot) or m       # 2026-10-24: the slot's design mass, not the lift (trim takes the rest)
    w["demo_ok_t"] = w["sim"].t + DEMO_COOL
    w["n_refill"] += 1
    w["L_ext"] += ang_mom(w) - L0
    q = np.array(st.xyz) if pos is None else np.array(pos, dtype=float)
    w["flash"].append((q, sim.t, STAR_LIFT_J))
    w["flash"] = w["flash"][-4:]
    w["log"].append(f"REFILL: lifted {m:.2e} ({m / m_d * 100:.0f} % of its design) from the star -> {slot} at r {r0:.2f}, transfer apocenter "
                    f"{target:.2f}, launch speed {v0:.3f}; waiting for the catch")
    return slot


# ============================================================================== STEP 2: THE SHIP PAIR
# Everything below runs between REBOUND steps and is booked: ships_step brackets its own changes with energy() so the
# log's "energy error" stays integrator-only (E_ext = hand + walls + ships).

def _pp(w, nm):
    return w["sim"].particles[w["ids"].index(nm)]


def _xv(p):
    return np.array(p.xyz), np.array(p.vxyz)


def grav(w, x, skip=None):
    """Gravity of the star + moons at x (what every body feels; ships use it to plan)."""
    a = ring_acc(w, x)                                   # RING PULLS BACK (2026-10-23): the ring's field, same for all
    for nm, c, r, m, _, _ in bodies(w):
        if nm == skip:
            continue
        d = c - x
        r2 = max(float(d @ d), 1e-9)
        a += m * d / (r2 * math.sqrt(r2))
    return a


def wanted_vel(w, x, a_home, m_self):
    """The home-orbit velocity field: circular speed at the body's distance, plus a capped pull back to radius a_home
    and to the ring plane. The ships push a moon toward this (and fly their own park orbit with it)."""
    st = w["sim"].particles[0]
    xs, vs = _xv(st)
    rel = x - xs
    rho = max(math.hypot(rel[0], rel[1]), 1e-6)
    er = np.array([rel[0] / rho, rel[1] / rho, 0.0])
    et = np.array([-er[1], er[0], 0.0])
    vc = math.sqrt((st.m + m_self) / rho)
    vr = float(np.clip(-K_HOME * (rho - a_home), -VR_MAX, VR_MAX))
    vz = float(np.clip(-K_HOME * rel[2], -VR_MAX, VR_MAX))
    return vs + et * vc + er * vr + np.array([0.0, 0.0, vz])


# ---- THE TARGET ORBIT (scope.md 2026-10-22): no slots any more -- the team keeps orbits round, flat and at the right
# distance. For the HORSESHOE PAIR the right distance moves with the dance: the co-orbital integral (Murray & Dermott
# 3.6) C = 3/(8 mu) (da/a)^2 + f(theta), f = 1/(2 sin(theta/2)) - cos(theta), mu = pair mass / star mass, da = a_A - a_B,
# theta = the angle between them seen from the star. An untouched dance keeps C (and the pair's mean distance) by
# itself; the team only acts when C leaves [PAIR_C_LO, PAIR_C_HI] or the mean leaves the lane.

def _orbit_a(w, nm):
    sim = w["sim"]
    st, p = sim.particles[0], _pp(w, nm)
    r = np.array(p.xyz) - np.array(st.xyz)
    u = np.array(p.vxyz) - np.array(st.vxyz)
    inv_a = 2.0 / max(float(np.linalg.norm(r)), 1e-9) - float(u @ u) / (st.m + p.m)
    return 1.0 / inv_a if inv_a > 1e-9 else 1e9, r


def _hs_f(th):
    return 1.0 / (2.0 * max(math.sin(0.5 * th), 1e-3)) - math.cos(th)


def pair_state(w):
    """(C, theta, da, mean a, masses) of the horseshoe pair, or None if one of them is gone."""
    if not all(n in w["ids"] for n in PAIR):
        return None
    (aA, rA), (aB, rB) = _orbit_a(w, PAIR[0]), _orbit_a(w, PAIR[1])
    mA, mB = _pp(w, PAIR[0]).m, _pp(w, PAIR[1]).m
    mu = (mA + mB) / w["sim"].particles[0].m
    th = math.acos(float(np.clip(rA @ rB / (np.linalg.norm(rA) * np.linalg.norm(rB)), -1.0, 1.0)))
    am = (mA * aA + mB * aB) / (mA + mB)
    da = aA - aB
    return 3.0 / (8.0 * mu) * (da / am) ** 2 + _hs_f(th), th, da, am, mA, mB, mu


def _pair_hs_target(w, nm, ps):
    """The horseshoe lane moon nm (A or B) should be on right now, from the pair state ps."""
    C, th, da, am, mA, mB, mu = ps
    am_t = min(max(am, PAIR_A - LANE_TOL), PAIR_A + LANE_TOL)
    lo = w.get("mode_c_lo", PAIR_C_LO)
    hi = w.get("mode_c_hi", PAIR_C_HI)
    C_t = min(max(C, lo + PAIR_AIM), hi - PAIR_AIM)
    if w.get("pair_entry") is not None:                  # PAIR LANE ENTRY: a member coming in from far aims for the
        C_t = 0.5 * (lo + hi)                             # middle of the band (the current C means nothing yet)
    da_t = math.copysign(am_t * math.sqrt(max(0.0, 8.0 * mu / 3.0 * (C_t - _hs_f(th)))), da if da != 0.0 else 1.0)
    return am_t + da_t * mB / (mA + mB) if nm == PAIR[0] else am_t - da_t * mA / (mA + mB)


def _orbit_e(w, nm):
    """Eccentricity of moon nm's orbit round the star (osculating)."""
    r, u = _rel(w, nm)
    mu = float(w["sim"].particles[0].m + _pp(w, nm).m)
    hv = _cross(r, u)
    return float(np.linalg.norm(_cross(u, hv) / mu - r / max(float(np.linalg.norm(r)), 1e-9)))


def _pair_opening(w):
    """Is the pair's angle apart growing? A ahead of B (signed phi) and A on the inner (faster) lane -> A pulls away."""
    phi, da = _ovt_state(w)
    return phi * da < 0.0


def pair_entry(w):
    """PAIR LANE ENTRY (2026-10-28): the pair member off its lane by more than PAIR_FAR_SIZE and what it does now:
    ("park", nm) = it waits PAIR_PARK inside / outside the horseshoe lane; ("cross", nm) = it crosses into the lane
    (started with the partner > PAIR_INSERT_DEG away and opening; latched until it is in the lane or PAIR_ENTRY_MAX).
    None = both members are in their lanes."""
    ps = pair_state(w)
    if ps is None:
        w["pair_entry"] = None
        return None
    t = w["sim"].t
    far = []
    for nm in PAIR:
        err = abs(_orbit_a(w, nm)[0] / _pair_hs_target(w, nm, ps) - 1.0)
        if err > PAIR_FAR_SIZE:
            far.append((err, nm))
    pe = w.get("pair_entry")
    if pe is not None:
        if pe["moon"] in [f[1] for f in far] and t - pe["t0"] <= PAIR_ENTRY_MAX:
            return ("cross", pe["moon"])
        w["log"].append(f"PAIR ENTRY: {pe['moon']} is {'in the horseshoe lane' if pe['moon'] not in [f[1] for f in far] else 'still off its lane'} "
                        f"after {t - pe['t0']:.1f} su")
        w["pair_entry"] = None
    if not far:
        w["pair_park"] = None
        return None
    nm = max(far)[1]
    e = _orbit_e(w, nm)
    partner = PAIR[1] if nm == PAIR[0] else PAIR[0]      # the partner must sit ROUND in its own lane first: the
    p_ok = (abs(_orbit_a(w, partner)[0] / _pair_hs_target(w, partner, ps) - 1.0) < PAIR_BAND_SIZE   # crossing aims
            and _orbit_e(w, partner) < PAIR_ENTRY_E)        # at the horseshoe lanes, a partner off its lane is the band
    if ps[1] > math.radians(PAIR_INSERT_DEG) and _pair_opening(w) and e < PAIR_ENTRY_E and p_ok:
        w["pair_entry"] = dict(moon=nm, t0=t)
        w["pair_park"] = None
        w["log"].append(f"PAIR ENTRY: {nm} crosses into the horseshoe lane ({math.degrees(ps[1]):.0f} deg from its partner "
                        f"and opening; lane {_orbit_a(w, nm)[0]:.2f} -> {_pair_hs_target(w, nm, ps):.2f})")
        return ("cross", nm)
    if w.get("pair_park") != nm:
        w["pair_park"] = nm
        w["log"].append(f"PAIR ENTRY: {nm} is {max(far)[0] * 100:.0f} % off its lane (e {e:.2f}) -- it parks {PAIR_PARK:.2f} "
                        f"{'inside' if _orbit_a(w, nm)[0] < _pair_hs_target(w, nm, ps) else 'outside'} until it is round "
                        f"(e < {PAIR_ENTRY_E}) and its partner is {PAIR_INSERT_DEG:.0f} deg away and opening ({math.degrees(ps[1]):.0f} deg now"
                        f"{'' if p_ok else f'; {partner} is off its own lane and gets fixed first'})")
    return ("park", nm)


def pair_exempt(w, nm):
    """The pair gate never pauses the lane entry (a member parking or crossing) nor the fix of a member inside the
    death band (PAIR_BAND_SIZE off the horseshoe lane): coasting through the pass there IS the collision."""
    pe = pair_entry(w)
    if pe is not None and pe[1] == nm:
        return True
    ps = pair_state(w)
    if ps is None or nm not in PAIR:
        return False
    aT = _pair_hs_target(w, nm, ps)
    p = _pp(w, nm)
    return (abs(_orbit_a(w, nm)[0] / aT - 1.0) > PAIR_BAND_SIZE
            or orbit_err(w, *_xv(p), p.m, aT) > 2.0 * D_SHAPE)   # (size, roundness or tilt: a lane-crossing orbit)


def target_a(w, nm):
    """The orbit size moon nm should have right now (see above); a single moon: its home distance."""
    if nm in PAIR:
        ps = pair_state(w)
        if ps is not None:
            aT = _pair_hs_target(w, nm, ps)
            pe = pair_entry(w)
            if pe is not None and pe[0] == "park" and pe[1] == nm:
                aP = _orbit_a(w, PAIR[1] if nm == PAIR[0] else PAIR[0])[0]   # PAIR_PARK from the partner's REAL lane
                return aP - PAIR_PARK if _orbit_a(w, nm)[0] < aP else aP + PAIR_PARK
            return aT
    return w["home"].get(nm, 1.0)


def lift_target(w, slot):
    """The lift's transfer apocenter: the slot's home; a pair member whose partner is alive is caught on the parking
    lane inside the horseshoe lane and joins it by the PAIR LANE ENTRY rule."""
    if slot in PAIR and (PAIR[1] if slot == PAIR[0] else PAIR[0]) in w["ids"]:
        return PAIR_A - PAIR_PARK
    return w["home"].get(slot, 2.55)


def _pair_sep(w):
    if not all(n in w["ids"] for n in PAIR):
        return 9.9
    a, b = np.array(_pp(w, PAIR[0]).xyz), np.array(_pp(w, PAIR[1]).xyz)
    return float(np.linalg.norm(a - b))


def pair_busy(w):
    """PAIR GATE (2026-10-28): the horseshoe pair is inside its swap window (< PAIR_GATE_DEG apart): no fix / trim
    pushes on either of them (a danger rescue ignores this)."""
    ps = pair_state(w)
    return ps is not None and ps[1] < math.radians(PAIR_GATE_DEG)


def pair_over_budget(w):
    """PAIR BUDGET (2026-10-28): the pair member to trim first (the fatter vs its design), or None."""
    if not all(n in w["ids"] for n in PAIR) or not all(mass_target(n) for n in PAIR):
        return None
    if _pp(w, PAIR[0]).m + _pp(w, PAIR[1]).m <= PAIR_BUDGET:
        return None
    return max(PAIR, key=lambda n: _pp(w, n).m / mass_target(n))


def _danger_moons(w):
    """2026-11-05 (user: B lost twice in DUAL RING): the moons heading for the star -- the team's DANGER rule (periapsis
    < DANGER_Q), minus a PLANNED dive (the feed impactor above Roche, the star mode's own moon in its sling). -> {nm: q}"""
    out = {}
    fdv = w.get("feed") or {}
    st = w.get("star") or {}
    for nm in w["ids"]:
        if kind(nm) != "moon":
            continue
        if (nm == fdv.get("imp") and fdv.get("sub") in ("guide", "brake", "plunge", "oberth")):
            continue
        if w.get("mode") in STAR_KINDS and nm == st.get("moon", "C") and st.get("phase") not in ("hold", None):
            continue                                     # the sling's own dive is planned
        if nm == w.get("refill_catch") or nm == (w.get("farm") or {}).get("slot"):
            continue                                     # a moon just LIFTED from the star (its transfer orbit starts there)
        q = peri(w, nm)
        if q < DANGER_Q:
            out[nm] = q
    return out


def _pair_off(w):
    """2026-11-05 (12:27 test: the pair's C sank to 1.13 in DUAL RING -- the team held C or trimmed, never fixed the
    pair): the horseshoe out of its C band, judged away from the close pass, as the team's pair_off_start."""
    ps = pair_state(w)
    if ps is None or w.get("coast") or ps[1] <= math.radians(60.0) or pair_entry(w) is not None:
        return False
    return not (w.get("mode_c_lo", PAIR_C_LO) - PAIR_HYST <= ps[0] <= w.get("mode_c_hi", PAIR_C_HI) + PAIR_HYST)


def _pair_fat(w):
    """2026-11-05: a pair member above PAIR_FEED_WAIT x its design mass, or the horseshoe out of its C band (the retro
    feed waits for the trim / the fix: a feed takes the team away and the pair collided, 12:16 test)."""
    ps = pair_state(w)
    if ps is not None and not (w.get("mode_c_lo", PAIR_C_LO) - PAIR_HYST <= ps[0] <= w.get("mode_c_hi", PAIR_C_HI) + PAIR_HYST):
        return True
    return any(n in w["ids"] and mass_target(n) and _pp(w, n).m > PAIR_FEED_WAIT * mass_target(n) for n in PAIR)


def _mode_set(w, mode, target=None):
    """Change only the pair's TARGET BAND (and the coast flag); the world, bodies and clocks are untouched."""
    old = w.get("mode", MODE_NORMAL)
    if mode in REMOVED_MODES:                            # 2026-11-05 MODE STRIP: a stale request (exit_to, a resume, a
        w["log"].append(f"MODE {mode} was removed (2026-11-05) -- normal")   # tool) -> NORMAL
        mode = MODE_NORMAL
    star = w.get("star") or {}
    if (old == MODE_POLAR and mode not in (MODE_POLAR, MODE_FREE) and w["sim"] is not None and "C" in w["ids"]
            and _plane_n(w, "C") is not None and w.get("mode_resume") is None and not star.get("abort")):
        # 2026-11-06 POLAR RING exit: C is (being) flown in the polar plane -> the hold swings it back to RETROGRADE-
        # EQUATORIAL first (stage "unswing"), then the usual exit (the exit sling's brake / dunk maths is 2D)
        if star.get("stage") == "unswing":
            star["exit_to"] = mode
            return
        if (w.get("feed") or {}).get("retro"):
            _feed_retro_end(w, "POLAR RING left")
        _plane_set(w, "C", POLAR_UNSWING)
        star.update(phase="hold", stage="unswing", t_stage=w["sim"].t, xfer=None, exit_to=mode, burn_hold=False,
                    allow=True, dual=True)
        w["mode_trim"] = None
        w["team"].update(target="C", mode="star", cls="star", dir=None, t0=w["sim"].t, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"POLAR RING: C swings back into the ring plane (retrograde) first, then {mode}")
        return
    if (old in STAR_KINDS and mode not in STAR_KINDS + (MODE_FREE,) and w["sim"] is not None and "C" in w["ids"]
            and w.get("mode_resume") is None and _cross(*_rel(w, "C"))[2] < 0.0 and not star.get("abort")):
        # 2026-10-28 (user: "the best fix would have been to reverse the star sling into prograde"): C is going
        # RETROGRADE now -> one more sling (brake, dunk, catch the other way), THEN the asked mode. The old way --
        # the normal shape job reversing C by ablation at r 2.8 -- cost 12 % of C and threw it out of the system.
        # An UPKEEP pause (mode_resume set) keeps C retrograde: the sling comes back.
        if star.get("exit_to"):
            star["exit_to"] = mode
            return
        if w.get("refill_catch") == "C":                 # (2026-11-05 RETRO REFILL: the catch gives way to the exit sling)
            w["refill_catch"] = None
        star.update(phase="brake", sense=1.0, tz=-float(star.get("tz", 1.0)), deep=False, allow=False,
                    last_check=-1e9, plan=None, exit_to=mode, dual=False, stage=None, a_hold=None)
        w["star"] = star
        w["team"].update(target="C", mode="star", cls="star", dir=None, t0=w["sim"].t, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"STAR SLING: C is retrograde -- one more sling to catch it PROGRADE, then {mode}")
        return
    if mode not in STAR_KINDS and w.get("mode_resume") is None:
        w["retro"] = None                                # (a pause keeps it: the sling resumes with C as it is)
        _plane_set(w, "C", None)                         # (POLAR RING 2026-11-06: C's plane only lives inside the mode)
    if mode == MODE_NORMAL and old in FORM_MODES and w["sim"] is not None:
        mode = MODE_RETURN                               # 2026-10-26: fly the moons home with the tracker first
    # Leaving a REFILL cancels a charge that is still in flight: an aborted job must not lift a moon later.
    f = w.get("farm")
    if old == MODE_FARM and mode != MODE_FARM and f and f.get("nuke"):
        nm = f["nuke"]
        live = nm in w["ids"] or nm in w["nukes"]
        w["nukes"].pop(nm, None)
        if nm in w["ids"]:
            w["sim"].remove(w["ids"].index(nm))
            w["ids"].remove(nm)
        if live:
            w["log"].append(f"REFILL: charge {nm} scuttled with the abort")
    w["coast"] = False
    if mode == MODE_NORMAL:
        w["mode_c_lo"], w["mode_c_hi"] = PAIR_C_LO, PAIR_C_HI
        w["mode_seen"] = False
    elif mode in STAR_KINDS:
        w["retro"] = None
        w["star"] = dict(phase="brake", allow=False, last_check=-1e9, plan=None,
                         t0=w["sim"].t if w["sim"] is not None else 0.0,
                         sense=-1.0, tz=1.0, n=0,   # sense: how C is caught (-1 retrograde)
                         dual=(mode in DUAL_KINDS), polar=(mode == MODE_POLAR), stage=None, a_hold=None)
        _plane_set(w, "C", None)                         # (POLAR RING: the plane is set at the swing, not before)
        if mode == MODE_POLAR:                           # 2026-11-21 POLAR SENSE: measured afresh (none: C's, at the swing)
            w["polar_sense"] = None
            _polar_sense_update(w)
        if mode in DUAL_KINDS and w["sim"] is not None and "C" in w["ids"]:
            r, v = _rel(w, "C")                          # DUAL RING: C already retrograde past the ring (a pause's
            if _cross(r, v)[2] < 0.0 and math.hypot(r[0], r[1]) >= STAR_FLAT_R:   # comeback) -> no sling, straight to the hold
                w["retro"] = "C"
                w["star"].update(phase="hold", allow=True, t_hold=w["sim"].t)
                # 2026-11-05 RESCUE (user): a ring that is already mostly retrograde needs no plow / burn -- straight
                # to KEEP (C onto its old orbit, retrograde; the retro feed keeps the ring filled)
                # (POLAR RING 2026-11-06: a ring already mostly polar -> KEEP, C swings into the plane on the way)
                rf = float(w.get("ring_frac", 1.0))
                share = float(w.get("ring_polar_dom" if mode == MODE_POLAR else "ring_retro", 0.0))   # (11-21 POLAR SENSE)
                rescue = rf > 0.0 and share / rf >= DUAL_RESCUE_SHARE
                w["star"]["swing_to"] = "keep"
                _dual_stage(w, w["star"], ("swing" if mode == MODE_POLAR else "keep") if rescue else "plow")
                w["log"].append(f"{HUD_NAMES[mode]}: C is retrograde already -- holding, no sling"
                                + (f" (ring {100.0 * share / rf:.0f} % {'polar' if mode == MODE_POLAR else 'retrograde'}:"
                                   f" straight to KEEP)" if rescue else ""))
        w["team"].update(target="C", mode="star", cls="star", dir=None,
                         t0=w["sim"].t if w["sim"] is not None else 0.0, J=0.0, dm=0.0, prevS={})
    elif mode == MODE_FARM:
        slot = target if (target is not None and target not in w["ids"]) else refill_slot(w)
        if slot is None:
            w["log"].append("REFILL: all three moons are alive -- no slot to fill")
            return
        if w["sim"] is None:
            return
        w["farm"] = dict(phase="launch", slot=slot, t0=w["sim"].t, phi=_lift_phase(w, lift_target(w, slot)),
                         launcher=None, nuke=None)
        w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
    elif mode == MODE_ROSETTE:
        if w["sim"] is None:
            return
        w["rosette"] = dict(phase="drop", t0=w["sim"].t)
        w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
    elif mode in TRACK_MODES:
        if w["sim"] is None:
            return
        w["form"] = dict(kind=mode, t0=w["sim"].t, assign={}, lock=False, locks=0)
        if mode == MODE_FREE:
            # 2026-11-12 (Fable review, user OK): a RESUME after an upkeep pause keeps the user's stored goal orbits
            # (free_enter re-read the orbits NORMAL had reshaped -> the goals were lost after every feed)
            if w.pop("free_resume", False) and w.get("free_goals"):
                w["log"].append("FREE: resumed -- the stored goal orbits are kept")
            else:
                free_enter(w)
        w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
    if mode != MODE_FREE and (w.get("feed") or {}).get("free"):
        _feed_free_end(w, f"FREE left for {mode} -- the feed is dropped")   # 2026-11-12 C3
    if mode not in TRACK_MODES:
        w["form"] = None
    if mode != MODE_FARM:
        w["farm"] = None
    if mode != MODE_ROSETTE:
        w["rosette"] = None
    w["mode"] = mode
    w["mode_t0"] = w["sim"].t if w["sim"] is not None else 0.0
    if mode not in STAR_KINDS and w["team"].get("target") is not None:
        w["team"]["target"] = None
        w["team"]["mode"] = None
    w["log"].append(f"MODE {old} -> {mode}"
                    + (", brake C then catch retrograde" if mode == MODE_STAR else "")
                    + (", ships hold the goal orbits (tracker)" if mode in FORM_MODES else "")
                    + (", the tracker flies the moons home first" if mode == MODE_RETURN else "")
                    + (f", manual star lift for {w['farm']['slot']}" if mode == MODE_FARM else "")
                    + (", A lead / B,C at 120/240 deg" if mode == MODE_ROSETTE else ""))


def _mode_update(w):
    """Remote mode state machine. Only the target band changes; the same integrator and ships do the work."""
    if w["sim"] is None:
        return
    _feed_retro_check(w)                                 # 2026-11-05 RETRO FEED: DUAL RING left -> the feed is abandoned
    _ring_upkeep(w)
    mode = w.get("mode", MODE_NORMAL)
    if mode in STAR_KINDS:
        _star_update(w)
        return
    if mode in TRACK_MODES:
        _form_update(w)
        return
    if mode == MODE_FARM:
        _farm_update(w)
        return
    if mode == MODE_ROSETTE:
        _rosette_update(w)
        return
    ps = pair_state(w)
    if ps is None:
        if mode != MODE_NORMAL:
            w["log"].append("MODE aborted: a pair moon is gone")
            _mode_set(w, MODE_NORMAL)
        return


UPKEEP_MODES = (MODE_ROSETTE, MODE_STAR) + DUAL_KINDS + TRACK_MODES   # (2026-11-05 MODE STRIP: SLINGSHOT, RECOVER,
                                                                     # PING-PONG out)
PAUSE_MAX = 500.0          # sim units a mode waits for its ring feed before it resumes anyway
RESUME_HOLD = 300.0        # after a resume the mode runs at least this long before the ring may pause it again
RING_PAUSE = 0.15          # (knob) ring gauge below this pauses a mode for a feed. Measured 10-24 ~20:50: the ring
                           # drains to ~5 % in normal mode too (rules, no modes, 4 seeds) -- pausing at RING_LOW 0.6
                           # left the modes running only 8-15 % of the time and did not save the ring


def _ring_upkeep(w):
    """(2026-11-05 RETRO FEED, scope.md: DUAL RING no longer pauses -- the pause's NORMAL would flip C prograde; its
    KEEP stage feeds the retrograde ring itself, _feed_retro_update.)
    RING UPKEEP (2026-10-24 ~20:45, user OK "upkeep inside modes"): the ring drains all the time (~half in 500 su,
    measured on the farm) and only normal mode's RING FEED refills it. A mode with the ring below RING_PAUSE (a knob) pauses:
    back to normal, the feed runs, then the same mode is requested again -- after the feed is
    done, or after PAUSE_MAX. A user / farm press cancels the pending resume (mode_press)."""
    sim = w["sim"]
    md = w.get("mode", MODE_NORMAL)
    pz = w.get("mode_resume")
    if pz is not None:
        if w.get("feed") is not None:
            pz["fed"] = True
        elif md == MODE_NORMAL and not w.get("sys_req") and (pz["fed"] or sim.t - pz["t0"] > PAUSE_MAX):
            w["mode_resume"] = None
            w["resume_t"] = sim.t
            w["sys_req"] = dict(want=pz["mode"], left=False)
            if pz["mode"] == MODE_FREE:
                w["free_resume"] = True                  # 2026-11-12: _mode_set keeps the stored goals
            w["log"].append(f"UPKEEP: ring {'fed' if pz['fed'] else 'wait over'} (RING {w.get('ring_frac', 1.0) * 100:.0f} %)"
                            f" -- back to {pz['mode']}")
        return
    if md in UPKEEP_MODES and w.get("mode_trim") is None \
            and float(w.get("ring_frac", 1.0)) - float(w.get("ring_retro", 0.0)) < RING_PAUSE \
            and md not in DUAL_KINDS \
            and not (md == MODE_FREE and FREE_FEED) \
            and sim.t - w.get("resume_t", -1e9) > RESUME_HOLD \
            and not (md in STAR_KINDS and (w.get("star") or {}).get("phase") in ("plunge", "catch")):
        w["mode_resume"] = dict(mode=md, t0=sim.t, fed=False)
        w["sys_req"] = dict(want=MODE_NORMAL, left=False)
        w["log"].append(f"UPKEEP: RING {w.get('ring_frac', 1.0) * 100:.0f} % -- {md} pauses for a ring feed")


def _mode_upkeep(w):
    """UPKEEP INSIDE MODES (scope.md 2026-10-24 ~20:30, user OK): a mode's moons sweep the ring (overtake A swings
    across it, retrograde C plows it head-on) while the normal jobs are off. A moon above TRIM_HI x its design mass gets
    the normal two-sided TRIM (both ships, beams head-on: the pushes cancel, the ablated mass goes back to the ring);
    the formation waits and resumes when the team is done. Not during star sling's CATCH (C would fly off) or an
    overtake pass. True while the team is trimming."""
    md = w.get("mode", MODE_NORMAL)
    tm = w["team"]
    cur = w.get("mode_trim")
    if md not in UPKEEP_MODES or w["sim"] is None:
        w["mode_trim"] = None
        return False
    dz = _danger_moons(w)                                # 2026-11-05: a moon heading for the star beats every trim
    if dz:
        if cur is not None:
            w["mode_trim"] = None
            w["log"].append(f"UPKEEP yields: {min(dz, key=dz.get)} is heading for the star -- the team rescues it first")
        return False
    if cur is not None:
        if cur in w["ids"] and tm.get("mode") == "trim" and tm.get("target") == cur:
            if cur in PAIR and pair_busy(w):             # PAIR GATE: the pass comes first; the trim resumes after
                w["mode_trim"] = None
                tm.update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
                w["log"].append(f"UPKEEP pauses the trim of {cur}: the pair is inside its swap window "
                                f"({math.degrees(pair_state(w)[1]):.0f} deg apart)")
                return False
            return True
        w["mode_trim"] = None                            # TEAM done (or left it for a danger): the mode goes on
        tm.update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"UPKEEP done: {md} goes on")
        return False
    if md in STAR_KINDS and (w.get("star") or {}).get("phase") == "catch":
        return False
    if (w.get("feed") or {}).get("retro"):              # 2026-11-05 RETRO FEED (scope.md): trims wait for the feed (as
        return False                                     # NORMAL's lift has the team to itself)
    if (w.get("star") or {}).get("phase") == "refill":  # 2026-11-05 RETRO REFILL: and for the new C's lift + catch
        return False
    if md in DUAL_KINDS and (w.get("star") or {}).get("stage") == "keep" and (w.get("star") or {}).get("burn_hold"):
        return False                                     # 2026-11-05 KEEP TRIM: the team holds C on its lane first
    if not all(sn in w["ids"] for sn in SHIPS):
        return False
    if md in DUAL_KINDS and _pair_off(w):                 # 2026-11-05: the pair's C band fix first, then trims
        return False
    # 2026-11-05 PAIR FIX FINISHES (DUAL KEEP, desktop: the pair's mean distance crept 1.44 -> 1.75 over ~2500 su: every
    # shape fix of A / B was taken over by an upkeep trim within seconds, the moons re-fattened in their new, wider lane,
    # repeat) -> a running shape fix of a pair member is not interrupted by a trim, unless the pair is over its budget.
    if tm.get("mode") == "fix" and tm.get("target") in PAIR and tm.get("target") in w["ids"] \
            and pair_over_budget(w) is None:
        return False
    dropped = w.get("trim_drop_t", {})
    busy = pair_busy(w)
    fat = [n for n in w["ids"] if kind(n) == "moon" and mass_target(n) and _pp(w, n).m > TRIM_HI * mass_target(n)
           and w["sim"].t - dropped.get(n, -1e9) > TRIM_RETRY and not (busy and n in PAIR)]
    sd = w.get("star") or {}
    keep_fat = (sd.get("stage") == "keep" and sd.get("phase") == "hold" and sd.get("xfer") is None and "C" in w["ids"]
                and mass_target("C") and _pp(w, "C").m > DUAL_KEEP_TRIM_HI * mass_target("C"))   # 2026-11-05 KEEP TRIM
    if md in DUAL_KINDS and ((sd.get("stage") not in ("burn",) and not keep_fat) or sd.get("burn_hold")
            or sd.get("stage") in ("swing", "unswing")):   # (POLAR RING: no trims while C turns)
        fat = [n for n in fat if n != "C"]               # (2026-11-05 BURN HOLD: nor while the team holds C on the lane)               # DUAL RING (2026-11-04): C is fat on purpose until the BURN stage
    over = None if busy else pair_over_budget(w)         # PAIR BUDGET: the pair too heavy -> its fatter member first
    if over is not None and w["sim"].t - dropped.get(over, -1e9) > TRIM_RETRY:
        fat = [over]
    if not fat:
        return False
    T = max(fat, key=lambda n: _pp(w, n).m / mass_target(n))
    w["mode_trim"] = T
    tm.update(target=T, mode="trim", cls="trim", dir=None, t0=w["sim"].t, J=0.0, dm=0.0, prevS={})
    w["log"].append(f"UPKEEP in {md}: {T} at {_pp(w, T).m / mass_target(T) * 100:.0f} % of its design mass -- "
                    f"trimming it back to {TRIM_LO * 100:.0f} %, the formation waits")
    return True


def _c_min_mass(w):
    """C's demolition line: MIN_MASS normally, DUAL_C_MIN while DUAL RING holds it retrograde on purpose (2026-11-05)."""
    return MIN_MASS                                   # 2026-11-05: the demolition rule is off for every moon (MIN_MASS 0)


def mode_press(w, kind):
    """A button press, with the same guards as the pad: STAR SLING / DUAL RING start only from normal; normal, rosette
    and the formations go through the sys_req path (back to normal first, then the new mode).
    Used by the pad handlers and the farm's mode schedule (tools/ringbox_farm.py). 2026-11-05 MODE STRIP: a removed
    mode (or the removed manual REFILL press) is only logged."""
    m = w.get("mode", MODE_NORMAL)
    if w.get("mode_resume") is not None:              # a press overrides the paused mode's comeback
        w["log"].append(f"UPKEEP: {w['mode_resume']['mode']} will not resume (button pressed)")
        w["mode_resume"] = None
    if kind in DUAL_KINDS and m == MODE_STAR:          # 2026-11-05 RESCUE: STAR SLING -> DUAL RING directly (NORMAL in
        _mode_set(w, kind)                          # between would flip C prograde again)
    elif kind in STAR_KINDS:
        if m != MODE_NORMAL:
            w["log"].append("STAR SLING: button ignored -- press NORMAL first")
        elif "C" not in w["ids"]:
            w["log"].append("STAR SLING: C is gone -- nothing to brake")
        else:
            _mode_set(w, kind)
    elif kind == MODE_FREE:                              # 2026-11-08 FREE MODE: straight in from any mode -- the goals
        if m in (MODE_FARM, MODE_RETURN):                # are the orbits as they are (C stays retrograde / polar)
            w["log"].append(f"FREE: waiting -- {m} is running")
            w["sys_req"] = dict(want=kind, left=True)
        else:
            w["sys_req"] = None
            _mode_set(w, kind)
    elif kind == MODE_FARM:
        w["log"].append("REFILL: no manual button any more (2026-11-05) -- the ships refill on their own")
    elif kind in REMOVED_MODES:
        w["log"].append(f"MODE {kind}: removed (2026-11-05 MODE STRIP) -- button ignored")
    elif kind in (MODE_NORMAL, MODE_ROSETTE) + FORM_MODES:
        w["sys_req"] = dict(want=kind, left=False)
        w["log"].append(f"MODE request -> {kind}")


def _ovt_state(w):
    """(phi, da): A's angle ahead of B round the star (wrapped, rad) and a_A - a_B (osculating). (Kept 2026-11-05: the
    normal mode's PAIR LANE ENTRY reads it via _pair_opening.)"""
    st = w["sim"].particles[0]
    ra = np.array(_pp(w, PAIR[0]).xyz) - np.array(st.xyz)
    rb = np.array(_pp(w, PAIR[1]).xyz) - np.array(st.xyz)
    phi = (math.atan2(ra[1], ra[0]) - math.atan2(rb[1], rb[0]) + math.pi) % (2.0 * math.pi) - math.pi
    return phi, _orbit_a(w, PAIR[0])[0] - _orbit_a(w, PAIR[1])[0]


def _farm_update(w):
    """REFILL state machine: launch (ship 0 holds the circular star station) -> shot (nuke in flight) -> hand the new
    moon to the normal team. There is deliberately no autostart: this mode exists only after the REFILL button."""
    sim = w["sim"]
    f = w.get("farm")
    if sim is None or f is None:
        _mode_set(w, MODE_NORMAL)
        return
    slot, t = f["slot"], sim.t
    if slot in w["ids"]:
        w["log"].append(f"REFILL: {slot} is back -- the normal team takes the catch (lasers only)")
        _mode_set(w, MODE_NORMAL)
        w["refill_catch"] = slot
        w["team"].update(target=slot, mode="fix", cls="shape", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
        return
    if f.get("phase") == "shot" and f.get("nuke") not in w["ids"]:
        w["log"].append("REFILL: charge missed the star -- no moon lifted (press REFILL to try again)")
        _mode_set(w, MODE_NORMAL)
        return
    if t - f["t0"] > FARM_TIMEOUT:
        w["log"].append("REFILL: timed out -- back to normal")
        _mode_set(w, MODE_NORMAL)


def _rosette_update(w):
    """ROSETTE phase machine: C drops into the lane, then B/C are phased around the lead A."""
    sim = w["sim"]
    f = w.get("rosette")
    if sim is None or f is None:
        _mode_set(w, MODE_NORMAL)
        return
    if not all(n in w["ids"] for n in ("A", "B", "C")):
        w["log"].append("ROSETTE aborted: A/B/C must all be present")
        _mode_set(w, MODE_NORMAL)
        return
    st = sim.particles[0]
    ra = np.array(_pp(w, "A").xyz) - np.array(st.xyz)
    rb = np.array(_pp(w, "B").xyz) - np.array(st.xyz)
    rc = np.array(_pp(w, "C").xyz) - np.array(st.xyz)
    ta = math.atan2(ra[1], ra[0])
    rA = float(np.linalg.norm(ra))
    rB, rC = float(np.linalg.norm(rb)), float(np.linalg.norm(rc))
    def wrap(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi
    eB = wrap(math.atan2(rb[1], rb[0]) - (ta + ROSETTE_ANG))
    eC = wrap(math.atan2(rc[1], rc[0]) - (ta + 2.0 * ROSETTE_ANG))
    if f.get("phase") == "drop":
        if abs(rC - ROSETTE_A) < ROSETTE_R_TOL:
            f["phase"] = "phase"
            w["log"].append(f"ROSETTE: C is in the lane (r {rC:.2f}); phasing B/C around A")
    elif f.get("phase") == "phase":
        if (abs(rB - ROSETTE_A) < ROSETTE_R_TOL and abs(rC - ROSETTE_A) < ROSETTE_R_TOL
                and abs(eB) < ROSETTE_PHASE_TOL and abs(eC) < ROSETTE_PHASE_TOL):
            f["phase"] = "lock"
            w["log"].append(f"ROSETTE LOCK: A lead, B {math.degrees(eB):+.1f} deg, "
                            f"C {math.degrees(eC):+.1f} deg from target")
    if f.get("phase") != "lock" and sim.t - f["t0"] > ROSETTE_TIMEOUT:
        w["log"].append("ROSETTE: timed out; back to normal")
        _mode_set(w, MODE_NORMAL)


# ---- ORBIT TRACKER (2026-10-26, scope.md "NEW FORMATIONS FOR THE BOTS"). A goal conic per moon; the beam pushes the
# moon toward the conic's velocity AT THE MOON'S OWN ANGLE (its natural motion along the goal costs nothing) plus a capped
# pull onto the curve. Phases (WEAVE, RESONANCE) are reached through orbit size, as in the rosette. REAL: REBOUND gravity
# + laser_push (booked as every push). SCRIPTED: the goal conics.
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---- FREE MODE (2026-11-08, scope.md "FREE MODE"): the goal conics come from the user (Xbox sticks on the big map),
# w["free_goals"][name] = [a, e, inclination deg, node deg, periapsis deg]. The tracker below holds them unchanged.
# A + B whose goals sit on top of each other = the HORSESHOE PAIR: flown on the co-orbital lanes (as NORMAL) in that plane.
FREE_A_MIN_Q, FREE_A_MAX_Q = 0.45, 3.3   # periapsis / apoapsis limits of a goal
FREE_E_MAX = 0.6
FREE_RATE_A, FREE_RATE_E = 0.30, 0.15    # per second at full stick
FREE_RATE_I, FREE_RATE_N = 30.0, 60.0    # deg per second at full stick (tilt, node)
FREE_STEP_W = 15.0                       # deg per hat click (periapsis direction)
FREE_PAIR_DA, FREE_PAIR_DEG, FREE_PAIR_E = 0.04, 2.0, 0.03   # "on top of each other" (relative size, plane, both e <)
FREE_RATIOS = (1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 1.0, 4/3, 3/2, 5/3, 2.0, 5/2, 3.0, 4.0)   # period ratios for the hat snap
FREE_SEL = ("A", "B", "AB", "C")         # LB / RB cycle; AB = the pair edited as one
FREE_DZ = 0.15                           # stick deadzone
FREE_SNAP_TOL = 0.025                    # a released touch drag lands on a whole period ratio within this (relative)
FREE_EXIT_HOLD = 1.0                     # s: VIEW held this long = leave FREE (a tap only opens / closes the map)


def _forms(w, kind):
    """The goal table of formation `kind` ({} for none): FORMS, or the user's goals in FREE."""
    if kind == MODE_FREE:
        return w.get("free_goals") or {}
    return FORMS.get(kind, {})


def _osc_goal(w, nm):
    """Moon nm's current osculating orbit as a goal [a, e, i, node, periapsis] (degrees, _form_frame's convention)."""
    r, v = _rel(w, nm)
    mu = float(w["sim"].particles[0].m + _pp(w, nm).m)
    rn = max(float(np.linalg.norm(r)), 1e-9)
    inv_a = 2.0 / rn - float(v @ v) / mu
    a = 1.0 / inv_a if inv_a > 1e-9 else FREE_A_MAX_Q
    hv = _cross(r, v)
    n = hv / max(float(np.linalg.norm(hv)), 1e-12)
    i = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
    si = math.sqrt(max(0.0, 1.0 - float(n[2]) ** 2))
    O = math.atan2(float(n[0]), -float(n[1])) if si > 1e-3 else 0.0
    l = np.array([math.cos(O), math.sin(O), 0.0])
    ev = _cross(v, hv) / mu - r / rn
    e = float(np.linalg.norm(ev))
    om = math.degrees(math.atan2(float(ev @ _cross(n, l)), float(ev @ l))) if e > 1e-3 else 0.0
    return _free_clamp([a, e, i, math.degrees(O) % 360.0, om % 360.0])


def _free_clamp(g):
    a, e, i, O, om = (float(x) for x in g)
    e = min(max(e, 0.0), FREE_E_MAX)
    a = min(max(a, FREE_A_MIN_Q / (1.0 - e)), FREE_A_MAX_Q / (1.0 + e))
    return [a, e, min(max(i, 0.0), 180.0), O % 360.0, om % 360.0]


def _free_paired(w):
    """Do A's and B's goals sit on top of each other (-> horseshoe pair)?"""
    fg = w.get("free_goals") or {}
    gA, gB = fg.get("A"), fg.get("B")
    if gA is None or gB is None:
        return False
    if abs(gA[0] - gB[0]) > FREE_PAIR_DA * 0.5 * (gA[0] + gB[0]) or max(gA[1], gB[1]) > FREE_PAIR_E:
        return False
    nA, nB = _form_frame(tuple(gA))[2], _form_frame(tuple(gB))[2]
    return float(nA @ nB) >= math.cos(math.radians(FREE_PAIR_DEG))


def _free_goal_eff(w, nm, g):
    """The goal the tracker flies: the user's, or for a paired A / B the shared plane on its horseshoe lane."""
    g = tuple(g)
    if nm in PAIR and _free_paired(w):
        ps = pair_state(w)
        fg = w["free_goals"]
        am = 0.5 * (fg["A"][0] + fg["B"][0])
        if ps is not None:
            C, th, da, _, mA, mB, mu = ps
            lo, hi = PAIR_C_LO, PAIR_C_HI
            C_t = min(max(C, lo + PAIR_AIM), hi - PAIR_AIM)
            da_t = math.copysign(am * math.sqrt(max(0.0, 8.0 * mu / 3.0 * (C_t - _hs_f(th)))), da if da != 0.0 else 1.0)
            a = am + da_t * mB / (mA + mB) if nm == PAIR[0] else am - da_t * mA / (mA + mB)
        else:
            a = am
        gA = fg["A"]
        return (a, 0.0, gA[2], gA[3], 0.0)
    return g


def free_enter(w):
    """Entering FREE: every moon's goal = its current orbit (nothing moves); A / B close together start as one pair."""
    fg = {nm: _osc_goal(w, nm) for nm in ("A", "B", "C") if nm in w["ids"]}
    if "A" in fg and "B" in fg:
        gA, gB = fg["A"], fg["B"]
        nA, nB = _form_frame(tuple(gA))[2], _form_frame(tuple(gB))[2]
        if abs(gA[0] - gB[0]) < 0.15 and float(nA @ nB) > math.cos(math.radians(10.0)):
            am = 0.5 * (gA[0] + gB[0])
            fg["A"] = _free_clamp([am, 0.0, gA[2], gA[3], 0.0])
            fg["B"] = list(fg["A"])
    w["free_goals"] = fg
    w["free_map"] = True
    w["free_sel"] = w.get("free_sel") if w.get("free_sel") in FREE_SEL else "AB"
    w["log"].append("FREE: goals = the current orbits -- " + ", ".join(
        f"{nm} a {g[0]:.2f} e {g[1]:.2f} i {g[2]:.0f}" for nm, g in fg.items())
        + (" (A+B paired)" if _free_paired(w) else ""))


def _free_ref(w, sel):
    """The reference moon of the period-ratio snap: C for A / B / the pair, A for C."""
    return "A" if sel == "C" else "C"


def _free_ratio(w, sel):
    fg = w.get("free_goals") or {}
    me, ref = fg.get(sel[0]), fg.get(_free_ref(w, sel))
    if me is None or ref is None:
        return None
    return (me[0] / ref[0]) ** 1.5


def free_cycle(w, step=1):
    """Next / previous selection (A -> B -> A+B -> C) among the live moons."""
    fg = w.get("free_goals") or {}
    live = [s_ for s_ in FREE_SEL if all(n in fg for n in s_)]
    if not live:
        return
    sel = w.get("free_sel", "AB")
    k = live.index(sel) if sel in live else 0
    w["free_sel"] = live[(k + step) % len(live)]
    w["log"].append(f"FREE: editing {'A+B' if w['free_sel'] == 'AB' else w['free_sel']}")


def free_apply(w, da=0.0, de=0.0, di=0.0, dn=0.0, snap=0, dw=0.0, reset=False, snap_near=False):
    """Change the selected goal (shared by the Xbox sticks and the phone's touch): deltas in a / e / deg, snap = +-1 to
    the next whole-number period ratio, snap_near = onto the nearest ratio if within FREE_SNAP_TOL (a released drag)."""
    fg = w.get("free_goals")
    if not fg:
        return
    sel = w.get("free_sel", "AB")
    names = [n for n in (("A", "B") if sel == "AB" else (sel,)) if n in fg]
    if not names:
        return
    g = list(fg[names[0]])
    if reset:
        g = [g[0], 0.0, 0.0, 0.0, 0.0]
    g[0] += da
    g[1] += de
    g[2] += di
    g[3] += dn
    g[4] += dw
    ref = fg.get(_free_ref(w, sel))
    snapped = False
    if ref is not None and (snap or snap_near):
        P = (g[0] / ref[0]) ** 1.5
        if snap:
            cand = [q for q in FREE_RATIOS if (q > P * 1.001 if snap > 0 else q < P * 0.999)]
            q = (min(cand) if snap > 0 else max(cand)) if cand else None
        else:
            q = min(FREE_RATIOS, key=lambda q_: abs(q_ / P - 1.0))
            q = q if abs(q / P - 1.0) <= FREE_SNAP_TOL else None
        if q is not None:
            g[0] = ref[0] * q ** (2.0 / 3.0)
            snapped = True
    g = _free_clamp(g)
    for n in names:
        fg[n] = list(g)
    if sel in ("A", "B") and "A" in fg and "B" in fg:      # dragged onto its partner -> snaps on = the pair
        other = "B" if sel == "A" else "A"
        go = fg[other]
        no, nm_ = _form_frame(tuple(go))[2], _form_frame(tuple(g))[2]
        if (abs(g[0] - go[0]) < FREE_PAIR_DA * go[0] and float(no @ nm_) > math.cos(math.radians(FREE_PAIR_DEG))
                and g[1] < FREE_PAIR_E and go[1] < FREE_PAIR_E and not _free_paired(w)):
            fg[sel] = list(go)
    w["free_t_edit"] = w["sim"].t
    if snap or dw or reset or snapped:
        r = _free_ratio(w, sel)
        w["log"].append(f"FREE: {'A+B' if sel == 'AB' else sel} a {g[0]:.2f} e {g[1]:.2f} i {g[2]:.0f} node {g[3]:.0f} "
                        f"peri {g[4]:.0f}" + (f" (period {r:.3f} x {_free_ref(w, sel)})" if r else ""))


# ---- FREE MODE touch v2 (2026-11-12, scope.md "FREE MODE touch v2 on the phone"): CHIPS over the big map, ROUND, RESONATE
FREE_CHIPS = ("A", "B", "C", "AB", "ROUND", "RES", "MENU")   # left -> right; minimap_hud.glsl draws the same row (u_hchip)
                                                     # (2026-11-21 MENU = the MAP MENU's door while FREE's big map is open)
FREE_CHIP_H = 16.0        # chip row height in text units (W / 120), above the maps, one text unit gap
RES_RATIOS = ((1, 1), (2, 1), (3, 2), (3, 1), (4, 3), (5, 3), (5, 2), (5, 4), (4, 1))   # period ratios p:q, low order first
RES_W_ORDER = 0.02        # score per unit of (p + q - 2) of a pair's ratio vs the size change it saves
RES_MIN_SEP = 0.18        # two (unpaired) goal orbits' sizes closer than this are rejected (they would meet)
RES_MAX_CHANGE = 0.35     # a moon's size moves at most this fraction


def free_chip_rect(canvas, i):
    """Canvas px (x0, y0, x1, y1) of chip i in the row above the BIG map (the same maths as minimap_hud.glsl)."""
    x0, y0, W, H = _hud_rect(canvas, True)
    un = W / 120.0
    cw = W / len(FREE_CHIPS)
    yb = y0 + H + un
    return x0 + i * cw + 0.6 * un, yb, x0 + (i + 1) * cw - 0.6 * un, yb + FREE_CHIP_H * un


def free_chip_at(canvas, xy):
    """The chip under a tap (canvas px, y up), or None."""
    for i, nm in enumerate(FREE_CHIPS):
        a, b, c, d = free_chip_rect(canvas, i)
        if a <= xy[0] <= c and b <= xy[1] <= d:
            return nm
    return None


def free_chip(w, nm):
    """A chip tap: select a moon (A / B / C / AB while paired), ROUND = the selection to a circle, RES = resonate."""
    fg = w.get("free_goals") or {}
    if nm in ("A", "B", "C"):
        if nm in fg:
            w["free_sel"] = nm
    elif nm == "AB":
        if _free_paired(w) or ("A" in fg and "B" in fg):
            w["free_sel"] = "AB"
    elif nm == "ROUND":
        sel = w.get("free_sel", "AB")
        for n in (("A", "B") if sel == "AB" else (sel,)):
            if n in fg:
                fg[n] = _free_clamp([fg[n][0], 0.0, fg[n][2], fg[n][3], fg[n][4]])
        w["free_t_edit"] = w["sim"].t
        w["log"].append(f"FREE: {'A+B' if sel == 'AB' else sel} round (e 0)")
    elif nm == "RES":
        free_resonate(w)
    elif nm == "MENU":
        hud_menu_toggle(w)


def free_resonate(w):
    """RESONATE (user 2026-11-12): keep every goal's tilt, node, stretch and periapsis; move only the SIZES, as little as
    possible, so every pair of moons sits on a low-order period ratio (RES_RATIOS). A paired A+B counts as one body (1:1).
    One body keeps its size (each is tried); the others take the ratio to it that best trades size change against order;
    candidates with two orbits closer than RES_MIN_SEP or a size moved more than RES_MAX_CHANGE are skipped."""
    fg = w.get("free_goals") or {}
    groups = []
    if _free_paired(w) and "A" in fg and "B" in fg:
        groups.append(("A", "B"))
    else:
        groups += [(n,) for n in ("A", "B") if n in fg]
    if "C" in fg:
        groups.append(("C",))
    if len(groups) < 2:
        w["log"].append("FREE: RESONATE needs two orbits")
        return
    a0 = [float(fg[g[0]][0]) for g in groups]
    rats = [p / q for p, q in RES_RATIOS] + [q / p for p, q in RES_RATIOS if p != q]
    order = {}
    for p, q in RES_RATIOS:
        order[p / q] = order[q / p] = p + q - 2

    def ratio_order(x):
        best = None
        for p in range(1, 7):
            for q in range(1, 7):
                if abs(p / q - x) < 1e-6 and (best is None or p + q < best):
                    best = p + q
        return None if best is None else best - 2

    best = None
    for ref in range(len(groups)):
        opts = []
        for k in range(len(groups)):
            if k == ref:
                opts.append([(a0[k], 0.0, None)])
                continue
            cand = []
            for P in rats:                                   # period of k / period of ref
                ak = a0[ref] * P ** (2.0 / 3.0)
                ch = abs(ak / a0[k] - 1.0)
                if ch <= RES_MAX_CHANGE:
                    cand.append((ak, ch, P))
            opts.append(sorted(cand, key=lambda c: c[1])[:5])
        def combos(i):
            if i == len(opts):
                yield []
                return
            for o in opts[i]:
                for rest in combos(i + 1):
                    yield [o] + rest
        for combo in combos(0):
            sizes = [c[0] for c in combo]
            if any(abs(sizes[i] - sizes[j]) < RES_MIN_SEP for i in range(len(sizes)) for j in range(i + 1, len(sizes))):
                continue
            score, ok = sum(c[1] for c in combo), True
            for i in range(len(sizes)):
                for j in range(i + 1, len(sizes)):
                    o = ratio_order((sizes[j] / sizes[i]) ** 1.5)
                    if o is None:
                        ok = False
                        break
                    score += RES_W_ORDER * o
                if not ok:
                    break
            if ok and (best is None or score < best[0]):
                best = (score, sizes)
    if best is None:
        w["log"].append("FREE: RESONATE found no close resonant setup (sizes would move > "
                        f"{RES_MAX_CHANGE * 100:.0f} % or orbits meet)")
        return
    sizes = best[1]
    for g, a in zip(groups, sizes):
        for n in g:
            old = fg[n]
            fg[n] = _free_clamp([a, old[1], old[2], old[3], old[4]])
    w["free_t_edit"] = w["sim"].t
    lbl = ["+".join(g) for g in groups]
    pairs = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            x = (sizes[j] / sizes[i]) ** 1.5
            pq = min(((p, q) for p in range(1, 7) for q in range(1, 7) if abs(p / q - x) < 1e-6), key=sum)
            pairs.append(f"{lbl[j]}:{lbl[i]} {pq[0]}:{pq[1]}")
    w["log"].append("FREE: RESONATE -- " + ", ".join(pairs) + " | sizes " +
                    ", ".join(f"{l} {a:.2f}" for l, a in zip(lbl, sizes)))


def free_input(w, xb, edges, dt):
    """The Xbox controller edits the selected goal (scope.md FREE MODE binds). edges = set of pressed buttons."""
    if not w.get("free_goals"):
        return
    if "rb" in edges or "lb" in edges:
        free_cycle(w, 1 if "rb" in edges else -1)
    dz = lambda v: 0.0 if abs(v) < FREE_DZ else float(v)
    ls, rs = (xb.get("ls") or [0.0, 0.0]), (xb.get("rs") or [0.0, 0.0])
    lx, ly, rx, ry = dz(ls[0]), -dz(ls[1]), dz(rs[0]), -dz(rs[1])   # (gamepad y: down = +)
    snap = 1 if "hat_up" in edges else -1 if "hat_down" in edges else 0
    dw = FREE_STEP_W * (("hat_right" in edges) - ("hat_left" in edges))
    reset = "y" in edges
    if not (lx or ly or rx or ry or snap or dw or reset):
        return
    free_apply(w, da=FREE_RATE_A * ly * dt, de=FREE_RATE_E * lx * dt, di=FREE_RATE_I * ry * dt,
               dn=FREE_RATE_N * rx * dt, snap=snap, dw=dw, reset=reset)


def _free_hud_text(w):
    """FREE: three 20-char lines -- mode + selection + pair, the selected goal's a / e / tilt, node + period ratio."""
    fg = w.get("free_goals") or {}
    sel = w.get("free_sel", "AB")
    f = w.get("form") or {}
    l1 = f"FREE {'A+B' if sel == 'AB' else sel}" + (" SHOE" if _free_paired(w) else "") + (" LOCK" if f.get("lock") else "")
    g = fg.get(sel[0])
    if g is None:
        return [l1, "-", "-"]
    l2 = f"A{g[0]:.2f} E{g[1]:.2f} I{g[2]:3.0f}"
    r = _free_ratio(w, sel)
    l3 = f"N{g[3]:3.0f} W{g[4]:3.0f}" + (f" {_free_ref(w, sel)}{r:5.2f}" if r else "")
    return [l1, l2, l3]


def _form_frame(g):
    """Goal conic -> (periapsis dir p, q = n x p, plane normal n). Inclination > 90 deg = retrograde."""
    i, O, om = (math.radians(x) for x in g[2:5])
    n = np.array([math.sin(i) * math.sin(O), -math.sin(i) * math.cos(O), math.cos(i)])
    l = np.array([math.cos(O), math.sin(O), 0.0])
    p = math.cos(om) * l + math.sin(om) * _cross(n, l)
    return p, _cross(n, p), n


def _form_M(w, nm, g):
    """Mean anomaly of moon nm measured on goal conic g (its position projected into the goal plane)."""
    p, q, _ = _form_frame(g)
    r, _ = _rel(w, nm)
    nu, e = math.atan2(float(r @ q), float(r @ p)), g[1]
    E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(0.5 * nu), math.sqrt(1.0 + e) * math.cos(0.5 * nu))
    return E - e * math.sin(E)


def _form_goal(w, nm, kind=None):
    """-> (goal conic, phase error in rad along the motion or None) of moon nm in formation `kind` (None, None = free)."""
    kind = kind or w.get("mode")
    g = _forms(w, kind).get(nm)
    if g is None or nm not in w["ids"] or w["sim"] is None:
        return None, None
    if kind == MODE_FREE:
        return _free_goal_eff(w, nm, g), None
    if g == "home":
        g = (w["home"].get(nm, PAIR_A), 0.0, 0.0, 0.0, 0.0)
        if nm == "B" and "A" in w["ids"]:
            return g, _wrap(_form_M(w, "B", g) - _form_M(w, "A", g) - math.pi)
        return g, None
    if kind == MODE_WEAVE and nm in WEAVE_PHASE and "A" in w["ids"]:
        return g, _wrap(_form_M(w, nm, g) - _form_M(w, "A", FORMS[kind]["A"]) - math.radians(WEAVE_PHASE[nm]))
    return g, None


def _form_need(w, nm, base=False):
    """The velocity change moon nm needs toward its goal conic -> (vector, phase error). base: the goal itself (the
    trainers' score), without the phasing offset of the orbit size."""
    g, ph = _form_goal(w, nm)
    if g is None:
        return None, None
    a, e = g[0], g[1]
    if ph is not None and not base:
        a *= 1.0 + max(-FORM_R_OFF, min(FORM_R_OFF, FORM_K_PH * ph))
    p, q, _ = _form_frame(g)
    r, v = _rel(w, nm)
    mu = float(w["sim"].particles[0].m + _pp(w, nm).m)
    nu = math.atan2(float(r @ q), float(r @ p))
    sl = a * (1.0 - e * e)
    X = sl / (1.0 + e * math.cos(nu)) * (math.cos(nu) * p + math.sin(nu) * q)
    V = (-math.sin(nu) * p + (e + math.cos(nu)) * q)       # the goal's flight direction at the moon's angle ...
    rn = max(float(np.linalg.norm(r)), 1e-9)                # ... at the speed the GOAL ENERGY gives at the moon's own
    V *= math.sqrt(mu * max(2.0 / rn - 1.0 / a, 0.0)) / max(float(np.linalg.norm(V)), 1e-12)   # distance (vis-viva;
    # the conic's own speed at the wrong radius flung A out of the system in the first test: 1.48 -> 7.2 in 15 su)
    return V + _clip(FORM_K_POS * (X - r), FORM_VR_MAX) - v, ph


def _form_update(w):
    """Formation bookkeeping: abort when no goaled moon is left; log LOCK / lost."""
    f, kind = w.get("form"), w.get("mode")
    goaled = [nm for nm in _forms(w, kind) if nm in w["ids"]]
    if f is None or not goaled:
        w["log"].append(f"FORMATION {kind}: no goaled moon left -- back to normal")
        _mode_set(w, MODE_NORMAL)
        return
    ev, pv = 0.0, 0.0
    for nm in goaled:
        err, ph = _form_need(w, nm, base=True)
        ev, pv = max(ev, float(np.linalg.norm(err))), max(pv, abs(ph) if ph is not None else 0.0)
    f["err"], f["ph"] = ev, pv
    if kind == MODE_RETURN:
        t = w["sim"].t - f["t0"]
        if (ev < 1.5 * FORM_LOCK_V and pv < RETURN_PH) or t > RETURN_MAX:
            w["log"].append(f"RETURN {'done' if t <= RETURN_MAX else 'timed out'} after {t:.0f} su "
                            f"(speed error {ev:.3f}, B {math.degrees(pv):.0f} deg off opposite A) -- normal")
            _mode_set(w, MODE_NORMAL)
        return
    if not f["lock"] and ev < FORM_LOCK_V and pv < FORM_LOCK_PH:
        f["lock"], f["locks"] = True, f["locks"] + 1
        w["log"].append(f"FORMATION {kind} LOCK #{f['locks']} after {w['sim'].t - f['t0']:.0f} su "
                        f"(worst speed error {ev:.3f}, phase {math.degrees(pv):.1f} deg)")
    elif f["lock"] and (ev > 3.0 * FORM_LOCK_V or pv > 3.0 * FORM_LOCK_PH):
        f["lock"] = False
        w["log"].append(f"FORMATION {kind} lost the lock (speed error {ev:.3f}, phase {math.degrees(pv):.1f} deg)")


def _form_step(w, h):
    """Two ships, up to three goaled moons: each ship serves the moon that is furthest off (hysteresis FORM_SWAP);
    the BRAIN may put the ships on moon k (FIX k) or hold every beam (HOLD). A second ship on the same moon waits on its
    far side without firing."""
    f, kind = w.get("form"), w.get("mode")
    if f is None:
        return
    needs = {}
    for nm in _forms(w, kind):
        if nm in w["ids"]:
            needs[nm] = _form_need(w, nm)[0]
    en = {nm: float(np.linalg.norm(e)) for nm, e in needs.items()}
    bj = w.get("brain_job")
    hold = bj is not None and bj[0] == "hold"
    pri = bj[1] if bj is not None and bj[0] == "fix" and bj[1] in en else None
    order = sorted(en, key=lambda n: -en[n])
    if pri is not None:
        order.remove(pri)
        order.insert(0, pri)
    ships = [sn for sn in SHIPS if sn in w["ids"]]
    asg = f["assign"]
    cur = [asg.get(sn) if asg.get(sn) in en else None for sn in ships]
    for u in order[:len(ships)]:
        if u in cur:
            continue
        free = [i for i, c in enumerate(cur) if c is None or cur.count(c) > 1]
        if free:
            cur[free[0]] = u
            continue
        if cur:
            i = min(range(len(cur)), key=lambda k: en[cur[k]] if cur[k] != pri else 1e9)
            if u == pri or en[u] > FORM_SWAP * en[cur[i]] + 1e-3:
                cur[i] = u
    for i, c in enumerate(cur):
        if c is None and order:
            cur[i] = order[0]
    seen = set()
    for sn, T in zip(ships, cur):
        asg[sn] = T
        s = w["ships"][sn]
        if T is None:
            s["laser"], s["beam"] = False, None
            continue
        dup = T in seen
        seen.add(T)
        if hold or dup:
            _, vT = _rel(w, T)
            d0 = vT / max(float(np.linalg.norm(vT)), 1e-9) * (-1.0 if dup else 1.0)
            _beam_follow(w, h, sn, T, np.zeros(3), d0=d0, fire=False)
            continue
        fire = en[T] > (OVT_FIRE_OFF if s["laser"] else OVT_FIRE_ON)
        dv = _clip(needs[T] * (h / FORM_TAU), FORM_DV_LIMIT)
        _, vT = _rel(w, T)
        want = needs[T] + vT
        vn, wn = float(np.linalg.norm(vT)), float(np.linalg.norm(want))
        if vn > 1e-6 and wn > 1e-6 and float(vT @ want) < FORM_TURN_COS * vn * wn:
            k = _cross(vT, want)                         # a big turn (plane flip, sense flip): swing the velocity
            if float(np.linalg.norm(k)) < 1e-9 * vn * wn:    # round at constant speed -- never through zero speed
                k = _cross(vT, np.array([0.0, 0.0, 1.0]))
            dv = _rot(vT, k / max(float(np.linalg.norm(k)), 1e-12), FORM_DV_LIMIT / vn) - vT
            fire = True
        _beam_follow(w, h, sn, T, dv, fire=fire)


def _star_kin(w, nm="C"):
    """The slung moon's (default C) state relative to the star + the local prograde tangent."""
    p = _pp(w, nm)
    st = w["sim"].particles[0]
    r = np.array(p.xyz) - np.array(st.xyz)
    v = np.array(p.vxyz) - np.array(st.vxyz)
    rn = max(float(np.linalg.norm(r)), 1e-9)
    th = np.array([-r[1], r[0], 0.0])
    th /= max(float(np.linalg.norm(th)), 1e-9)
    return p, st, r, v, rn, math.sqrt(st.m / rn), th, float(_cross(r, v)[2])


def _star_target(w, phase, r, v, rn, vc, th, base=False):
    """C's wanted velocity (star frame) in a STAR SLING phase. brake: STAR_F x circular, tilted STAR_TILT (THE DUNK);
    catch / hold: retrograde with the energy of the normal C orbit (a = 2.55) -- in-plane only while C is inside
    STAR_FLAT_R (its vertical speed is left alone: it stays off the ring plane), flat beyond."""
    star = w.get("star") or {}
    sense = float(star.get("sense", -1.0))              # 2026-10-26 PING-PONG: the sense C is caught in (-1 = retrograde)
    if phase == "brake":                                 # brake along C's CURRENT sense (= -sense)
        f = (knob_base("STAR_F") if base else STAR_F) * vc
        return th * (-sense * f * math.cos(STAR_TILT)) + np.array([0.0, 0.0, f * math.sin(STAR_TILT) * star.get("tz", 1.0)])
    # (at r != 2.55 this is a slightly eccentric ellipse, and the same loop keeps trimming it)
    a_hold = (star.get("a_hold") or STAR_HOLD_A) if sense < 0.0 else w["home"].get("C", 2.55)   # prograde catches go back home
    vt = math.sqrt(max(2.0 / rn - 1.0 / a_hold, 0.0))
    n_pl = _plane_n(w, star.get("moon", "C"))
    if n_pl is not None:
        # 2026-11-06 POLAR RING: the hold in C's PLANE (its sense is in the normal): circular there with the lane's energy.
        # A wanted velocity far round from v (the swing into / out of the plane) is reached by TURNING v at constant speed,
        # POLAR_SWING_STEP ahead per target (a straight target - v would pass through 0.7 x speed: a plunge). No "flat"
        # rule: the whole velocity is held (the plane is the point).
        t = _plane_tangent(n_pl, r) * vt
        vn_ = float(np.linalg.norm(v))
        if star.get("stage") in ("swing", "unswing") and vn_ > 1e-6:
            cosang = float(v @ t) / (vn_ * float(np.linalg.norm(t)) + 1e-12)
            ang = math.acos(max(-1.0, min(1.0, cosang)))
            if ang > POLAR_SWING_MIN:
                k = _cross(v, t)
                if float(np.linalg.norm(k)) < 1e-9 * vn_:
                    k = _cross(v, r)                     # exactly backwards: turn through the radial direction
                k /= max(float(np.linalg.norm(k)), 1e-12)
                th_ = min(ang, POLAR_SWING_STEP)
                # / cos: the error (t - v) is then EXACTLY perpendicular to v (the chord of a same-speed rotation has a
                # 12 % backward part: the first test lost 30 % of C's speed, a 2.0 -> 1.4, and 45 % of its mass)
                return _rot(v, k, th_) / math.cos(th_)
        elif star.get("dual") and star.get("xfer") is not None:
            rh = r / max(rn, 1e-9)
            t = t + rh * float(v @ rh)
        # the POSITION too: a C off the plane with its normal velocity zeroed swings back through it on the orbital period
        # (first test: +-11 deg about the plane for 135 su, 53 % of C ablated) -> the wanted normal speed closes the height
        # over POLAR_PLANE_TAU (critically damped approach instead of an overdamped creep)
        t = t - n_pl * (float(r @ n_pl) / POLAR_PLANE_TAU)
        return t
    t = th * (sense * vt)
    if math.hypot(r[0], r[1]) < STAR_FLAT_R:
        t[2] = float(v[2])                              # inside the ring's reach: keep the dunk's height motion
    if star.get("dual") and star.get("xfer") is not None:   # DUAL RING lane change: ride the half-ellipse -- the radial
        rh = r / max(rn, 1e-9)                              # speed is left alone (damping it made the hold a 330 su
        t = t + rh * float(v @ rh)                          # crawl, offline test 11-04); the hold rounds it at the lane
    return t


def _star_need(w, base=False):
    """The velocity change C needs in the current STAR_SLING phase (brake / catch / retrograde hold).
    base: with the rule STAR_F (the trainers' GOAL), not a policy's current one."""
    star = w.get("star") or {}
    p, st, r, v, rn, vc, th, _ = _star_kin(w, star.get("moon", "C"))
    phase = star.get("phase", "brake")
    target = _star_target(w, phase, r, v, rn, vc, th, base)
    err = target - v
    n = float(np.linalg.norm(err))
    return err, (err / n if n > 1e-9 else np.zeros(3)), "now"


def _star_path_plan(w, f=None, nm_s="C"):
    """2026-10-24 (user: calculate, never simulate): is the plunge after the brake clear? By formula: the periapsis of
    C's braked orbit must stay outside STAR_MIN_R, and where C crosses A's / B's distance from the star (Kepler's
    equation) A and B -- read off their own orbits at those moments -- must not be there. None if blocked, else
    dict(minr, dt) (dt = time until C is back out at 2.5)."""
    sim = w["sim"]
    if sim is None or nm_s not in w["ids"]:
        return None
    f = STAR_F if f is None else f
    mu = float(sim.particles[0].m)
    r, _ = _rel(w, nm_s)
    rn = max(float(np.linalg.norm(r)), 1e-9)
    th = np.array([-r[1], r[0], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9)
    fv = f * math.sqrt(mu / rn)
    star = w.get("star") or {}
    v = (th * (-float(star.get("sense", -1.0)) * fv * math.cos(STAR_TILT))
         + np.array([0.0, 0.0, fv * math.sin(STAR_TILT) * star.get("tz", 1.0)]))   # THE DUNK (tilted plunge)
    q = kepler.periapsis(r, v, mu)
    if q < STAR_MIN_R:
        return None
    el = kepler.elements(r, v, mu)
    if el is None:
        return None
    back = (2.0 * math.pi / el[3]) if rn <= 2.5 else (kepler.crossing_times(r, v, mu, 2.5, 60.0) or [60.0])[-1]
    rc = _pp(w, nm_s).r
    for nm in ("A", "B", "C", FEED_SLOT):                # (+ the feed moon, 2026-11-05: a retro feed abandoned by NORMAL
        if nm == nm_s or nm not in w["ids"]:            # leaves F next to C's lane -- the exit sling merged C into it)
            continue
        ra, va = _rel(w, nm)
        R = float(np.linalg.norm(ra))
        for t in kepler.crossing_times(r, v, mu, R, back):
            xc, _ = kepler.propagate(r, v, t, mu)
            xa, _ = kepler.propagate(ra, va, t, mu)
            if float(np.linalg.norm(xc - xa)) < _pp(w, nm).r + rc + 0.03 + 0.05:   # +0.05: A/B's own wobble
                return None
    return dict(minr=q, dt=back)


def _star_update(w):
    """STAR_SLING phase machine. Runs after the ships have flown/fired; changes only the target/phase."""
    if w["sim"] is None:
        return
    sd = w.get("star") or {}
    if w.get("mode") in DUAL_KINDS and sd.get("dual") and not sd.get("exit_to") and (
            "C" not in w["ids"] or sd.get("phase") == "refill"):
        _dual_refill(w, sd)                              # 2026-11-05 RETRO REFILL: DUAL RING stays on, a new C is lifted
        return                                           # RETROGRADE onto 2.55
    if "C" not in w["ids"]:
        w["log"].append("STAR SLING aborted: C is gone")
        _mode_set(w, MODE_NORMAL)
        return
    p, st, r, v, rn, vc, th, Lz = _star_kin(w)
    star = w.setdefault("star", dict(phase="brake", allow=False, last_check=-1e9, plan=None, t0=w["sim"].t))
    phase = star.get("phase", "brake")
    t = w["sim"].t
    m0 = (w.get("mass0") or {}).get("C")
    demo_open = t >= w.get("demo_ok_t", DEMO_COOL) and float(w.get("ring_frac", 1.0)) < DEMO_ROOM
    if m0 and demo_open and p.m < _c_min_mass(w) * m0:
        # 2026-11-04 (DUAL RING offline test): a sling costs C ~10 % per brake / catch (LASER_ABL); under the demolition
        # line (same gates as the team's "small" list: MIN_MASS x its start mass, DEMO_COOL / DEMO_ROOM open) the team
        # refuses to push it ("TEAM drops C") while the phase machine keeps asking -> stuck forever. Abort: the asked
        # mode now, C left as it is (the normal rules demolish + refill it -- C is in their small list already).
        ex = star.get("exit_to") or MODE_NORMAL
        w["log"].append(f"STAR SLING aborted in {phase}: C is down to {100.0 * p.m / m0:.0f} % of its mass "
                        f"(demolition line {100.0 * MIN_MASS:.0f} %) -- {ex}, C left as it is")
        star["abort"] = True
        _mode_set(w, ex)
        return
    if phase == "brake":
        if t - star.get("last_check", -1e9) >= STAR_ARM_EVERY:
            star["last_check"] = t
            plan = _star_path_plan(w)
            allow = plan is not None
            if allow != star.get("allow"):
                w["log"].append("STAR SLING: plunge path " + ("clear" if allow else "blocked by A/B or the star"))
            star["allow"] = allow
            if plan is not None:
                star["plan"] = plan
        target = _star_target(w, "brake", r, v, rn, vc, th)
        if float(np.linalg.norm(target - v)) < STAR_BRAKE_TOL:
            star["phase"] = "plunge"
            star["allow"] = False
            w["team"]["target"] = None
            w["team"]["mode"] = None
            w["log"].append(f"STAR SLING: brake done at r {rn:.2f}, C goes in (path check "
                            f"{'clear' if star.get('plan') else 'not stored'})")
    elif phase == "plunge":
        if rn < 1.2:
            star["deep"] = True                          # 2026-10-24: the catch waits for a real dive (C drifting
        if star.get("deep") and rn > 1.0 and float(r @ v) > 0.0:   # outward right after the brake caught it in place)
            star["phase"] = "catch"
            star["allow"] = True
            w["team"].update(target="C", mode="star", cls="star", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"STAR SLING: C outbound at r {rn:.2f}; CATCH phase")
    elif phase == "catch":
        target = _star_target(w, "catch", r, v, rn, vc, th)
        sense = float(star.get("sense", -1.0))
        if (Lz * sense > 0.0 and float(np.linalg.norm(target - v)) < STAR_CATCH_TOL
                and math.hypot(r[0], r[1]) >= STAR_FLAT_R):  # caught = level and in the wanted sense, past the ring
            w["retro"] = "C" if sense < 0.0 else None
            star["phase"] = "hold"
            star["allow"] = True
            star["t_hold"] = t
            w["team"].update(target="C", mode="star", cls="star", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            word = "retrograde" if sense < 0.0 else "prograde"
            w["log"].append(f"STAR SLING: C caught {word} at r {rn:.2f} (Lz {Lz:+.3f}); HOLDING the {word} orbit")
            if star.get("dual") and sense < 0.0:
                _dual_stage(w, star, "plow")
            if star.get("exit_to") and sense > 0.0:      # 2026-10-28: the exit cycle is done -> the mode that was asked
                ex = star.pop("exit_to")
                w["log"].append(f"STAR SLING: C is prograde again -> {ex}")
                _mode_set(w, ex)
                return
    elif phase == "hold" and star.get("dual"):
        _dual_update(w, star, p, r, v, rn, st.m, t)


def _dual_refill(w, star):
    """2026-11-05 RETRO REFILL (user): C lost while DUAL RING is on -> the mode stays; the team lifts a NEW C RETROGRADE
    (the retro feed's backwards lift: w["farm"] with retro=True, flown by _farm_step, gated by RETRO LIFTS vs THE PAIR),
    catches it at the top of its transfer on 2.55 (the apocenter catch, C in w["retro"]), then KEEP."""
    sim = w["sim"]
    t = sim.t
    if star.get("phase") != "refill":                   # C just lost
        if (w.get("feed") or {}).get("retro"):
            _feed_retro_end(w, "C was lost")
        star.update(phase="refill", stage=None, xfer=None, allow=False, burn_hold=False, sense=-1.0)
        w["retro"] = "C"
        _plane_set(w, "C", _polar_n(w) if star.get("polar") else None)   # 2026-11-06 POLAR RING: the new C lifted straight
                                                                    # into the polar plane
        w["mode_trim"] = None
        w["refill_catch"] = None
        w["farm"] = None
        w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"DUAL RING: C is lost -- lifting a NEW C {_dual_word(w)} onto 2.55 (DUAL RING stays on)")
    f = w.get("farm")
    if "C" in w["ids"]:
        if f is not None and f.get("slot") == "C":       # lifted: the apocenter catch (circular in the sense it flies)
            w["farm"] = None
            w["refill_catch"] = "C"
            w["team"].update(target="C", mode="fix", cls="shape", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            r_, v_ = _rel(w, "C")
            w["log"].append(f"DUAL RING: new C lifted (Lz {float(_cross(r_, v_)[2]):+.3f}) -- catching it {_dual_word(w)} at 2.55")
        elif not w.get("refill_catch"):                  # caught -> the hold, KEEP
            r_, v_ = _rel(w, "C")
            star.update(phase="hold", allow=True, t_hold=t, sense=-1.0, dual=True)
            w["team"].update(target="C", mode="star", cls="star", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"DUAL RING: new C caught {_dual_word(w)} (Lz {float(_cross(r_, v_)[2]):+.3f}, a "
                            f"{_orbit_a(w, 'C')[0]:.2f}) -- KEEP")
            _dual_stage(w, star, "keep")
        return
    if f is None:
        w["farm"] = dict(phase="launch", slot="C", t0=t, phi=_lift_phase(w, lift_target(w, "C"), -1.0, n_pl=_plane_n(w, "C")),
                         launcher=None, nuke=None, retro=True)
    elif f.get("phase") == "shot" and f.get("nuke") not in w["ids"]:
        w["log"].append("DUAL RING: the refill charge did not lift a C -- trying again")
        w["farm"] = None
    elif t - f["t0"] > FARM_TIMEOUT:
        nm = f.get("nuke")
        if nm in w["ids"]:
            w["nukes"].pop(nm, None)
            sim.remove(w["ids"].index(nm))
            w["ids"].remove(nm)
        w["log"].append(f"DUAL RING: the refill lift timed out ({FARM_TIMEOUT:.0f} su) -- trying again")
        w["farm"] = None


def _dual_goto(w, star, lane):
    """DUAL RING lane change: a Hohmann half-ellipse from C's radius to the lane (a = the mean; _star_target leaves the
    radial speed alone while star["xfer"] is set); arriving within DUAL_LIFT_TOL the plain hold rounds it there."""
    rn = float(np.linalg.norm(_rel(w, "C")[0]))
    star["xfer"] = float(lane)
    star["t_xfer"] = w["sim"].t
    star["a_hold"] = 0.5 * (rn + float(lane))


def _dual_stage(w, star, stage, lane=None):
    """DUAL RING (2026-11-04): enter a stage of the hold; plow lanes / the burn lane are reached by _dual_goto."""
    star["stage"] = stage
    star["t_stage"] = w["sim"].t
    star["burn_hold"] = False                            # 2026-11-05 BURN HOLD (only inside BURN)
    if stage == "plow":
        star["lane_i"] = 0 if lane is None else lane
        star["m_mark"], star["t_mark"] = None, w["sim"].t
        _dual_goto(w, star, DUAL_PLOW_LANES[star["lane_i"]])
    elif stage == "lift":
        _dual_goto(w, star, DUAL_BURN_A)
    elif stage == "keep":                                # 2026-11-05 (user): after the plow + burn C goes back to its
        _dual_goto(w, star, DUAL_KEEP_A)                 # OLD ORBIT, still retrograde, and just orbits there
    elif stage == "swing":                               # 2026-11-06 POLAR RING: on the lane, wait for the node, then
        star["xfer"] = None                              # turn C's velocity into the polar plane at constant speed
        star["a_hold"] = star.get("a_hold") or DUAL_BURN_A
        star["y_last"] = None
    else:
        star["xfer"], star["a_hold"] = None, DUAL_BURN_A
    w["log"].append(f"{HUD_NAMES.get(w.get('mode'), 'DUAL RING')}: {stage.upper()} "
                    f"(lane {star['xfer'] if star.get('xfer') is not None else star['a_hold']:.2f}; "
                    f"prograde {100.0 * (w.get('ring_frac', 1.0) - w.get('ring_retro', 0.0) - w.get('ring_polar', 0.0)):.0f} %, "
                    f"retro {100.0 * w.get('ring_retro', 0.0):.0f} %, polar {100.0 * w.get('ring_polar', 0.0):.0f} %"
                    + (f"; polar plane: prograde {100.0 * w.get('ring_polar_pro', 0.0):.0f} %, retrograde "   # 11-21
                       f"{100.0 * w.get('ring_polar_ret', 0.0):.0f} %, sense {_polar_word(w)}"
                       if w.get("mode") == MODE_POLAR else "") + ")")


def _dual_update(w, star, p, r, v, rn, mu, t):
    """DUAL RING stage machine, inside the star sling's HOLD (C retrograde). PLOW (user 11-04: "shove C right through the
    middle of it"): C is held head-on on DUAL_PLOW_LANES, outer lane first, one lane inward whenever a lane stops feeding
    it (DUAL_STALL_*), until DUAL_FAT x its design mass, the last lane is swept, or the prograde share is below
    DUAL_INNER_MIN. LIFT: lane change to the burn lane; BURN: the UPKEEP trim (the only stage that trims C) ablates it
    down to TRIM_LO, the mass leaving retrograde -- the trim's recoil walking C off the lane pauses it for a re-lift.
    KEEP: hold at the burn lane; the retro share under DUAL_SHARE -> PLOW again."""
    stage = star.get("stage") or "plow"
    mt = mass_target("C") or p.m
    ratio = p.m / mt
    pro = float(w.get("ring_frac", 1.0)) - float(w.get("ring_retro", 0.0))
    retro = float(w.get("ring_retro", 0.0))
    a_now = 1.0 / max(2.0 / rn - float(v @ v) / mu, 1e-6)              # vis-viva orbit size
    vr = float(v @ r) / max(rn, 1e-9)
    xf = star.get("xfer")
    if stage == "keep":                                  # 2026-11-05 RETRO FEED (scope.md): KEEP feeds the retro ring
        _feed_retro_update(w, start=xf is None)          # (a running feed goes on through a lane re-issue)
    if xf is not None:                                   # a lane change under way
        if abs(rn - xf) < DUAL_LIFT_TOL:
            star["xfer"], star["a_hold"] = None, xf        # arrived: the hold rounds the orbit here
            star["t_arrive"] = t
        elif t - star.get("t_xfer", t) > DUAL_XFER_MAX:
            w["log"].append(f"DUAL RING: lane change to {xf:.2f} overdue (C at r {rn:.2f}) -- re-issued")
            _dual_goto(w, star, xf)
        return
    if stage == "plow":
        if star.get("m_mark") is None:
            star["m_mark"], star["t_mark"] = p.m, t
        done = ratio >= DUAL_FAT or pro < DUAL_INNER_MIN
        if not done and t - star["t_mark"] > DUAL_STALL_T:
            stalled = (p.m - star["m_mark"]) < DUAL_STALL_DM * mt
            star["m_mark"], star["t_mark"] = p.m, t
            if stalled:
                if star.get("lane_i", 0) + 1 < len(DUAL_PLOW_LANES):
                    star["lane_i"] += 1
                    star["m_mark"] = None
                    w["log"].append(f"DUAL RING: lane {DUAL_PLOW_LANES[star['lane_i'] - 1]:.2f} swept (C {100.0 * ratio:.0f} %) "
                                    f"-- plowing lane {DUAL_PLOW_LANES[star['lane_i']]:.2f}")
                    _dual_goto(w, star, DUAL_PLOW_LANES[star["lane_i"]])
                else:
                    done = ratio >= TRIM_HI + 0.5         # the last lane is swept: burn what C has (if anything)
        if done:
            w["log"].append(f"DUAL RING: plow done, C at {100.0 * ratio:.0f} % of its design mass (prograde "
                            f"{100.0 * pro:.0f} %) -- lifting it to the burn lane")
            _dual_stage(w, star, "lift")
    elif stage == "lift":
        if abs(a_now - DUAL_BURN_A) < DUAL_LIFT_TOL and abs(vr) < DUAL_CIRC_VR:
            if star.get("polar") and _plane_n(w, "C") is None:   # 2026-11-06 POLAR RING: into the plane before the burn
                star["swing_to"] = "burn"
                _dual_stage(w, star, "swing")
            else:
                _dual_stage(w, star, "burn")
        elif abs(rn - DUAL_BURN_A) > 3.0 * DUAL_LIFT_TOL and t - star.get("t_arrive", t) > 30.0:
            _dual_goto(w, star, DUAL_BURN_A)            # missed the lane: ride the ellipse once more
    elif stage in ("swing", "unswing"):
        # 2026-11-06 POLAR RING: SWING = at the NODE (C crosses the x axis, y changes sign) C's plane becomes POLAR_N and the
        # hold (_star_target) turns its velocity into it at constant speed; done when its orbit normal is within
        # POLAR_ALIGN of the plane -> the stage it was swung for (burn after the lift, keep on a rescue). UNSWING (leaving
        # the mode): the same turn back to retrograde-equatorial (plane POLAR_UNSWING, set by _mode_set), then the exit.
        n_t = POLAR_UNSWING if stage == "unswing" else _polar_n(w)   # (2026-11-21 POLAR SENSE: the mode's sense)
        if _plane_n(w, "C") is None:
            y_last = star.get("y_last")
            star["y_last"] = float(r[1])
            if y_last is not None and (y_last <= 0.0) != (float(r[1]) <= 0.0):
                _plane_set(w, "C", n_t)
                w["log"].append(f"POLAR RING: C at the node (x {r[0]:+.2f}) -- swinging its orbit into the polar plane "
                                f"({100.0 * ratio:.0f} % of its design mass; the turn ablates ~9 %)")
            return
        if _plane_align(_plane_n(w, "C"), r, v) > math.cos(POLAR_ALIGN) and abs(vr) < 3.0 * DUAL_CIRC_VR:
            if stage == "unswing":
                _plane_set(w, "C", None)
                star["stage"] = None
                ex = star.pop("exit_to", MODE_NORMAL)
                w["log"].append(f"POLAR RING: C is back in the ring plane, retrograde (Lz {float(_cross(r, v)[2]):+.3f}) -> {ex}")
                _mode_set(w, ex)
                return
            nxt = star.get("swing_to") or "burn"
            if w.get("polar_sense") is None:             # 2026-11-21 POLAR SENSE: no polar ring measured yet -> the sense
                w["polar_sense"] = 1 if float(_cross(r, v) @ POLAR_N) >= 0.0 else -1   # C flies after its swing
            w["log"].append(f"POLAR RING: C is in the polar plane (orbit a {a_now:.2f}, "
                            f"{100.0 * ratio:.0f} % of its design mass, {_polar_word(w)}) -- {nxt.upper()}")
            _dual_stage(w, star, nxt)
        elif t - star.get("t_stage", t) > 3.0 * DUAL_XFER_MAX:
            w["log"].append(f"POLAR RING: the {stage} is taking long (align {_plane_align(_plane_n(w, 'C'), r, v):.2f}, "
                            f"{t - star.get('t_stage', t):.0f} su) -- still turning")
            star["t_stage"] = t
    elif stage == "burn":
        off = abs(a_now - DUAL_BURN_A)
        if w.get("mode_trim") is None and ratio <= TRIM_HI:
            _dual_stage(w, star, "keep")
        elif off <= DUAL_BURN_DRIFT and not star.get("burn_hold") and off > DUAL_BURN_HOLD_HI:
            star["burn_hold"] = True                     # 2026-11-05 BURN HOLD: the team puts C back on the lane first
            star["n_hold"] = star.get("n_hold", 0) + 1
            if w.get("mode_trim") == "C":
                w["mode_trim"] = None
                w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
        elif star.get("burn_hold") and off < DUAL_BURN_HOLD_LO and abs(vr) < DUAL_CIRC_VR:
            star["burn_hold"] = False                    # back on the lane: the trim goes on (_mode_upkeep)
        elif off > DUAL_BURN_DRIFT:                          # the trim walked C off the lane: pause it, re-lift
            if w.get("mode_trim") == "C":
                w["mode_trim"] = None
                w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"DUAL RING: burn paused at {100.0 * ratio:.0f} % -- C drifted to a {a_now:.2f}, re-lifting")
            star["burn_hold"] = False
            _dual_stage(w, star, "lift")
    elif stage == "keep":
        pass                                             # 2026-11-05 (user): no automatic re-plow -- C orbits retrograde
                                                         # on its old orbit (the held lane) until the mode is left
        # 2026-11-05 KEEP TRIM: C off its hold (orbit size OR shape: an eccentric C dips into the prograde ring and sweeps
        # it up -- sanity run: 125 -> 1023 % while the team trimmed B) -> every upkeep trim stops and the team holds C
        # (hysteresis on the hold's velocity error, as the retro feed's DUAL_FEED_C_HI / _LO)
        n_hold = float(np.linalg.norm(_star_need(w)[0]))
        if not star.get("burn_hold") and n_hold > DUAL_FEED_C_HI and (w.get("feed") or {}).get("retro") is None:
            star["burn_hold"] = True
            star["n_hold"] = star.get("n_hold", 0) + 1
            if w.get("mode_trim") is not None:
                w["mode_trim"] = None
                w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
        elif star.get("burn_hold") and n_hold < DUAL_FEED_C_LO:
            star["burn_hold"] = False


def _retro_set(w):
    """The moons flown RETROGRADE on purpose (w["retro"]: None, one name, or a list -- 2026-10-28 SWAP SHOE)."""
    r = w.get("retro")
    return set() if not r else {r} if isinstance(r, str) else set(r)


def size_err(w, nm):
    """|a - a_target| / a_target (the pair's dance depends on its distances to a fraction of a percent)."""
    a, _ = _orbit_a(w, nm)
    return abs(a / target_a(w, nm) - 1.0)


# ---- STAGE 1, SHAPE: the orbit's size, roundness and tilt back to home (orbit elements; same as STEP 2 BUILT)

def _is_retro(w, m_self):
    """Is the moon with this (current) mass the one the star sling caught RETROGRADE? Identity by NAME (2026-10-28:
    the old exact-mass match died at the first swept grain, so the team fought the retrograde C mid-sling and, on
    the switch to normal, reversed it by ablation at r 2.8 -> C left the system; phone loss window 04:12)."""
    return any(nm in w["ids"] and abs(_pp(w, nm).m - m_self) < 1e-12 for nm in _retro_set(w))


def orbit_err(w, x, v, m_self, a_home):
    """How far a body's ORBIT is from home, as a speed: D = v_home * sqrt((da/2a)^2 + (e/2)^2 + tilt^2) (the classic
    small-change costs: changing a by da costs v da/2a, removing eccentricity e ~ v e/2, a tilt i ~ v i). Built from
    the orbit's energy, eccentricity vector and angular momentum around the star -- quantities that stay put while a
    moon coasts, so the team never chases the natural swing of an eccentric orbit."""
    st = w["sim"].particles[0]
    xs, vs = _xv(st)
    mu = st.m + m_self
    r = x - xs
    u = v - vs
    rn = max(float(np.linalg.norm(r)), 1e-9)
    inv_a = 2.0 / rn - float(u @ u) / mu                 # 1 / semi-major axis (<= 0 when unbound: stays finite)
    term_a = 0.5 * (1.0 - inv_a * a_home)
    hv = _cross(r, u)
    hn = max(float(np.linalg.norm(hv)), 1e-12)
    ev = _cross(u, hv) / mu - r / rn
    term_e = 0.5 * float(np.linalg.norm(ev))
    sign = -1.0 if _is_retro(w, m_self) else 1.0
    n_pl = _plane_n_mass(w, m_self)                      # 2026-11-06 POLAR RING: the tilt against the moon's own plane
    term_i = math.sqrt(max(0.0, 2.0 * (1.0 - (sign * hv[2] if n_pl is None else float(hv @ n_pl)) / hn)))   # 0 at the target sense; 2 when backwards
    return math.sqrt(mu / a_home) * math.sqrt(term_a * term_a + term_e * term_e + term_i * term_i)


def _err_grad(w, x, v, m, ah):
    """orbit_err and its gradient over the velocity (central differences)."""
    D = orbit_err(w, x, v, m, ah)
    g = np.zeros(3)
    eps = 1e-5
    for k in range(3):
        dvk = np.zeros(3); dvk[k] = eps
        g[k] = (orbit_err(w, x, v + dvk, m, ah) - orbit_err(w, x, v - dvk, m, ah)) / (2.0 * eps)
    return D, g


def moon_dv(w, nm):
    """The push the moon needs, as a vector: length = orbit_err, direction = the steepest way down (minus the gradient
    of orbit_err over the moon's velocity). A small push within 90 deg of it always brings the orbit closer to home."""
    p = _pp(w, nm)
    x, v = _xv(p)
    D, g = _err_grad(w, x, v, p.m, target_a(w, nm))
    gn = float(np.linalg.norm(g))
    return -g / gn * D if gn > 0.0 else np.zeros(3)


def push_eff(w, nm):
    """How much orbit error one unit of push removes HERE (|gradient|), and the best value anywhere on the moon's
    current orbit (sampled around the two-body ellipse, refreshed every EFF_EVERY). Pushing where it pays is what
    real orbit corrections do (burn at the right point of the orbit); the team holds fire elsewhere."""
    p = _pp(w, nm)
    x, v = _xv(p)
    ah = target_a(w, nm)
    _, g = _err_grad(w, x, v, p.m, ah)
    now = float(np.linalg.norm(g))
    cache = w.setdefault("effmax", {})
    t = w["sim"].t
    if nm not in cache or t - cache[nm][0] > EFF_EVERY:
        st = w["sim"].particles[0]
        xs, vs = _xv(st)
        mu = st.m + p.m
        r, u = x - xs, v - vs
        hv = _cross(r, u)
        hn = float(np.linalg.norm(hv))
        ev = _cross(u, hv) / mu - r / max(float(np.linalg.norm(r)), 1e-9)
        e = float(np.linalg.norm(ev))
        best = now
        if hn > 1e-9:
            hh = hv / hn
            P = ev / e if e > 1e-6 else r / float(np.linalg.norm(r))
            Q = _cross(hh, P)
            pl = hn * hn / mu
            for f in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
                den = 1.0 + e * math.cos(f)
                if den < 0.05:
                    continue                         # unbound branch: the orbit never gets there
                rr = pl / den
                xo = xs + rr * (math.cos(f) * P + math.sin(f) * Q)
                vo = vs + math.sqrt(mu / pl) * (-math.sin(f) * P + (e + math.cos(f)) * Q)
                best = max(best, float(np.linalg.norm(_err_grad(w, xo, vo, p.m, ah)[1])))
        cache[nm] = (t, best)
    return now, max(cache[nm][1], now)


def best_push(w, nm, dirn, smax):
    """Along direction dirn: the speed change (0..smax) that brings the moon's orbit closest to home (a line search
    over orbit_err; how a ship sizes a nuke for the line it actually fires along)."""
    p = _pp(w, nm)
    x, v = _xv(p)
    ah = target_a(w, nm)
    ss = np.linspace(0.0, smax, 41)
    errs = [orbit_err(w, x, v + dirn * sv, p.m, ah) for sv in ss]
    i = int(np.argmin(errs))
    return float(ss[i]), errs[0], errs[i]


# ---- the job (scope.md 2026-10-22: orbit shape only)

def _rel(w, nm):
    """Position / velocity relative to the star."""
    st = w["sim"].particles[0]
    xs, vs = _xv(st)
    x, v = _xv(_pp(w, nm))
    return x - xs, v - vs


# ---- NASA-STYLE ORBIT FIX (2026-10-26, user: "do what nasa does ... math, not a second solar system simulation")
# The fix as burn POINTS, not a push every frame: (1) tilt -> one plane change at the node (the far one: slower there,
# cheaper); (2) size + roundness -> the cheaper two-burn apsis plan: at peri or apo "make this point an apsis whose
# other apsis is the home radius", then at the other end the same rule = circularise. Every frame the plan is solved
# again from the moon's REAL state (two-body math, closed form), so whatever the other moons / the ring did since the
# last burn is corrected at the next one -- the trajectory-correction part. Nothing is simulated ahead.

def _f_now(r, u, mu):
    """True anomaly now and the eccentricity vector (None for a near-circular orbit)."""
    rn = float(np.linalg.norm(r))
    hv = _cross(r, u)
    ev = _cross(u, hv) / mu - r / rn
    e = float(np.linalg.norm(ev))
    if e < 1e-6:
        return 0.0, None
    c = max(-1.0, min(1.0, float(ev @ r) / (e * rn)))
    f = math.acos(c)
    return (f if float(r @ u) >= 0.0 else 2.0 * math.pi - f), ev


def _t_to_f(a, e, f0, f1, mu):
    """Time from true anomaly f0 to f1 on a bound orbit (forward; Kepler's equation)."""
    def M(f):
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(f / 2.0), math.sqrt(1.0 + e) * math.cos(f / 2.0))
        return E - e * math.sin(E)
    n = math.sqrt(mu / a ** 3)
    return ((M(f1) - M(f0)) % (2.0 * math.pi)) / n


def _planned_fix(w, T):
    """-> (need, next, "now") for the planned orbit fix, or None to leave it to the greedy push.
    Every burn has the same target, the home orbit's rule: velocity IN THE RING PLANE, along the orbit, at the speed
    that makes the burn point an apsis whose other apsis is the home radius. Only WHERE it burns is chosen: (1) tilted
    -> the next node (one burn fixes tilt + shape: NASA's combined plane change); (2) in the plane -> the cheaper apsis,
    or right now when that costs at most GUIDE_NOW x the apsis burn; the second burn is then the other apsis, at home
    (= circularise). The burn vector at the point comes from two-body propagation (kepler.propagate: math, no second
    simulation), so the ships are in place before it starts; it fires only with both ships set."""
    p = _pp(w, T)
    r, u = _rel(w, T)
    mu = float(w["sim"].particles[0].m) + p.m
    rn = float(np.linalg.norm(r))
    R = target_a(w, T)
    sense = -1.0 if _is_retro(w, p.m) else 1.0
    hv = _cross(r, u)
    hn = float(np.linalg.norm(hv))
    inv_a = 2.0 / rn - float(u @ u) / mu
    if inv_a <= 0.0 or hn < 1e-12 or sense * hv[2] <= 0.0:
        return None                                      # unbound / flipped: the greedy push
    a = 1.0 / inv_a
    f, ev = _f_now(r, u, mu)
    e = 0.0 if ev is None else float(np.linalg.norm(ev))
    if e > GUIDE_E_MAX or a * (1.0 - e) < 0.5 * R:
        return None
    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    F2 = 2.0 * F_LASER                                   # two beams
    zh = np.array([0.0, 0.0, 1.0])
    g = w.setdefault("guide", {}).setdefault(T, {})
    tm = w["team"]
    done = 0.2 * D_SHAPE

    def need_at(rv, uv):
        """The home rule's velocity at (rv, uv) minus the velocity there."""
        rr = float(np.linalg.norm(rv))
        tq = _cross(zh, rv)
        tq = sense * tq / max(float(np.linalg.norm(tq)), 1e-12)
        return tq * math.sqrt(mu * max(2.0 / rr - 2.0 / (rr + R), 0.0)) - uv

    def ready(dirn):
        """Both ships on the burn side, inside the "now" beam rule: attitude first, then the burn (10-26 A/B: a burn
        opened before the ships were there delivered nothing)."""
        xT = np.array(p.xyz)
        dh = dirn / max(float(np.linalg.norm(dirn)), 1e-12)
        for sn in SHIPS:
            if sn not in w["ids"]:
                g["why"] = f"{sn} gone"
                return False
            d = xT - np.array(_pp(w, sn).xyz)
            dn = float(np.linalg.norm(d))
            if dn > 1.3 * D_STAND or float(d @ dh) < FIRE_COS_NOW * dn:
                g["why"] = (f"{sn} {dn:.2f} from the moon, "
                            f"{math.degrees(math.acos(max(-1.0, min(1.0, float(d @ dh) / max(dn, 1e-12))))):.0f} deg off the push")
                return False
        return True

    def close():
        if g.get("on"):
            dvd = (tm.get("J", 0.0) - g.get("J0", 0.0)) / p.m
            w["log"].append(f"GUIDANCE {T}: burn at {g['what']} done, delivered dv {dvd:.4f} of planned {g['dv0']:.4f} "
                            f"({w['sim'].t - g['t0']:.2f} su)")
            g.update(on=False, spent=True)               # one burn per pass; what is left is the next pass's

    def burn(pt, dt_to, what, rule=None):
        rule = rule or need_at
        now = w["sim"].t
        tb = now + dt_to if dt_to <= 0.5 * period else now - (period - dt_to)   # this pass: ahead or just behind
        if g.get("on"):
            tb = g["tb"]                                 # a running burn keeps its point (it relabels apsides itself)
        elif g.get("pt") != pt or abs(tb - g.get("tb", -1e9)) > 0.25 * period:   # a new point, or the next pass
            g.clear()
            g.update(pt=pt)
        if not g.get("on"):
            g["tb"] = tb
        need = rule(r, u)
        needn = float(np.linalg.norm(need))
        ahead = tb - now
        if ahead > 1e-6:                                 # the burn vector AT the point (two-body propagation)
            rb, ub = kepler.propagate(r, u, ahead, mu)
            nxt = rule(np.asarray(rb), np.asarray(ub))
        else:
            nxt = need
        H = g["half"] if g.get("on") else max(0.5 * needn * p.m / F2, 0.01 * period)
        if pt in ("here", "one"):
            H = max(H, 0.05 * period)                    # burn-now: the window waits for the ships
        # LATE START: ships still flying in (another job) may start up to GUIDE_LATE of an orbit after the point --
        # the rule holds anywhere, it only costs a little more off the apsis (10-26: C waited a whole orbit)
        late = H if g.get("on") else max(H, GUIDE_LATE * period)
        inwin = -H <= now - tb <= late if pt not in ("here", "one") else now - tb <= H
        if inwin and needn > done and not g.get("spent") and (g.get("on") or ready(need)):
            if not g.get("on"):
                g.update(on=True, half=H, dv0=needn, J0=tm.get("J", 0.0), t0=now, what=what)
                w["log"].append(f"GUIDANCE {T}: burn at {what} (r {rn:.3f}), planned dv {needn:.4f}")
            return need, need, "now"
        close()
        if not g.get("on") and not g.get("spent") and g.get("why") and now - tb > late:   # the window passed unfired
            w["log"].append(f"GUIDANCE {T}: burn at {what} skipped -- ships not set ({g['why']})")
            g["spent"] = True
        return np.zeros(3), nxt, "now"

    # 1. TILT: the angle between the orbit and the ring plane (in the target sense) -> the next node
    tilt = math.acos(max(-1.0, min(1.0, sense * hv[2] / hn)))
    if math.sqrt(mu / R) * tilt > GUIDE_TILT * D_SHAPE:
        nv = _cross(zh, hv)                              # towards the ascending node
        nn = float(np.linalg.norm(nv))
        if nn < 1e-12:
            return None
        ref = ev / e if ev is not None else r / rn
        best = None
        for sgn in (1.0, -1.0):
            dirn = sgn * nv / nn
            fn = math.atan2(float(_cross(ref, dirn) @ (hv / hn)), float(ref @ dirn)) % (2.0 * math.pi)
            if ev is not None:
                dt = (_t_to_f(a, e, f, fn, mu))
            else:
                dt = ((fn - math.atan2(float(_cross(ref, r / rn) @ (hv / hn)), float(ref @ (r / rn)))) % (2.0 * math.pi)) / (hn / (rn * rn))
            if best is None or dt < best[0]:
                best = (dt, sgn)
        return burn(f"node{int(best[1])}", best[0], "the node")

    # 2. IN THE PLANE: the cheaper apsis (or now), then the other apsis at home
    def cost(r1):
        """(first burn at apsis r1, its total with the circularisation at the home radius)"""
        v1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a))
        a2 = 0.5 * (r1 + R)
        d1 = abs(math.sqrt(mu * (2.0 / r1 - 1.0 / a2)) - v1)
        return d1, d1 + abs(math.sqrt(mu / R) - math.sqrt(mu * (2.0 / R - 1.0 / a2)))
    def one_burn(rv, uv):
        """SINGLE CORRECTION: the home SIZE right now (vis-viva for a = home), along the orbit in the ring plane; the
        roundness left over is |R - r| / R. Done in one burn when that lands inside the tolerance (NASA: one
        correction when it is enough)."""
        rr = float(np.linalg.norm(rv))
        tq = _cross(zh, rv)
        tq = sense * tq / max(float(np.linalg.norm(tq)), 1e-12)
        return tq * math.sqrt(mu * max(2.0 / rr - 1.0 / R, 0.0)) - uv
    used = w.setdefault("guide_here", {})
    if g.get("pt") == "one" and g.get("on"):
        return burn("one", 0.0, "its position (one burn)", one_burn)
    xa, va = _xv(p)
    one = one_burn(r, u)
    if (used.get(T) != tm.get("t0") and orbit_err(w, xa, va + one, p.m, R) < 0.7 * D_SHAPE
            and float(np.linalg.norm(one)) > done):
        if g.get("pt") != "one":
            used[T] = tm.get("t0")
        return burn("one", 0.0, "its position (one burn)", one_burn)
    if ev is None or e < 1e-3:                           # ~circular, wrong size: any point is an apsis
        return burn("here", 0.0, "its position")
    rp, ra = a * (1.0 - e), a * (1.0 + e)
    (dp, cp), (da, ca) = cost(rp), cost(ra)
    if dp < done:
        apo = True                                       # the periapsis is already right: circularise at the apoapsis
    elif da < done:
        apo = False
    elif g.get("pt") in ("peri", "apo"):                 # hysteresis: keep the chosen point unless the other is clearly
        apo = (ca < 0.9 * cp) if g["pt"] == "peri" else not (cp < 0.9 * ca)   # cheaper
    else:
        apo = ca < cp
    d1 = da if apo else dp
    now_dv = float(np.linalg.norm(need_at(r, u)))
    if g.get("pt") == "here" and g.get("on"):
        return burn("here", 0.0, "its position")
    # ONE burn-now per job (incl. the single correction): after it, only the planned points (10-26: tiny re-burns)
    if used.get(T) != tm.get("t0") and d1 >= done and done <= now_dv <= GUIDE_NOW * d1:   # (10-26: tiny re-burns)
        if g.get("pt") != "here":
            used[T] = tm.get("t0")
        return burn("here", 0.0, "its position")       # waiting is not worth it
    return burn("apo" if apo else "peri", _t_to_f(a, e, f, math.pi if apo else 0.0, mu),
                "apoapsis" if apo else "periapsis")


# ---- Q-LAW (2026-10-26, user: "start with the q-law port"; scope "Q-LAW PORT")
# Petropoulos' Q-law, the standard feedback guidance for weak continuous thrust (ion engines; here: the lasers), ported
# from pyqlaw (github.com/Yuricst/pyqlaw, MIT, Yuri Shimane), Keplerian form, as plain numpy. Q = how long the closing
# of each element gap takes at the best possible rate, summed; the push is the steepest way down in Q through the Gauss
# equations; the team coasts where a push removes little Q compared with the rest of the orbit (effectivity).

def _ql_elements(r, u, mu, sense):
    """(a, e, i, theta, u_lat, omega, h, p, rn) with i measured from the ring plane in the target sense."""
    rn = float(np.linalg.norm(r))
    hv = _cross(r, u)
    hn = float(np.linalg.norm(hv))
    a = 1.0 / (2.0 / rn - float(u @ u) / mu)
    ev = _cross(u, hv) / mu - r / rn
    e = float(np.linalg.norm(ev))
    i = math.acos(max(-1.0, min(1.0, sense * hv[2] / hn)))
    nv = _cross(np.array([0.0, 0.0, 1.0]) * sense, hv)  # ascending node (in the target sense)
    nn = float(np.linalg.norm(nv))
    hh = hv / hn
    ref = nv / nn if nn > 1e-12 else np.array([1.0, 0.0, 0.0])
    u_lat = math.atan2(float(_cross(ref, r / rn) @ hh), float(ref @ (r / rn)))          # argument of latitude
    if e > 1e-9:
        th = math.atan2(float(_cross(ev / e, r / rn) @ hh), float(ev / e @ (r / rn)))   # true anomaly
        om = math.atan2(float(_cross(ref, ev / e) @ hh), float(ref @ (ev / e)))         # argument of periapsis
    else:
        th, om = u_lat, 0.0
    return a, e, i, th, u_lat, om, hn, hn * hn / mu, rn


def _ql_Q(a, e, i, om, aT, mu, f, rpmin):
    """pyqlaw's Keplerian quotient Q over (a, e, i) with targets (aT, 0, 0)."""
    e = max(e, 1e-6)
    p = a * (1.0 - e * e)
    h = math.sqrt(max(a * mu * (1.0 - e * e), 1e-30))
    adot = 2.0 * f * math.sqrt(a ** 3 * (1.0 + e) / (mu * (1.0 - e)))
    edot = 2.0 * p * f / h
    idot = p * f / (h * (math.sqrt(max(1.0 - e * e * math.sin(om) ** 2, 1e-12)) - e * abs(math.cos(om))))
    sa = (1.0 + ((a - aT) / (QL_M * aT)) ** QL_N) ** (1.0 / QL_R)
    P = math.exp(QL_K * (1.0 - a * (1.0 - e) / rpmin))
    return (1.0 + QL_WP * P) * (QL_W[0] * sa * ((a - aT) / adot) ** 2 + QL_W[1] * (e / edot) ** 2
                                + QL_W[2] * (i / idot) ** 2)


def _ql_D(a, e, i, th, u_lat, om, h, p, aT, mu, f, rpmin):
    """dQ/d(a, e, i) through the Gauss equations: the RTN vector whose negative is the push direction."""
    oe = [a, e, i]
    g = []
    for k in range(3):                                   # central differences on Q (pyqlaw: symbolic diff)
        d = 1e-6 * max(abs(oe[k]), 1e-3)
        up, dn = list(oe), list(oe)
        up[k] += d
        dn[k] -= d
        g.append((_ql_Q(*up, om, aT, mu, f, rpmin) - _ql_Q(*dn, om, aT, mu, f, rpmin)) / (2.0 * d))
    r = p / (1.0 + e * math.cos(th))
    st, ct = math.sin(th), math.cos(th)
    psi = np.array([[2.0 * a * a / h * e * st, 2.0 * a * a / h * p / r, 0.0],              # da / (f_r, f_t, f_h)
                    [p / h * st, ((p + r) * ct + r * e) / h, 0.0],                          # de
                    [0.0, 0.0, r * math.cos(u_lat) / h]])                                   # di
    return np.array(g) @ psi


def _ql_fix(w, T):
    """-> (need, next, "now") from the Q-law, or None to leave it to the greedy push."""
    p = _pp(w, T)
    r, u = _rel(w, T)
    mu = float(w["sim"].particles[0].m) + p.m
    sense = -1.0 if _is_retro(w, p.m) else 1.0
    if 2.0 / float(np.linalg.norm(r)) - float(u @ u) / mu <= 0.0:
        return None                                      # unbound: the greedy push
    a, e, i, th, u_lat, om, h, pl, rn = _ql_elements(r, u, mu, sense)
    if e > GUIDE_E_MAX or i > 0.5 * math.pi:
        return None
    aT = target_a(w, T)
    f = 2.0 * F_LASER / p.m                              # two beams' acceleration on this moon
    rpmin = QL_RPMIN * aT
    D = _ql_D(a, e, i, th, u_lat, om, h, pl, aT, mu, f, rpmin)
    Dn = float(np.linalg.norm(D))
    if Dn <= 0.0 or not math.isfinite(Dn):
        return None
    Rh = r / rn
    Nh = _cross(r, u) / h
    Th = _cross(Nh, Rh)
    dirn = -(D[0] * Rh + D[1] * Th + D[2] * Nh) / Dn     # the push: steepest descent of Q
    # EFFECTIVITY: Qdot here vs the best / worst place on this orbit (sampled; cached like push_eff)
    qd_now = -f * Dn
    cache = w.setdefault("ql_eff", {})
    t = w["sim"].t
    if T not in cache or t - cache[T][0] > EFF_EVERY:
        qs = []
        for thk in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
            ul = thk + om
            Dk = _ql_D(a, e, i, thk, ul, om, h, pl, aT, mu, f, rpmin)
            qs.append(-f * float(np.linalg.norm(Dk)))
        cache[T] = (t, min(qs), max(qs))
    qmin, qmax = min(cache[T][1], qd_now), max(cache[T][2], qd_now)
    eta_r = (qd_now - qmax) / (qmin - qmax) if qmin < qmax else 1.0
    x, v = _xv(p)
    size = orbit_err(w, x, v, p.m, aT)                   # how much push is still wanted (speed units)
    if eta_r < QL_ETA_R:
        return np.zeros(3), dirn, "now"                  # coast: the ships wait on the push side
    return dirn * size, dirn * size, "now"



PLUME_ESC_K = 2.5         # plume speed scale >= this x the moon's surface escape speed (13:30, see ablate())
PLUME_COS = 0.5           # PLUME AIM (2026-10-28 RING RETURN): the hit point's normal stays within 60 deg of the direction to
                          # the ship (the beam lands on the facing side; closer to the limb is a graze)


def _plume_fate(w, T, d, ej):
    """Two-body score of a plume direction d (unit, star frame) at speed scale ej: the weighted share of the plume's speed
    quantiles whose orbit round the star is bound, clears the sublimation radius and stays inside R_EXIT; x1.5 when
    its size lands inside the ring (RING_VISC_TAU settles it there). C at 0.1: backward 1.25 vs radial 1.0; B at 0.27
    (2.5 x its escape speed): backward 0.65 (the tail dips into the star) vs radial 1.2."""
    r, v = _rel(w, T)
    mu = float(w["sim"].particles[0].m)
    score = 0.0
    for k, wt in ((0.5, 0.4), (1.0, 0.4), (2.5, 0.2)):
        V = v + d * (k * ej)
        E = 0.5 * float(V @ V) - mu / max(float(np.linalg.norm(r)), 1e-9)
        if E >= 0.0:
            continue
        a = -mu / (2.0 * E)
        L2 = float(_cross(r, V) @ _cross(r, V))
        e = math.sqrt(max(1.0 - L2 / (mu * a), 0.0))
        if a * (1.0 - e) > R_SUB0 and a * (1.0 + e) < R_EXIT:
            score += wt * (1.5 if R_IN <= a <= R_OUT else 1.0)   # stays; a settle radius inside the ring counts half more
    return score


def _plume_hit(w, T, x):
    """PLUME AIM (2026-10-28 RING RETURN, scope.md): the point on T's surface the beam should hit so that the vapour plume
    (it leaves along the surface normal there, the trim rule since 10-26) flies the way that keeps the debris in the
    system: BACKWARDS along T's motion when that drops it into the ring (C: a slow plume lowers the periapsis into the
    band, RING_VISC_TAU settles it), RADIAL when a backward plume would fall into the star (the pair at 1.45: its
    plume must leave above B's escape speed 0.108, and that much against the orbit dips below the sublimation radius;
    13:30, the farm's first ring-return hour). Chosen per push by _plume_fate; backward wins ties (neat). The push
    itself stays along the beam (declared exchange rate). Clamped to PLUME_COS of the direction toward the ship.
    Returns (hit point, surface normal there)."""
    p = _pp(w, T)
    xT = np.array(p.xyz)
    to_s = x - xT
    to_s /= max(float(np.linalg.norm(to_s)), 1e-9)
    r, v = _rel(w, T)
    hv = _cross(r, v)
    hn, rn = float(np.linalg.norm(hv)), float(np.linalg.norm(r))
    if hn > 1e-12 and rn > 1e-9:
        rh = r / rn
        back = -_cross(hv / hn, rh)                      # backwards along T's motion
        ej = max(EJ_SPEED, PLUME_ESC_K * math.sqrt(2.0 * p.m / max(p.r, 1e-6)))
        cands = [(back, 0.05), (rh, 0.0), (-rh, 0.0)]
        want = max(cands, key=lambda c: _plume_fate(w, T, c[0], ej) + c[1]
                   + 0.01 * float(c[0] @ to_s))[0]      # ... then the one nearest the ship's side (radial: mirrored recoil)
    else:
        want = to_s
    c = float(want @ to_s)
    if c < PLUME_COS:                                    # outside the facing cone: the nearest normal on the cone's edge
        perp = want - c * to_s
        pn = float(np.linalg.norm(perp))
        n = to_s if pn < 1e-9 else PLUME_COS * to_s + math.sqrt(1.0 - PLUME_COS ** 2) * perp / pn
    else:
        n = want
    return xT + p.r * n, n


def _c_trim_phis(w):
    """2026-11-05: the trim stations of C's DUAL RING trims -- BURN: ahead / behind (DUAL_BURN_PHI); KEEP TRIM: ahead /
    behind just inside C (DUAL_KEEP_PHI). None otherwise."""
    st = w.get("star") or {}
    if w.get("mode") not in DUAL_KINDS or "C" not in w["ids"]:
        return None
    return DUAL_BURN_PHI if st.get("stage") == "burn" else DUAL_KEEP_PHI if st.get("stage") == "keep" else None


def _burn_trim(w, T):
    """2026-11-05 BURN SERVO (scope.md): in DUAL RING's BURN (and KEEP TRIM) the C trim uses _c_trim_phis stations and a
    servoed beam share instead of TRIM_P's. -> ship 0's share, or None (not such a trim)."""
    if T != "C" or _c_trim_phis(w) is None:
        return None
    p = _pp(w, "C")
    n = _star_need(w)[0]                                 # the hold's velocity error (lane DUAL_BURN_A)
    d0 = -_trim_param(w, T, 0, phis=_c_trim_phis(w))[0]  # ship 0's beam direction (ship -> moon)
    d0 = d0 / max(float(np.linalg.norm(d0)), 1e-12)
    full = 2.0 * F_LASER * DUAL_BURN_POWER * TRIM_RECOIL / max(p.m, 1e-12)   # net dv per su at share 1 vs 0
    x = float(n @ d0) / DUAL_BURN_TAU / max(full, 1e-12)  # = 2 share - 1
    return 0.5 + 0.5 * max(-2.0 * DUAL_BURN_SHR, min(2.0 * DUAL_BURN_SHR, x))


def _trim_param(w, T, i, phis=None):
    """TRIM DRILL geometry for ship i: (station offset from the moon, aim point on its disk). Frame: R radial out (in
    the ring plane), N the ring normal, A = N x R along the orbit."""
    xT = np.array(_pp(w, T).xyz)
    r = xT - np.array(w["sim"].particles[0].xyz)
    n_pl = _plane_n(w, T)                                # 2026-11-06 POLAR RING: the stations in the moon's own plane
    Nh = np.array([0.0, 0.0, 1.0]) if n_pl is None else n_pl
    Rh = np.array([r[0], r[1], 0.0]) if n_pl is None else r - Nh * float(r @ Nh)
    Rh /= max(float(np.linalg.norm(Rh)), 1e-12)
    Ah = _cross(Nh, Rh)
    ph, th = math.radians((phis or TRIM_P["phi"])[i]), math.radians(TRIM_P["theta"][i])   # (phis: 2026-11-05 burn / keep trim)
    d = math.cos(th) * (math.cos(ph) * Rh + math.sin(ph) * Ah) + math.sin(th) * Nh
    rel = d * D_STAND * TRIM_P["dist"][i]
    los = -d                                             # ship -> moon
    e1 = _cross(los, Nh)
    if float(np.linalg.norm(e1)) < 0.2:
        e1 = _cross(los, Ah)
    e1 /= float(np.linalg.norm(e1))
    e2 = _cross(e1, los)
    off = TRIM_P["ox"][i] * e1 + TRIM_P["oy"][i] * e2
    on = float(np.linalg.norm(off))
    if on > 0.95:
        off *= 0.95 / on                                 # stay on the disk (a graze hits nothing)
    return rel, xT + _pp(w, T).r * off

def team_need(w, T):
    """The push moon T needs RIGHT NOW (vector), the direction to get ready for next, and how the burn is gated
    ("eff": only where a push pays; "now": burn at once). Orbit shape (size / roundness / tilt) toward its target;
    then a fine size trim (the pair's dance needs its distances to ~0.2 %)."""
    if w.get("mode") in STAR_KINDS and T == "C" and w.get("refill_catch") != "C":   # (2026-11-05: a refilled C is
        return _star_need(w)                                                          # caught first)
    fds = w.get("feed") or {}                            # 2026-11-05 SCOOP (scope.md): F's drop to the retro ring lane
    if T == FEED_SLOT and fds.get("retro") and fds.get("phase") in ("sweep", "drop") and T in w["ids"]:
        return _scoop_drop_need(w, fds)                  # (sweep: the hold on the sweep lane)
    if T == w.get("refill_catch") and T in w["ids"]:     # APOCENTER CATCH (2026-10-24): coast up, one burn at the top
        r, v = _rel(w, T)
        rn = float(np.linalg.norm(r))
        hv = _cross(r, v)
        th = _cross(hv / max(float(np.linalg.norm(hv)), 1e-12), r / max(rn, 1e-9))
        home = w["home"].get(T, rn)
        if float(r @ v) > 0.0 and rn < 0.97 * home:
            return np.zeros(3), th, "now"                # rising: no push (the ships take the side behind it)
        if T == FEED_SLOT and (w.get("feed") or {}).get("retro") and rn < 0.9 * home:
            return np.zeros(3), th, "now"                # 2026-11-05 RETRO FEED: missed the top (the team was on C's
                                                         # hold) -> the next apocenter, never a catch in the A/B lanes
        n_pl = _plane_n(w, T)                            # 2026-11-06 POLAR RING: the catch in the moon's own plane
        if n_pl is None:
            thp = np.array([-r[1], r[0], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9) * (1.0 if hv[2] >= 0.0 else -1.0)
        else:
            thp = _plane_tangent(n_pl, r) * (1.0 if float(hv @ n_pl) >= 0.0 else -1.0)
        need = thp * math.sqrt(float(w["sim"].particles[0].m) / rn) - v     # circular IN THE RING PLANE
        if float(np.linalg.norm(need)) < 0.02:           # caught: the normal team trims the rest (eff-gated)
            w["refill_catch"] = None
            w["log"].append(f"REFILL: catch complete -- {T} caught at the top of its transfer orbit (r {rn:.2f})")
            return moon_dv(w, T), moon_dv(w, T), "eff"
        return need, need, "now"
    fd = w.get("feed")
    if fd and fd.get("phase") == "flip" and T == fd.get("imp"):
        return _feed_need(w, T)
    p = _pp(w, T)
    mu = w["sim"].particles[0].m + p.m
    dv = moon_dv(w, T)
    if float(np.linalg.norm(dv)) > D_SHAPE:
        if GUIDANCE == "planned" and w["team"].get("cls") != "danger":
            plan = _planned_fix(w, T)
            if plan is not None:
                return plan
        if GUIDANCE == "qlaw" and w["team"].get("cls") != "danger":
            plan = _ql_fix(w, T)
            if plan is not None:
                return plan
        return dv, dv, "eff"
    r, v = _rel(w, T)
    rn = float(np.linalg.norm(r))
    rh = np.array([r[0], r[1], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9)
    th = np.array([-rh[1], rh[0], 0.0])
    if size_err(w, T) >= SIZE_TOL:
        vsz = th * math.sqrt(mu * max(2.0 / rn - 1.0 / target_a(w, T), 0.0)) - v
        return vsz, vsz, "now"
    return np.zeros(3), th, "now"


def _sky_frac(R, d):
    """Fraction of a blast's sky covered by a sphere of radius R at distance d (1/2 at contact)."""
    if d <= R:
        return 0.5
    return 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - (R / d) ** 2)))


def light_push(w, nm, J, heat=1.0, recoil=1.0):
    """LASER (user 2026-10-21: "stop the lasers burning down the moons"): the beam pushes with LIGHT (radiation
    pressure). Momentum J onto the moon, no mass lost, no ejecta, a little heat. Real light pressure is far weaker;
    F_LASER is a declared strength. `heat` scales the thermal book only (STAR_SLING uses a gentler value on C)."""
    p = _pp(w, nm)
    Jm = float(np.linalg.norm(J))
    if Jm <= 0.0:
        return 0.0, 0.0
    dv = J * recoil / p.m
    p.vx += float(dv[0]); p.vy += float(dv[1]); p.vz += float(dv[2])
    w["heat"][nm] = w["heat"].get(nm, 0.0) + heat * HEAT_FRAC * 0.5 * Jm * V_EJ / (HEAT_C * p.m)
    return Jm, 0.0


LASER_ABL = 0.3           # 2026-10-24 (user): share of every LASER push paid by a vapour jet (mass off, as ablate()); rest = light


def laser_push(w, nm, J, heat=1.0, recoil=1.0, spray=-1.0, jet=None, cone=None):
    """LASER (2026-10-24, scope.md): LASER_ABL of the push is a vapour jet off the lit side (ablate(): mass, radius,
    ring grains), the rest is light (light_push). -> (|J|, mass lost). recoil < 1 / jet / cone = a V trim (2026-10-26)."""
    Ja, dma = ablate(w, nm, LASER_ABL * J, recoil, spray, jet, cone)
    if nm not in w["ids"]:
        return Ja, dma
    Jl, _ = light_push(w, nm, (1.0 - LASER_ABL) * J, heat, recoil)
    return Ja + Jl, dma


def ablate(w, nm, J, recoil=1.0, spray=-1.0, jet=None, cone=None):
    """THE PUSH RULE (laser and nuke alike): impulse J (vector) on body nm, paid with mass |J| / V_EJ blasted off the
    side facing the source. Moon momentum + J; radius shrinks with mass; HEAT_FRAC of the ejecta energy heats it;
    the lost mass is queued as ejecta grains."""
    p = _pp(w, nm)
    Jm = float(np.linalg.norm(J))
    if Jm <= 0.0:
        return 0.0, 0.0
    dm = Jm / V_EJ
    if dm > 0.9 * p.m:                          # cannot blast off more than the body has
        dm = 0.9 * p.m
        J = J * (dm * V_EJ / Jm)
        Jm = dm * V_EJ
    m0 = p.m
    m1 = m0 - dm
    dv = J * recoil / m1                                 # recoil < 1: a V trim (the ejecta's real momentum)
    p.vx += float(dv[0]); p.vy += float(dv[1]); p.vz += float(dv[2])
    p.m = m1
    p.r = p.r * (m1 / m0) ** (1.0 / 3.0)
    w["heat"][nm] = w["heat"].get(nm, 0.0) + HEAT_FRAC * 0.5 * Jm * V_EJ / (HEAT_C * m1)
    n = dm / GRAIN_MASS + w["carry"].get(nm, 0.0)
    ni = int(n)
    w["carry"][nm] = n - ni
    if ni > 0:
        x, v = _xv(p)
        ejd = np.asarray(jet, dtype=float) if jet is not None else spray * J / Jm   # jet = the HIT POINT's normal (V trims, 2026-10-26: the plume follows the surface, not the beam)
        cs = EJ_COS if cone is None else cone                 # cone = a tighter plume (V trims: a jet along the disk, 2026-10-26)
        ej = max(EJ_SPEED, PLUME_ESC_K * math.sqrt(2.0 * p.m / max(p.r, 1e-6)))   # 2026-10-28 13:30: a plume slower than
                          # the moon's own escape speed falls back on it (B: 0.108; at 0.1 two thirds did -> every trim
                          # timed out on the farm, B 173 %, C 372 %): the scale stays above it (fall-back ~ exp(-K) = 8 %)
        w["emit"].append((x, v, ejd, p.r, ni, cs, ej / (0.5 * (1.0 + cs)), _tag(nm)))
    w["dm_total"] += dm
    w["ring_mass"] += dm
    return Jm, dm


def shatter(w, nm, J, e_spec):
    """SHATTER RULE: the blast gave body nm more than Q_STAR per unit mass -> it breaks apart. It leaves REBOUND; ALL its
    mass becomes grains around its post-blast velocity, thrown in all directions with the surplus energy."""
    w["demo_ok_t"] = w["sim"].t + DEMO_COOL            # 2026-10-24: the next demolition waits DEMO_COOL
    p = _pp(w, nm)
    m = p.m
    x, v = _xv(p)
    v1 = v + J / m
    n = int(m / GRAIN_MASS)
    vf = math.sqrt(2.0 * max(e_spec - Q_STAR, 1e-6))
    Jn = float(np.linalg.norm(J))
    w["emit"].append((x, v1, J / max(Jn, 1e-30), p.r, n, -1.0, vf, _tag(nm)))
    w["sim"].remove(w["ids"].index(nm))
    w["ids"].remove(nm)
    w["heat"].pop(nm, None)
    w["dm_total"] += m
    w["ring_mass"] += m
    w["n_shatter"] = w.get("n_shatter", 0) + 1
    w["flash"].append((x, w["sim"].t, 3.0 * J_NUKE_MAX))
    w["flash"] = w["flash"][-4:]
    w["log"].append(f"SHATTERED: {nm} ({m / w['mass0'].get(nm, m) * 100:.0f} % of its start mass) took {e_spec:.2f} per "
                    f"unit mass > strength {Q_STAR} -> {n} grains, fragments fly at ~{vf:.2f}")
    for dn, dk in w["nukes"].items():                # DEFLECTOR (2026-11-02): arm it for the next frame
        if dk.get("deflect") and dk.get("target") == nm and dk.get("go") is None:
            dk.update(go=w["sim"].t, dv=DEFLECT_K * (Jn / m + vf), R=DEFLECT_R * p.r)


def detonate(w, nm, pos, why):
    """A nuke goes off at pos: every moon is pushed by yield x its sky fraction, away from the blast (ablation)."""
    nk = w["nukes"].pop(nm, None)
    sim = w["sim"]
    if nm in w["ids"]:
        sim.remove(w["ids"].index(nm))
        w["ids"].remove(nm)
    if nk is None:
        return
    hits = []
    if nk.get("Jset") and nk.get("target") in w["ids"]:  # SMART FUSE (2026-10-24 feed): the yield is dialled at the
        pT = _pp(w, nk["target"])                        # blast for the push it was launched for, at the real distance
        dT = float(np.linalg.norm(np.array(pT.xyz) - np.array(pos, dtype=float)))
        if dT <= pT.r + FUSE_NEAR:                       # only a blast AT the target is dialled (a miss keeps its yield)
            nk["Jfull"] = nk["Jset"] / max(_sky_frac(pT.r, dT), 1e-6)
    # STAR SHADOW start point: a blast touching the star radiates from just above its surface
    sc = np.array(sim.particles[0].xyz)
    p0 = np.array(pos, dtype=float)
    rr = p0 - sc
    rn = float(np.linalg.norm(rr))
    if rn < sim.particles[0].r + 0.005:
        p0 = sc + rr / max(rn, 1e-9) * (sim.particles[0].r + 0.005)
    for bn, c, r, m, _, _ in bodies(w)[1:]:
        d = c - pos
        dist = float(np.linalg.norm(d))
        if _star_blocks(w, p0, c):
            continue                                     # STAR SHADOW (2026-10-22): the star is in the way
        J = nk["Jfull"] * _sky_frac(r, dist)
        if J > 1e-12:
            e_spec = 0.5 * J * V_EJ / m
            if e_spec > Q_STAR:
                shatter(w, bn, d / max(dist, 1e-9) * J, e_spec)
                hits.append(f"{bn} SHATTERED")
                continue
            Jm, dm = ablate(w, bn, d / max(dist, 1e-9) * J)
            hits.append(f"{bn} dv {Jm / _pp(w, bn).m:.3f} (mass -{dm / (_pp(w, bn).m + dm) * 100:.1f} %, "
                        f"{dist - r:.3f} off its surface)")
            if bn == w["team"]["target"]:
                w["team"]["J"] += Jm; w["team"]["dm"] += dm
    if nk.get("star_push"):
        st = sim.particles[0]
        dd = np.array(st.xyz) - np.array(pos)
        dist = float(np.linalg.norm(dd))
        if dist <= st.r + FUSE + 0.12:
            Jm, dm = star_push(w, dd / max(dist, 1e-9) * nk["Jfull"] * _sky_frac(st.r, dist))
            hd = w.get("herd")
            if hd:
                hd["J"] += Jm; hd["dm"] += dm
            hits.append(f"STAR PUSH dv {Jm / st.m:.4f} (star mass -{dm / (st.m + dm) * 100:.3f} %)")
        else:
            hits.append("STAR PUSH MISS (blast not at the star)")
    if nk.get("star_lift"):
        st = sim.particles[0]
        dist = float(np.linalg.norm(np.array(pos) - np.array(st.xyz)))
        if dist <= st.r + FUSE + 0.12:
            slot = lift_star(w, nk.get("slot"), pos)
            hits.append(f"STAR LIFT -> {slot}" if slot else "STAR LIFT failed (no free slot)")
        else:
            hits.append("STAR LIFT MISS (blast not at the star)")
    if nk.get("deflect") and nk.get("dv"):            # DEFLECTOR: the blast wave on the fresh cloud's grains
        w["grain_blast"] = (np.array(pos, dtype=float), float(nk["dv"]), float(nk["R"]))
        hits.append(f"BLAST WAVE on the debris (dv {nk['dv']:.3f}, radius {nk['R']:.3f})")
    w["flash"].append((np.array(pos, dtype=float), sim.t, nk["Jfull"]))
    w["flash"] = w["flash"][-4:]
    w["n_det"] += 1
    if not hits or why.startswith("timer"):
        w["n_miss"] += 1
    w["log"].append(f"NUKE {nm} {why}: " + ("; ".join(hits) if hits else "nothing near -- MISS"))


def wreck(w, sn, other):
    """TOY RULE 2: a ship that touches a moon / the star is gone; a new one starts on the park orbit later."""
    sim = w["sim"]
    if sn not in w["ids"]:
        return
    p = _pp(w, sn)
    w["flash"].append((np.array(p.xyz), sim.t, 2e-7))
    w["flash"] = w["flash"][-4:]
    sim.remove(w["ids"].index(sn))
    w["ids"].remove(sn)
    s = w["ships"][sn]
    s.update(laser=False, beam=None, a=np.zeros(3), dead_until=sim.t + SHIP_REBUILD)
    w["n_wreck"] += 1
    w["log"].append(f"WRECK {sn} hit {other} (toy rule 2: a new one in {SHIP_REBUILD:.0f} sim units)")


def _spring_accel(w, x, v, S, vS, aS, T):
    """The hand-written flight: fly to the station S (riding with the moon), round the star / the moon if in the way."""
    P, via = _route(w, x, S)
    fd = w.get("feed") or {}
    if fd.get("style") == "plunge" and T == fd.get("imp") and fd.get("sub") in ("plunge", "oberth", "guide"):
        P, via = S, True                               # PLUNGE: ride the moon past the star (no routing round it)
        a = (vS + _clip(K_POS * (S - x), V_CLOSE) - v) / TAU_V + (aS - grav(w, x))
        return _clip(a, A_SHIP)
    if not via:                                        # switching sides of the moon: go round it, not into it
        S, _ = _route_round(x, S, np.array(_pp(w, T).xyz), _pp(w, T).r + AVOID + 0.06)
    if via:                                            # going round the star first
        a = (_clip(K_POS * (P - x), V_CLOSE) - v) / TAU_V
    else:                                              # ride with the moon toward the station (or the waypoint)
        a = (vS + _clip(K_POS * (S - x), V_CLOSE) - v) / TAU_V + (aS - grav(w, x))
    return _clip(a, A_SHIP)


def _clip(v, lim):
    n = float(np.linalg.norm(v))
    return v * (lim / n) if n > lim else v


def _avoid(w, x, v=None):
    """Steer clear of every body: a radial push near its surface, and (looking ahead 0.6 sim units along the ship's
    motion relative to the body) a full-thrust sidestep when the straight path would hit it."""
    a = np.zeros(3)
    sim = w["sim"]
    for nm, c, r, m, _, k in bodies(w):
        d = x - c
        dist = float(np.linalg.norm(d))
        mg = AVOID_STAR if nm == "star" else AVOID
        if dist < r + mg:
            a += 2.0 * A_SHIP * (1.0 - max(dist - r, 0.0) / mg) * d / max(dist, 1e-9)
        if v is None or nm == "star":
            continue
        u = v - np.array(sim.particles[k].vxyz)
        uu = float(u @ u)
        if uu < 1e-12:
            continue
        tca = -float(d @ u) / uu
        if 0.0 < tca < 0.6:
            miss = d + u * tca
            mn = float(np.linalg.norm(miss))
            if mn < r + mg:
                side = miss / mn if mn > 1e-6 else _cross(u, [0.0, 0.0, 1.0])
                side /= max(float(np.linalg.norm(side)), 1e-9)
                a += A_SHIP * (side - 0.5 * u / math.sqrt(uu))
    return a


def _keepout(w):
    """The ships' no-fly radius about the star (EXT: the ringhole makes it 3 Rs)."""
    if EXT["keepout"]:
        return EXT["keepout"](w)
    return w["sim"].particles[0].r + STAR_ROUTE


def _star_blocks(w, a, b):
    st = w["sim"].particles[0]
    c = np.array(st.xyz)
    d = b - a
    L = float(np.linalg.norm(d))
    d /= max(L, 1e-9)
    t = float(np.clip((c - a) @ d, 0.0, L))
    q = a + d * t - c
    return float(q @ q) < st.r * st.r


def _route(w, x, S):
    """Where to fly first: the station itself, or (when the straight line passes the star too closely) a waypoint
    beside the star. Returns (point, is_waypoint)."""
    st = w["sim"].particles[0]
    c = np.array(st.xyz)
    d = S - x
    L = float(np.linalg.norm(d))
    if L < 0.5:
        return S, False                              # close to the station: no detour (the fall guard still watches)
    dh = d / L
    t = float(np.clip((c - x) @ dh, 0.0, L))
    q = x + dh * t - c
    Rs = _keepout(w)
    if float(np.linalg.norm(q)) >= Rs or t <= 0.0 or t >= L:
        return S, False
    out = q if float(np.linalg.norm(q)) > 1e-6 else _cross(dh, [0.0, 0.0, 1.0])
    out /= max(float(np.linalg.norm(out)), 1e-9)
    return c + out * Rs * 1.25, True


def _route_round(x, S, c, Rs):
    """Going to the other side of sphere (c, Rs): fly via the point halfway round it (repeated every frame, this
    walks the ship round the moon at a safe height instead of into it)."""
    u1, u2 = x - c, S - c
    n1, n2 = float(np.linalg.norm(u1)), float(np.linalg.norm(u2))
    if n1 < 1e-9 or n2 < 1e-9:
        return S, False
    u1, u2 = u1 / n1, u2 / n2
    if float(u1 @ u2) > 0.5:
        return S, False
    mid = u1 + u2
    if float(np.linalg.norm(mid)) < 0.1:
        mid = _cross(u1, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(mid)) < 0.1:
            mid = _cross(u1, [1.0, 0.0, 0.0])
    mid /= float(np.linalg.norm(mid))
    return c + mid * max(Rs * 1.3, n2), True


def _fall_guard(w, x, v):
    """If the ship's own two-body path around the star dips below the safe height, turn sideways + outward at full
    thrust (the engines are weaker than the star's pull close in, so this has to happen early)."""
    st = w["sim"].particles[0]
    xs, vs = _xv(st)
    r, u = x - xs, v - vs
    rn = float(np.linalg.norm(r))
    if float(r @ u) >= 0.0:
        return None                                  # moving away: fine
    mu = st.m
    hv = _cross(r, u)
    h2 = float(hv @ hv)
    E = 0.5 * float(u @ u) - mu / rn
    e = math.sqrt(max(0.0, 1.0 + 2.0 * E * h2 / (mu * mu)))
    q = h2 / (mu * (1.0 + e))
    if q >= _keepout(w) - STAR_ROUTE + STAR_SAFE:
        return None
    rh = r / rn
    tang = u - rh * float(u @ rh)
    tn = float(np.linalg.norm(tang))
    th = tang / tn if tn > 1e-9 else _cross(rh, [0.0, 0.0, 1.0]) / max(float(np.linalg.norm(_cross(rh, [0.0, 0.0, 1.0]))), 1e-9)
    a = th + 0.5 * rh
    return a / float(np.linalg.norm(a)) * A_SHIP


def _farm_step(w, h):
    """The manual REFILL crew. Ship 0 holds a circular station at FARM_STATION_R and fires one heavy charge straight
    at the star; the other ship waits on its park orbit (the normal team catches the lifted moon after the handoff)."""
    sim = w["sim"]
    f = w.get("farm")
    if sim is None or f is None:
        _mode_set(w, MODE_NORMAL)
        return
    st = sim.particles[0]
    if f.get("launcher") not in w["ids"]:
        alive = [sn for sn in SHIPS if sn in w["ids"]]
        if not alive:
            return
        f["launcher"] = alive[0]
    launcher = f["launcher"]
    phase = f.get("phase", "launch")
    for sn in SHIPS:
        s = w["ships"][sn]
        if sn not in w["ids"]:
            continue
        p = _pp(w, sn)
        x, v = _xv(p)
        if sn == launcher and phase == "launch":
            phi = f.get("phi", 0.0)
            # Circular star station, not a hover: below ~0.41 the star's pull is stronger than A_SHIP, and a ship that
            # falls inside cannot climb back out. A 0.55 circular orbit is stable and still a short shot to the surface.
            rs = FARM_STATION_R
            om = math.sqrt(max(st.m, 1e-9) / rs ** 3)
            ang = phi + om * (sim.t - f["t0"])
            S = np.array(st.xyz) + rs * np.array([math.cos(ang), math.sin(ang), 0.0])
            vc = math.sqrt(max(st.m, 1e-9) / rs)
            vS = np.array(st.vxyz) + vc * np.array([-math.sin(ang), math.cos(ang), 0.0])
            aS = grav(w, S)
            P, via = _route(w, x, S)
            if via:
                a = (_clip(K_POS * (P - x), V_CLOSE) - v) / TAU_V
            else:
                a = (vS + _clip(K_POS * (S - x), V_CLOSE) - v) / TAU_V + (aS - grav(w, x))
            a = _clip(a + _avoid(w, x, v), A_SHIP)
            fg = _fall_guard(w, x, v)
            if fg is not None:
                a = fg
            p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h
            s["a"] = a
            s["laser"], s["beam"] = False, None
            off = float(np.linalg.norm(x - S))
            safe = True
            if f.get("retro"):                           # 2026-11-05 RETRO LIFTS vs THE PAIR: fire only into a safe window
                if sim.t >= f.get("safe_next", -1.0):
                    f["safe_next"] = sim.t + RETRO_LIFT_EVERY
                    f["safe_clr"] = _lift_phase(w, lift_target(w, f["slot"]), -1.0, with_clear=True, n_pl=_plane_n(w, f["slot"]))[1]
                    if f["safe_clr"] < RETRO_LIFT_CLEAR and not f.get("waited"):
                        f["waited"] = True
                        w["log"].append(f"RETRO LIFT of {f['slot']}: no safe crossing of the moons' lanes now (clear "
                                        f"{f['safe_clr']:+.2f}) -- waiting")
                safe = f.get("safe_clr", -9.9) >= RETRO_LIFT_CLEAR
            if safe and off < 2.0 * FIRE_TOL and not any(nk.get("star_lift") for nk in w["nukes"].values()):
                aim = np.array(st.xyz) - x
                an = float(np.linalg.norm(aim))
                if an > 1e-9:
                    aim /= an
                    w["n_nuke"] += 1
                    nm = f"nuke{w['n_nuke']}"
                    vn = np.array(st.vxyz) + aim * NUKE_V        # 2026-10-22: the heavy charge's kick motor
                    # cancels the station's orbit speed (as the herd charges); it used to inherit it and often missed
                    xn = x + aim * 2.0 * (SHIP_R + NUKE_R)
                    sim.add(m=NUKE_M, r=NUKE_R, x=float(xn[0]), y=float(xn[1]), z=float(xn[2]),
                            vx=float(vn[0]), vy=float(vn[1]), vz=float(vn[2]))
                    w["ids"].append(nm)
                    w["nukes"][nm] = dict(target="star", Jfull=STAR_LIFT_J, t0=sim.t, prev=None,
                                          fuse=FUSE, near=0.03, star_lift=True, slot=f["slot"])
                    f["phase"], f["nuke"] = "shot", nm
                    s["reload"] = sim.t + NUKE_RELOAD
                    w["log"].append(f"REFILL: heavy charge {nm} launched by {sn} at the star "
                                    f"({off:.2f} off station, yield x{STAR_LIFT_J / J_NUKE_MAX:.0f})")
            continue
        # not the launcher (or the shot is away): hold the park orbit
        dvp = wanted_vel(w, x, R_PARK + R_PARK_STEP * SHIPS.index(sn), p.m) - v
        a = _clip(dvp / TAU_V, A_SHIP) if float(np.linalg.norm(dvp)) > PARK_DEAD else np.zeros(3)
        a = _clip(a + _avoid(w, x, v), A_SHIP)
        fg = _fall_guard(w, x, v)
        if fg is not None:
            a = fg
        p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h
        s["a"] = a
        s["laser"], s["beam"] = False, None


def _rosette_step(w, h):
    """Two ships, one follower each: ship0 holds B at +120 deg from A, ship1 holds C at +240 deg.
    POLAR guidance (2026-10-25): per follower the beam tracks (a) a radial speed toward its lane radius -- offset by
    the phase error, so phasing happens through orbital mechanics (higher = slower, lower = faster) -- and (b) the local
    circular speed; z is damped flat. Every correction is a small beam push (ROSETTE_DV_LIMIT per frame), never a vector
    through the star. Light push: no mass loss. This is a guided formation, not a blind orbital burn."""
    sim = w["sim"]
    if "A" not in w["ids"]:                              # the lead is gone: _rosette_update ends the mode this frame
        for sn in SHIPS:                                 # (2026-10-24: crashed the sim before -- found by the mode farm)
            if sn in w["ships"]:
                w["ships"][sn]["laser"], w["ships"][sn]["beam"] = False, None
        return
    st = sim.particles[0]
    sx = np.array(st.xyz)
    sv = np.array(st.vxyz)
    A = _pp(w, "A")
    ra = np.array(A.xyz) - sx
    va = np.array(A.vxyz) - sv
    rA = max(float(np.linalg.norm(ra)), 1e-9)
    omA = float(ra[0] * va[1] - ra[1] * va[0]) / (rA * rA)
    ta = math.atan2(ra[1], ra[0])
    for i, sn in enumerate(SHIPS):
        s = w["ships"][sn]
        if sn not in w["ids"]:
            continue
        T = ("B", "C")[i]
        if T not in w["ids"]:
            s["laser"], s["beam"] = False, None
            continue
        xT, vT = _xv(_pp(w, T))
        rel, vrel = xT - sx, vT - sv
        rT = max(math.hypot(float(rel[0]), float(rel[1])), 1e-9)
        rhat = np.array([rel[0] / rT, rel[1] / rT, 0.0])
        that = np.array([-rhat[1], rhat[0], 0.0])
        vr, vt = float(vrel @ rhat), float(vrel @ that)
        ang = ta + ROSETTE_ANG * (1.0 if i == 0 else 2.0)
        e = (math.atan2(float(rel[1]), float(rel[0])) - ang + math.pi) % (2.0 * math.pi) - math.pi
        e *= 1.0 if omA >= 0.0 else -1.0                # + = ahead of its slot along the direction of motion
        r_des = ROSETTE_A * (1.0 + max(-ROSETTE_R_OFF, min(ROSETTE_R_OFF, ROSETTE_K_PHASE_R * e)))
        vr_des = max(-ROSETTE_VR_MAX, min(ROSETTE_VR_MAX, ROSETTE_K_RAD * (r_des - rT)))
        vt_des = math.copysign(math.sqrt(st.m / rT), omA if omA != 0.0 else 1.0)   # local circular speed (G = 1)
        acc = (ROSETTE_KP * ((vr_des - vr) * rhat + (vt_des - vt) * that)
               - np.array([0.0, 0.0, ROSETTE_KD * float(vrel[2]) + ROSETTE_KP * float(rel[2])]))
        dv = _clip(acc * h, ROSETTE_DV_LIMIT)
        _beam_follow(w, h, sn, T, dv, that * (1.0 if omA >= 0.0 else -1.0))


def _beam_follow(w, h, sn, T, dv, d0=None, fire=None):
    """One ship holds station D_STAND behind moon T (against the push dv) and its laser gives T the speed change dv
    (laser_push: ablation + light). Shared by ROSETTE and the OVERTAKE. fire: the caller's on/off decision (None =
    ROSETTE's per-frame rule with hysteresis)."""
    s = w["ships"][sn]
    sp = _pp(w, sn)
    x, v = _xv(sp)
    q = _pp(w, T)
    xT, vT = _xv(q)
    needn = float(np.linalg.norm(dv))
    if d0 is None:
        d0 = vT / max(float(np.linalg.norm(vT)), 1e-9)
    d = dv / needn if needn > 1e-9 else d0
    S = xT - d * D_STAND
    vS = vT
    aS = grav(w, S)
    P, via = _route(w, x, S)
    if via:
        a = (_clip(K_POS * (P - x), V_CLOSE) - v) / TAU_V
    else:
        a = (vS + _clip(K_POS * (S - x), V_CLOSE) - v) / TAU_V + (aS - grav(w, x))
    a = _clip(a + _avoid(w, x, v), A_SHIP)
    fg = _fall_guard(w, x, v)
    if fg is not None:
        a = fg
    sp.vx += float(a[0]) * h; sp.vy += float(a[1]) * h; sp.vz += float(a[2]) * h
    s["a"] = a
    if fire is None:
        fire = needn > (0.0006 if s["laser"] else 0.0040)
    if fire:
        laser_push(w, T, dv * q.m)
        f = xT - x
        fn = max(float(np.linalg.norm(f)), 1e-9)
        s["beam"] = xT - (f / fn) * q.r
        s["pw"] = 1.0
        fire = True
    else:
        fire = False
    s["laser"] = fire
    if not fire:
        s["beam"] = None


def star_push(w, J):
    """A blast on the STAR (herding): impulse J onto the star, paid with |J| / V_EJ_STAR of its mass, blown off the
    blasted side as ejecta grains (drawn count capped). Same rule as ablate(); the star's radius is left alone."""
    st = w["sim"].particles[0]
    Jm = float(np.linalg.norm(J))
    if Jm <= 0.0:
        return 0.0, 0.0
    dm = Jm / V_EJ_STAR
    m1 = st.m - dm
    dv = J / m1
    st.vx += float(dv[0]); st.vy += float(dv[1]); st.vz += float(dv[2])
    st.m = m1
    n = int(dm / GRAIN_MASS)                     # (2026-10-22 feed: debris goes into the ring pool, no drawn cap)
    if n > 0:
        x, v = _xv(st)
        w["emit"].append((x, v, -J / Jm, st.r, n, EJ_COS, V_EJ_STAR / (0.5 * (1.0 + EJ_COS)), 5))   # star plasma
    w["dm_total"] += dm
    w["ring_mass"] += dm
    return Jm, dm


def _herd_update(w):
    """Is the star to be herded home this frame? Sets w["herd"]["dv"] (the star velocity change wanted)."""
    sim = w["sim"]
    st = sim.particles[0]
    # 2026-10-24 HERD THE SYSTEM: the centre of mass of star + moons, not the star (a fat moon swings the star round
    # it faster than HERD_DONE_V -- that swing is real and no herd can or should cancel it). Pushes still go on the star.
    ms = [_pp(w, nm) for nm in w["ids"] if nm == "star" or kind(nm) == "moon"]
    Ms = sum(p.m for p in ms)
    x = sum(np.array(p.xyz) * p.m for p in ms) / Ms
    v = sum(np.array(p.vxyz) * p.m for p in ms) / Ms
    d, vn = float(np.linalg.norm(x)), float(np.linalg.norm(v))
    if w.get("mode") == MODE_FARM:
        return False
    hd = w.get("herd")
    if hd is None:
        if not HERD_ON or d <= HERD_START or w.get("herd_cool", -1e9) > sim.t:
            return False
        hd = w["herd"] = dict(t0=sim.t, shots=0, J=0.0, dm=0.0, m0=st.m, dv=np.zeros(3))
        w["log"].append(f"STAR HERD: the star is {d:.2f} from home, drifting {vn:.4f} -- both ships to the star")
    else:
        if d < HERD_DONE_R and vn < HERD_DONE_V:
            w["log"].append(f"STAR HERD done after {sim.t - hd['t0']:.1f} sim units: star {d:.3f} from home, drifting "
                            f"{vn:.5f}; {hd['shots']} charges, star lost {(hd['m0'] - st.m) / hd['m0'] * 100:.3f} %")
            w["herd"] = None
            return False
        if sim.t - hd["t0"] > HERD_TIMEOUT:
            w["log"].append(f"STAR HERD gives up after {HERD_TIMEOUT:.0f} sim units (star {d:.2f} from home)")
            w["herd"] = None
            w["herd_cool"] = sim.t + HERD_COOL
            return False
    for nm in w["ids"]:
        if kind(nm) == "moon" and peri(w, nm) < DANGER_Q:
            return False                                 # a moon diving at the star comes first
    if w.get("mode") == MODE_ROSETTE and d > HERD_ROSETTE_LOSE:
        _mode_set(w, MODE_NORMAL)                        # user 2026-10-22: not sustainable -> restore, then herd
        w["herd_restore"] = sim.t
        w["log"].append(f"ROSETTE broken off: the star got {d:.2f} from home -- the team restores the moons first, "
                        f"then herds the star")
        return False
    rs0 = w.get("herd_restore")
    if rs0 is not None:
        if sim.t - rs0 < 5.0 or w["team"]["target"] is not None:
            return False                                 # restoring the moons (normal jobs run)
        w["herd_restore"] = None
    vw = -x / d * min(HERD_K * d, HERD_VMAX) if d > 1e-9 else np.zeros(3)
    hd["dv"] = vw - v
    return True


def _herd_step(w, h):
    """Both ships ride circular station orbits round the star and drop heavy charges on its far side."""
    sim = w["sim"]
    st = sim.particles[0]
    hd = w["herd"]
    xs, vs = _xv(st)
    dv = hd["dv"]
    dvn = float(np.linalg.norm(dv))
    pdir = dv / dvn if dvn > 1e-12 else None
    rs = HERD_STATION_R
    om = math.sqrt(max(st.m, 1e-9) / rs ** 3)
    vc = math.sqrt(max(st.m, 1e-9) / rs)
    for i, sn in enumerate(SHIPS):
        if sn not in w["ids"]:
            continue
        s = w["ships"][sn]
        p = _pp(w, sn)
        x, v = _xv(p)
        ang = math.pi * i + om * (sim.t - hd["t0"])
        S = xs + rs * np.array([math.cos(ang), math.sin(ang), 0.0])
        vS = vs + vc * np.array([-math.sin(ang), math.cos(ang), 0.0])
        P, via = _route(w, x, S)
        if via:
            a = (_clip(K_POS * (P - x), V_CLOSE) - v) / TAU_V
        else:
            a = (vS + _clip(K_POS * (S - x), V_CLOSE) - v) / TAU_V + (grav(w, S) - grav(w, x))
        a = _clip(a + _avoid(w, x, v), A_SHIP)
        fg = _fall_guard(w, x, v)
        if fg is not None:
            a = fg
        p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h
        s["a"] = a
        s["laser"], s["beam"] = False, None
        if float(np.linalg.norm(x - S)) <= 2.0 * FIRE_TOL:
            _herd_fire(w, sn)


def _herd_fire(w, sn, max_r=None):
    """Drop one heavy charge on the star's far side if this ship is round there (and reloaded). max_r: fire from
    wherever the ship is (ROSETTE: the ships keep holding the formation and lob charges down from it)."""
    sim = w["sim"]
    st = sim.particles[0]
    hd = w["herd"]
    s = w["ships"][sn]
    if sn not in w["ids"]:
        return
    xs, vs = _xv(st)
    x, v = _xv(_pp(w, sn))
    dv = hd["dv"]
    dvn = float(np.linalg.norm(dv))
    if dvn < HERD_DV_MIN or s.get("reload", 0.0) > sim.t:
        return
    if any(nk.get("star_push") and nk.get("ship") == sn for nk in w["nukes"].values()):
        return
    if max_r is not None and float(np.linalg.norm(x - xs)) > max_r:
        return
    pdir = dv / dvn
    side = (x - xs) / max(float(np.linalg.norm(x - xs)), 1e-9)
    cosang = float(side @ -pdir)
    if cosang < HERD_FIRE_COS:
        return                                       # not yet round on the far side
    Jw = min(st.m * dvn * HERD_SHARE / cosang, STAR_LIFT_J)
    fp = 0.5                                         # contact fuse: half the blast's sky is the star
    Pb = xs + side * st.r
    aim = Pb - x
    aim /= max(float(np.linalg.norm(aim)), 1e-9)
    vn = vs + aim * NUKE_V                           # DECLARED: the heavy charge's kick motor cancels the orbit speed
    xn = x + aim * 2.0 * (SHIP_R + NUKE_R)
    w["n_nuke"] += 1
    nm = f"nuke{w['n_nuke']}"
    sim.add(m=NUKE_M, r=NUKE_R, x=float(xn[0]), y=float(xn[1]), z=float(xn[2]),
            vx=float(vn[0]), vy=float(vn[1]), vz=float(vn[2]))
    w["ids"].append(nm)
    w["nukes"][nm] = dict(target="star", Jfull=Jw / fp, t0=sim.t, prev=None, fuse=0.0, near=0.03,
                          star_push=True, ship=sn)
    s["reload"] = sim.t + NUKE_RELOAD
    hd["shots"] += 1
    w["log"].append(f"STAR HERD: {sn} drops heavy charge {nm} on the far side (push {Jw / st.m:.4f} toward home, "
                    f"{cosang:.2f} on line)")


def _inc(w, nm):
    r, v = _rel(w, nm)
    hv = _cross(r, v)
    return math.degrees(math.acos(max(-1.0, min(1.0, hv[2] / max(float(np.linalg.norm(hv)), 1e-12)))))


def _dive_pick(w, imp, tgt):
    """2026-10-24 STAR DIVE by calculation: for each flight time, Lambert's backwards orbit from the impactor now to
    the target's position after that time (its own orbit, Kepler). Keep the hardest hit whose speed change the ships
    can deliver early in the flight and whose path stays outside DIVE_QMIN. -> dict or None. Formulas only."""
    mu = float(w["sim"].particles[0].m)
    ri, vi = _rel(w, imp)
    rt, vt = _rel(w, tgt)
    amax = 2.0 * F_LASER / _pp(w, imp).m * DIVE_EFF
    best = None
    for tof in DIVE_TOF:
        rtf, vtf = kepler.propagate(rt, vt, float(tof), mu)
        sol = kepler.lambert(ri, rtf, float(tof), mu, retro=True)
        if sol is None:
            continue
        V1, V2 = sol
        dv = float(np.linalg.norm(V1 - vi))
        if dv > min(DIVE_DV_MAX, amax * DIVE_DV_SHARE * (tof - DIVE_SETUP)):
            continue
        q = kepler.min_r_on_arc(ri, V1, rtf, V2, mu)
        if q < DIVE_QMIN:
            continue
        vrel = float(np.linalg.norm(V2 - vtf))
        if best is None or vrel > best["vrel"]:
            best = dict(tof=float(tof), dv=dv, q=q, vrel=vrel)
    return best


def _dive_guide(w, imp, tgt, t_hit, retro=True):
    """Re-solve the intercept from NOW for the time left -> the speed change to push for (zeros when coasting)."""
    T = t_hit - w["sim"].t
    if T <= DIVE_COAST_T:
        return np.zeros(3)
    mu = float(w["sim"].particles[0].m)
    ri, vi = _rel(w, imp)
    rt, vt = _rel(w, tgt)
    rtf, _ = kepler.propagate(rt, vt, T, mu)
    sol = kepler.lambert(ri, rtf, T, mu, retro=retro)
    return np.zeros(3) if sol is None else sol[0] - vi


def _feed_sense_edge(w, sense):
    """2026-11-05 FEED SPRAY GEOMETRY: the edge of the ring flowing in `sense` (+1 prograde / -1 retro) that faces the
    other ring -- prograde: its OUTER edge, retro: its INNER edge -- from the packing profile; None if there is no such
    ring (no bin at least FEED_EDGE_D x a fresh ring dense in that sense)."""
    prof = w.get("rad_prof")
    if prof is None:
        return None
    rc, dd, ff = prof[0], prof[1], prof[2]
    den = np.asarray(dd) * (np.asarray(ff) if sense < 0 else 1.0 - np.asarray(ff))
    hit = rc[den >= FEED_EDGE_D]
    if len(hit) == 0:
        return None
    return float(hit.max()) if sense > 0 else float(hit.min())


def _feed_blast_dir(w, fd, T):
    """2026-11-05 FEED SPRAY GEOMETRY: the demolition shove's direction for the feed moon = RADIAL (the ships stand beside
    it, not behind), outward or inward: the side whose ship stations (D_STAND the other way) have more room from every
    moon's orbit size and from the star. Chosen once per feed (fd["blast_s"]), so the ships do not swap sides."""
    r = _rel(w, T)[0]
    rh = np.array([r[0], r[1], 0.0])
    rn = max(float(np.linalg.norm(rh)), 1e-9)
    rh /= rn
    if fd.get("blast_s") is None:
        moon_a = [_orbit_a(w, nm)[0] for nm in w["ids"] if kind(nm) == "moon" and nm != T]
        def room(sg):                                    # ships at rn - sg x D_STAND (the push goes +sg x radial)
            rs = rn - sg * D_STAND
            return min([abs(rs - a) for a in moon_a] + [rs - DANGER_Q])
        fd["blast_s"] = 1.0 if room(1.0) >= room(-1.0) else -1.0
        w["log"].append(f"{_feed_tag(w) if fd.get('retro') else 'RING FEED'}: the ships blast the feed moon "
                        f"from {'inside' if fd['blast_s'] > 0 else 'outside'} (a radial shove keeps the debris on its lane)")
    vh = _rel(w, T)[1]
    vh = vh / max(float(np.linalg.norm(vh)), 1e-9)
    d = fd["blast_s"] * rh - FEED_BLAST_BACK * vh
    return d / max(float(np.linalg.norm(d)), 1e-9)


def _lane_near_moon(w, L, clear=None):
    """2026-11-12 (Fable review, user OK; phone-ringbox scope): does lane L (a ring-plane radius) touch a moon's orbit?
    The old test was |L - a| < FEED_LANE_CLEAR (circular moons only). Now from the osculating orbit: a moon near the
    ring's plane (i < LANE_FLAT_I, or > 180 - it) sweeps everything from periapsis to apoapsis (+- clear); an inclined
    one meets the plane only at its two NODE radii r = p / (1 +- e cos w) (+- clear). F itself is never counted."""
    clear = FEED_LANE_CLEAR if clear is None else clear
    for nm in w["ids"]:
        if kind(nm) != "moon" or nm == FEED_SLOT:
            continue
        a, e, i, _node, wp = _osc_goal(w, nm)[:5]
        e = min(max(float(e), 0.0), 0.95)
        if i < LANE_FLAT_I or i > 180.0 - LANE_FLAT_I:
            if a * (1.0 - e) - clear < L < a * (1.0 + e) + clear:
                return nm
        else:
            pl = a * (1.0 - e * e)
            cw = math.cos(math.radians(float(wp)))
            for rn in (pl / max(1.0 + e * cw, 1e-6), pl / max(1.0 - e * cw, 1e-6)):
                if abs(L - rn) < clear:
                    return nm
    return None


LANE_FLAT_I = 15.0        # deg: below this a moon counts as IN the ring's plane (its whole radial range is swept)


def _feed_lane(w):
    """THE EMPTIEST LANE (2026-10-24, user idea: "move moons to the empty lane before blasting them"): with PR drag off
    the debris stays where it is born, so the feed moon goes where the ring is thinnest -- the ring's own density map
    (w["ring_cells"], the RING PULLS BACK grid) binned by distance from the star, per unit area; lanes within
    FEED_LANE_CLEAR of a moon's orbit size are skipped. -> (lane, why)."""
    # 2026-11-12 (Fable review, user OK): the density comes from the per-bin RADIAL PROFILE when there is one (desktop
    # pack_update's rad_prof, the phone's exported pk density row -> w["ring_prof_d"]): it counts every grain in 3D,
    # tilted / polar ones included. The xy grid (equatorial only, foreshortens tilted grains) is the fallback.
    prof = w.get("rad_prof") or w.get("ring_prof_d")
    rc = w.get("ring_cells")
    if prof is None and rc is None:
        return FEED_LANE, "no density map yet"
    if rc is not None:
        P, M = rc
        xs = np.array(w["sim"].particles[0].xyz)
        r = np.hypot(P[:, 0] - xs[0], P[:, 1] - xs[1])
    edge = _feed_sense_edge(w, -1.0)                     # 2026-11-05 FEED SPRAY GEOMETRY: the retro ring's inner edge
    best = None
    for L in FEED_LANES:
        if abs(L - PAIR_A) < FEED_PAIR_CLEAR or _lane_near_moon(w, L):
            continue
        if edge is not None and L > edge - FEED_SENSE_CLEAR:
            continue
        dens = None
        if prof is not None:
            prc, pdd = np.asarray(prof[0]), np.asarray(prof[1])
            sel = np.abs(prc - L) < 0.1
            if sel.any():
                dens = float(pdd[sel].mean())            # x a fresh ring's density
        if dens is None:
            if rc is None:
                continue
            lo, hi = L - 0.1, L + 0.1
            dens = float(M[(r >= lo) & (r < hi)].sum()) / (math.pi * (hi * hi - lo * lo))
        if best is None or dens < best[1]:
            best = (L, dens)
    if best is None:
        return FEED_LANE, "every lane is next to a moon"
    return best[0], (f"the emptiest lane, x{best[1]:.2f} of a fresh ring (radial profile)" if prof is not None
                     else f"the emptiest lane, {best[1]:.1e} per unit area")


def _feed_lane_retro(w):
    """2026-11-05 RETRO FEED (scope.md): the retro feed's catch lane = the DENSEST RETROGRADE radius of the live packing
    profile (pack_update: rad_d density x a fresh ring, rad_f the retrograde share per bin over RING_BAND), +-0.1
    averaged, inside RING_BAND, with _feed_lane's clearances (PAIR_A by FEED_PAIR_CLEAR, every moon's orbit size -- C's
    included -- and C's KEEP lane DUAL_KEEP_A by FEED_LANE_CLEAR). -> (lane, why)."""
    prof = w.get("rad_prof")
    polar = w.get("mode") == MODE_POLAR                  # 2026-11-06 POLAR RING: the densest POLAR lane instead
    if polar:                                            # 2026-11-21 POLAR SENSE: the polar density IN THE MODE'S SENSE
        pp = w.get("polar_prof")                         # (_polar_src; the phone has it too, from the packd rows)
        prof = None if pp is None else (np.asarray(pp[0]), np.ones(len(pp[0])), None,
                                        np.asarray(pp[2] if w.get("polar_sense") == -1 else pp[1]))
    moon_a = [_orbit_a(w, nm)[0] for nm in w["ids"] if kind(nm) == "moon" and nm != FEED_SLOT] + [DUAL_KEEP_A]
    c_a = [DUAL_KEEP_A] + ([_orbit_a(w, "C")[0]] if "C" in w["ids"] else [])
    lanes = [float(L) for L in np.round(np.arange(RING_BAND[0] + 0.1, RING_BAND[1] - 0.1 + 1e-9, 0.05), 2)
             if not (abs(L - PAIR_A) < FEED_PAIR_CLEAR or any(abs(L - a) < FEED_LANE_CLEAR for a in moon_a)
                     or any(abs(L - a) < DUAL_FEED_C_CLEAR for a in c_a) or L > DUAL_KEEP_A - DUAL_FEED_C_CLEAR
                     or L < PAIR_A + FEED_PAIR_CLEAR
                     or L < PAIR_A + DUAL_RETRO_PAIR_CLEAR)]          # (between the pair's gap and C: 2.05-2.25 since
                                                                      # 2026-11-05 RETRO LIFTS vs THE PAIR)
    # 2026-11-05 ~08:35 (user: "we want the ring INSIDE C"): the retrograde ring takes the plowed prograde ring's place,
    # between the pair's gap and C (C at 2.55 = its outer shepherd) -> INNER lanes only (was outer-only: that built the
    # retro ring outside C, where C as its inner neighbour pushed it out into the stray disk). No prograde-edge rule here.
    if not lanes:
        return None, "no outer lane clear of C / the moons"
    best = None
    if prof is not None:
        rc, dd, ff = prof[0], prof[1], (prof[3] if polar and len(prof) > 3 else prof[2])
        rd = np.asarray(dd) * np.asarray(ff)             # retrograde (polar) density per bin (x a fresh ring)
        for L in lanes:
            sel = np.abs(rc - L) < 0.1
            dens = float(rd[sel].mean()) if sel.any() else 0.0
            if best is None or dens > best[1]:
                best = (L, dens)
    if best is None or best[1] < DUAL_FEED_MIN:          # no retro ring (yet): the clear lane nearest the burn lane
        L = min(lanes, key=lambda x: abs(x - DUAL_FEED_LANE))
        return L, ("no packing profile yet" if prof is None else f"no {_polar_word(w) if polar else 'retrograde'} ring in the profile (best "
                                                                 f"x{best[1]:.3f} at r {best[0]:.2f})") + \
            f" -- the clear lane nearest {DUAL_FEED_LANE:.2f}"
    return best[0], f"the densest {_polar_word(w) if polar else 'retrograde'} lane, x{best[1]:.2f} of a fresh ring's density"


def _scoop_out(w):
    """2026-11-05 SCOOP (scope.md): the stray retrograde material beyond RING_BAND (of N_RING0, the smoothed counter shells)."""
    return float(sum(w.get("ring_retro_out") or (0.0,)))


def _scoop_lane(w):
    """2026-11-05 SCOOP (scope.md): the SWEEP lane just outside the stray retrograde material beyond the band: its outer
    edge = the radius holding DUAL_SCOOP_Q of it (the 4 counter shells, uniform inside a shell) + DUAL_SCOOP_OUT, capped
    at DUAL_SCOOP_AMAX. -> (lane, why), lane None = no sweep (nothing to scoop, or no lane clear of the moons)."""
    sh = list(w.get("ring_retro_out") or ())
    tot = float(sum(sh))
    if len(sh) != 4 or tot < DUAL_SCOOP_MIN:
        return None, f"no stray retrograde material outside the ring ({100.0 * tot:.1f} % < {100.0 * DUAL_SCOOP_MIN:.0f} %)"
    edges = (RING_BAND[1],) + tuple(DUAL_SCOOP_EDGES) + (R_EXIT,)
    want, acc, edge = DUAL_SCOOP_Q * tot, 0.0, edges[-1]
    for k in range(4):
        if acc + sh[k] >= want and sh[k] > 0.0:
            edge = edges[k] + (want - acc) / sh[k] * (edges[k + 1] - edges[k])
            break
        acc += sh[k]
    lane = round(min(edge + DUAL_SCOOP_OUT, DUAL_SCOOP_AMAX), 2)
    moon_a = [_orbit_a(w, nm)[0] for nm in w["ids"] if kind(nm) == "moon" and nm != FEED_SLOT]
    if any(abs(lane - a) < FEED_LANE_CLEAR for a in moon_a):
        return None, f"the sweep lane {lane:.2f} is next to a moon"
    return lane, f"stray retro material {100.0 * tot:.1f} % of a fresh ring, outer edge r {edge:.2f}"


def _scoop_period(w, a):
    return 2.0 * math.pi * math.sqrt(max(a, 1e-6) ** 3 / max(float(w["sim"].particles[0].m), 1e-12))


def _scoop_busy(w):
    """2026-11-05 SCOOP: F is out sweeping or dropping (no nukes on it, never demolished there for being light)."""
    fd = w.get("feed") or {}
    return bool(fd.get("retro")) and fd.get("phase") in ("sweep", "drop")


def _scoop_drop_need(w, fd):
    """2026-11-05 SCOOP (scope.md): the velocity change F needs while it SWEEPS (team_need, phase "sweep": the vis-viva
    hold on the sweep lane, as C's retrograde hold) and on its DROP from the sweep lane to the retro ring lane (phase
    "drop"). Transfer (fd["xfer"]): the Hohmann half-ellipse from fd["x_q"] (start
    radius) to the lane, in the ring plane, RETROGRADE: tangential speed = its angular momentum / r (exact anywhere on
    that ellipse, so a coasting F needs nothing), radial speed left alone (as _dual_goto / _star_target do for C).
    Arrived (within DUAL_LIFT_TOL of the lane, or past the pericenter close to it): circular retrograde at r."""
    r, v = _rel(w, FEED_SLOT)
    rn = max(float(np.linalg.norm(r)), 1e-9)
    mu = float(w["sim"].particles[0].m)
    n_pl = _plane_n(w, FEED_SLOT)                        # 2026-11-06 POLAR RING: the sweep / drop in F's own plane
    if n_pl is None:
        rh = np.array([r[0], r[1], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9)
        th = -np.array([-rh[1], rh[0], 0.0])             # retrograde along-track
    else:
        rh = r / rn
        th = _plane_tangent(n_pl, r)
    vr = float(v @ rh)
    if fd.get("phase") == "sweep":                       # SWEEP HOLD (as C's retrograde hold): the vis-viva speed of the
        vt = math.sqrt(max(mu * (2.0 / rn - 1.0 / float(fd["sweep"])), 0.0))   # sweep lane's orbit, along-track, no
        need = th * vt - v                               # radial / vertical speed (the team's fix job, lasers only)
        return need, need, "now"
    lane = float(fd["lane"])
    if fd.get("xfer") and (abs(rn - lane) < DUAL_LIFT_TOL or (vr > 0.0 and rn < lane + 3.0 * DUAL_LIFT_TOL)):
        fd["xfer"], fd["t_arr"] = False, w["sim"].t
        w["log"].append(f"{_feed_tag(w)}: F arrived at r {rn:.2f} (lane {lane:.2f}) -- rounding its orbit there")
    if fd.get("xfer"):
        Q = float(fd["x_q"])
        hm = math.sqrt(2.0 * mu * lane * Q / max(lane + Q, 1e-9))
        want = th * (hm / rn) + rh * vr
    else:
        want = th * math.sqrt(mu / rn)
    need = want - v
    return need, need, "now"


def _scoop_drop(w, fd, why):
    """2026-11-05 SCOOP: start (or re-issue) the drop from where F is now."""
    rn = float(np.linalg.norm(_rel(w, FEED_SLOT)[0]))
    if "t_drop" not in fd:                               # the retro ring lane picked again now (C settled, the profile
        lane, lwhy = _feed_lane_retro(w)                 # moved on during the sweep); none clear: the one from the lift
        if lane is not None:
            fd["lane"] = lane
            why += f"; lane: {lwhy}"
    fd.update(phase="drop", xfer=True, x_q=rn, t_x=w["sim"].t)
    fd.setdefault("t_drop", w["sim"].t)
    w["home"][FEED_SLOT] = fd["lane"]
    w["log"].append(f"{_feed_tag(w)}: {why} -- F drops from r {rn:.2f} to the retro ring lane {fd['lane']:.2f} "
                    f"(Hohmann half-ellipse)")


def _scoop_sweep(w, fd):
    """2026-11-05 SCOOP (scope.md): F sweeps retrograde on its lane (the normal team keeps it round there); every F orbit
    the stray retro material is compared with an orbit before -> DROP after DUAL_SCOOP_ORB_MIN orbits once it stopped
    falling (< DUAL_SCOOP_STALL), at the latest after DUAL_SCOOP_ORB_MAX."""
    t = w["sim"].t
    P = _scoop_period(w, float(fd["sweep"]))
    if t - fd["t_mark"] < P:
        return
    out = _scoop_out(w)
    fd["n_orb"] = fd.get("n_orb", 0) + 1
    fell = (fd["out_mark"] - out) / max(fd["out_mark"], 1e-9)
    w["log"].append(f"{_feed_tag(w)}: sweep orbit {fd['n_orb']} -- stray retro {100.0 * out:.1f} % (fell "
                    f"{100.0 * fell:.0f} %), F {_pp(w, FEED_SLOT).m / fd['m_sw0'] * 100.0 - 100.0:+.0f} % mass")
    fd["t_mark"], fd["out_mark"] = t, out
    if fd["n_orb"] >= DUAL_SCOOP_ORB_MAX or (fd["n_orb"] >= DUAL_SCOOP_ORB_MIN and fell < DUAL_SCOOP_STALL) \
            or out < DUAL_SCOOP_MIN:
        _scoop_drop(w, fd, f"sweep done after {fd['n_orb']} orbits (scooped {(_pp(w, FEED_SLOT).m - fd['m_sw0']) * 1e4:.3f}e-4)")


def _feed_retro_on(w):
    """2026-11-05 RETRO FEED: a retro feed runs AND DUAL RING is still in KEEP (C held retrograde)."""
    star = w.get("star") or {}
    return (bool((w.get("feed") or {}).get("retro")) and w.get("mode") in DUAL_KINDS and star.get("dual")
            and star.get("phase") == "hold" and star.get("stage") == "keep")


def _feed_retro_unset(w):
    """F leaves the retrograde set (C stays in it while the star sling holds it)."""
    rs = _retro_set(w) - {FEED_SLOT}
    w["retro"] = None if not rs else next(iter(rs)) if len(rs) == 1 else sorted(rs)
    _plane_set(w, FEED_SLOT, None)                       # (POLAR RING 2026-11-06)


def _feed_retro_end(w, why):
    """End a retro feed early (logged): a lift charge still in flight is scuttled, the catch is dropped, F leaves the
    retro set and stays where it is (the normal rules have it), FEED_COOL as after any feed."""
    f = w.get("farm") or {}
    nm = f.get("nuke")
    if nm is not None and (nm in w["ids"] or nm in w["nukes"]):
        w["nukes"].pop(nm, None)
        if nm in w["ids"]:
            w["sim"].remove(w["ids"].index(nm))
            w["ids"].remove(nm)
        w["log"].append(f"{_feed_tag(w)}: charge {nm} scuttled with the abort")
    w["farm"] = None
    if w.get("refill_catch") == FEED_SLOT:
        w["refill_catch"] = None
    _feed_retro_unset(w)
    w["log"].append(f"{_feed_tag(w)} gives up: {why}"
                    + (" (the feed moon stays where it is, the normal rules have it)" if FEED_SLOT in w["ids"] else ""))
    w["feed"] = None
    w["feed_cool"] = w["sim"].t + FEED_COOL


def _feed_retro_check(w):
    """2026-11-05 RETRO FEED (scope.md): DUAL RING left (NORMAL pressed -> the exit sling, C lost, a load) mid-feed ->
    abandoned like NORMAL's give-up."""
    fd = w.get("feed")
    if fd and fd.get("retro") and not _feed_retro_on(w):
        _feed_retro_end(w, "DUAL RING left mid-feed")


def _feed_retro_hold_c(w):
    """True while C's hold needs the team (hysteresis DUAL_FEED_C_HI / _LO on C's hold error); the feed waits then."""
    fd = w.get("feed") or {}
    if "C" not in w["ids"]:
        return False
    n = float(np.linalg.norm(_star_need(w)[0]))
    if not fd.get("c_hold") and n > DUAL_FEED_C_HI:
        fd["c_hold"] = True
        w["log"].append(f"{_feed_tag(w)}: C's hold is off by {n:.3f} -- the team holds C first, the feed waits")
    elif fd.get("c_hold") and n < DUAL_FEED_C_LO:
        fd["c_hold"] = False
        w["log"].append(f"{_feed_tag(w)}: C back on its lane ({n:.3f}) -- the team goes on with the feed")
    return bool(fd.get("c_hold"))


def _feed_retro_update(w, start=True):
    """2026-11-05 RETRO FEED (scope.md; user: "they need to fill just like before, only flipped direction"): DUAL RING's
    KEEP stage runs NORMAL's DEMOLITION FEED with the same triggers (RING_LOW, FEED_COOL, the farming switch, a free
    team: no upkeep trim, C settled on its lane), flipped: F leaves the star RETROGRADE (lift_star), the apocenter catch
    circularises it retrograde on _feed_lane_retro's lane (F joins w["retro"], so no rule fixes it prograde), the team's
    demolition nuke breaks it there -> the debris orbits backwards. The mode stays DUAL RING: the lift is w["farm"]
    flown by _farm_step from ships_step (no MODE_FARM), the star sling's HOLD keeps running (_feed_retro_hold_c)."""
    sim = w["sim"]
    t = sim.t
    fd = w.get("feed")
    if fd is None:
        rf = float(w.get("ring_frac", 1.0))
        if (not start or not w.get("farm_on", True) or w.get("herd") or w.get("feed_cool", -1e9) > t
                or rf >= RING_LOW or FEED_SLOT in w["ids"] or w.get("refill_catch") or w.get("mode_trim") is not None
                or w.get("sys_req") or "C" not in w["ids"] or _pair_fat(w) or _danger_moons(w)
                or float(np.linalg.norm(_star_need(w)[0])) > DUAL_FEED_C_HI):
            return
        lane, why = _feed_lane_retro(w)
        if lane is None:                                 # no clear outer lane yet (C settling on its lane): look again later
            w["feed_cool"] = t + DUAL_CHECK
            return
        sw, swhy = _scoop_lane(w)                        # 2026-11-05 SCOOP (scope.md): first a sweep outside, if
        star_ = w.get("star") or {}
        if sw is not None and star_.get("sweeps", 0) >= DUAL_SCOOP_MAX_SWEEPS:   # 2026-11-05 (user: "one or two is
            sw, swhy = None, f"{DUAL_SCOOP_MAX_SWEEPS} sweeps done this DUAL RING -- C shepherds the rest"   # enough")
        elif sw is not None:
            star_["sweeps"] = star_.get("sweeps", 0) + 1
        w["feed"] = dict(phase="lift", style="demolish", retro=True, t0=t, rf0=rf, lane=lane, c_hold=False, sweep=sw,
                         polar=bool(star_.get("polar")))
        _plane_set(w, FEED_SLOT, _polar_n(w) if star_.get("polar") else None)   # 2026-11-06 POLAR RING: the same feed, in
                                                                           # the polar plane (lift, catch, sweep, drop)
        w["home"][FEED_SLOT] = lane if sw is None else sw    # there is stray retro material out there (else none)
        w["log"].append(f"{_feed_tag(w)}: " + (f"SCOOP first -- sweep lane r {sw:.2f} ({swhy})" if sw is not None
                                                  else f"no sweep ({swhy})"))
        rs = _retro_set(w) | {FEED_SLOT}
        w["retro"] = sorted(rs)
        w["farm"] = dict(phase="launch", slot=FEED_SLOT, t0=t, phi=_lift_phase(w, lift_target(w, FEED_SLOT), -1.0, n_pl=_plane_n(w, FEED_SLOT)),
                         launcher=None, nuke=None, retro=True)
        w["log"].append(f"{_feed_tag(w)}: the ring is down to {rf * 100:.0f} % (retro {w.get('ring_retro', 0.0) * 100:.0f} %)"
                        f" -- lifting a feed moon {_dual_word(w)} to r {lane:.2f} to break it up there ({why}); DUAL RING "
                        f"stays on")
        return
    if not fd.get("retro"):
        return
    if not w.get("farm_on", True):
        _feed_retro_end(w, "RING FARM OFF")
        return
    f = w.get("farm")
    if f is not None:                                    # the lift (as _farm_update, without the mode change)
        if FEED_SLOT in w["ids"]:
            w["farm"] = None
            w["refill_catch"] = FEED_SLOT
            w["team"].update(target=FEED_SLOT, mode="fix", cls="shape", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            r_, v_ = _rel(w, FEED_SLOT)
            w["log"].append(f"{_feed_tag(w)}: {FEED_SLOT} lifted (Lz {float(_cross(r_, v_)[2]):+.3f}) -- the team "
                            f"catches it {_dual_word(w)} at the top, r {w['home'][FEED_SLOT]:.2f}")   # (SCOOP: the sweep lane)
        elif f.get("phase") == "shot" and f.get("nuke") not in w["ids"]:
            _feed_retro_end(w, "the charge missed the star -- no feed moon")
        elif t - f["t0"] > FARM_TIMEOUT:
            _feed_retro_end(w, f"the lift timed out ({FARM_TIMEOUT:.0f} su)")
        return
    _feed_demolish(w, fd)


FREE_FEED = True          # 2026-11-12 C3 (Fable review, user OK; phone-ringbox scope): FREE feeds the ring itself


def _feed_free_update(w):
    """2026-11-12 C3 FREE FEED (Fable review, user OK): FREE runs NORMAL's DEMOLITION FEED inside the mode, the way DUAL
    RING's KEEP stage runs the retro feed -- same triggers (RING_LOW, FEED_COOL, the farming switch, a free team), F lifted
    PROGRADE by w["farm"] flown from ships_step (no MODE_FARM), caught on _feed_lane's lane (which now clears every moon's
    real orbit: periapsis..apoapsis / node radii), blasted apart. FREE never pauses for a feed any more, so the user's goal
    orbits are never handed to NORMAL; the moons coast on them while the team is busy with F."""
    sim = w["sim"]
    t = sim.t
    fd = w.get("feed")
    if fd is None:
        rf = float(w.get("ring_frac", 1.0))
        if (not FREE_FEED or not w.get("farm_on", True) or w.get("herd") or w.get("feed_cool", -1e9) > t
                or rf >= RING_LOW or FEED_SLOT in w["ids"] or w.get("refill_catch") or w.get("mode_trim") is not None
                or w.get("sys_req") or _danger_moons(w)):
            return
        lane, why = _feed_lane(w)
        w["feed"] = dict(phase="lift", style="demolish", free=True, t0=t, rf0=rf, lane=lane)
        _plane_set(w, FEED_SLOT, None)
        w["home"][FEED_SLOT] = lane
        w["farm"] = dict(phase="launch", slot=FEED_SLOT, t0=t, phi=_lift_phase(w, lift_target(w, FEED_SLOT), 1.0,
                                                                                n_pl=_plane_n(w, FEED_SLOT)),
                         launcher=None, nuke=None)
        w["log"].append(f"RING FEED (free): the ring is down to {rf * 100:.0f} % -- lifting a feed moon to r {lane:.2f} "
                        f"to break it up there ({why}); FREE stays on, the goal orbits stay held")
        return
    if not fd.get("free"):
        return
    if not w.get("farm_on", True):
        _feed_free_end(w, "RING FARM OFF")
        return
    dz = _danger_moons(w)                                # a goal moon heading for the star beats the feed: FREE's own
    if dz and min(dz, key=dz.get) != FEED_SLOT:          # tracker (which rescues) takes the team back
        _feed_free_end(w, f"{min(dz, key=dz.get)} is heading for the star -- the feed yields")
        return
    f = w.get("farm")
    if f is not None:                                    # the lift (as _farm_update, without the mode change)
        if FEED_SLOT in w["ids"]:
            w["farm"] = None
            w["refill_catch"] = FEED_SLOT
            w["team"].update(target=FEED_SLOT, mode="fix", cls="shape", dir=None, t0=t, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"RING FEED (free): {FEED_SLOT} lifted -- the team catches it at the top, r "
                            f"{w['home'][FEED_SLOT]:.2f}")
        elif f.get("phase") == "shot" and f.get("nuke") not in w["ids"]:
            _feed_free_end(w, "the charge missed the star -- no feed moon")
        elif t - f["t0"] > FARM_TIMEOUT:
            _feed_free_end(w, f"the lift timed out ({FARM_TIMEOUT:.0f} su)")
        return
    _feed_demolish(w, fd)


def _feed_free_end(w, why):
    """End a FREE feed early (logged): a charge in flight is scuttled, the catch dropped, FEED_COOL as after any feed."""
    f = w.get("farm") or {}
    nm = f.get("nuke")
    if nm is not None and (nm in w["ids"] or nm in w["nukes"]):
        w["nukes"].pop(nm, None)
        if nm in w["ids"]:
            w["sim"].remove(w["ids"].index(nm))
            w["ids"].remove(nm)
    w["farm"] = None
    if w.get("refill_catch") == FEED_SLOT:
        w["refill_catch"] = None
    w["feed"] = None
    w["feed_cool"] = w["sim"].t + FEED_COOL
    w["log"].append(f"RING FEED (free): {why}")


def _feed_demolish(w, fd):
    """DEMOLITION FEED phases: lift (MODE_FARM lifts F, the team catches it on FEED_LANE) -> break (the team's demolition
    nuke; ships_step treats F as a demolition target) -> done when F is gone. The team never pushes F for the feed."""
    sim = w["sim"]
    t = sim.t
    there = FEED_SLOT in w["ids"]
    done = None
    rv = bool(fd.get("retro"))                           # 2026-11-05 RETRO FEED (scope.md): the same phases inside DUAL
    tag = _feed_tag(w) if rv else "RING FEED"     # RING (its lift ran in _feed_retro_update, not MODE_FARM)
    md_ok = ((w.get("mode", MODE_NORMAL) in DUAL_KINDS) if rv else
             (w.get("mode", MODE_NORMAL) == MODE_FREE) if fd.get("free") else (w.get("mode", MODE_NORMAL) == MODE_NORMAL))
    if fd.get("free"):
        tag = "RING FEED (free)"
    if fd["phase"] == "lift":
        if there and not w.get("refill_catch") and md_ok and fd.get("sweep") is not None:
            r_, v_ = _rel(w, FEED_SLOT)                  # 2026-11-05 SCOOP (scope.md): caught on the sweep lane -> SWEEP,
            slots = [b[0] for b in bodies(w)[1:5]]       # if F has a grain-counter body slot (absorbed grains book there)
            if FEED_SLOT in slots:
                fd.update(phase="sweep", t_sw=t, t_mark=t, out_mark=_scoop_out(w), out0=_scoop_out(w), n_orb=0,
                          m_sw0=float(_pp(w, FEED_SLOT).m))
                w["log"].append(f"{_feed_tag(w)}: F caught {_dual_word(w)} on the sweep lane, r {float(np.linalg.norm(r_)):.2f}"
                                f" (orbit a {_orbit_a(w, FEED_SLOT)[0]:.2f}) -- SWEEPING the stray retro material "
                                f"({100.0 * _scoop_out(w):.1f} %)")
            else:
                _scoop_drop(w, fd, f"no grain-counter slot for F (bodies {slots}) -- no sweep")
        elif there and not w.get("refill_catch") and md_ok:
            fd.update(phase="break", t1=t)
            r_, v_ = _rel(w, FEED_SLOT)
            w["log"].append(f"{tag}: feed moon caught at r {float(np.linalg.norm(r_)):.2f} -- "
                            + (f"{_dual_word(w)} (Lz {float(_cross(r_, v_)[2]):+.3f}, orbit a {_orbit_a(w, FEED_SLOT)[0]:.2f}) -- "
                               if rv else "") + "blasting it apart")
        elif not there and md_ok and t - fd["t0"] > 5.0:
            done = "the lift missed -- no feed moon"
    elif fd["phase"] in ("sweep", "drop") and not there:  # 2026-11-05 SCOOP
        done = f"the feed moon was lost in the {fd['phase']}"
    elif fd["phase"] == "sweep":
        _scoop_sweep(w, fd)
    elif fd["phase"] == "drop":
        if (not fd.get("xfer") and fd.get("t_round") is None
                and float(np.linalg.norm(_scoop_drop_need(w, fd)[0])) < DUAL_SCOOP_CIRC):
            fd["t_round"] = t                            # round on the lane: the team holds it DUAL_SCOOP_SETTLE more
        if not fd.get("xfer") and ((fd.get("t_round") is not None and t - fd["t_round"] > DUAL_SCOOP_SETTLE)
                                   or t - fd.get("t_arr", t) > DUAL_SCOOP_ROUND_T):
            fd.update(phase="break", t1=t)
            r_, v_ = _rel(w, FEED_SLOT)
            w["log"].append(f"{tag}: feed moon on the retro ring lane at r {float(np.linalg.norm(r_)):.2f} (orbit a "
                            f"{_orbit_a(w, FEED_SLOT)[0]:.2f}, Lz {float(_cross(r_, v_)[2]):+.3f}; scooped "
                            f"{(_pp(w, FEED_SLOT).m - fd['m_sw0']) * 1e4 if 'm_sw0' in fd else 0.0:.3f}e-4) -- blasting it apart")
        elif fd.get("xfer") and t - fd["t_x"] > DUAL_SCOOP_XFER_MAX * 0.5 * _scoop_period(
                w, 0.5 * (float(fd["x_q"]) + float(fd["lane"]))):
            _scoop_drop(w, fd, "the drop is overdue")
    elif not there:
        done = (f"feed moon broken up after {t - fd['t1']:.0f} su -- its fragments go round the "
                + (("polar ring" if w.get("mode") == MODE_POLAR else "retrograde ring backwards") if rv else "outer ring"))
    if done is None and fd["phase"] != "sweep" and t - fd.get("t_drop", fd["t0"]) > FEED_DEMO_TIMEOUT:
        done = f"gives up after {FEED_DEMO_TIMEOUT:.0f} su" + (" (the feed moon stays where it is)" if there else "")
        # (2026-11-05 SCOOP: a scooping feed counts from its drop; the sweep itself is bounded by DUAL_SCOOP_ORB_MAX)
    if done is not None:
        w["log"].append(f"{tag}: {done}")
        w["feed"] = None
        w["feed_cool"] = t + FEED_COOL
        if rv:
            _feed_retro_unset(w)


def _feed_update(w):
    """RING FEED state machine (scope 2026-10-22). Returns the moon the team must push now, or None."""
    sim = w["sim"]
    fd = w.get("feed")
    if fd is None:
        rf = w.get("ring_frac", 1.0)
        # AUTO REFILL (2026-10-24, user): an empty slot comes back on its own when the team is free
        if (w.get("farm_on", True) and w.get("mode", MODE_NORMAL) == MODE_NORMAL and not w.get("refill_catch")
                and w["team"].get("target") is None and refill_slot(w) is not None
                and sim.t >= w.get("refill_next", -1.0)):
            w["refill_next"] = sim.t + REFILL_COOL
            slot = refill_slot(w)
            w["log"].append(f"AUTO REFILL: slot {slot} is empty and the team is free -- lifting a new {slot}")
            _mode_set(w, MODE_FARM, target=slot)
            return None
        if (not w.get("farm_on", True) or w.get("mode", MODE_NORMAL) != MODE_NORMAL or w.get("herd")
                or w.get("feed_cool", -1e9) > sim.t):
            return None
        if FEED_STYLE == "demolish":
            tmf = w["team"]                      # 2026-11-02: a due feed interrupts ROUTINE work (trims, small orbit
            if (rf >= RING_LOW or FEED_SLOT in w["ids"] or w.get("refill_catch")   # fixes) -- with TRIM at 105 % the
                    or (tmf.get("target") is not None and tmf.get("cls") not in ("trim", "shape"))):   # team is never idle
                return None
            if tmf.get("target") is not None:
                w["log"].append(f"RING FEED interrupts the team's {tmf.get('cls')} job on {tmf.get('target')}")
                tmf.update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
            lane, why = _feed_lane(w)
            w["feed"] = dict(phase="lift", style="demolish", t0=sim.t, rf0=rf, lane=lane)
            w["home"][FEED_SLOT] = lane
            w["log"].append(f"RING FEED: the ring is down to {rf * 100:.0f} % -- lifting a feed moon to r {lane:.2f} "
                            f"to break it up there ({why})")
            _mode_set(w, MODE_FARM, target=FEED_SLOT)
            return None
        if rf >= RING_LOW:                               # OPPORTUNISTIC (2026-10-24): a good window -> go now
            if (FEED_STYLE != "plunge" or rf >= FEED_OPP or w.get("refill_catch")
                    or not all(n in w["ids"] for n in FEED_PAIR) or sim.t < w.get("opp_next", -1.0)):
                return None
            w["opp_next"] = sim.t + FEED_OPP_EVERY
            imp = max(FEED_PAIR, key=lambda n: _pp(w, n).m)
            tgt = [n for n in FEED_PAIR if n != imp][0]
            if any(float(np.linalg.norm(_rel(w, n)[0])) > R_EXIT for n in FEED_PAIR):
                return None
            best = _plunge_window(w, imp, tgt, [q for q in PLUNGE_QS if q <= FEED_OPP_Q])
            if best is None:
                return None
            r0, _ = _rel(w, imp)
            rn0 = float(np.linalg.norm(r0))
            mu0 = float(sim.particles[0].m)
            fd = w["feed"] = dict(phase="flip", sub="brake", style="plunge", imp=imp, tgt=tgt, t1=sim.t, tw0=sim.t,
                                  next_plan=sim.t, merges0=w["n_merge"], nuked=[], q=best[0], va=best[2],
                                  h_t=rn0 * best[2], E_t=-mu0 / (rn0 + best[0]), opp=True)
            w["log"].append(f"RING FEED (opportunistic): ring at {rf * 100:.0f} %, a good window -- braking {imp} to "
                            f"dive to {best[0]:.2f} into {tgt} (predicted crossing {math.degrees(best[1]):+.0f} deg)")
            return imp
        fd = w["feed"] = dict(phase="gather", t0=sim.t)
        w["log"].append(f"RING FEED: the ring is down to {w.get('ring_frac', 1.0) * 100:.0f} % -- the team will crash "
                        f"two moons into it")
    if not w.get("farm_on", True):
        w["log"].append("RING FEED stopped (RING FARM OFF)")
        w["feed"] = None
        return None
    if fd.get("style") == "demolish":
        _feed_demolish(w, fd)
        return None
    if fd["phase"] == "gather":
        missing = [n for n in FEED_PAIR if n not in w["ids"]]
        if w.get("mode", MODE_NORMAL) != MODE_NORMAL or w.get("refill_catch"):
            return None                                  # a lift or its catch is running
        if missing:
            _mode_set(w, MODE_FARM, target=missing[0])
            w["log"].append(f"RING FEED: lifting a new {missing[0]} off the star first (auto refill)")
            return None
        if FEED_STYLE == "plunge":
            imp = max(FEED_PAIR, key=lambda n: _pp(w, n).m)
            tgt = [n for n in FEED_PAIR if n != imp][0]
            fd.update(phase="flip", sub="window", style="plunge", imp=imp, tgt=tgt, t1=sim.t, tw0=sim.t,
                      next_plan=sim.t, merges0=w["n_merge"], nuked=[])
            w["log"].append(f"RING FEED: PLUNGE -- waiting for the window to drop {imp} past the star into {tgt}")
            return imp
        imp = min(FEED_PAIR, key=lambda n: _pp(w, n).m)
        tgt = [n for n in FEED_PAIR if n != imp][0]
        fd.update(phase="flip", sub="raise", imp=imp, tgt=tgt, t1=sim.t, merges0=w["n_merge"])
        w["log"].append(f"RING FEED: FAR TURN -- pushing {imp} out to {FLIP_R_FAR} where it is slow, turning it round "
                        f"there, then a STAR DIVE into {tgt} on the way back in")
    if fd["phase"] != "flip":
        return None
    imp, tgt = fd["imp"], fd["tgt"]
    if imp not in w["ids"] or tgt not in w["ids"]:
        if w["n_merge"] > fd.get("merges0", 0):
            how = ("STAR-DIVE" if fd.get("sub") == "guide" else
                   "MID-FLIP" if fd.get("sub") in ("raise", "out", "turn", "fall") else "HEAD-ON")
            w["log"].append(f"RING FEED: {how} CRASH after {sim.t - fd['t1']:.1f} sim units -- the debris goes into "
                            f"the ring")
        else:
            gone = imp if imp not in w["ids"] else tgt
            w["log"].append(f"RING FEED: lost {gone} before the crash (star / tide) -- no debris this time")
        w["feed"] = None
        w["feed_cool"] = sim.t + FEED_COOL
        return None
    if sim.t - fd["t1"] > FEED_TIMEOUT and fd.get("sub") != "window":
        w["log"].append(f"RING FEED gives up: no crash after {FEED_TIMEOUT:.0f} sim units")
        w["feed"] = None
        w["feed_cool"] = sim.t + FEED_COOL
        return None
    sub = fd["sub"]
    r, v = _rel(w, imp)
    rn = float(np.linalg.norm(r))
    if rn > R_EXIT or float(np.linalg.norm(_rel(w, tgt)[0])) > R_EXIT:
        return _feed_quit(w, f"{imp if rn > R_EXIT else tgt} is out of reach (beyond {R_EXIT:.1f})")
    if sub in ("window", "brake", "plunge", "oberth"):
        return _plunge_update(w, fd, imp, tgt, r, v, rn)
    if sub == "guide" and fd.get("style") == "plunge":
        if sim.t > fd["t_hit"] + DIVE_LATE:
            return _feed_quit(w, f"the side attack missed {tgt}")
        return imp
    if sub == "guide" and peri(w, imp) < ROCHE_R + 0.02:
        fd["sub"] = "aim"                                # SAFETY: the dive went too deep -> pull out, head-on
        w["log"].append(f"RING FEED: the dive went too deep ({peri(w, imp):.2f}) -- pulling {imp} out, head-on instead")
        return imp
    # 2026-10-24 FAR TURN (user: the flip ate its own impactor, 98 -> 28 %): turning an orbit round costs the least
    # where the moon is slowest -- raise the far point to FLIP_R_FAR, coast up, reverse the sideways speed there
    # (small), fall back backwards. ~1.0 of speed change instead of ~2.6 for the old sideways tilt.
    mu_s = float(sim.particles[0].m)
    lz = float(r[0] * v[1] - r[1] * v[0])
    if sub == "raise":
        el = kepler.elements(r, v, mu_s)
        if el is None or el[0] * (1.0 + el[1]) >= FLIP_R_FAR:
            fd["sub"] = "out"
            w["log"].append(f"RING FEED: {imp} is on its way out to {FLIP_R_FAR} -- coasting up")
    elif sub == "out":
        if float(r @ v) <= 0.0:                          # the far point: falling again
            th0 = np.array([-r[1], r[0], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9)
            fd.update(sub="turn", vt0=abs(float(v @ th0)), sgn=1.0 if lz > 0.0 else -1.0)
            w["log"].append(f"RING FEED: {imp} at the far point ({rn:.2f}, sideways speed {fd['vt0']:.2f}) -- turning it round")
    elif sub == "turn":
        if lz * fd["sgn"] < 0.0 and abs(lz) > 0.8 * fd["vt0"] * rn:
            fd.update(sub="fall", t_fall=sim.t, next_plan=sim.t)
            w["log"].append(f"RING FEED: {imp} flies backwards -- falling in, the dive is calculated on the way")
    elif sub == "fall":
        if sim.t >= fd["next_plan"]:
            fd["next_plan"] = sim.t + DIVE_PLAN_EVERY
            pl = _dive_pick(w, imp, tgt)
            if pl is not None:
                fd.update(sub="guide", plan=pl, t_dive=sim.t, t_hit=sim.t + pl["tof"], g_next=-1.0, dv=np.zeros(3))
                w["log"].append(f"RING FEED: STAR DIVE -- {imp} on a backwards intercept of {tgt}: hit in "
                                f"{pl['tof']:.1f} sim units at {pl['vrel']:.2f}, closest to the star {pl['q']:.2f}, "
                                f"speed change {pl['dv']:.2f}")
            elif float(r @ v) > 0.0 and sim.t - fd["t_fall"] > 2.0:   # past its low point without a dive: the old wait
                fd.update(sub="wait", t_wait=sim.t, next_plan=sim.t + 0.5)
                w["log"].append(f"RING FEED: no dive on the way in -- waiting {DIVE_DR} outside {tgt}'s lane")
    elif sub == "wait":
        if sim.t - fd["t_wait"] > DIVE_WAIT_MAX:
            fd["sub"] = "aim"
            w["log"].append("RING FEED: no dive window -- head-on instead")
        elif sim.t >= fd["next_plan"]:
            fd["next_plan"] = sim.t + DIVE_PLAN_EVERY
            pl = _dive_pick(w, imp, tgt)
            if pl is not None:
                fd.update(sub="guide", plan=pl, t_dive=sim.t, t_hit=sim.t + pl["tof"], g_next=-1.0, dv=np.zeros(3))
                w["log"].append(f"RING FEED: STAR DIVE -- {imp} on a backwards intercept of {tgt}: hit in "
                                f"{pl['tof']:.1f} sim units at {pl['vrel']:.2f}, closest to the star {pl['q']:.2f}, "
                                f"speed change {pl['dv']:.2f} (re-aimed every {DIVE_GUIDE_EVERY} by the same math)")
    elif sub == "guide":
        if sim.t > fd["t_hit"] + DIVE_LATE:
            fd["sub"] = "aim"
            w["log"].append(f"RING FEED: the dive missed {tgt} -- head-on instead")
    return imp


def _feed_quit(w, why):
    w["log"].append(f"RING FEED gives up: {why}")
    w["feed"] = None
    w["feed_cool"] = w["sim"].t + FEED_COOL
    return None


def _plunge_predict(w, imp, tgt, q, t_brake):
    """PLUNGE by calculation: brake at mid-brake onto the ellipse apoapsis-here / periapsis q, half an orbit to q,
    PLUNGE_NUKES nukes' dv prograde there, universal-Kepler coast out to the target's distance; the target by Kepler.
    -> (miss angle at the crossing, apoapsis speed) or None."""
    mu = float(w["sim"].particles[0].m)
    ri, vi = _rel(w, imp)
    rt, vt = _rel(w, tgt)
    r0, v0 = kepler.propagate(ri, vi, 0.5 * t_brake, mu)
    rn = float(np.linalg.norm(r0))
    if q >= rn:
        return None
    rh = r0 / rn
    hv = _cross(r0, v0)
    hh = hv / max(float(np.linalg.norm(hv)), 1e-12)
    th = _cross(hh, rh)
    a = 0.5 * (rn + q)
    va = math.sqrt(mu * (2.0 / rn - 1.0 / a))
    t_half = math.pi * math.sqrt(a ** 3 / mu)
    vp = math.sqrt(mu * (2.0 / q - 1.0 / a))
    m = _pp(w, imp).m
    dvn = 0.0
    for _ in range(PLUNGE_NUKES):
        J = min(J_NUKE_MAX, 0.9 * m * V_EJ)
        m -= J / V_EJ
        dvn += J / max(m, 1e-12)
    rp, vpv = -rh * q, -th * (vp + dvn)
    R_t = float(np.linalg.norm(rt))
    t_lo, t_hi = 0.0, None
    for k in range(1, 81):                          # first time out at the target's distance (scan + bisection)
        x, _ = kepler.propagate(rp, vpv, 0.05 * k, mu)
        if float(np.linalg.norm(x)) >= R_t:
            t_lo, t_hi = 0.05 * (k - 1), 0.05 * k
            break
    if t_hi is None:
        return None
    for _ in range(18):
        tm_ = 0.5 * (t_lo + t_hi)
        x, _ = kepler.propagate(rp, vpv, tm_, mu)
        t_lo, t_hi = (tm_, t_hi) if float(np.linalg.norm(x)) < R_t else (t_lo, tm_)
    xc, _ = kepler.propagate(rp, vpv, t_hi, mu)
    xt, _ = kepler.propagate(rt, vt, 0.5 * t_brake + t_half + t_hi, mu)
    miss = (math.atan2(xc[1], xc[0]) - math.atan2(xt[1], xt[0]) + math.pi) % (2.0 * math.pi) - math.pi
    return miss, va


def _plunge_aim(w, fd, imp, tgt, r, v, t_p):
    """AIM THE NUKES (calculation): from where the moon will be at the blasts (Kepler), Lambert to the target's future
    position for each flight time; the nukes' push goes along the needed change (fastest hit within their reach)."""
    sim = w["sim"]
    mu = float(sim.particles[0].m)
    tb = max(t_p - PLUNGE_LEAD, 0.0) + 0.25              # the blasts: ~0.25 su after the launch
    rb, vb = kepler.propagate(r, v, tb, mu)
    rt, vt = _rel(w, tgt)
    m = _pp(w, imp).m
    cap = 0.0
    for _ in range(PLUNGE_NUKES):
        J = min(J_NUKE_MAX, 0.9 * m * V_EJ); m -= J / V_EJ; cap += J / max(m, 1e-12)
    best = None
    for tof in PLUNGE_TOF:
        rtf, vtf = kepler.propagate(rt, vt, tb + float(tof), mu)
        sol = kepler.lambert(rb, rtf, float(tof), mu, retro=False)
        if sol is None:
            continue
        dvv = sol[0] - vb
        dv = float(np.linalg.norm(dvv))
        if dv > cap * 1.1:
            continue
        vrel = float(np.linalg.norm(sol[1] - vtf))
        if best is None or vrel > best["vrel"]:
            best = dict(tof=float(tof), dv=dv, dir=dvv / max(dv, 1e-12), vrel=vrel)
    if best is None:
        fd["ob_dir"], fd["ob_dv"] = None, cap
    else:
        fd.update(ob_dir=best["dir"], ob_dv=best["dv"], ob_vrel=best["vrel"], t_hit=sim.t + tb + best["tof"])


def _plunge_window(w, imp, tgt, qs):
    """The deepest periapsis in qs whose predicted crossing is within PLUNGE_WIN of the target -> (q, miss, va) or None."""
    mu = float(w["sim"].particles[0].m)
    r, v = _rel(w, imp)
    rn = float(np.linalg.norm(r))
    amax = 2.0 * F_LASER / _pp(w, imp).m * DIVE_EFF
    for q in qs:
        a = 0.5 * (rn + q)
        dvb = abs(float(np.linalg.norm(v)) - math.sqrt(mu * (2.0 / rn - 1.0 / a)))
        pr = _plunge_predict(w, imp, tgt, q, dvb / amax)
        if pr is not None and abs(pr[0]) < PLUNGE_WIN:
            return q, pr[0], pr[1]
    return None


def _plunge_update(w, fd, imp, tgt, r, v, rn):
    """PLUNGE phase machine (scope.md 2026-10-24): window -> brake -> plunge -> oberth -> guide (Lambert, prograde)."""
    sim = w["sim"]
    sub = fd["sub"]
    mu = float(sim.particles[0].m)
    if sub == "window":
        if sim.t - fd["tw0"] > PLUNGE_WAIT_MAX:
            return _feed_quit(w, f"no plunge window in {PLUNGE_WAIT_MAX:.0f} sim units")
        if sim.t >= fd["next_plan"]:
            fd["next_plan"] = sim.t + DIVE_PLAN_EVERY
            best = _plunge_window(w, imp, tgt, PLUNGE_QS)  # the DEEPEST dive that fits (most Oberth energy)
            if best is not None:
                fd.update(sub="brake", q=best[0], va=best[2], t1=sim.t,
                          h_t=rn * best[2], E_t=-mu / (rn + best[0]))     # the planned ellipse (energy, ang. momentum)
                w["log"].append(f"RING FEED: PLUNGE window -- braking {imp} to dive to {best[0]:.2f} from the star "
                                f"(predicted crossing {math.degrees(best[1]):+.0f} deg from {tgt})")
    elif sub == "brake":
        need = _feed_need(w, imp)[0]
        if float(np.linalg.norm(need)) < 0.01 or kepler.periapsis(r, v, mu) <= fd["q"] + 0.01:
            fd["sub"] = "plunge"
            w["log"].append(f"RING FEED: brake done -- {imp} falls toward the star (periapsis "
                            f"{kepler.periapsis(r, v, mu):.2f}), ships to its tail")
    elif sub == "plunge":
        el = kepler.elements(r, v, mu)
        if el is None or float(r @ v) > 0.0:
            if fd.get("ob_dir") is None:
                return _feed_quit(w, f"{imp} passed the star before the nukes were aimed")
            fd["sub"] = "oberth"
            fd["t_ob"] = sim.t
        else:
            a, e, E, n = el
            t_p = (2.0 * math.pi - (E - e * math.sin(E))) / n
            if t_p <= PLUNGE_PREP and sim.t >= fd.get("aim_next", -1.0):
                fd["aim_next"] = sim.t + DIVE_GUIDE_EVERY      # re-aimed while falling: the ships take the side early
                _plunge_aim(w, fd, imp, tgt, r, v, t_p)
            if t_p <= PLUNGE_LEAD:
                fd["sub"] = "oberth"
                fd["t_ob"] = sim.t
                if fd.get("ob_dir") is None:
                    w["log"].append(f"RING FEED: OBERTH -- {imp} at {rn:.2f}: no aimed hit in reach, nukes straight ahead")
                else:
                    w["log"].append(f"RING FEED: OBERTH -- {imp} at {rn:.2f}, {t_p:.2f} su before periapsis: nukes aimed "
                                    f"for {fd['ob_dv']:.2f} -> hit {tgt} in {fd['t_hit'] - sim.t:.2f} su at "
                                    f"{fd['ob_vrel']:.2f}")
    elif sub == "oberth":
        if float(r @ v) > 0.0 and (len(fd["nuked"]) >= PLUNGE_NUKES or sim.t - fd.get("t_ob", sim.t) > 1.0) \
                and not any(nk["target"] == imp for nk in w["nukes"].values()):
            # after the burn the hit is PICKED AGAIN from the real speed (the blasts never deliver exactly the plan)
            ri, vi = r, v
            rt, vt = _rel(w, tgt)
            amax = 2.0 * F_LASER / _pp(w, imp).m * PLUNGE_EFF
            best = None
            for tof in PLUNGE_TOF:
                rtf, vtf = kepler.propagate(rt, vt, float(tof), mu)
                sol = kepler.lambert(ri, rtf, float(tof), mu, retro=False)
                if sol is None:
                    continue
                V1, V2 = sol
                dv = float(np.linalg.norm(V1 - vi))
                if dv > amax * float(tof):
                    continue
                vrel = float(np.linalg.norm(V2 - vtf))
                if best is None or vrel > best["vrel"]:
                    best = dict(tof=float(tof), dv=dv, vrel=vrel)
            if best is None:
                return _feed_quit(w, f"no side-attack path from {imp} to {tgt} after the Oberth burn")
            fd.update(sub="guide", retro=False, plan=best, t_dive=sim.t, t_hit=sim.t + best["tof"], g_next=-1.0,
                      dv=np.zeros(3))
            w["log"].append(f"RING FEED: SIDE ATTACK -- {imp} at {float(np.linalg.norm(v)):.2f} after the burn: hit "
                            f"{tgt} in {best['tof']:.2f} su at {best['vrel']:.2f}, speed change {best['dv']:.2f}")
    return imp


def _feed_need(w, T):
    """The push for impactor T in each stage of the feed (see _feed_update)."""
    st = w["sim"].particles[0]
    fd = w.get("feed") or {}
    sub = fd.get("sub", "tilt")
    r, v = _rel(w, T)
    rn = float(np.linalg.norm(r))
    rh = r / max(rn, 1e-9)
    th = _cross([0.0, 0.0, 1.0], rh)
    th /= max(float(np.linalg.norm(th)), 1e-9)
    vh = v / max(float(np.linalg.norm(v)), 1e-9)
    if sub == "window":
        return np.zeros(3), -vh, "now"                   # PLUNGE: ships take the front station for the brake
    if sub == "brake":                                   # onto the PLANNED ellipse at wherever the moon is now
        hv = _cross(r, v)
        th_ = _cross(hv / max(float(np.linalg.norm(hv)), 1e-12), rh)
        mu = float(st.m)
        vt_d = fd["h_t"] / rn
        vr_d = -math.sqrt(max(2.0 * (fd["E_t"] + mu / rn) - vt_d * vt_d, 0.0))
        need = th_ * vt_d + rh * vr_d - v
        return need, (need if float(np.linalg.norm(need)) > 1e-9 else -vh), "now"
    if sub == "plunge":                                  # no push on the way in (it would lift the periapsis);
        d = fd.get("ob_dir")                             # the ships move to the side the nukes will push from
        return np.zeros(3), (vh if d is None else d), "now"
    if sub == "oberth":                                  # nukes (+ lasers) along the aimed change, else straight ahead
        d = fd.get("ob_dir")
        d = vh if d is None else d
        return d * fd.get("ob_dv", 1.0), d, "now"
    if sub in ("wait", "aim") and fd.get("tgt") in w["ids"]:
        # a flat backwards orbit sized (vis-viva) to the target's distance (+ DIVE_DR while waiting for a dive)
        a_t = float(np.linalg.norm(_rel(w, fd["tgt"])[0])) + (DIVE_DR if sub == "wait" else 0.0)
        vw = -th * math.sqrt(max(st.m, 1e-9) * max(2.0 / rn - 1.0 / a_t, 0.0))
        need = vw - v
        return need, need, "now"
    if sub == "guide" and fd.get("tgt") in w["ids"]:
        sim = w["sim"]
        if sim.t >= fd.get("g_next", -1.0):
            fd["g_next"] = sim.t + DIVE_GUIDE_EVERY
            fd["dv"] = _dive_guide(w, T, fd["tgt"], fd["t_hit"], fd.get("retro", True))
        need = fd["dv"]
        return need, (need if float(np.linalg.norm(need)) > 1e-9 else vh), "now"
    if sub == "raise":
        return vh, vh, "now"                             # FAR TURN: prograde, stretch the orbit out
    if sub in ("out", "fall"):
        return np.zeros(3), vh, "now"
    if sub == "turn":                                    # reverse the sideways speed, keep the radial one
        th_ = np.array([-r[1], r[0], 0.0]) / max(math.hypot(r[0], r[1]), 1e-9) * fd.get("sgn", 1.0)
        vt_now = v - float(v @ rh) * rh
        need = -fd.get("vt0", 0.0) * th_ - vt_now
        return need, (need if float(np.linalg.norm(need)) > 1e-9 else vh), "now"
    # TILT: only SIDEWAYS to the motion (it never slows, so it never falls), toward the backwards circular velocity
    vc = math.sqrt(max(st.m, 1e-9) / rn)
    dv = -vc * th - v
    dn = float(np.linalg.norm(dv))
    if dn < 0.005:
        return np.zeros(3), th, "now"
    dperp = dv - float(dv @ vh) * vh
    if float(np.linalg.norm(dperp)) < 0.15 * dn:         # exactly backwards: start by tipping it up
        hv = _cross(r, v)
        dperp = hv / max(float(np.linalg.norm(hv)), 1e-12) * dn
    d = dperp / max(float(np.linalg.norm(dperp)), 1e-12) + (vc - float(np.linalg.norm(v))) * vh * 4.0 \
        - float(v @ rh) * rh * 2.0
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    return d, d, "now"


def _race_gate(w, k):
    st = w["sim"].particles[0]
    r, deg, z = RACE_GATES[k % len(RACE_GATES)]
    a = math.radians(deg)
    return np.array([st.x + r * math.cos(a), st.y + r * math.sin(a), st.z + z])


def _race_grid(w, i):
    """Side by side on the start line (G0), 0.15 apart radially."""
    g = _race_gate(w, 0)
    st = np.array(w["sim"].particles[0].xyz)
    rh = (g - st) / max(float(np.linalg.norm(g - st)), 1e-9)
    return g + rh * (0.075 if i == 0 else -0.075)


def _race_off(w, why):
    if w.get("race"):
        w["log"].append(f"RACE called off: {why}")
    w["race"] = None


def _race_update(w):
    """The team is free: line up, then count gates, laps and wins (scope 2026-10-22 IDLE RACE)."""
    sim = w["sim"]
    rc = w.get("race")
    if rc is None:
        rc = w["race"] = dict(phase="grid", ships={sn: dict(gate=1, lap=0, t_lap=0.0) for sn in SHIPS},
                              score={sn: 0 for sn in SHIPS}, laps={})
        w["log"].append("RACE: nothing to do -- the ships line up on the grid")
    if rc["phase"] == "grid":
        if all(float(np.linalg.norm(np.array(_pp(w, sn).xyz) - _race_grid(w, i))) < RACE_GRID_R
               for i, sn in enumerate(SHIPS)):
            rc["phase"] = "go"
            for sn in SHIPS:
                rc["ships"][sn].update(gate=1, lap=0, t_lap=sim.t)
            w["log"].append("RACE: lights out!")
        return
    n = len(RACE_GATES)
    for i, sn in enumerate(SHIPS):
        s = rc["ships"][sn]
        x = np.array(_pp(w, sn).xyz)
        dg = float(np.linalg.norm(x - _race_gate(w, s["gate"])))
        prev = s.get("dprev", 9.0)
        s["dprev"] = dg
        if not (prev < RACE_GATE_R and dg > prev):     # counted at the closest pass (moving away again)
            continue
        s["dprev"] = 9.0
        if s["gate"] % n == 0:                         # the finish line
            s["lap"] += 1
            lt = (sim.t - s["t_lap"]) / SIM_RATE
            s["t_lap"] = sim.t
            L = rc["laps"].setdefault(s["lap"], {})
            L[sn] = lt
            if len(L) == len(SHIPS):
                win = min(L, key=L.get)
                rc["score"][win] += 1
                other = [k for k in SHIPS if k != win][0]
                w["log"].append(f"RACE lap {s['lap']}: {win} ({RACE_PILOTS[SHIPS.index(win)]['name']}) "
                                f"{L[win]:.1f} s vs {L[other]:.1f} s -> wins by {L[other] - L[win]:.1f} s | score "
                                f"ship0 {rc['score']['ship0']} - {rc['score']['ship1']} ship1")
                rc["laps"].pop(s["lap"])
        s["gate"] += 1


def _race_accel(w, i, x, v):
    """Racing steering: same engine, same gravity (felt, not cancelled), only the target changes."""
    rc = w["race"]
    vs = np.array(w["sim"].particles[0].vxyz)
    if rc["phase"] == "grid":                          # fly to the grid spot and hold it
        P, via = _route(w, x, _race_grid(w, i))
        a = (vs + _clip(K_POS * (P - x), V_CLOSE) - v) / TAU_V - grav(w, x)
        return _clip(a, A_SHIP)
    pl = RACE_PILOTS[i]
    s = rc["ships"][SHIPS[i]]
    g, gn = _race_gate(w, s["gate"]), _race_gate(w, s["gate"] + 1)
    aim, _ = _route(w, x, g)
    d = aim - x
    dg = float(np.linalg.norm(d))
    dh = d / max(dg, 1e-9)
    if dg < RACE_LEAD_D:                               # the racing line: start bending toward the next gate
        u = (gn - g) / max(float(np.linalg.norm(gn - g)), 1e-9)
        dh = dh + u * pl["lead"] * (1.0 - dg / RACE_LEAD_D)
        dh /= max(float(np.linalg.norm(dh)), 1e-9)
    vw = vs + dh * pl["v"]
    return _clip((vw - v) / RACE_TAU, A_SHIP)


def ships_step(w, h, grabbed=()):
    """The team, once per frame after the integrator: contacts, fuses, the job, flight, lasers, nukes."""
    sim = w["sim"]
    if sim is None or h <= 0.0:
        return
    e0 = energy(w)
    # STELLAR WEATHER: a flare/CME applies ONE directional light-pressure kick to moons inside its cone. It is
    # ablative only in the sense of the existing light_push (momentum + heat, no mass loss).
    f = w.get("flare")
    if f is not None and not f.get("applied"):
        st = sim.particles[0]
        sx = np.array(st.xyz)
        fd = np.asarray(f["dir"], dtype=float)
        for bn, c, r, m, _, _ in bodies(w)[1:]:
            d = c - sx
            dd = float(np.linalg.norm(d))
            if dd <= 1e-9:
                continue
            cang = float((d / dd) @ fd)
            if cang >= FLARE_COS:
                J = FLARE_J * f.get("amp", 1.0) * (r / 0.085) ** 2
                light_push(w, bn, fd * J)
                w["log"].append(f"STAR FLARE: {bn} caught the CME (cos {cang:.2f}, J {J:.1e})")
        f["applied"] = True
    _feed_retro_check(w)                                 # 2026-11-05 RETRO FEED: DUAL RING left -> abandoned
    rc = w.get("refill_catch")
    if rc and rc not in w["ids"]:
        w["refill_catch"] = None
        w["log"].append("REFILL: catch target gone")
    # 1. what touched what during the step (recorded by the resolver)
    for nm, (other, pos) in list(w["contacts"].items()):
        if nm in w["ids"]:
            if kind(nm) == "nuke":
                detonate(w, nm, pos, f"hit {other}")
            else:
                wreck(w, nm, other)
    w["contacts"].clear()
    # 2. nukes in flight: fuse
    for nm in list(w["nukes"]):
        nk = w["nukes"][nm]
        if nm not in w["ids"]:
            w["nukes"].pop(nm)
            continue
        x = np.array(_pp(w, nm).xyz)
        tg = nk["target"]
        if nk.get("deflect"):                           # DEFLECTOR: goes off the frame after the shatter, where it is
            if nk.get("go") is not None and sim.t > nk["go"]:
                detonate(w, nm, x, "DEFLECTOR, one frame after the shatter")
            elif nk.get("go") is None and sim.t - nk["t0"] > nk["tmax"]:
                detonate(w, nm, x, "timer: DEFLECTOR without a shatter")
            continue
        if tg in w["ids"]:
            pt = _pp(w, tg)
            surf = float(np.linalg.norm(x - np.array(pt.xyz))) - pt.r
            if surf <= nk.get("fuse", FUSE):
                detonate(w, nm, x, f"fuse at {surf:.3f} above {tg}")
                continue
            if nk["prev"] is not None and surf > nk["prev"] and nk["prev"] < nk.get("near", FUSE_NEAR):
                detonate(w, nm, x, f"closest approach {nk['prev']:.3f} above {tg}")
                continue
            nk["prev"] = surf
        if sim.t - nk["t0"] > NUKE_LIFE:
            detonate(w, nm, x, "timer: MISS")
    # 3. toy rule 2: replacements
    for i, sn in enumerate(SHIPS):
        s = w["ships"][sn]
        if sn not in w["ids"] and s["dead_until"] is not None and sim.t >= s["dead_until"]:
            _add_ship(sim, i)
            w["ids"].append(sn)
            s["dead_until"] = None
            w["log"].append(f"NEW SHIP {sn} on the park orbit (toy rule 2)")
    # 3a. STAR HERDING: above every job and mode except a moon in danger and a running refill
    if _herd_update(w):
        if w.get("race"):
            _race_off(w, "the star is drifting off")
        if w.get("mode") == MODE_ROSETTE:            # the formation needs both ships: lob from it
            _rosette_step(w, h)
            for sn in SHIPS:
                _herd_fire(w, sn, max_r=2.0)
        else:
            _herd_step(w, h)
        w["E_ext"] += energy(w) - e0
        return
    # 3a2. UPKEEP INSIDE MODES (2026-10-24 ~20:30): a fat mode moon is trimmed by the normal team, the formation waits
    upkeep = _mode_upkeep(w)
    # 3b. MANUAL REFILL / ROSETTE: custom two-ship jobs, never selected by a moon error.
    if w.get("mode") in (MODE_FARM, MODE_ROSETTE) + TRACK_MODES and w.get("race"):
        _race_off(w, f"mode {w.get('mode')}")
    if w.get("mode") == MODE_FARM:
        _farm_step(w, h)
        w["E_ext"] += energy(w) - e0
        return
    # 2026-11-05 RETRO FEED (scope.md): inside DUAL RING's KEEP the team leaves C's hold for the feed (lift, catch, blast)
    # while C sits on its lane; C off its hold takes the team back (rf_c)
    rf_on = _feed_retro_on(w) and not upkeep
    rf_c = rf_on and _feed_retro_hold_c(w)
    if rf_on and not rf_c and w.get("farm") is not None:
        _farm_step(w, h)                                 # the lift, flown like MODE_FARM's (the mode stays DUAL RING)
        w["E_ext"] += energy(w) - e0
        return
    rf_team = rf_on and not rf_c and FEED_SLOT in w["ids"]
    refill_c = w.get("mode") in DUAL_KINDS and (w.get("star") or {}).get("phase") == "refill"   # 2026-11-05 RETRO REFILL
    if refill_c and not upkeep and (w.get("farm") or {}).get("slot") == "C":
        _farm_step(w, h)                                 # the new C's backwards lift (the mode stays DUAL RING)
        w["E_ext"] += energy(w) - e0
        return
    if w.get("mode") == MODE_ROSETTE and not upkeep:
        _rosette_step(w, h)
        w["E_ext"] += energy(w) - e0
        return
    # 2026-11-12 C3 FREE FEED: inside FREE the feed's lift is flown here, and while F exists the team works on F (catch,
    # then the demolition) through the normal job code below -- restricted to F, so no moon is reshaped toward home
    ff_team = False
    if w.get("mode") == MODE_FREE and not upkeep and FREE_FEED:
        _feed_free_update(w)
        fdf = w.get("feed") or {}
        if fdf.get("free") and w.get("farm") is not None:
            _farm_step(w, h)
            w["E_ext"] += energy(w) - e0
            return
        ff_team = bool(fdf.get("free")) and FEED_SLOT in w["ids"]
    if w.get("mode") in TRACK_MODES and not upkeep and not ff_team:   # 2026-10-26 NEW FORMATIONS: the orbit tracker
        _form_step(w, h)
        w["E_ext"] += energy(w) - e0
        return
    # 4. the job: the moon whose orbit is furthest off its target
    tm = w["team"]
    demo_open = sim.t >= w.get("demo_ok_t", DEMO_COOL) and float(w.get("ring_frac", 1.0)) < DEMO_ROOM
    imp = (w.get("feed") or {}).get("imp")             # 2026-10-24: the moon being flipped for a ring feed is never
    xs0 = np.array(sim.particles[0].xyz)               # 2026-10-24: a moon beyond R_EXIT (a wide but bound orbit) is out
    far = {b[0] for b in bodies(w)[1:] if float(np.linalg.norm(np.asarray(b[1]) - xs0)) > R_EXIT}   # of reach until it is back
    moons = [b[0] for b in bodies(w)[1:] if b[0] not in grabbed and b[0] not in far and kind(b[0]) == "moon"    # demolished (it is crashed anyway)
             and (b[3] >= MIN_MASS * w["mass0"].get(b[0], b[3]) or not demo_open or b[0] == imp
                  or (b[0] == FEED_SLOT and _scoop_busy(w)))]   # 2026-11-05 SCOOP: F is broken up at the ring lane only
    if ff_team:                                          # 2026-11-12 C3: in FREE the team only works on F
        moons = [nm for nm in moons if nm == FEED_SLOT]
    errs = {}
    for nm in moons:                                  # (orbit error D in speed units, size error |a / a_target - 1|)
        p = _pp(w, nm)
        errs[nm] = (orbit_err(w, *_xv(p), p.m, target_a(w, nm)), size_err(w, nm))
    small = [b[0] for b in bodies(w)[1:] if b[0] not in grabbed
             and b[3] < (_c_min_mass(w) if b[0] == "C" else MIN_MASS) * w["mass0"].get(b[0], b[3])
             and demo_open and b[0] != imp and not (b[0] == FEED_SLOT and _scoop_busy(w))]
    fdd = w.get("feed") or {}
    if (fdd.get("style") == "demolish" and fdd.get("phase") == "break" and FEED_SLOT in w["ids"]
            and FEED_SLOT not in grabbed and FEED_SLOT not in small):
        small.insert(0, FEED_SLOT)                       # DEMOLITION FEED: break the caught feed moon up
    # priorities: DANGER (orbit dips toward the Roche limit) > orbit off. No slots (2026-10-22).
    danger = {}
    fdv = w.get("feed") or {}
    for nm in moons:
        q = peri(w, nm)
        if (nm == fdv.get("imp") and fdv.get("sub") in ("guide", "brake", "plunge", "oberth")
                and q > ROCHE_R + 0.02):
            continue                                     # a PLANNED star dive is not a danger (above Roche + margin)
        if q < DANGER_Q:
            danger[nm] = q

    ps = pair_state(w)
    coast = bool(w.get("coast", False))
    lo = w.get("mode_c_lo", PAIR_C_LO)
    hi = w.get("mode_c_hi", PAIR_C_HI)
    # C is trusted only away from the close pass (the osculating distances jump while they turn round each other).
    # COAST = the remote mode deliberately lets the pair pass without a burn.
    pair_off = (ps is not None and not coast and ps[1] > math.radians(60.0) and not (lo <= ps[0] <= hi)
                and pair_entry(w) is None)           # PAIR LANE ENTRY: a parked / crossing member is not "the pair off"
    # FIDGET FIX (2026-10-22): a job only STARTS on what is real -- the pair's sizes jump during the close pass, and
    # C wobbles across the band edge by itself (start only beyond PAIR_HYST; a running job still aims PAIR_AIM inside)
    pair_far = ps is None or ps[1] > math.radians(60.0)
    pair_off_start = pair_off and not (lo - PAIR_HYST <= ps[0] <= hi + PAIR_HYST)

    def needs_fix(nm):
        if coast and nm in PAIR and nm not in danger:
            return False
        size_bad = errs[nm][1] > 3.0 * SIZE_TOL and (nm not in PAIR or pair_far)
        return (nm in danger or errs[nm][0] > 2.0 * D_SHAPE or size_bad
                or (pair_off_start and nm == PAIR[0]))

    star_mode = w.get("mode") in STAR_KINDS and not upkeep and not rf_team and not refill_c
    if star_mode and w.get("mode") in DUAL_KINDS and (w.get("star") or {}).get("stage") == "keep" and \
            (pair_off_start or tm.get("target") == PAIR[0] and tm.get("mode") == "fix" and pair_off):
        star_mode = False                                # 2026-11-05: in KEEP the pair's C band outranks C's hold
        if tm.get("mode") == "star":
            tm.update(target=None, mode=None, cls=None)
    if star_mode and _danger_moons(w):
        star_mode = False                                # 2026-11-05: a moon heading for the star outranks the star job
    star_phase = (w.get("star") or {}).get("phase", "")
    if star_mode:
        smn = (w.get("star") or {}).get("moon", "C")
        want = smn if (star_phase in ("brake", "boost", "catch", "hold", "circ", "coast")
                       or (star_phase == "plunge" and (w.get("star") or {}).get("H"))) and smn in w["ids"] else None
        tm["target"] = want
        tm["mode"] = "star" if want else None
    if (refill_c and w.get("refill_catch") == "C" and tm.get("target") != "C" and "C" not in danger
            and "C" not in grabbed):                     # RETRO REFILL: the catch of the new C
        tm.update(target="C", mode="fix", cls="shape", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
    if (rf_team and w.get("refill_catch") == FEED_SLOT and tm.get("target") != FEED_SLOT and not danger
            and FEED_SLOT not in grabbed):               # RETRO FEED: the catch of F (again after a turn on C's hold)
        tm.update(target=FEED_SLOT, mode="fix", cls="shape", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
    if (rf_team and (w.get("feed") or {}).get("phase") == "drop" and tm.get("target") != FEED_SLOT and not danger
            and FEED_SLOT not in grabbed):               # 2026-11-05 SCOOP: the drop (again after a turn on C's hold)
        tm.update(target=FEED_SLOT, mode="fix", cls="shape", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
    # RING FEED: the flip outranks every job except a moon in DANGER (and the hand holding the impactor)
    feeding = False
    if not star_mode and w.get("mode", MODE_NORMAL) == MODE_NORMAL:
        fi = _feed_update(w)
        if fi is not None and not danger and fi not in grabbed:
            feeding = True
            if tm["target"] != fi or tm.get("mode") != "feed":
                tm.update(target=fi, mode="feed", cls="feed", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
        elif tm.get("mode") == "feed":
            tm.update(target=None, mode=None)
    T = tm["target"]
    demo = tm.get("mode") == "demolish"
    if coast and T in PAIR and not demo:
        w["log"].append(f"MODE coast: team holds fire on {T}")
        T = tm["target"] = None
        tm["mode"] = None
    if T is not None and demo and T not in small:
        if T not in w["ids"]:
            w["log"].append(f"TEAM: {T} is gone -- its lane is free for a new moon")
        else:
            w["log"].append(f"TEAM drops the demolition of {T} ({'in your hand' if T in grabbed else 'no longer small'})")
        T = tm["target"] = None
        tm["mode"] = None
    elif T is not None and not demo and T not in errs:
        why = ("in your hand" if T in grabbed else "gone" if T not in w["ids"] else
               f"down to {MIN_MASS * 100:.0f} % of its mass: it will be demolished")
        w["log"].append(f"TEAM drops {T} ({why})")
        T = tm["target"] = None
    if T is not None and not demo and not star_mode:
        if T in danger:
            tm["cls"] = "danger"
        elif tm.get("cls") == "danger":
            tm["cls"] = "shape"
        if [n for n in danger if n != T] and T not in danger:
            w["log"].append(f"TEAM leaves {T}: {min((n for n in danger if n != T), key=danger.get)} is heading for the star")
            T = tm["target"] = None
    if (fdd.get("style") == "demolish" and fdd.get("phase") == "break" and FEED_SLOT in w["ids"]
            and FEED_SLOT not in grabbed and not danger and not star_mode
            and not (T == FEED_SLOT and tm.get("mode") == "demolish")):
        if T is not None:                                # the caught feed moon eats ring while it waits: it goes first
            w["log"].append(f"TEAM leaves {T} for the feed moon")
        T = None
    if T is None and small and not star_mode:
        T = small[0]
        tm.update(target=T, mode="demolish", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"TEAM: blasting the feed moon {T} apart on the outer ring" if T == FEED_SLOT else
                        f"TEAM: {T} is down to {_pp(w, T).m / w['mass0'].get(T, 1.0) * 100:.0f} % -- blasting it "
                        f"apart for the ring (its lane then waits for a new moon)")
    demo = tm.get("mode") == "demolish" and T is not None
    if T is not None and tm.get("mode") == "trim" and _pp(w, T).m <= TRIM_LO * (mass_target(T) or 0.0):
        w["log"].append(f"TEAM done: {T} trimmed to {_pp(w, T).m / mass_target(T) * 100:.0f} % of its design mass after "
                        f"{sim.t - tm['t0']:.1f} sim units")
        T = tm["target"] = None
    if T is not None and tm.get("mode") == "trim":       # progress mark: the best mass so far and when it was reached
        mT = _pp(w, T).m
        if mT < tm.get("trim_best", (1e9, 0.0))[0] * 0.98 or tm.get("trim_best_for") != (T, tm["t0"]):
            tm["trim_best"], tm["trim_best_for"] = (mT, sim.t), (T, tm["t0"])
    if T is not None and tm.get("mode") == "trim" and (sim.t - tm["trim_best"][1] > TRIM_TIMEOUT
                                                          or (T in errs and errs[T][0] > TRIM_ORBIT_MAX
                                                              and w.get("mode", MODE_NORMAL) == MODE_NORMAL)):
        # (in a mode the moons are off their normal targets on purpose: only the timeout applies there)
        # 2026-10-24 TRIM WATCHDOG: a trim fires only with BOTH ships in place; if the two beams don't cancel, the orbit
        # drifts, the stations become unreachable and the job never ends -- seen: 2700 su stuck, feeds blocked, C 557 %
        why = (f"its orbit is off by {errs[T][0]:.3f} -- that comes first" if T in errs and errs[T][0] > TRIM_ORBIT_MAX
               else f"no progress for {TRIM_TIMEOUT:.0f} sim units")
        w["log"].append(f"TEAM drops the trim of {T}: {why}")
        w.setdefault("trim_drop_t", {})[T] = sim.t
        T = tm["target"] = None
        tm["mode"] = None
    if (T is not None and not demo and tm.get("mode") != "trim" and not star_mode and not feeding and T not in danger and errs[T][0] < D_SHAPE
            and errs[T][1] < SIZE_TOL and not (pair_off and T == PAIR[0])):
        mm = _pp(w, T).m
        w["log"].append(f"TEAM done: {T}'s orbit is back after {sim.t - tm['t0']:.1f} sim units (pushed "
                        f"{tm['J'] / mm:.3f} of speed, {T} lost {tm['dm'] / (mm + tm['dm']) * 100:.1f} % of its mass)")
        if T == w.get("refill_catch"):
            w["refill_catch"] = None
            w["log"].append("REFILL: catch complete")
        T = tm["target"] = None
    # PAIR GATE (2026-10-28): a fix / trim on a pair member stops while the pair is inside its swap window; the
    # job is picked again once they are apart (a danger rescue is never paused)
    busy = pair_busy(w)
    if (T is not None and T in PAIR and busy and tm.get("mode") in ("fix", "trim") and tm.get("cls") != "danger"
            and not star_mode and not pair_exempt(w, T)):   # PAIR LANE ENTRY: parking / crossing goes on
        w["log"].append(f"TEAM pauses the {tm['mode']} of {T}: the pair is inside its swap window "
                        f"({math.degrees(pair_state(w)[1]):.0f} deg apart)")
        T = tm["target"] = None
        tm["mode"] = None
    # RL BRAIN (2026-10-24, scope.md): in normal mode with no danger and no feed, the brain may pick the job
    # (FIX / TRIM a moon) or HOLD the team; None = the rules below pick as always
    hold = False
    bj = w.get("brain_job")
    if (bj is not None and not star_mode and not feeding and not danger and not demo
            and w.get("mode", MODE_NORMAL) == MODE_NORMAL):
        jk, jn = bj
        if jk == "hold":
            hold = True
            if T is not None and tm.get("mode") in ("fix", "trim"):
                T = tm["target"] = None
                tm["mode"] = None
        elif jn in errs and (T != jn or tm.get("mode") != jk):
            mt = mass_target(jn) or 0.0
            useful = (errs[jn][0] > D_SHAPE or errs[jn][1] > SIZE_TOL) if jk == "fix" else _pp(w, jn).m > TRIM_LO * mt
            if useful and not (busy and jn in PAIR):     # PAIR GATE applies to the brain's picks too
                T = jn
                tm.update(target=T, mode=jk, cls="shape" if jk == "fix" else "trim", dir=None, t0=sim.t, J=0.0,
                          dm=0.0, prevS={})
    if (T is None and errs and not star_mode and not feeding and not hold and not danger and not busy
            and w.get("mode", MODE_NORMAL) == MODE_NORMAL and pair_over_budget(w) in errs
            and errs[pair_over_budget(w)][0] <= TRIM_ORBIT_MAX           # (else the watchdog drops it at once: fix first)
            and sim.t - w.get("trim_drop_t", {}).get(pair_over_budget(w), -1e9) > TRIM_RETRY):
        T = pair_over_budget(w)                          # PAIR BUDGET (2026-10-28): outranks shape fixes
        tm.update(target=T, mode="trim", cls="trim", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
        w["log"].append(f"TEAM trims {T} first: the pair weighs {(_pp(w, PAIR[0]).m + _pp(w, PAIR[1]).m) * 1e4:.2f}e-4 "
                        f"(budget {PAIR_BUDGET * 1e4:.1f}e-4) -- down to {TRIM_LO * 100:.0f} % of its design")
    if T is None and errs and not star_mode and not hold:
        best, cls = None, None
        if danger:
            best, cls = min(danger, key=danger.get), "danger"
        else:
            sh = [n for n in errs if needs_fix(n) and not (busy and n in PAIR and not pair_exempt(w, n))]   # PAIR GATE
            if sh:                                       # a pair member in the death band (lane-crossing orbit) first
                best, cls = max(sh, key=lambda n: errs[n][0] + errs[n][1] + (0.2 if n in PAIR and pair_exempt(w, n) else 0.0)), "shape"
        if best is not None:
            T = best
            tm.update(target=T, mode="fix", cls=cls, dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"TEAM takes {T} ({cls}{f': its orbit dips to {danger[T]:.2f} from the star' if cls == 'danger' else ''}): "
                            f"orbit off by {errs[T][0]:.3f} (speed units), size {errs[T][1] * 100:.2f} % off its target")
    # TRIM (2026-10-24, user: "they'd just blast off what's too much"): nothing to fix -> the heaviest moon over
    # TRIM_HI x its design mass is lasered from both sides at once (the two pushes cancel; the ablation stays)
    if T is None and errs and not star_mode and not feeding and not hold and w.get("mode", MODE_NORMAL) == MODE_NORMAL:
        fat = [n for n in errs if mass_target(n) and _pp(w, n).m > TRIM_HI * mass_target(n) and not (busy and n in PAIR)]
        over = None if busy else pair_over_budget(w)     # PAIR BUDGET (2026-10-28): the pair too heavy -> trim first
        if over is not None and over in errs:
            fat = [over]
        if fat:
            T = max(fat, key=lambda n: _pp(w, n).m / mass_target(n))
            tm.update(target=T, mode="trim", cls="trim", dir=None, t0=sim.t, J=0.0, dm=0.0, prevS={})
            w["log"].append(f"TEAM trims {T}: {_pp(w, T).m / mass_target(T) * 100:.0f} % of its design mass -- lasers "
                            f"from both sides down to {TRIM_LO * 100:.0f} %")
    trim = tm.get("mode") == "trim" and T is not None
    burn_shr = _burn_trim(w, T) if trim else None       # 2026-11-05 BURN SERVO: DUAL RING's burn trim on C
    # IDLE RACE: the team is free and nothing else is running
    if T is None and not star_mode and not hold and w.get("mode", MODE_NORMAL) == MODE_NORMAL and all(sn in w["ids"] for sn in SHIPS):
        _race_update(w)
    elif w.get("race"):
        _race_off(w, f"the team is needed for {T}" if T is not None else
                  "a ship is down" if not all(sn in w["ids"] for sn in SHIPS) else f"mode {w.get('mode')}")
    # 5. what to push now, and the stations for it
    stations = {}
    need = np.zeros(3)
    gate = "now"
    if demo and T == FEED_SLOT and fdd.get("style") == "demolish" and fdd.get("phase") == "break":
        nxt = _feed_blast_dir(w, fdd, T)                 # 2026-11-05 FEED SPRAY GEOMETRY: a radial shove (beside, not behind)
    elif demo:                                          # any side will do: take it from behind along its orbit
        vrel = _rel(w, T)[1]
        nxt = vrel / max(float(np.linalg.norm(vrel)), 1e-9)
    elif trim:                                          # stations straight in- and outward of the moon
        nxt = _rel(w, T)[0]
    elif T is not None:
        need, nxt, gate = team_need(w, T)
    if T is not None:
        nn = float(np.linalg.norm(nxt))
        if nn > 1e-9:
            dh = nxt / nn
            al = 1.0 - math.exp(-h / (0.3 if gate == "eff" else 0.05))   # SHAPE's direction jitters: smoothed
            tm["dir"] = dh if tm["dir"] is None else tm["dir"] * (1.0 - al) + dh * al
            tm["dir"] /= max(float(np.linalg.norm(tm["dir"])), 1e-12)
    if T is not None and tm["dir"] is not None:
        d = tm["dir"]
        u = _cross(d, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(u)) < 0.2:
            u = _cross(d, [1.0, 0.0, 0.0])
        u /= float(np.linalg.norm(u))
        up = _cross(u, d)
        pT = _pp(w, T)
        xT, vT = _xv(pT)
        aT = grav(w, xT, skip=T)
        prevS = tm.setdefault("prevS", {})
        for i, sn in enumerate(SHIPS):
            di = d * math.cos(TEAM_ANG) + up * math.sin(TEAM_ANG) * (1.0 if i == 0 else -1.0)
            rel = (_trim_param(w, T, i, phis=_c_trim_phis(w) if burn_shr is not None else None)[0] if trim
                   else -D_STAND * di)                   # TRIM: the mirrored pincer (TRIM_P)
            # the station turns round the moon as the push direction turns (e.g. along the orbit): ride that too
            vrel = (rel - prevS[sn]) / h if sn in prevS and h > 0.0 else np.zeros(3)
            prevS[sn] = rel
            stations[sn] = (xT + rel, vT + _clip(vrel, V_CLOSE), aT)
    needn = float(np.linalg.norm(need))
    dnow = need / max(needn, 1e-12)
    effok = nukeok = True
    if T is not None and gate == "eff" and needn > 0.0 and tm.get("cls") != "danger":   # SHAPE: push only where it
                                                                                        # pays (DANGER: push now)
        en, emx = push_eff(w, T)
        effok, nukeok = en >= EFF_MIN * emx, en >= EFF_NUKE * emx
    # 6. each ship: fly, fire
    nuke_out = any(nk["target"] == T for nk in w["nukes"].values()) if T is not None else True
    trim_fire = trim and all(sn in w["ids"] and float(np.linalg.norm(np.array(_pp(w, sn).xyz) - stations[sn][0]))
                             < 2.0 * FIRE_TOL for sn in SHIPS)          # both in place, or neither fires
    # (the old pincer's head-on gate is gone with the V, 10-26: the mirrored pincer + real recoil needs none)
    for sn in SHIPS:
        s = w["ships"][sn]
        if sn not in w["ids"]:
            continue
        p = _pp(w, sn)
        x, v = _xv(p)
        pact, pR = None, None
        if sn in stations:
            S, vS, aS = stations[sn]
            a = _spring_accel(w, x, v, S, vS, aS, T)
            if _PILOT is not None:                        # LEARNED PILOT (2026-10-23): a RESIDUAL on the spring's thrust
                obs, pR = pilot_obs(w, sn, x, v, S, vS, aS, T, need, gate, a)   # (+ gate / aim / yield nudges below)
                pact = pilot_act(obs)
                a = _clip(a + pact["a"], A_SHIP)
            s["thrust_sum"] = s.get("thrust_sum", 0.0) + float(np.linalg.norm(a)) * h
        elif w.get("race"):                            # idle: RACE (2026-10-22)
            a = _race_accel(w, SHIPS.index(sn), x, v)
        else:                                          # idle: hold the park orbit
            dvp = wanted_vel(w, x, R_PARK + R_PARK_STEP * SHIPS.index(sn), p.m) - v
            a = _clip(dvp / TAU_V, A_SHIP) if float(np.linalg.norm(dvp)) > PARK_DEAD else np.zeros(3)
        a = _clip(a + _avoid(w, x, v), A_SHIP)
        fg = _fall_guard(w, x, v)
        if fg is not None:
            a = fg
        p.vx += float(a[0]) * h; p.vy += float(a[1]) * h; p.vz += float(a[2]) * h     # THE ENGINE
        s["a"] = a
        # the laser
        fire = False
        if T is not None and sn in stations:
            pT = _pp(w, T)
            xT = np.array(pT.xyz)
            off = float(np.linalg.norm(x - stations[sn][0]))
            hitp, pn_ = _plume_hit(w, T, x)              # PLUME AIM (2026-10-28): the beam lands where the plume flies backwards
            if trim and burn_shr is not None and (w.get("star") or {}).get("stage") == "keep":
                rT = xT - np.array(sim.particles[0].xyz)     # 2026-11-05 KEEP TRIM: the beam at C's INNER limb (the plume
                n_c = _plane_n(w, "C")                       # leaves along the normal there: inward, into the retro ring)
                if n_c is None:
                    rT[2] = 0.0
                else:
                    rT = rT - n_c * float(rT @ n_c)          # (POLAR RING: inward within C's plane)
                hitp = xT - DUAL_KEEP_AIM * pT.r * rT / max(float(np.linalg.norm(rT)), 1e-9)
                f = hitp - x
            elif trim:                                   # TRIM: the beam at the plume point (TRIM_P's aim point was the centre)
                f = hitp - x
            else:
                f = xT - x                               # FIX: the push along the centre line (declared); the plume from hitp
            fn = float(np.linalg.norm(f))
            fh = f / max(fn, 1e-9)
            if trim:
                if trim_fire:
                    # PHYSICS (2026-10-26, user: "I want stuff to fly where physics makes it fly"): the plume leaves
                    # along the SURFACE NORMAL at the point the beam hits -- aimed at the centre that is back toward
                    # the laser (the old rule), aimed at the edge it is sideways. One rule for every beam.
                    oc = x - xT
                    bq = float(oc @ fh)
                    disc = bq * bq - float(oc @ oc) + pT.r * pT.r
                    if disc > 0.0:
                        hitp = x + fh * (-bq - math.sqrt(disc))          # the near intersection of the beam with the moon
                        jet = (hitp - xT) / max(float(np.linalg.norm(hitp - xT)), 1e-9)
                    else:
                        jet = -fh                                        # a graze / miss: back toward the laser
                    s0 = TRIM_P["share"] if burn_shr is None else burn_shr     # (2026-11-05 BURN SERVO share)
                    shr = s0 if SHIPS.index(sn) == 0 else 1.0 - s0     # one push rule:
                    bp = (DUAL_BURN_POWER if (T == "C" and w.get("mode") in DUAL_KINDS     # 2026-11-05 BURN POWER
                                              and (w.get("star") or {}).get("stage") == "burn") else 1.0)
                    Jm, dm = laser_push(w, T, fh * (2.0 * shr * F_LASER * h * bp), recoil=TRIM_RECOIL, jet=jet, cone=TRIM_CONE)
                    tm["J"] += Jm; tm["dm"] += dm
                    s["laser"], s["beam"], s["pw"] = True, (hitp if disc > 0.0 else xT - fh * pT.r), 1.0   # drawn to the REAL hit point (02:25: the old end point sat on the near limb and misled)
                else:
                    s["laser"], s["beam"] = False, None
                continue
            if demo:
                # DEMOLITION: one full-yield nuke straight at the moon's centre (lead for its motion), contact fuse
                if (not nuke_out and tm.get("reload", 0.0) <= sim.t and off < 2.0 * FIRE_TOL
                        and not _star_blocks(w, x, xT)):
                    vT = np.array(pT.vxyz)
                    tf = fn / NUKE_V
                    aim = xT + (vT - v) * tf - x
                    aim /= max(float(np.linalg.norm(aim)), 1e-9)
                    w["n_nuke"] += 1
                    nm = f"nuke{w['n_nuke']}"
                    vn = v + aim * NUKE_V
                    xn = x + aim * 2.0 * (SHIP_R + NUKE_R)
                    sim.add(m=NUKE_M, r=NUKE_R, x=float(xn[0]), y=float(xn[1]), z=float(xn[2]),
                            vx=float(vn[0]), vy=float(vn[1]), vz=float(vn[2]))
                    w["ids"].append(nm)
                    over = FEED_DEMO_OVER if T == FEED_SLOT else DEMO_OVER
                    w["nukes"][nm] = dict(target=T, Jfull=over * Q_STAR * 2.0 * pT.m / (V_EJ * DEMO_FRAC), t0=sim.t, prev=None, fuse=0.0, near=0.03)
                    if T == FEED_SLOT:                  # SMART FUSE: dialled at the blast to just past the strength
                        w["nukes"][nm]["Jset"] = FEED_DEMO_E * Q_STAR * 2.0 * pT.m / V_EJ   # -> slow fragments
                        o2 = [o for o in SHIPS if o != sn and o in w["ids"]]
                        if DEFLECT and o2:              # DEFLECTOR (2026-11-02): the other ship, same arrival time
                            p2 = _pp(w, o2[0])
                            x2, v2 = np.array(p2.xyz), np.array(p2.vxyz)
                            ahead = xT + vT * tf + aim * (pT.r * (1.0 + DEFLECT_AHEAD) + FUSE)
                            vd = (ahead - x2) / max(tf, 1e-3)
                            if float(np.linalg.norm(vd - v2)) <= 2.0 * NUKE_V:
                                w["n_nuke"] += 1
                                dnm = f"nuke{w['n_nuke']}"
                                ud = (vd - v2) / max(float(np.linalg.norm(vd - v2)), 1e-9)
                                xd = x2 + ud * 2.0 * (SHIP_R + NUKE_R)
                                sim.add(m=NUKE_M, r=NUKE_R, x=float(xd[0]), y=float(xd[1]), z=float(xd[2]),
                                        vx=float(vd[0]), vy=float(vd[1]), vz=float(vd[2]))
                                w["ids"].append(dnm)
                                w["nukes"][dnm] = dict(target=T, Jfull=DEFLECT_J * w["nukes"][nm]["Jfull"], t0=sim.t,
                                                       prev=None, deflect=True, go=None, tmax=tf + 1.0)
                                w["log"].append(f"NUKE {dnm} (DEFLECTOR) launched by {o2[0]} at the point ahead of {T} "
                                                f"(arrives with {nm} in {tf:.2f} su)")
                            else:
                                w["log"].append(f"DEFLECTOR skipped: {o2[0]} cannot reach the point ahead of {T} in time")
                    tm["reload"] = sim.t + NUKE_RELOAD
                    nuke_out = True
                    w["log"].append(f"NUKE {nm} (demolition, sized to just break it) launched by {sn} at {T}")
                if s["laser"]:
                    w["log"].append(f"LASER {sn} off")
                s["laser"], s["beam"] = False, None
                continue
            aim_ok = (needn > 0.0 and float(fh @ dnow) > (FIRE_COS if gate == "eff" else FIRE_COS_NOW)
                      and not _star_blocks(w, x, xT))
            fdn = w.get("feed") or {}
            ob = feeding and fdn.get("sub") == "oberth" and T == fdn.get("imp")      # PLUNGE: each ship one nuke
            nuke_due = (needn > NUKE_DV and tm.get("reload", 0.0) <= sim.t and not star_mode
                        and T != w.get("refill_catch") and not feeding
                        and not (T == FEED_SLOT and _scoop_busy(w)))  # 2026-11-05 SCOOP: lasers only on F out there
            if ob:
                nuke_due = s.get("reload", 0.0) <= sim.t and sn not in fdn["nuked"]
                nuke_out = False
            # a ship that is placed for a nuke holds its laser until the nuke goes (a ship that cannot get placed
            # keeps lasering instead)
            hold = nuke_due and off < 2.0 * FIRE_TOL and aim_ok
            on_at = COAST_DV if gate == "eff" else 0.25 * COAST_DV   # phasing pushes can be tiny (throttled beam)
            lit = needn > (0.5 * on_at if s["laser"] else on_at) and (effok or s["laser"])
            nuke_ok_here = nukeok
            if pact is not None:                            # LEARNED PILOT: gate nudges
                lit = _gate(lit, pact["laser"]) and needn > 0.0
                nuke_ok_here = _gate(nukeok, pact["nuke"])
            star_go = (not star_mode) or (w.get("star") or {}).get("allow", False)
            fire = aim_ok and lit and fn < 1.6 * D_STAND and not nuke_out and not hold and star_go
            if (s["laser"] and not fire and aim_ok and not nuke_out and fn < 1.6 * D_STAND
                    and needn > 0.25 * COAST_DV and star_go):
                fire = sim.t - s.get("t_on", 0.0) < MIN_BURN          # a burn, once lit, runs MIN_BURN (no flicker)
            if fire:
                # THROTTLE: a beam gives at most half of what is still needed this frame (two beams), never more
                # than full power -- small corrections get a dim beam instead of an overshoot
                Jf = min(F_LASER * h, 0.5 * pT.m * needn * max(float(fh @ dnow), 0.0))
                if Jf > 0.0:
                    Jm, dm = laser_push(w, T, fh * Jf, jet=pn_, cone=TRIM_CONE)   # PLUME AIM: a backward jet, one rule
                    tm["J"] += Jm; tm["dm"] += dm
                    needn = max(needn - Jm / pT.m, 0.0)
                s["beam"] = hitp
                s["pw"] = Jf / (F_LASER * h)
            # a nuke: big push needed now, at station, reloaded, none in flight
            if nuke_due and (nuke_ok_here or ob) and not nuke_out and off < (4.0 if ob else 2.0) * FIRE_TOL and aim_ok:
                # aim at the BLAST POINT: just above the moon's surface on the side opposite the push, where the moon
                # will be when the nuke gets there (straight-line lead: it can miss)
                vT = np.array(pT.vxyz)
                Pb = xT - dnow * (pT.r + FUSE)
                tf = float(np.linalg.norm(Pb - x)) / NUKE_V
                aim = Pb + (vT - v) * tf - x
                aim /= max(float(np.linalg.norm(aim)), 1e-9)
                if pact is not None:                        # LEARNED PILOT: aim correction (moon frame -> world)
                    aim = aim + pR.T @ pact["aim"]
                    aim /= max(float(np.linalg.norm(aim)), 1e-9)
                fp = _sky_frac(pT.r, pT.r + FUSE)
                dvw = needn * NUKE_SHARE
                if ob:
                    dvw = fdn.get("ob_dv", needn) / PLUNGE_NUKES
                Jw = min(pT.m * dvw / (1.0 + dvw / V_EJ), J_NUKE_MAX)   # the moon is lighter after the blast
                if pact is not None:                        # LEARNED PILOT: yield scale (learns the overshoot away)
                    Jw = min(Jw * pact["yscale"], J_NUKE_MAX)
                Jw = min(Jw, NUKE_SAFE * 2.0 * Q_STAR * pT.m / V_EJ)   # V_EJ 3 (10-24): a push never shatters
                w["n_nuke"] += 1
                nm = f"nuke{w['n_nuke']}"
                vn = v + aim * NUKE_V
                xn = x + aim * 2.0 * (SHIP_R + NUKE_R)      # leaves the ship's nose (never at the same point: 1/r^2)
                sim.add(m=NUKE_M, r=NUKE_R, x=float(xn[0]), y=float(xn[1]), z=float(xn[2]),
                        vx=float(vn[0]), vy=float(vn[1]), vz=float(vn[2]))
                w["ids"].append(nm)
                w["nukes"][nm] = dict(target=T, Jfull=Jw / fp, t0=sim.t, prev=None)
                if ob:
                    w["nukes"][nm]["Jset"] = Jw
                s["reload"] = sim.t + NUKE_RELOAD
                tm["reload"] = sim.t + NUKE_RELOAD          # one nuke at a time for the team, then a look at the result
                nuke_out = True
                if ob:
                    fdn["nuked"].append(sn)
                w["log"].append(f"NUKE {nm} launched by {sn} at {T} ({fn:.2f} away, yield for dv {Jw / pT.m:.3f})")
        if fire and not s["laser"]:
            s["t_on"] = sim.t
        if fire != s["laser"]:
            w["log"].append(f"LASER {sn} {'on' if fire else 'off'}" + (f" -> {T}" if fire else ""))
        s["laser"] = fire
        if not fire:
            s["beam"] = None
    w["E_ext"] += energy(w) - e0


def _start_flare(w, amp=None, direction=None, why="AUTO"):
    """Ignite one flare/CME. `direction` is the outward world direction; None = automatic pseudo-random angle."""
    sim = w["sim"]
    if sim is None:
        return None
    spot = float(w.get("star_spot", 0.0))
    if amp is None:
        amp = 0.65 + 0.35 * spot
    if direction is None:
        a = (sim.t * 2.399 + 0.7) % (2.0 * math.pi)
        d = np.array([math.cos(a), math.sin(a), 0.12])
    else:
        d = np.asarray(direction, dtype=float).copy()
    d /= max(float(np.linalg.norm(d)), 1e-9)
    w["flare"] = dict(t0=sim.t, dir=d, amp=float(amp), applied=False)
    w["flare_next"] = sim.t + FLARE_GAP * (0.8 + 0.4 * (1.0 - spot))
    w["n_flare"] = w.get("n_flare", 0) + 1
    w["log"].append(f"STAR FLARE #{w['n_flare']} amp {float(amp):.2f} ({why} CME cone)")
    return w["flare"]


# ============================================================================== THE RENDERER SIDE

def _grains_init(n):
    """Grains on circular orbits around the star (massless: their speed is the two-body speed around the star);
    surface density ~ flat between R_IN and R_OUT, a hair of thickness (z ~ 0.004) and eccentricity."""
    rng = np.random.default_rng(1)
    r = np.sqrt(rng.uniform(R_IN ** 2, R_OUT ** 2, n))
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    z = rng.normal(0.0, 0.004, n)
    v = np.sqrt(1.0 / r) * (1.0 + rng.normal(0.0, 0.001, n))
    P = np.zeros((n, 4), dtype="f4")
    V = np.zeros((n, 4), dtype="f4")
    P[:, 0], P[:, 1], P[:, 2], P[:, 3] = r * np.cos(th), r * np.sin(th), z, 1.0       # w = 1 alive, 0 absorbed
    V[:, 0], V[:, 1] = -v * np.sin(th), v * np.cos(th)
    V[:, 2] = rng.normal(0.0, 0.002, n)
    return P, V


def _reset(api, s, why):
    s["w"] = new_world()
    P, V = (EXT["grains_init"] or _grains_init)(GW * GH)
    # ROOM TO OVERFILL (2026-11-02): the rest of the pool = free slots, SCATTERED -- the debris spawner scans a window of
    # the pool assuming free slots are spread evenly (a contiguous free block made ~half the debris "no free slot" dust)
    P[np.random.default_rng(7).random(P.shape[0], dtype=np.float32) >= RING_FILL0, 3] = 0.0
    s["gpos"].write(P.tobytes())
    s["gvel"].write(V.tobytes())
    Z = np.zeros((EW * EW, 4), dtype="f4")              # the ejecta pool starts empty (w = 0 = no grain)
    s["epos"].write(Z.tobytes())
    s["evel"].write(Z.tobytes())
    s["e_off"], s["e_wrapped"], s["e_seed"] = 0, False, 1
    s["cnt"].write(np.zeros(16, dtype=np.uint32).tobytes())
    s["cnt_t"], s["cnt_pending"], s["cnt_names"] = 0.0, False, []
    s["g_off"] = 0
    s["grab"] = dict(on=False, held=[], pv=None, vel=np.zeros(3))
    if s["w"]["sim"] is None:
        print("ringbox: REBOUND NOT INSTALLED -- nothing moves", file=sys.stderr)
    else:
        print(f"ringbox: {why} -- REBOUND {rebound.__version__} IAS15, star + {N_MOONS} moons "
              f"(GM {', '.join('%.0e' % m[2] for m in MOONS)}), {N_RING0} ring grains in a pool of {GW * GH}, box half-width {BOX_W:.1f}",
              file=sys.stderr)


def setup(api):
    s = api.state
    s["k_clear"] = api.kernel("ring.comp", "CLEAR")
    s["k_grain"] = api.kernel("ring.comp", "GRAIN")
    s["gpos"] = api.texture2d((GW, GH), "rgba32f", nearest=True)
    s["gvel"] = api.texture2d((GW, GH), "rgba32f", nearest=True)
    s["k_spawn"] = api.kernel("ring.comp", "SPAWN")
    s["k_spawnr"] = api.kernel("ring.comp", "SPAWNR")
    s["k_shift"] = api.kernel("ring.comp", "SHIFT")       # 2026-10-24 star-centred frame
    s["epos"] = api.texture2d((EW, EW), "rgba32f", nearest=True)
    s["evel"] = api.texture2d((EW, EW), "rgba32f", nearest=True)
    c = api.ctx.texture((16, 1), 1, dtype="u4")          # RING GAUGE counters (ring.comp cntImg)
    c.filter = (moderngl.NEAREST, moderngl.NEAREST)
    s["cnt"] = c
    g4 = api.ctx.texture((RING_GRID_N, RING_GRID_N), 1, dtype="u4")   # RING PULLS BACK density grid (ring.comp gridImg)
    g4.filter = (moderngl.NEAREST, moderngl.NEAREST)
    g4.write(np.zeros(RING_GRID_N * RING_GRID_N, dtype=np.uint32).tobytes())
    s["grid"], s["grid_pending"], s["grid_t"] = g4, False, 0.0
    cd = api.ctx.texture((RING_GRID_N, RING_GRID_N), 1, dtype="f4")   # RING CATCH density (ring.comp catImg)
    cd.write(np.zeros(RING_GRID_N * RING_GRID_N, dtype=np.float32).tobytes())
    s["catd"], s["cat_seed"] = cd, 0
    rd = api.ctx.texture((RAD_NB, RAD_ROWS), 1, dtype="u4")   # RING PACKING profile counters (ring.comp radImg, 2026-11-02; 8 rows POLAR RING 2026-11-06);
    rd.filter = (moderngl.NEAREST, moderngl.NEAREST)     # row 1 = retrograde per bin (DUAL RING 2026-11-04)
    rd.write(np.zeros(RAD_ROWS * RAD_NB, dtype=np.uint32).tobytes())
    pk = api.ctx.texture((RAD_NB, PACK_ROWS), 1, dtype="f4")   # RING PACKING push + viscosity scale + flow sense + bin plane n + thickness (ring.comp packImg)
    pk.write(np.concatenate([np.zeros(RAD_NB), np.ones(RAD_NB), np.ones(RAD_NB), np.zeros(RAD_NB), np.zeros(RAD_NB),
                             np.ones(RAD_NB), np.full(RAD_NB, PLANE_T0)]).astype(np.float32).tobytes())
    s["rad"], s["pack"], s["rad_pending"], s["rad_d"], s["pack_t_log"] = rd, pk, False, None, 0.0
    cw, ch = hand.canvas(api)
    s["canvas"] = (int(cw), int(ch))
    g = api.ctx.texture(s["canvas"], 1, dtype="u4")
    g.filter = (moderngl.NEAREST, moderngl.NEAREST)
    s["acc"] = g
    api.expose("u_acc", g)
    gh = api.ctx.texture(s["canvas"], 1, dtype="u4")     # SUBLIMATION glow accumulator (ring.comp accHotImg)
    gh.filter = (moderngl.NEAREST, moderngl.NEAREST)
    s["acc_hot"] = gh
    api.expose("u_accHot", gh)
    gt = api.ctx.texture(s["canvas"], 1, dtype="u4")     # DEBRIS ORIGIN accumulator (ring.comp accTagImg, 2026-10-26)
    s["acc_tag"] = gt
    api.expose("u_accTag", gt)
    if EXT["setup"]:
        EXT["setup"](api, s)
    s["t_log"] = 0.0
    s["itime"] = 0.0
    _reset(api, s, "fresh system")


# 2026-11-04 SAVE STATES (scope.md "SAVE STATES"): renderer.py's named save slots (~/bin/backdrop-savestate).
# A save = the world dict w (REBOUND sim included) + the GPU world images + the world counters in api.state. Camera,
# input edge counters, the per-frame splat accumulators (acc, acc_hot, acc_tag) and the brain/pilot policies are not
# part of a world: they stay as they are live. A load refuses a different pool size / image shape before touching
# anything; fields a newer sim added since the save get the fresh world's defaults.
SAVE_VERSION = 1
SAVE_IMAGES = ("gpos", "gvel", "epos", "evel", "cnt", "grid", "catd", "rad", "pack")
SAVE_KEYS = ("g_off", "e_off", "e_wrapped", "e_seed", "cat_seed", "rad_d", "rad_f", "rad_fa", "rad_p", "rad_n", "rad_t",
             "splash", "recenter_t")   # (+ rad_fa / rad_p / rad_n / rad_t: POLAR RING 2026-11-06)
_TEX_DT = {"f4": np.float32, "u4": np.uint32, "f2": np.float16, "i4": np.int32}


def _img_array(t):
    return np.frombuffer(t.read(), dtype=_TEX_DT[t.dtype]).reshape(t.size[1], t.size[0], t.components)


def _fill_missing(dst, fresh):
    """Only ever ADDS keys: whatever a newer sim put into new_world() since the save gets its fresh default."""
    for k, v in fresh.items():
        if k == "sim":
            continue
        if k not in dst:
            dst[k] = v
        elif isinstance(v, dict) and isinstance(dst[k], dict):
            _fill_missing(dst[k], v)


def save_world(api):
    """The CPU half of a save: (meta, py) -- pickle py RIGHT AWAY (it is the live world). The phone brain calls this
    one (its GPU images are ShaderEditor's); the desktop's save_state adds the images."""
    s = api.state
    if any(EXT.values()):
        raise RuntimeError("a layer on the ringbox (EXT hooks) keeps state of its own -- no save support for it yet")
    w = s["w"]
    if w["sim"] is None:
        raise RuntimeError("REBOUND is not installed -- there is no world to save")
    py = dict(w=w, s={k: s[k] for k in SAVE_KEYS if k in s})
    held, _SAVE_HUD["text"] = _SAVE_HUD["text"], None   # the summary = the world, never the remote's pick line
    try:
        summary = " | ".join(" ".join(line.split()) for line in _hud_text(w))
    finally:
        _SAVE_HUD["text"] = held
    meta = dict(version=SAVE_VERSION, pool=[GW, GH], ew=EW, t_sim=float(w["sim"].t), summary=summary,
                ring_pct=round(100.0 * float(w.get("ring_frac", 0.0)), 1),
                retro_pct=round(100.0 * float(w.get("ring_retro", 0.0)), 1), mode=str(w.get("mode")))
    return meta, py


def save_state(api):
    meta, py = save_world(api)
    arrays = {k: _img_array(api.state[k]) for k in SAVE_IMAGES}
    return meta, py, arrays


def _check_world(meta, py):
    if any(EXT.values()):
        raise RuntimeError("a layer on the ringbox (EXT hooks) keeps state of its own -- no save support for it yet")
    if int(meta.get("version", 0)) != SAVE_VERSION:
        raise ValueError(f"save format v{meta.get('version')}, this sim reads v{SAVE_VERSION}")
    if (py.get("w") or {}).get("sim") is None:
        raise ValueError("the save holds no REBOUND world")


def load_world(api, meta, py):
    """The CPU half of a load (checks first, then replaces the live world); the phone brain calls this one."""
    global STAR_LUM
    _check_world(meta, py)
    s = api.state
    w = py["w"]
    _fill_missing(w, new_world())
    w["sim"].collision_resolve = _merge_resolver(w)
    s["w"] = w
    saved_s = py.get("s") or {}
    for k in SAVE_KEYS:                                                # one the save lacks = its default, never the
        if k in saved_s:                                               # old world's (a stale splash / timer)
            s[k] = saved_s[k]
        else:
            s.pop(k, None)
    s["cnt_t"], s["cnt_pending"], s["cnt_names"] = 0.0, False, []      # readbacks in flight belonged to the old world
    s["grid_pending"] = s["rad_pending"] = False
    s["grab"] = dict(on=False, held=[], pv=None, vel=np.zeros(3))
    STAR_LUM = float(w.get("star_lum", 1.0))
    _RIDE.update(ro=None, at=None, dir=None)                           # a ride / lock may name a body that is gone
    _FLY.update(lock=None, form=False)
    _KNOB["t"] = -1e9                                                  # sim-time timers: the saved clock may be earlier
    ringbrain._B.update(t=-1e9, prev=None, ledger=None)
    w["log"].append(f"SAVE STATE '{meta.get('slot', '?')}' loaded (saved {meta.get('saved', '?')})")
    print(f"ringbox: SAVE STATE '{meta.get('slot', '?')}' loaded -- sim t {w['sim'].t:.0f}, {meta.get('summary', '')}",
          file=sys.stderr)
    return meta.get("summary", "")


def load_state(api, meta, py, arrays):
    s = api.state
    _check_world(meta, py)
    for k in SAVE_IMAGES:
        a, t = arrays.get(k), s[k]
        want = (t.size[1], t.size[0], t.components)
        if a is None:
            raise ValueError(f"the save has no '{k}' image")
        if a.shape != want or a.dtype != _TEX_DT[t.dtype]:
            raise ValueError(f"'{k}' was saved {a.shape[1]}x{a.shape[0]}, the live one is {want[1]}x{want[0]}"
                             + (" (a different grain pool: ~/bin/ringbox-grains)" if k in ("gpos", "gvel") else ""))
    # ---- checks passed: from here on the live world is replaced ----
    msg = load_world(api, meta, py)
    for k in SAVE_IMAGES:
        s[k].write(np.ascontiguousarray(arrays[k]).tobytes())
    return msg


def fresh_state(api):
    """`backdrop-savestate fresh` (2026-11-04): a fresh world, the same as the hand's reset."""
    _reset(api, api.state, "fresh world (save states)")
    return "fresh world"


def empty_world():
    """2026-11-04 EMPTY START (user: "no grain no moons"): a fresh world minus the three moons -- their slots stay, so the
    team's AUTO REFILL lifts new ones from the star -- and an empty ring book (the slot tool saves it with zero grains)."""
    w = new_world()
    if w["sim"] is None:
        return w
    for nm in [m[0] for m in MOONS]:
        if nm in w["ids"]:
            w["sim"].remove(w["ids"].index(nm))
            w["ids"].remove(nm)
            w["heat"].pop(nm, None)
    w.update(ring_live=0, ring_frac=0.0, mass_total0=1.0)
    w["E0"], w["L0"] = energy(w), ang_mom(w)
    w["log"].append("EMPTY START: no moons, no ring -- the team lifts new moons from the star")
    return w


def _pick(w, ro, rd):
    B = bodies(w)[1:]
    if not B:
        return None
    i, _ = hand.pick(ro, rd, [b[1] for b in B], [b[2] for b in B], PICK_SLACK)
    return None if i is None else B[i][5]


def _ray_hits_star(w, ro, rd):
    """Does the hand's ray hit the star's disc (a little slack, like the moon pick)?"""
    st = w["sim"].particles[0]
    oc = np.array(st.xyz) - np.asarray(ro, dtype=float)
    tc = float(oc @ rd)
    if tc <= 0.0:
        return False
    d2 = float(oc @ oc) - tc * tc
    r = float(st.r) * 1.25
    return d2 < r * r


def _ring_point(w, ro, rd):
    """Where the hand's ray meets the ring plane (the star's z), if it does (and not absurdly far)."""
    sz = float(w["sim"].particles[0].z)
    if abs(rd[2]) < 1e-6:
        return None
    t = (sz - ro[2]) / rd[2]
    if t <= 0.0:
        return None
    P = ro + rd * t
    return P if float(np.linalg.norm(P - np.array(w["sim"].particles[0].xyz))) < BOX_W else None


def _grab(api, s, xy, held, dt):
    g = s["grab"]
    w = s["w"]
    ro, fw, rt, up = camera()
    ro, rd = hand.ray(xy[0], xy[1], hand.canvas(api), ro, fw, rt, up, cam_fov())
    rate = SIM_RATE * SIM_SPEED                              # SIM SPEED: the hand moves things at the same screen speed
    if held and not g["on"]:                                   # PRESS: catch the moon under the cursor
        k = _pick(w, ro, rd)
        g["held"] = []
        if k is not None:
            p = w["sim"].particles[k]
            g["held"] = [(w["ids"][k], float((np.array(p.xyz) - ro) @ rd))]
            w["log"].append(f"HAND grab {w['ids'][k]}")
        else:
            g["plow"] = _ring_point(w, ro, rd)            # no moon under the cursor: PLOW the ring
            if g["plow"] is not None:
                w["log"].append("HAND plows the ring")
        g["on"], g["pv"], g["vel"] = True, None, np.zeros(3)
    elif held and g["on"]:                                     # HOLD: drag at the moon's own depth
        if g.get("plow") is not None:
            g["plow"] = _ring_point(w, ro, rd)
        for nm, depth in g["held"]:
            if nm not in w["ids"]:
                continue
            k = w["ids"].index(nm)
            P = ro + rd * depth
            if g["pv"] is not None and dt > 1e-4:
                g["vel"] = 0.7 * g["vel"] + 0.3 * (P - g["pv"]) / dt
            g["pv"] = P
            hand_set_vel(w, k, (P - np.array(w["sim"].particles[k].xyz)) / (GRAB_FOLLOW_S * rate))
    elif not held and g["on"]:                                 # RELEASE: throw with the cursor's speed
        for nm, _ in g["held"]:
            if nm in w["ids"]:
                v = g["vel"] * GRAB_THROW / rate
                hand_set_vel(w, w["ids"].index(nm), v)
                w["log"].append(f"HAND throw {nm} at {float(np.linalg.norm(v)):.3f}")
        g["on"], g["held"], g["plow"] = False, [], None


def drop_moonlets(w):
    """MOONLETS were tried and REMOVED (2026-11-05, scope.md). A world (or save) still holding ml1..ml5 loses them
    here, booked like THE EXIT (leave): mass -> mass_out, energy / angular momentum -> E_ext / L_ext. Without this the
    old kind() would take them for moons."""
    sim = w.get("sim")
    if sim is None or not any(nm.startswith("ml") for nm in w["ids"]):
        return
    gone = [nm for nm in w["ids"] if nm.startswith("ml")]
    for nm in gone:
        leave(w, nm)
    w["log"].append(f"MOONLETS removed from this world: {', '.join(gone)}")


def drop_removed_modes(w):
    """2026-11-05 MODE STRIP (scope.md): a world / save in a deleted mode (or with a pending request / paused resume
    of one) goes to NORMAL, once, logged. PING-PONG leaves like a STAR SLING (C retrograde -> one sling back to
    prograde); the deleted formations fly home by RETURN; the rest drop their mode state and go straight to normal."""
    rq, pz = w.get("sys_req"), w.get("mode_resume")
    if rq is not None and rq.get("want") in REMOVED_MODES:
        w["log"].append(f"MODE request {rq['want']}: removed (2026-11-05) -- dropped")
        w["sys_req"] = None
    if pz is not None and pz.get("mode") in REMOVED_MODES:
        w["log"].append(f"UPKEEP: {pz['mode']} was removed (2026-11-05) -- no resume")
        w["mode_resume"] = None
    md = w.get("mode", MODE_NORMAL)
    if md not in REMOVED_MODES or w.get("sim") is None:
        return
    w["log"].append(f"MODE {md} was removed (2026-11-05 MODE STRIP) -- this world goes to normal")
    w["overtake"] = w["swap"] = None
    w["mode_trim"] = None
    if md == MODE_PING and w.get("star") is not None:
        w["star"].pop("pp", None)
        w["mode"] = MODE_STAR                            # leave it as the star sling it was
        _mode_set(w, MODE_NORMAL)
        return
    w["star"], w["retro"] = None, None
    w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
    w["mode"] = MODE_NORMAL
    _mode_set(w, MODE_RETURN if md in (MODE_ECC, MODE_SHEP, MODE_RES) else MODE_NORMAL)


def speed_input(w, prs):
    """SIM SPEED (2026-11-05): the remote's SPEED - / SPEED 1X / SPEED + move one stop on SPEED_LADDER."""
    k = speed_index()
    if prs.get("SPEED +"):
        k += 1
    elif prs.get("SPEED -"):
        k -= 1
    elif prs.get("SPEED 1X"):
        k = SPEED_LADDER.index(1.0)
    else:
        return
    speed_set(w, k)


def speed_index():
    """SIM_SPEED's stop on SPEED_LADDER."""
    return min(range(len(SPEED_LADDER)), key=lambda i: abs(SPEED_LADDER[i] - SIM_SPEED))


def speed_set(w, k):
    """SIM SPEED: go to ladder stop k (clamped to the ladder and SPEED_MAX). The phone's top-edge swipe calls this."""
    global SIM_SPEED
    top = max(i for i, v in enumerate(SPEED_LADDER) if v <= SPEED_MAX)
    v = SPEED_LADDER[max(0, min(int(k), top))]
    if v != SIM_SPEED:
        SIM_SPEED = v
        _HUD["t"] = -1e9                                  # redraw the HUD now
        w["log"].append(f"SIM SPEED {SIM_SPEED:g}x ({max(1, math.ceil(SIM_SPEED - 1e-9))} sub-steps per frame)")


def step(api, dt):
    if api.state.get("itime", 0.0) >= _GC_T.get("freeze_t", 0.0):   # 2026-11-05 LAG FIX: Python 3.14's GC scans old objects in
        _GC_T["freeze_t"] = api.state.get("itime", 0.0) + GC_FREEZE_S   # increments (17-36 ms passes, ~1/min hitches); freezing the
        n_obj = len(_gc.get_objects())                    # long-lived ones takes them out of every later pass
        _gc.freeze()
        print(f"ringbox: GC freeze: {n_obj} tracked objects -> permanent ({_gc.get_freeze_count()} frozen)",
              file=sys.stderr, flush=True)
    s = api.state
    dt = min(max(dt, 0.0), DT_MAX)
    s["itime"] += dt
    w = s["w"]
    pilot_poll(s["itime"])                                # LEARNED PILOT: hot-load the trained flight when switched on
    if not os.environ.get("RINGBOX_KNOB_TRAIN"):
        knob_poll(s["itime"])                             # KNOB PILOT: live only while knob_pilot_on exists
    drop_removed_modes(w)                                 # 2026-11-05 MODE STRIP: a world in a removed mode -> normal
    ringbrain.tick(_SELF, w, s["itime"])                  # RL BRAIN: team job + the 8 knobs (live only with brain_on)
    if not ringbrain.active():
        knob_apply(w)
    # SLOW STELLAR ACTIVITY CYCLE (2026-10-22, coupled star): spot cover dims the photosphere and the ring;
    # faculae/luminosity feed the moons' equilibrium temperature through t_eq(). Declared, not a physical period.
    global CAM_MODE, STAR_LUM
    if w["sim"] is not None:
        tsim = w["sim"].t
        cyc = 0.5 - 0.5 * math.cos(2.0 * math.pi * tsim / STAR_CYCLE)
        spot = max(0.0, cyc - 0.55) / 0.45
        STAR_LUM = 1.0 - 0.12 * spot + 0.02 * (cyc - 0.5)
        w["star_lum"], w["star_spot"] = STAR_LUM, spot
        # 2026-10-22: eruptions are dormant. The live star is the slow magnetic atmosphere; the arcade
        # changes are in image.glsl and driven by the observed EUV active-region map + differential rotation.
        w["flare"] = None
    # CAMERA TOGGLE: the pad's Moon Shocks switch is repurposed on this pad as PORTRAIT CAM (ON = portrait).
    # Set it before any hand/camera use so boops, grabs and the ring/image all move together.
    inp = getattr(api, "inputs", None) or {}
    _SAVE_HUD["text"] = inp.get("savestate_hud")
    shocks = tuple(inp.get("pad_shocks") or ()) + (0.0, 0.0)
    sl = inp.get("pad_sliders") or {}
    # CAMERA (2026-10-22 slider; 2026-10-23 ride presets, dpad cycling, free flight -- scope.md CAM STEERING).
    # Presets: 0 normal, 1 portrait, 2/3 chase ship0/ship1, 4 sit on C. The slider acts only when it MOVES.
    # 2026-10-24: the dpad cycles cam_list() (every live moon + the sun cam); the slider 0..5 (4 = SIT on C, 5 = COCKPIT).
    cams = cam_list(w)
    labels = [c[0] for c in cams]
    want = None
    if sl.get("cam_mode") is not None:
        ck = max(0, min(len(CAM_PRESETS) - 1, int(round(float(sl["cam_mode"])))))
        if s.get("sl_cam") is not None and ck != s["sl_cam"]:
            want = CAM_PRESETS[ck] if CAM_PRESETS[ck] in labels else "normal"
        s["sl_cam"] = ck
    elif "sl_cam" not in s:
        want = "portrait" if shocks[1] > 0.5 else "normal"
        s["sl_cam"] = None                               # once (no slider at all: headless / no pad)
    dp = inp.get("pad_dpad") or {}
    turn = int(dp.get("RIGHT", 0)) - int(dp.get("LEFT", 0))
    cur = s.get("cam_name", "normal")
    src = "dpad" if turn else "slider"
    if turn:
        k = labels.index(cur) if cur in labels else 0
        want = labels[(k + turn) % len(labels)]
    # BUTTON REMOTE (2026-10-26, scope.md): VIEW cycles portrait -> landscape (normal) -> xbox (COCKPIT);
    # RIDE cycles the ships and every live moon (+ the sun cam)
    pr = inp.get("pad_press") or {}
    if pr.get("cam_view"):
        cyc = [c for c in ("portrait", "normal", "COCKPIT") if c in labels]
        want, src = (cyc[(cyc.index(cur) + 1) % len(cyc)] if cur in cyc else cyc[0]), "VIEW button"
    if pr.get("cam_ride"):
        cyc = [l for l, t in cams if t and t != "cockpit"]
        if cyc:
            want, src = (cyc[(cyc.index(cur) + 1) % len(cyc)] if cur in cyc else cyc[0]), "RIDE button"
    if _HUD["cam"] is not None:                          # 2026-11-21 MAP MENU: a CAMERA row (a cam_list label)
        if _HUD["cam"] in labels:
            want, src = _HUD["cam"], "map menu"
        _HUD["cam"] = None
    if want is not None:
        old_t = dict(cams).get(cur)
        new_t = dict(cams).get(want)
        s["cam_name"] = want
        if not (_is_moon(w, old_t) and _is_moon(w, new_t)):
            _RIDE.update(ro=None, at=None, dir=None)    # moon -> moon glides, anything else cuts
        CAM_MODE = ("cockpit" if new_t == "cockpit" else "pilot" if new_t == "pilot" else "ride" if new_t else
                    "portrait" if want == "portrait" else "normal")
        w["log"].append(f"CAM {want} ({src})")
    # XBOX (2026-10-24): MENU toggles the cockpit (press counters: an edge = a change since last frame)
    xb = inp.get("xb") or {}
    prs = xb.get("press") or {}
    if s.get("xb_menu") is not None and int(prs.get("menu", 0)) != s["xb_menu"]:
        back = s.get("cam_name") == "COCKPIT"
        s["cam_name"] = s.get("cam_before_cockpit", "normal") if back else "COCKPIT"
        if not back:
            s["cam_before_cockpit"] = s.get("cam_name_prev", "normal")
        _RIDE.update(ro=None, at=None, dir=None)
        tgt = dict(cams).get(s["cam_name"])
        CAM_MODE = ("cockpit" if tgt == "cockpit" else "pilot" if tgt == "pilot" else "ride" if tgt else
                    "portrait" if s["cam_name"] == "portrait" else "normal")
        w["log"].append(f"CAM {s['cam_name']} (xbox menu)")
    s["xb_menu"] = int(prs.get("menu", 0))
    if s.get("cam_name") != "COCKPIT":
        s["cam_name_prev"] = s.get("cam_name", "normal")
    if HUD_MENU_CAMS is None:                            # 2026-11-21 MAP MENU: the CAMERA page marks the current one
        _HUD["cam_cur"] = s.get("cam_name", "normal")
    if CAM_MODE == "ride" and not ride_update(w, dict(cams).get(s.get("cam_name")), dt):
        CAM_MODE = "normal"                              # its target is gone (merged / shattered / wrecked)
        s["cam_name"] = "normal"
    joy = inp.get("pad_joy") or {}
    mx, my = (_dz(v) for v in (joy.get(STICK_MOVE) or (0.0, 0.0)))
    lx, ly = (_dz(v) for v in (joy.get(STICK_LOOK) or (0.0, 0.0)))
    climb = int(dp.get("UP", 0)) - int(dp.get("DOWN", 0))
    if (mx or my or lx or ly or climb) and CAM_MODE not in ("free", "cockpit", "pilot"):
        ro0, fw0, _, _ = camera()
        free_engage(ro0, fw0)
        CAM_MODE = "free"
        w["log"].append("CAM FREE (stick) from the current view")
    if CAM_MODE == "free":
        free_update(mx, my, lx, ly, climb, dt)
    farm_on = not float(inp.get("pad_farm_off", 0.0) or 0.0) > 0.5   # RING FARM OFF switch (pad "ring_farm_off")
    if farm_on != s["w"].get("farm_on", True):
        print(f"ringbox: RING FARMING {'ON' if farm_on else 'OFF'} (pad switch)", file=sys.stderr)
    s["w"]["farm_on"] = farm_on
    for kind, xy in hand.events(api, s):
        if kind == "reset":
            _reset(api, s, "YOUR HAND: reset")
            w = s["w"]
        elif kind == "boop" and w["sim"] is not None:
            ro, fw, rt, up = camera()
            ro, rd = hand.ray(xy[0], xy[1], hand.canvas(api), ro, fw, rt, up, cam_fov())
            # Eruptions are dormant; the boop only pokes moons now, never the star.
            k = _pick(w, ro, rd)
            if CAM_MODE == "cockpit" and inp.get("fly") is not None:   # GYRO FLIGHT: a tap = lock / formation / unlock
                fly_tap(w, ro, rd)
            elif k is not None:
                hand_kick(w, k, rd * BOOP_DV)
            elif STAR_TAP_COLOUR and _ray_hits_star(w, ro, rd):   # PHONE ONLY (user): a tap on the STAR = next colour / skin
                w["star_mode"] = (int(w.get("star_mode", 0)) + 1) % len(STAR_MODES)
                _save_skin(w["star_mode"])
                w["log"].append(f"STAR COLOUR {STAR_MODES[w['star_mode']]} (tap on the star)")
            else:                                        # empty ring under the click: SPLASH a hole
                P = _ring_point(w, ro, rd)
                if P is not None:
                    s["splash"] = (P, w["sim"].t + SPLASH_T)
                    rr = float(np.linalg.norm(P - np.array(w["sim"].particles[0].xyz)))
                    w["log"].append(f"HAND splash in the ring at r {rr:.2f}")
    minp = tuple((getattr(api, "inputs", None) or {}).get("mouse", (0.0,) * 7)) + (0.0,) * 7
    hud_held = (hud_drag(w, (minp[1], minp[2]), minp[3] > 0.5, hand.canvas(api)) if int(minp[0]) == 2
                else _HUD.update(drag=None))             # (None: another mouse mode ends a drag)
    if w["sim"] is not None and (int(minp[0]) == 2 or s["grab"]["on"]) and not hud_held:
        _grab(api, s, (minp[1], minp[2]), int(minp[0]) == 2 and minp[3] > 0.5, dt)
    # ---- REMOTE MODES: DIRECT buttons, no next/previous cycle.
    # Dwarf Big Shock = STAR SLING, Ring Aurora = NORMAL, mode_rosette = ROSETTE.
    # (2026-11-05 MODE STRIP: Moon Shock = SLINGSHOT and mode_recover = RECOVER removed -- pad_fire[1] / pad_mode[0] unread)
    fire = tuple(inp.get("pad_fire") or ()) + (0.0, 0.0, 0.0)
    mode_fire = tuple(inp.get("pad_mode") or ()) + (0.0, 0.0, 0.0)
    if fire[0] > 0.5:
        mode_press(w, MODE_STAR)
    if fire[2] > 0.5 and w.get("mode", MODE_NORMAL) != MODE_NORMAL:
        _mode_set(w, MODE_NORMAL)
    if mode_fire[1] > 0.5:
        if w.get("mode", MODE_NORMAL) != MODE_NORMAL:
            w["log"].append("ROSETTE: button ignored -- press NORMAL first")
        else:
            _mode_set(w, MODE_ROSETTE)
    # STEP SLIDERS (2026-10-22). star_colour: the position IS the colour. sys_mode: a REQUEST made only when the
    # slider moves (never by itself after a reload); the sim gets there safely: back to normal first, wait for the
    # team to be free (and for a running refill), then enter the requested mode. (2026-11-05: stop 1 SLINGSHOT removed.)
    scol = sl.get("star_colour")
    if scol is not None:
        k = max(0, min(len(STAR_MODES) - 1, int(round(float(scol)))))
        if s.get("sl_col") is not None and k != s["sl_col"]:   # only when the slider MOVES (a stale slider in pad.json used to re-apply white at every reload)
            w["star_mode"] = k
            _save_skin(k)
            w["log"].append(f"STAR COLOUR {STAR_MODES[k]} (slider)")
        s["sl_col"] = k
    smode = sl.get("sys_mode")
    if smode is not None:
        k = max(0, min(2, int(round(float(smode)))))
        if s.get("sl_sys") is not None and k != s["sl_sys"]:
            if k == 1:
                w["log"].append("MODE slider: SLINGSHOT was removed (2026-11-05) -- ignored")
            else:
                w["sys_req"] = dict(want=(MODE_NORMAL, None, MODE_ROSETTE)[k], left=False)
                w["log"].append(f"MODE slider -> {w['sys_req']['want']}")
        s["sl_sys"] = k
    rq = w.get("sys_req")
    if rq is not None and rq.get("want") in REMOVED_MODES:   # 2026-11-05 MODE STRIP: the phone's MODE cycle may still ask
        w["log"].append(f"MODE request {rq['want']}: removed (2026-11-05) -- ignored")
        w["sys_req"] = rq = None
    if rq is not None:
        m = w.get("mode", MODE_NORMAL)
        if m == rq["want"]:
            w["sys_req"] = None
        elif m in (MODE_FARM, MODE_RETURN):
            pass                                         # a refill / a formation's RETURN home is running: wait
                                                         # (2026-10-26: cutting RETURN short left C retrograde -> lost)
        elif m != MODE_NORMAL:
            if not rq["left"]:
                _mode_set(w, MODE_NORMAL)
                rq["left"] = True
        elif rq["want"] == MODE_NORMAL:
            w["sys_req"] = None
        elif w["team"]["target"] is None and not w.get("herd") and not w.get("feed"):
            _mode_set(w, rq["want"])
            w["sys_req"] = None
    if float(inp.get("pad_star_tint", 0.0) or 0.0) > 0.5:
        w["star_mode"] = (int(w.get("star_mode", 0)) + 1) % len(STAR_MODES)
        _save_skin(w["star_mode"])
        w["log"].append(f"STAR COLOUR {STAR_MODES[w['star_mode']]}")
    if (inp.get("pad_press") or {}).get("HUD"):          # 2026-10-26 MINIMAP HUD toggle (desk island / starbox / phone)
        hud_button(w)                                    # 2026-11-22: FREE's big map open -> the small map first
    # 2026-11-08 FREE MODE (scope.md): VIEW (or a remote button "FREE") toggles it; in FREE the Xbox edits the goals
    # (user 2026-11-08: closing the map must NOT send the moons home) -> VIEW tap = map on/off (the goals stay held),
    # VIEW held FREE_EXIT_HOLD s = leave FREE (RETURN home). Outside FREE a tap enters it with the map open.
    xbe = _xb_edges(s, xb)
    if CAM_MODE != "cockpit" and w["sim"] is not None:
        vdown = bool(int((xb.get("btn") or {}).get("view", 0)))
        vh = s.setdefault("xb_view_hold", dict(t=0.0, fired=False, was=False))
        if vdown:
            vh["t"] = vh["t"] + dt if vh["was"] else 0.0
            if vh["t"] >= FREE_EXIT_HOLD and not vh["fired"] and w.get("mode") == MODE_FREE:
                vh["fired"] = True
                w["log"].append("FREE: VIEW held -- leaving, the moons fly home")
                mode_press(w, MODE_NORMAL)
        elif vh["was"] and not vh["fired"]:              # a TAP (released before the hold)
            if w.get("mode") == MODE_FREE:
                w["free_map"] = not w.get("free_map", True)
                w["log"].append(f"FREE: map {'open (editing)' if w['free_map'] else 'closed (goals still held)'}")
            else:
                w["free_map"] = True
                mode_press(w, MODE_FREE)
        if not vdown:
            vh["fired"] = False
        vh["was"] = vdown
        if (inp.get("pad_press") or {}).get("FREE"):     # remote button: plain on / off
            mode_press(w, MODE_NORMAL if w.get("mode") == MODE_FREE else MODE_FREE)
        if w.get("mode") == MODE_FREE and w.get("free_map", True):
            free_input(w, xb, xbe, dt)
    for bid, md_ in (("WEAVE", MODE_WEAVE), ("DUAL RING", MODE_DUAL), ("POLAR RING", MODE_POLAR)):   # 2026-11-05: DUAL RING gets a remote button; POLAR RING 2026-11-06 (no pad button placed yet)   # 2026-10-26 NEW FORMATIONS: one button each (raw pad ids; 2026-11-05: WEAVE left)
        if (inp.get("pad_press") or {}).get(bid):
            mode_press(w, md_)
    for k, bid in enumerate(("star_white", "star_orange", "star_red", "SKIN PHONE", "SKIN LASER", "SKIN RADAR")):   # BUTTON REMOTE: direct (skins by raw id)
        if (inp.get("pad_press") or {}).get(bid) and int(w.get("star_mode", 0)) != k:
            w["star_mode"] = k
            _save_skin(k)
            w["log"].append(f"STAR COLOUR {STAR_MODES[k]} (button)")
    if (inp.get("pad_press") or {}).get("SKIN LOUD") and "loud" in STAR_MODES:   # 2026-11-21 LOUD: its own button (raw id)
        k = STAR_MODES.index("loud")
        if int(w.get("star_mode", 0)) != k:
            w["star_mode"] = k
            _save_skin(k)
            w["log"].append(f"STAR COLOUR {STAR_MODES[k]} (button)")
    drop_moonlets(w)                                     # 2026-11-05: the removed MOONLETS leave old worlds (scope.md)
    speed_input(w, inp.get("pad_press") or {})          # SIM SPEED (2026-11-05, scope.md)
    nsub = max(1, int(math.ceil(SIM_SPEED - 1e-9)))
    dts = dt / nsub                                      # real seconds per sub-step
    h = dt * SIM_RATE * SIM_SPEED / nsub                 # sim units per sub-step (<= the 1x step)
    start = {b[0]: np.array(b[1], dtype=float) for b in bodies(w)} if w["sim"] is not None else {}   # frame start
    for sub in range(nsub):
        if CAM_MODE == "cockpit" and w["sim"] is not None:
            if inp.get("fly") is not None:                   # 2026-11-03 GYRO FLIGHT (the phone)
                player_fly_step(w, inp["fly"], dts, h, s["itime"])
            else:
                player_step(w, xb, dts, h, s["itime"])
        else:
            if _FLY["on"]:                                    # leaving the cockpit: lasers OFF (2026-11-04 bug: a fire
                _PLAYER["beam"] = None                        # held when the 3-finger tap left kept firing forever,
                if PLAYER in w["ships"]:                      # nothing ran player_fly_step to clear it)
                    w["ships"][PLAYER]["laser"] = False
            _FLY["on"] = False
            if inp.get("xb_auto") is not None and w["sim"] is not None:   # 2026-11-21 AUTOPILOT: the host's virtual pad
                autopilot_step(w, inp["xb_auto"], dts, h, s["itime"])
        phys_step(w, h)
        if PLAYER in w["ids"]:
            _PLAYER["ro"] = np.array(_pp(w, PLAYER).xyz)
        ships_step(w, h, grabbed=[nm for nm, _ in s["grab"]["held"]] if s["grab"]["on"] else ())
        losslog.tick(_SELF, w, s)                            # LOSS LOG (2026-10-28): a lost moon dumps its last 72 su
        _mode_update(w)
        cool(w, dts * SIM_SPEED)                         # heat runs on world time
        if w["sim"] is not None and w["sim"].t - s.get("recenter_t", -1e9) >= RECENTER_EVERY:
            s["recenter_t"] = w["sim"].t
            dsh = recenter(api, w)                           # STAR-CENTRED FRAME (2026-10-24)
            if dsh is not None:                              # (the grains were shifted too: keep the start in step)
                start = {k: v - dsh for k, v in start.items()}
    if CAM_MODE == "pilot" and _PLAYER["ro"] is not None:   # 2026-11-21 RIDE: the smoothed view (once per frame)
        ridep_update(dt)
    else:
        _RIDEP["fw"] = None
    for line in w["log"]:
        print("ringbox: " + line, file=sys.stderr)
    w["log"].clear()

    # ---- the grains (GPU): same gravity, same walls; then splat into the accumulator
    B = bodies(w)
    st = B[0][1] if B else np.zeros(3)
    mo = np.zeros((4, 4), dtype="f4")            # moons: xyz, GM (0 = no moon)
    mr = np.zeros(4, dtype="f4")
    mh = np.zeros(4, dtype="f4")
    for j, b in enumerate(B[1:5]):
        mo[j, :3], mo[j, 3], mr[j], mh[j] = b[1], b[3], b[2], b[4]
    star_m = B[0][3] if B else 1.0
    star_r = B[0][2] if B else STAR_R
    if EXT["pre_frame"]:
        star_r = EXT["pre_frame"](api, s, w, star_m) or star_r
    # RING PULLS BACK (2026-10-23): read the density grid binned last frame, schedule the next binning
    grid_now = 0
    if s["grid_pending"]:
        counts = np.frombuffer(s["grid"].read(), dtype=np.uint32).reshape(RING_GRID_N, RING_GRID_N)
        w["ring_cells"] = ring_cells_from_counts(counts)
        cell = 2.0 * RING_GRID_HALF / RING_GRID_N           # RING CATCH: density / a full fresh ring's (1 in 16 counted)
        full = N_RING0 / RING_GRID_SAMPLE * cell * cell / (math.pi * (R_OUT ** 2 - R_IN ** 2))
        if s.get("catd") is not None:
            s["catd"].write((counts.astype(np.float32) / np.float32(full)).tobytes())
        s["grid"].write(np.zeros(RING_GRID_N * RING_GRID_N, dtype=np.uint32).tobytes())
        s["grid_pending"] = False
    else:
        s["grid_t"] += dt
        if s["grid_t"] >= RING_GRID_EVERY:
            s["grid_t"], grid_now, s["grid_pending"] = 0.0, 1, True
    # RING GAUGE: read last count frame's sampled counters, move the absorbed ring mass into the bodies it hit
    count_now = 0
    if s["cnt_pending"] and w["sim"] is not None:
        raw = np.frombuffer(s["cnt"].read(), dtype=np.uint32).astype(np.float64)
        s["cnt"].write(np.zeros(16, dtype=np.uint32).tobytes())
        s["cnt_pending"] = False
        w["ring_alive"] = raw[0] * CNT_SAMPLE           # every live grain (the debris spawner's free-slot estimate)
        w["ring_live"] = raw[6] * CNT_SAMPLE            # RING GAUGE: grains in RING_BAND only (2026-10-24)
        w["ring_frac"] = w["ring_live"] / N_RING0          # 2026-11-02: can pass 100 % (ROOM TO OVERFILL)
        w["ring_stir"] = raw[8] / max(raw[6], 1.0)        # DISTURBANCE (2026-10-25): share of in-band grains excited (same sampling)
        w["ring_retro"] = raw[9] * CNT_SAMPLE / N_RING0    # DUAL RING (2026-11-04): in-band RETROGRADE grains, of N_RING0
        w["ring_polar"] = (float(raw[15]) if len(raw) > 15 else 0.0) * CNT_SAMPLE / N_RING0   # POLAR RING (2026-11-06): in-band
                                                           # grains with |L-hat.z| < 0.5 (phone cnt[25]; ring.comp: later)
        if w.get("mode") == MODE_POLAR:                  # 2026-11-21 POLAR SENSE: both senses, the dominant one
            _polar_sense_update(w)
        ro = [float(raw[10 + k]) * CNT_SAMPLE / N_RING0 for k in range(4)]   # 2026-11-05 SCOOP (scope.md): retrograde
        po = w.get("ring_retro_out")                     # grains beyond the band per DUAL_SCOOP_EDGES shell (ring.comp
        w["ring_retro_out"] = ro if not po else [(1.0 - DUAL_SCOOP_EMA) * a + DUAL_SCOOP_EMA * b for a, b in zip(po, ro)]
        # (cnt 10..13), of N_RING0, smoothed: a shell holds only a few sampled grains at small pools
        e0 = energy(w)
        dm_star = raw[1] * CNT_SAMPLE * RING_GRAIN_M
        if dm_star > 0.0:
            w["sim"].particles[0].m += dm_star
            w["ring_in_star"] += dm_star
        dm_all = dm_star
        for j, nm in enumerate(s["cnt_names"][:4]):
            dmj = raw[2 + j] * CNT_SAMPLE * RING_GRAIN_M
            if dmj > 0.0 and nm in w["ids"]:
                pj = _pp(w, nm)
                m0j = pj.m
                pj.m += dmj
                if nm != "star" and not nm.startswith(("ship", "nuke")):   # a moon (step() shadows kind())
                    # 2026-10-24 MOONS GROW (r ~ m^1/3, as merges/ablation) + ACCRETION HEAT: landing energy G m / r per
                    # unit mass (the minimum; approach speed left out, declared). Own binding -> heat only, no book.
                    w["heat"][nm] = w["heat"].get(nm, 0.0) + dmj * (m0j / pj.r) / (HEAT_C * pj.m)
                    pj.r = pj.r * (pj.m / m0j) ** (1.0 / 3.0)
                dm_all += dmj
        w["ring_in"] += dm_all
        w["ring_out"] = w.get("ring_out", 0.0) + raw[7] * CNT_SAMPLE * RING_GRAIN_M   # 2026-10-24: out through the walls
        w["E_ext"] += energy(w) - e0                   # booked: absorbed grains bring their mass, not their motion
    else:
        s["cnt_t"] += dt
        if s["cnt_t"] >= CNT_EVERY:
            s["cnt_t"], count_now, s["cnt_pending"] = 0.0, 1, True
            s["cnt_names"] = [b[0] for b in B[1:5]]
    # THE HAND ON THE RING: a running splash, else a plow while held
    hand_u, hand_r = (0.0, 0.0, 0.0, 0.0), SPLASH_R
    spl = s.get("splash")
    if spl is not None and w["sim"] is not None and w["sim"].t < spl[1]:
        hand_u = (float(spl[0][0]), float(spl[0][1]), float(spl[0][2]), SPLASH_DV / SPLASH_T)
    elif s["grab"].get("plow") is not None:
        P = s["grab"]["plow"]
        hand_u, hand_r = (float(P[0]), float(P[1]), float(P[2]), PLOW_A), PLOW_R
    elif w["sim"] is not None and PLAYER in w["ids"]:            # the player ship's wake (tiny)
        P = _pp(w, PLAYER).xyz
        hand_u, hand_r = (float(P[0]), float(P[1]), float(P[2]), WAKE_A), WAKE_R
    ro, fw, rt, up = camera()
    cw, ch = s["canvas"]
    if not HEADLESS:
        api.run(s["k_clear"], ((cw + 15) // 16, (ch + 15) // 16, 1), images={0: s["acc"]},
                uniforms={"u_canvas": (cw, ch)})
        api.run(s["k_clear"], ((cw + 15) // 16, (ch + 15) // 16, 1), images={0: s["acc_hot"]},
                uniforms={"u_canvas": (cw, ch)})
        api.run(s["k_clear"], ((cw + 15) // 16, (ch + 15) // 16, 1), images={0: s["acc_tag"]},
                uniforms={"u_canvas": (cw, ch)})
    if EXT["pre_grains"]:
        EXT["pre_grains"](api, s, w)
    # DEBRIS -> RING (2026-10-22 RING FEED): every debris queue (ablation, collisions, shatters, the tide, star plasma)
    # is born as RING grains of RING_GRAIN_M each, in DEAD ring slots only (a scanned range, sized from the gauge).
    # The exact number placed is read back (rare frames only); what finds no free slot is booked as undrawn dust.
    NG = GW * GH
    for (ex, ev, ed, eR, en, ecos, escale, *etag) in w["emit"]:
        n = int(float(en) * GRAIN_MASS / RING_GRAIN_M)
        if n <= 0:
            continue
        dead = max(1.0 - float(w.get("ring_alive", GW * GH)) / (GW * GH), 0.01)
        scan = min(int(n / dead * 1.3) + 4096, NG)
        api.run(s["k_spawnr"], ((scan + 255) // 256, 1, 1), images={0: s["gpos"], 1: s["gvel"], 3: s["cnt"]},
                uniforms={"u_ec": tuple(map(float, ex)), "u_ev": tuple(map(float, ev)), "u_ed": tuple(map(float, ed)),
                          "u_eR": float(eR), "u_es": float(escale), "u_ecos": float(ecos), "u_en": n,
                          **({"u_etag": int(etag[0]) if etag else 0} if ORIGIN_TAGS else {}),
                          "u_escan": scan, "u_eoff": int(s["g_off"]), "u_epw": GW, "u_eseed": int(s["e_seed"])})
        got = int(np.frombuffer(s["cnt"].read(), dtype=np.uint32)[14])
        s["cnt"].write(np.zeros(1, dtype=np.uint32).tobytes(), viewport=(14, 0, 1, 1))
        placed = min(got, n)
        s["e_seed"] += 1
        s["g_off"] = (s["g_off"] + scan) % NG
        w["ring_placed"] = w.get("ring_placed", 0) + placed
        if placed < n:
            w["dust"] = w.get("dust", 0.0) + (n - placed) * RING_GRAIN_M
            print(f"ringbox: RING FEED: {n - placed} of {n} debris grains found no free ring slot (booked as dust)",
                  file=sys.stderr)
    w["emit"].clear()
    # Flare envelope for the ring + image: strongest at ignition, decaying over FLARE_SIM.
    flare = w.get("flare")
    rad_now = 0
    if PACK_C > 0.0 and s.get("rad") is not None:
        if s["rad_pending"]:
            pack_update(s, w)
            s["rad_pending"] = False
        else:
            rad_now, s["rad_pending"] = 1, True
    if flare is not None and w["sim"] is not None:
        flare_age = max(0.0, min(1.0, (w["sim"].t - flare["t0"]) / FLARE_SIM))
        flare_amp = float(flare["amp"] * max(0.0, 1.0 - flare_age) ** 0.7)
        flare_dir = tuple(map(float, flare["dir"]))
    else:
        flare_age, flare_amp, flare_dir = 0.0, 0.0, (0.0, 0.0, 1.0)
    h_frame = h * nsub                                   # SIM SPEED: the grains take the whole frame in one pass
    st0 = start.get(B[0][0], st) if B else st
    m0s = np.zeros((4, 3), dtype="f4")
    for j, b in enumerate(B[1:5]):
        m0s[j] = start.get(b[0], b[1])                   # a body born this frame starts where it is
    szs = (1.0, 0.0, 1.0, 2) if os.path.exists(SIZES_OFF_FILE) else size_params()
    gu = {"u_h": float(h_frame), "u_frameSub": int(nsub),
          "u_sizeMax": float(szs[0]), "u_sizeBig": float(szs[1]), "u_sizeNorm": float(szs[2]), "u_sizeDot": int(szs[3]),
          "u_star0": (float(st0[0]), float(st0[1]), float(st0[2]), 0.0),
          **{f"u_m{j}0": (float(m0s[j, 0]), float(m0s[j, 1]), float(m0s[j, 2]), 0.0) for j in range(4)},
          "u_star": (float(st[0]), float(st[1]), float(st[2]), float(star_m)),
          "u_starR": float(star_r),
          "u_m0": tuple(map(float, mo[0])), "u_m1": tuple(map(float, mo[1])),
          "u_m2": tuple(map(float, mo[2])), "u_m3": tuple(map(float, mo[3])),
          "u_mr": tuple(map(float, mr)), "u_boxW": float(BOX_W), "u_wallE": float(WALL_E),
          "u_ro": tuple(map(float, ro)), "u_fw": tuple(map(float, fw)), "u_rt": tuple(map(float, rt)),
          "u_up": tuple(map(float, up)), "u_fov": float(cam_fov()), "u_canvas": (cw, ch),
          "u_gw": GW, "u_splatK": float(SPLAT_K_RING), "u_starLum": float(STAR_LUM),
          "u_flare": flare_amp, "u_flareDir": flare_dir, "u_flareAge": flare_age,
          "u_prK": float(PR_K), "u_countLive": int(count_now), "u_cbase": 0, "u_gridOn": int(grid_now),
          "u_noDraw": int(HEADLESS), "u_rSub": float(R_SUB0 * math.sqrt(max(STAR_LUM, 0.0))),
          "u_rGlow": float(R_GLOW_K * R_SUB0 * math.sqrt(max(STAR_LUM, 0.0))), "u_band": tuple(map(float, RING_BAND)),
          "u_hand": hand_u, "u_handR": float(hand_r), "u_visc": float(1.0 / RING_VISC_TAU) if RING_VISC_TAU > 0.0 else 0.0,
          "u_starV": tuple(map(float, w["sim"].particles[0].vxyz)) if w["sim"] is not None else (0.0, 0.0, 0.0)}
    s["cat_seed"] = (s.get("cat_seed", 0) + 7) % 1000003
    gu.update({"u_catP": float(CATCH_P), "u_catVz": float(CATCH_VZ), "u_catSeed": int(s["cat_seed"])})
    gu["u_starMode"] = int(w.get("star_mode", 0))      # 2026-11-05 GRAVITY SKIN: the splat packs gravity in skin 6
    gb = w.pop("grain_blast", None) if w is not None else None    # DEFLECTOR blast wave: this frame only
    gu.update({"u_blast": (float(gb[0][0]), float(gb[0][1]), float(gb[0][2]), float(gb[1] / max(h_frame, 1e-6)))
               if gb else (0.0, 0.0, 0.0, 0.0), "u_blastR": float(gb[2]) if gb else 0.1})
    g_imgs = {0: s["gpos"], 1: s["gvel"], 2: s["acc"], 3: s["cnt"], 4: s["grid"], 5: s["acc_hot"], 6: s["catd"], 7: s["acc_tag"]}
    gu.update({"u_radOn": int(rad_now), "u_packOn": int(PACK_C > 0.0 and s.get("rad_d") is not None)})
    if s.get("rad") is not None:
        g_imgs.update({8: s["rad"], 9: s["pack"]})
    if EXT["grain_images"]:
        g_imgs = EXT["grain_images"](s, g_imgs)
    if EXT["grain_uniforms"]:
        gu = EXT["grain_uniforms"](s, w, gu)
    api.run(s["k_grain"], (GW // 16, GH // 16, 1), images=g_imgs, uniforms=gu)
    if EXT["post_grains"]:
        EXT["post_grains"](api, s, w, h_frame, gu)
    # (the old 1M ejecta pool is no longer fed or drawn since 2026-10-22: debris lives in the ring pool)
    # ---- the image pass
    api.render_uniform("u_ro", tuple(map(float, ro)))
    api.render_uniform("u_fw", tuple(map(float, fw)))
    api.render_uniform("u_rt", tuple(map(float, rt)))
    api.render_uniform("u_up", tuple(map(float, up)))
    api.render_uniform("u_fov", float(cam_fov()))
    api.render_uniform("u_star", (float(st[0]), float(st[1]), float(st[2]), float(star_r)))
    for j in range(4):
        api.render_uniform(f"u_m{j}", (float(mo[j, 0]), float(mo[j, 1]), float(mo[j, 2]), float(mr[j])))
    api.render_uniform("u_mh", tuple(map(float, mh)))
    api.render_uniform("u_splatK", float(SPLAT_K))
    api.render_uniform("u_starLum", float(STAR_LUM))
    api.render_uniform("u_starMode", int(w.get("star_mode", 0)))
    gravskin.render_uniforms(api, B)                  # 2026-11-05 GRAVITY SKIN: masses + slot names for the image pass
    if EXT["render"]:
        EXT["render"](api, s, w)
    api.render_uniform("u_flare", float(flare_amp))
    api.render_uniform("u_flareDir", flare_dir)
    api.render_uniform("u_flareAge", float(flare_age))
    # ---- STEP 2 drawing: ships (+ thrust flame), beams, nukes, blast flashes
    for i, sn in enumerate(SHIPS + (PLAYER,)):
        sh = w["ships"].get(sn) or dict(a=np.zeros(3), beam=None)
        alive = w["sim"] is not None and sn in w["ids"] and not (sn == PLAYER and CAM_MODE in ("cockpit", "pilot"))
        sp = np.array(_pp(w, sn).xyz) if alive else np.zeros(3)
        api.render_uniform(f"u_sp{i}", (float(sp[0]), float(sp[1]), float(sp[2]), 1.0 if alive else 0.0))
        fa = sh["a"] / A_SHIP if alive else np.zeros(3)
        api.render_uniform(f"u_sa{i}", (float(fa[0]), float(fa[1]), float(fa[2]), 0.0))
        # HEADING (drawing only): a fixed main engine means the nose turns toward the thrust while burning, and
        # toward the motion while coasting; eased so the model never snaps. The flame then leaves the tail.
        sv = (np.array(_pp(w, sn).vxyz) - np.array(w["sim"].particles[0].vxyz)) if alive else np.zeros(3)
        thr = float(np.linalg.norm(fa))
        want = fa / thr if thr > 0.08 else sv / max(float(np.linalg.norm(sv)), 1e-9)
        hd = sh.get("hd")
        if hd is None or not alive:
            hd = want
        else:
            k = 1.0 - math.exp(-dt / 0.12)
            hd = hd * (1.0 - k) + want * k
            hd = hd / max(float(np.linalg.norm(hd)), 1e-9)
        sh["hd"] = hd
        api.render_uniform(f"u_shv{i}", (float(hd[0]), float(hd[1]), float(hd[2]), 0.0))
        if sn == PLAYER:
            hd = _PLAYER["fw"] if alive else hd            # the player's model points where you point
            api.render_uniform(f"u_shv{i}", (float(hd[0]), float(hd[1]), float(hd[2]), 0.0))
        bm = sh["beam"] if (alive and sh["beam"] is not None) else None
        api.render_uniform(f"u_bm{i}", (0.0, 0.0, 0.0, 0.0) if bm is None else
                           (float(bm[0]), float(bm[1]), float(bm[2]), 1.0))
    # PLAYER (2026-10-24): twin wing beams + the cockpit flag (crosshair)
    pb = _PLAYER["beam"] if (w["sim"] is not None and PLAYER in w["ids"] and w["ships"].get(PLAYER, {}).get("laser")) else None
    api.render_uniform("u_cockpit", 1.0 if CAM_MODE in ("cockpit", "pilot") else 0.0)
    if w["sim"] is not None and PLAYER in w["ids"]:     # HUD: your velocity relative to the star (+ km/s, star = the Sun)
        pv = np.array(_pp(w, PLAYER).vxyz) - np.array(w["sim"].particles[0].vxyz)
        api.render_uniform("u_pvel", (float(pv[0]), float(pv[1]), float(pv[2]), float(np.linalg.norm(pv)) * HUD_KMS))
    api.render_uniform("u_pmode", (float(PLAYER_MODES.index(_PLAYER["mode"])), 1.0 if _PLAYER["cant_hold"] else 0.0,
                                   1.0 if _PLAYER["burning"] else 0.0, 0.0))   # HUD mode tag (2026-10-25)
    lk = _FLY["lock"] if CAM_MODE == "cockpit" and _FLY["on"] else None   # GYRO FLIGHT lock -> HUD brackets (2026-11-03)
    if lk is not None and w["sim"] is not None and lk in w["ids"]:
        q = _pp(w, lk)
        api.render_uniform("u_plock", (float(q.x), float(q.y), float(q.z), 2.0 if _FLY["form"] else 1.0))
        api.render_uniform("u_plockR", float(q.r))
    else:
        api.render_uniform("u_plock", (0.0, 0.0, 0.0, 0.0))
        api.render_uniform("u_plockR", 0.0)
    api.render_uniform("u_pb", (0.0, 0.0, 0.0, 0.0) if pb is None else (float(pb[0]), float(pb[1]), float(pb[2]), 1.0))
    hud_uniforms(api, w, [b[0] for b in B[1:5]], (cw, ch))   # MINIMAP HUD (2026-10-26)
    if pb is not None:
        xp = np.array(_pp(w, PLAYER).xyz)
        for nmw, side in (("u_pwL", -1.0), ("u_pwR", 1.0)):
            wg = xp + _PLAYER["rt"] * (side * PLAYER_WING[0]) - _PLAYER["up"] * PLAYER_WING[1] + _PLAYER["fw"] * PLAYER_WING[2]
            api.render_uniform(nmw, (float(wg[0]), float(wg[1]), float(wg[2]), 1.0))
    nk = [nm for nm in w["nukes"] if nm in w["ids"]][:4]
    for j in range(4):
        if j < len(nk):
            q = np.array(_pp(w, nk[j]).xyz)
            api.render_uniform(f"u_nk{j}", (float(q[0]), float(q[1]), float(q[2]), 1.0))
        else:
            api.render_uniform(f"u_nk{j}", (0.0, 0.0, 0.0, 0.0))
    tnow = w["sim"].t if w["sim"] is not None else 0.0
    fl = w["flash"]
    fs = [0.0] * 4
    for j in range(4):
        if j < len(fl) and tnow - fl[j][1] < FLASH_SIM:
            q = fl[j][0]
            api.render_uniform(f"u_fx{j}", (float(q[0]), float(q[1]), float(q[2]), (tnow - fl[j][1]) / FLASH_SIM))
            fs[j] = min(1.0, math.sqrt(fl[j][2] / J_NUKE_MAX * 0.3) + 0.3)
        else:
            api.render_uniform(f"u_fx{j}", (0.0, 0.0, 0.0, -1.0))
    api.render_uniform("u_fxs", tuple(fs))

    if s["itime"] >= s["t_log"]:
        s["t_log"] = s["itime"] + LOG_S
        if w["sim"] is not None:
            E, L = energy(w), ang_mom(w)
            dE = (E + w["E_heat"] - w["E_self"] - w["E_ext"] + w["E_grain"] - w["E0"]) / abs(w["E0"])
            mass_now = B[0][3] + sum(b[3] for b in B[1:]) + w["ring_mass"] - w.get("ring_in", 0.0) + w.get("mass_out", 0.0)
            dM = (mass_now - w["mass_total0"]) / w["mass_total0"]
            alive = [f"{b[0]} r {math.sqrt(((b[1] - st) ** 2).sum()):.2f} T {b[4]:.2f}" for b in B[1:]]
            if w.get("ring_cells") is not None:          # RING PULLS BACK: the ring's pull vs the star's, per moon
                rp = []
                for b in B[1:]:
                    d2 = float(((b[1] - st) ** 2).sum())
                    rp.append(f"{b[0]} {100.0 * float(np.linalg.norm(ring_acc(w, b[1]))) / (B[0][3] / max(d2, 1e-9)):.2f} %")
                print(f"ringbox: ring pull vs the star's pull: {', '.join(rp)} | grid cells {len(w['ring_cells'][1])} mass {w['ring_cells'][1].sum():.2e}", file=sys.stderr)
            print(f"ringbox: t {w['sim'].t:.1f} | energy error (hand/walls/heat booked) {dE:+.1e} | |L| {np.linalg.norm(L):.5f} "
                  f"(start {np.linalg.norm(w['L0']):.5f}, lift input {np.linalg.norm(w['L_ext']):.5f}) | "
                  f"mass error {dM:+.1e} | star at ({st[0]:+.5f}, {st[1]:+.5f}, {st[2]:+.5f}) lum {w.get('star_lum', 1.0):.3f} "
                  f"spot {w.get('star_spot', 0.0):.2f} mode {STAR_MODES[int(w.get('star_mode', 0))]} | walls {w['n_wall']} merges {w['n_merge']} | "
                  f"{'; '.join(alive)}", file=sys.stderr)
            tm = w["team"]
            fdl = w.get("feed")
            job = (f"herding the star ({w['herd']['shots']} charges)" if w.get("herd") else
                   f"RING FEED{' (retro)' if fdl.get('retro') else ''} {fdl['phase']}"   # (retro: 2026-11-05 RETRO FEED)
                   + (f" ({fdl['imp']} -> {fdl['tgt']})" if fdl.get("imp") else "")
                   if fdl else
                   f"on {tm['target']} (size {size_err(w, tm['target']) * 100:.2f} % off)"
                   if tm["target"] in w["ids"] else
                   (f"racing lap {max(r['lap'] for r in w['race']['ships'].values()) + 1} "
                    f"(score {w['race']['score']['ship0']}-{w['race']['score']['ship1']})"
                    if w.get("race") and w["race"]["phase"] == "go" else
                    "lining up for a race" if w.get("race") else "idle"))
            masses = ", ".join(f"{b[0]} {b[3] / w['mass0'].get(b[0], b[3]) * 100:.0f}%" for b in B[1:])
            print(f"ringbox: ships {job} | lasers {sum(w['ships'][n]['laser'] for n in SHIPS)} | nukes {w['n_nuke']} "
                  f"({w['n_miss']} missed) | wrecks {w['n_wreck']} | moon mass {masses} | ring mass "
                  f"{w['ring_mass']:.2e} ({int(w['ring_mass'] / GRAIN_MASS)} grains) | refills {w['n_refill']} | "
                  f"flares {w.get('n_flare', 0)} | RING {w.get('ring_frac', 1.0) * 100:.1f} % (retro "
                  f"{100.0 * float(w.get('ring_retro', 0.0)) / max(float(w.get('ring_frac', 1.0)), 1e-6):.0f} %) stir {w.get('ring_stir', 0.0) * 100:.1f} % "
                  f"(PR drag; {w.get('ring_in_star', 0.0):.2e} fell into the star; debris placed "
                  f"{w.get('ring_placed', 0)}, dust {w.get('dust', 0.0):.1e}, out past the walls {w.get('ring_out', 0.0):.1e}; farming "
                  f"{'on' if w.get('farm_on', True) else 'OFF'})", file=sys.stderr)
            if w.get("mode") in DUAL_KINDS and w.get("rad_prof") is not None:   # 2026-11-05 PROFILE LOG (debug):
                rc_, dd_, ff_ = w["rad_prof"][:3]                # retro / prograde density (x a fresh ring) per 0.1 r
                cells = []
                for r0_ in np.arange(1.0, 3.21, 0.1):
                    sel_ = (rc_ >= r0_) & (rc_ < r0_ + 0.1)
                    if sel_.any():
                        dr_ = float((dd_[sel_] * ff_[sel_]).mean()); dp_ = float((dd_[sel_] * (1 - ff_[sel_])).mean())
                        cells.append(f"{r0_:.1f}:{dr_:.2f}/{dp_:.2f}")
                print("ringbox: PROFILE retro/pro " + " ".join(cells), file=sys.stderr)
            ps = pair_state(w)
            if ps is not None:
                print(f"ringbox: horseshoe {PAIR[0]}+{PAIR[1]}: C {ps[0]:.3f} "
                      f"(mode {w.get('mode', MODE_NORMAL)}, target {w.get('mode_c_lo', PAIR_C_LO):.2f}-"
                      f"{w.get('mode_c_hi', PAIR_C_HI):.2f}), "
                      f"{math.degrees(ps[1]):.0f} deg apart, da {ps[2]:+.4f}, mean distance {ps[3]:.4f}", file=sys.stderr)



