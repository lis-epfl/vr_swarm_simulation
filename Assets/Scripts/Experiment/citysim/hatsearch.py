"""S14 Hat Search Strategies (the hat-search study): once a goal has been found, which way of searching it finds the
hat soonest, for one drone with the trials' camera, one drone with a 360 camera (Sphere360Display preset
MatchedToFeeds) and the swarm?

    python -B -m citysim.hatsearch sites                          # the goal sites and their geometry -> sites.json
    python -B -m citysim.hatsearch atlas [--procs 28]             # the vantage atlas of every site -> atlas/
    python -B -m citysim.hatsearch one COND STRAT --site K --draw J   # one trial in this process
    python -B -m citysim.hatsearch smoke [--procs 28]             # every strategy on a few trials, with timings
    python -B -m citysim.hatsearch stage NAME [--procs 28]        # screen | main | sens -> hat_search/<NAME>/

THE TASK is the trials' at-goal search and nothing else. A GOAL SITE is a block BlockGoals could draw a goal at in the
trial city (BlockShaped__bbB_p40_s18_patch150_j0.15_sight487_seed1, which ScenicPatchCityWorld flies): its building
(the goal, with nobody round it) and the ring of buildings across the streets from it (5-8, mostly 6), each walked
round by 16 pedestrians at 2 m/s 1.1-1.5 m off its facade, one of them in a hat. All 175 such sites are used. A TRIAL
is one site with one DRAW: which ring building the hat walks round, where on its loop and which way, and where the
pilot arrives from (a random bearing, the street route in from 400 m out, as S12's pilot approaches; the trial starts
where that route enters the goal's zone, the patch disc grown by 15 m, analyse.py's phase zone). Every strategy and
every condition of a draw faces the same hat and the same arrival (common random numbers). The clock starts at the
zone and stops at the press on the hat.

SEEING is S12/S13's model (citysim.views): a hat is recognised at lambda(d) = 0.57 / (1 + (d / 26 m)^5.3) per second
(press-credited, fitted to internal_4 on the head basis: on a shown screen inside the HMD's +-50 deg, with a clear 2-D
line, in the camera's frame at the gimbal pitch; the 360 view has no frame), the press 1 s later. The 360 drone's
distances are scaled by the feeds' pixels per degree over the sphere's (x1.06 at MatchedToFeeds). The head is a
recorded internal_4 head trace of the condition, unless the strategy says where to look.

THE EXPECTATION, NOT A DRAW. A pilot does not react to the hat until it is recognised, so the flight does not depend on
the recognition threshold: the trial is flown on until the integrated hazard Lambda(t) is large, and the time to the
press is its exact expectation over the threshold, E[T] = latency + integral_0^cap exp(-Lambda(t)) dt (the tail past
the stop extrapolated at the last minute's rate). P(found by t) = 1 - exp(-Lambda(t)). Every hazard variant (first-sight
credit, the half-rate distance x0.75 / x1.33, perfect attention) is integrated on the same flight.

THE CONDITIONS fly the 2-D replica (ContactSim, ScenicPatchCityWorld's SwarmManager: S11's law with the neighbour
shield on), as S13 does:
  single   one drone, one forward camera on the screen in front (always in the head's view); altitude 6.6 m
  sphere   one drone, a 360 camera on a sphere round the pilot at the feeds' sharpness; the head sees +-50 deg
  swarm    ten drones, the hull drones' feeds on the 2 m ring (display.FeedLatch), the rig's yaw the stick's
THE STRATEGIES are STRATS below: paths (circle the goal building on its streets, circle the ring on its outer streets,
orbit each ring building, hover at junctions or at the vantage points the atlas picks, internal_4's own ways), with
the camera / head / rig policy, speed, standoff, dwell, spread, altitude and gimbal as each one sets them.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402

from citysim import REPO, blockcity, camera, display, practicecity  # noqa: E402
from citysim import scaling as SC  # noqa: E402
from citysim import swarmtune as T  # noqa: E402
from citysim import views as V  # noqa: E402
from citysim.los import wrap_deg  # noqa: E402

rep = T.rep
OUT = REPO / "experiment_results" / "hat_search"
CITY_SEED = 1
CAP_S = 360.0                     # at-goal seconds; internal_4's at-goal medians were 41-100 s
SETTLE_S = 15.0                   # the swarm's formation settles at the arrival point before the clock starts
SAMPLE_S = 0.2                    # the recognition check (S12's REC_EVERY_S)
LATCH_S = 0.1
STOP_LAMBDA = 4.0                 # fly on until the primary and first-sight hazards have integrated this (survival 1.8%)
TAIL_WINDOW_S = 60.0              # the tail past the stop extrapolated at this window's rate
LOCAL_R = 150.0                   # footprints within this of the goal centre: exact for every sight line at a goal
ARRIVE_FROM_M = 400.0
N_SWARM = 10
D_REF = 2.0
HOLD_STICK = 0.3
SEED_TAG = "hatsearch"
# altitude (m), gimbal pitch (deg) at a goal: internal_4's medians over pilots (views.BAND); the 360 drone flies the
# single drone's altitude, as in S13 (its camera has no frame, so the pitch does nothing)
ALT = {"single": (6.6, -4.3), "sphere": (6.6, 0.0), "swarm": (7.2, -7.2)}
KIND = {"single": "single", "sphere": "sphere", "swarm": "swarm"}
CONDITIONS = ("single", "sphere", "swarm")
SPHERE_STREAM = 6016              # Sphere360Display preset MatchedToFeeds


# ============================================================================= hazard variants

def variants():
    """name -> (hazard (lam0, d50, k), basis 'head' | 'screen'). `press` is the primary (S12/S13's gate pick)."""
    press, _ = V.rec_params("pooled", "swarm")
    start, _ = V.rec_params("start", "swarm")
    return {"press": (press, "head"),
            "start": (start, "head"),
            "attend": (press, "screen"),                       # every shown screen attended: perfect attention
            "d50x0.75": ((press[0], press[1] * 0.75, press[2]), "head"),
            "d50x1.33": ((press[0], press[1] * 1.33, press[2]), "head")}


STOP_ON = ("press", "start")


# ============================================================================= the city and the sites

_C, _SITES, _LOCAL, _ATLAS = {}, {}, {}, {}


def city():
    if "C" not in _C:
        _C["C"] = SC.city(CITY_SEED, "base")
    return _C["C"]


def model():
    return SC.model()


def site_ids():
    C = city()
    return [int(k) for k in practicecity.candidates(C["L"], C["blocks"])]


def site(k):
    """The goal dict of block k, in views.draw_goals' keys (so views.Pilot can fly it), plus the paths the strategies
    use: `inner` (the goal block's corners in angular order: the streets round the goal building), `outer` (the
    junctions of the streets round the outside of the ring, in order), and the local footprints."""
    k = int(k)
    if k in _SITES:
        return _SITES[k]
    C = city()
    L, blocks, net = C["L"], C["blocks"], C["net"]
    by_id = {b["id"]: b for b in blocks}
    ring = practicecity.neighbours(L.streets)
    c = practicecity.block_centre(L, by_id[k])
    rb = sorted(ring[k])
    polys = [blockcity.building_poly(L.boxes[by_id[j]["building"]]) for j in rb]
    patch = max(float(np.max(np.linalg.norm(p - c, axis=1))) for p in polys)
    r_g = float(np.mean([np.linalg.norm(p.mean(0) - c) for p in polys]))
    own = blockcity.building_poly(L.boxes[by_id[k]["building"]])
    from citysim import discovery
    pts, w = discovery.polygon_loop_points(polys, n_walkers=V.N_WALKERS, step=V.CROWD_STEP_M)
    g = dict(index=0, block=k, centre=c, ring_blocks=rb, polys=polys, own=own, patch=patch, r_g=r_g,
             zone=patch + V.ZONE_EXTRA_M, crowd=(pts, w))
    # ---- the inner circuit: the goal block's corners round its building
    corners = np.array(net.blocks[k]["corners"])
    ang = np.arctan2(*(net.jpos[corners] - c).T[::-1])
    g["inner"] = [int(x) for x in corners[np.argsort(ang)]]
    # ---- the outer circuit: the streets with exactly one side in {goal} + ring
    S = set(rb) | {k}
    bedges = []
    for st in net.streets:
        bs = st["blocks"]
        inside = [b in S for b in bs]
        if len(bs) == 2 and sum(inside) == 1:
            bedges.append((st["u"], st["v"]))
    g["outer"] = _cycle(bedges, c, net)
    # ---- the inner streets' midpoints, each with the ring building across it, in angular order
    faces = []
    for st in net.streets:
        if k in st["blocks"]:
            other = [b for b in st["blocks"] if b != k]
            if other and other[0] in rb and st["length"] >= 6.0:
                mid = 0.5 * (net.jpos[st["u"]] + net.jpos[st["v"]])
                faces.append((math.atan2(mid[1] - c[1], mid[0] - c[0]), mid, rb.index(other[0])))
    faces.sort(key=lambda x: x[0])
    g["faces"] = [(m, b) for _, m, b in faces]
    # ---- the radial streets (between two ring blocks) and the ring blocks' corners
    g["ring_corners"] = [[int(x) for x in net.blocks[b]["corners"]] if b in net.blocks else [] for b in rb]
    _SITES[k] = g
    return g


def _cycle(edges, c, net):
    """The junctions of a boundary cycle in order round c (counter-clockwise by angle); if the edges do not form one
    simple cycle, the boundary junctions in angular order."""
    adj = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    js = sorted(adj)
    ang = {j: math.atan2(net.jpos[j][1] - c[1], net.jpos[j][0] - c[0]) for j in js}
    if js and all(len(adj[j]) == 2 for j in js):
        start = min(js, key=lambda j: ang[j])
        a, b = sorted(adj[start])
        nxt = a if wrap_deg(math.degrees(ang[a] - ang[start])) > 0 else b
        cyc, prev, cur = [start], start, nxt
        while cur != start and len(cyc) <= len(js):
            cyc.append(cur)
            nb = [x for x in adj[cur] if x != prev]
            prev, cur = cur, nb[0]
        if len(cyc) == len(js):
            return [int(j) for j in cyc]
    return [int(j) for j in sorted(js, key=lambda j: ang[j])]


def local_fp(k):
    if k not in _LOCAL:
        C = city()
        g = site(k)
        _LOCAL[k] = C["fp"].subset(C["fp"].near(g["centre"], LOCAL_R))
    return _LOCAL[k]


def site_table():
    """Per site: the geometry the results are read against."""
    C = city()
    net = C["net"]
    rows = []
    for k in site_ids():
        g = site(k)
        perims = [float(V.offset_path(p, 1.3)[1][-1]) for p in g["polys"]]
        own_r = float(np.max(np.linalg.norm(g["own"] - g["centre"], axis=1)))
        inner_len = float(sum(np.linalg.norm(net.jpos[a] - net.jpos[b])
                              for a, b in zip(g["inner"], g["inner"][1:] + g["inner"][:1])))
        outer_len = float(sum(np.linalg.norm(net.jpos[a] - net.jpos[b])
                              for a, b in zip(g["outer"], g["outer"][1:] + g["outer"][:1])))
        rows.append(dict(site=k, centre=[round(float(x), 1) for x in g["centre"]], n_ring=len(g["polys"]),
                         patch=round(g["patch"], 1), zone=round(g["zone"], 1), r_g=round(g["r_g"], 1),
                         own_r=round(own_r, 1), own_area=round(_area(g["own"]), 0),
                         ring_area=round(float(np.mean([_area(p) for p in g["polys"]])), 0),
                         ring_perim=round(float(np.mean(perims)), 1), inner_n=len(g["inner"]),
                         inner_len=round(inner_len, 1), outer_n=len(g["outer"]), outer_len=round(outer_len, 1)))
    return rows


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


# ============================================================================= draws

def draw_seed(k, j):
    return int.from_bytes(hashlib.sha256(f"{SEED_TAG}|{CITY_SEED}|{k}|{j}".encode()).digest()[:8], "little")


def draw(k, j):
    """(hat dict, arrival (point (2,), heading deg), seed) of draw j at site k: common to every strategy and condition."""
    g = site(k)
    seed = draw_seed(k, j)
    rng = np.random.default_rng(seed)
    h = int(rng.integers(len(g["polys"])))
    wi = int(rng.integers(V.N_WALKERS))
    gap = V.WALK_GAP[0] + rng.uniform(0.0, V.WALK_GAP[1] - V.WALK_GAP[0])
    path, cum = V.offset_path(g["polys"][h], gap)
    hat = dict(hat_b=h, hat_path=path, hat_cum=cum, hat_s0=float(rng.uniform(0.0, cum[-1])),
               hat_sign=-1.0 if wi < V.N_WALKERS // 2 else 1.0, gap=gap)
    arr = None
    for _ in range(64):
        th = rng.uniform(0.0, 2 * math.pi)
        arr = arrival(g, th)
        if arr is not None:
            break
    if arr is None:
        raise RuntimeError(f"no arrival at site {k}")
    return hat, arr, seed


def arrival(g, theta):
    """Where S12's approach (the street route from the junction nearest a point ARRIVE_FROM_M out on bearing theta to
    the goal block's nearest corner, then the centre) first enters the zone: (point, heading deg), or None."""
    C = city()
    net = C["net"]
    far = g["centre"] + ARRIVE_FROM_M * np.array([math.sin(theta), math.cos(theta)])
    inter = np.flatnonzero(net.j_interior)
    j0 = int(inter[int(np.argmin(np.linalg.norm(net.jpos[inter] - far, axis=1)))])
    if np.linalg.norm(net.jpos[j0] - g["centre"]) <= g["zone"] + 20.0:
        return None
    corners = net.blocks[g["block"]]["corners"]
    j1 = int(min(corners, key=lambda j: np.linalg.norm(net.jpos[j] - net.jpos[j0])))
    js, _ = net.route(j0, j1)
    if not js:
        return None
    pts = np.vstack([net.jpos[js], g["centre"][None]])
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        L = float(np.linalg.norm(seg))
        if L < 1e-6:
            continue
        for s in np.arange(0.0, L, 1.0):
            p = a + seg * (s / L)
            if np.linalg.norm(p - g["centre"]) <= g["zone"]:
                return p, math.degrees(math.atan2(seg[0], seg[1]))
    return None


def hat_pos(hat, t):
    return V.path_at(hat["hat_path"], hat["hat_cum"], hat["hat_s0"] + hat["hat_sign"] * V.WALK_SPEED * t)[0]


# ============================================================================= the vantage atlas

ATLAS_STEP_M = 4.0                # candidate points along the street centrelines
LOOP_STEP_M = 2.0                 # walker loop points (2 m at 2 m/s: each point is 1 s of a walker's lap)
ATLAS_MAX = 6                     # at most this many vantage points per site


def atlas_path(k):
    return OUT / "atlas" / f"site_{k}.json"


def atlas(k, cond="sphere"):
    """The site's vantage points for a camera: per candidate point on a street centreline inside the zone, the
    integrated hazard over one lap of each ring building's walker loop (Lambda_lap: the chance a walker going round
    that building once is recognised is 1 - exp(-Lambda_lap)) with the best yaw for the camera (single: the 74 deg
    frame at the gimbal; sphere: the HMD's 100 deg; `sphere360`: all round), and the greedy choice of up to
    ATLAS_MAX points that cover every ring building. Cached in atlas/."""
    key = (k, cond)
    if key in _ATLAS:
        return _ATLAS[key]
    p = atlas_path(k)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for c2, v in data.items():
            _ATLAS[(k, c2)] = v
        if key in _ATLAS:
            return _ATLAS[key]
    data = build_atlas(k)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    for c2, v in data.items():
        _ATLAS[(k, c2)] = v
    return _ATLAS[key]


def build_atlas(k):
    C = city()
    net = C["net"]
    g = site(k)
    fp = local_fp(k)
    haz, _ = variants()["press"]
    zone = g["zone"]
    S = set(g["ring_blocks"]) | {g["block"]}
    cand = []
    for st in net.streets:
        if not (set(st["blocks"]) & S):
            continue
        a, b = net.jpos[st["u"]], net.jpos[st["v"]]
        n = max(int(math.ceil(st["length"] / ATLAS_STEP_M)), 1)
        for t in np.linspace(0.0, 1.0, n + 1):
            q = a + t * (b - a)
            if np.linalg.norm(q - g["centre"]) <= zone:
                cand.append(q)
    cand = np.unique(np.round(np.array(cand), 1), axis=0)
    loops, owner = [], []
    for i, poly in enumerate(g["polys"]):
        path, cum = V.offset_path(poly, 1.3)
        n = max(int(cum[-1] // LOOP_STEP_M), 6)
        loops.append(V.path_at(path, cum, (np.arange(n) + 0.5) / n * cum[-1]))
        owner.append(np.full(n, i))
    Q = np.vstack(loops)
    own = np.concatenate(owner)
    nb = len(g["polys"])
    out = {}
    clear = np.zeros((len(cand), len(Q)), bool)
    for i, p in enumerate(cand):
        clear[i] = ~fp.blocked(np.broadcast_to(p, Q.shape), Q)
    for cond in ("single", "sphere", "sphere360"):
        h, pitch = ALT["single"] if cond != "single" else ALT["single"]
        f = V.sphere_factor(dict(sphere_stream=SPHERE_STREAM)) if cond.startswith("sphere") else 1.0
        rows = []
        for i, p in enumerate(cand):
            rel = Q - p
            hd = np.hypot(rel[:, 0], rel[:, 1])
            d = np.hypot(hd, camera.HAT_HEIGHT_M - h)
            lam = V.hill(d * f, *haz) * clear[i]
            bearing = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))
            if cond == "single":
                elev = np.degrees(np.arctan2(camera.HAT_HEIGHT_M - h, np.maximum(hd, 1e-6)))
                pitch_best, best = None, None
                for pt in (-4.3, -15.0, -25.0):
                    vis = np.abs(elev - pt) <= camera.VFOV_DEG / 2
                    yaw, val = _best_window(bearing, lam * vis, camera.HFOV_DEG / 2)
                    if best is None or val > best[1]:
                        best, pitch_best = (yaw, val), pt
                yaw = best[0]
                inw = (np.abs(wrap_deg(bearing - yaw)) <= camera.HFOV_DEG / 2) & \
                      (np.abs(elev - pitch_best) <= camera.VFOV_DEG / 2)
                lw = lam * inw
            elif cond == "sphere":
                yaw, _ = _best_window(bearing, lam, V.HMD_HALF)
                pitch_best = 0.0
                lw = lam * (np.abs(wrap_deg(bearing - yaw)) <= V.HMD_HALF)
            else:
                yaw, pitch_best, lw = 0.0, 0.0, lam
            lap = np.bincount(own, weights=lw, minlength=nb) * (LOOP_STEP_M / V.WALK_SPEED)
            rows.append(dict(p=[round(float(x), 1) for x in p], yaw=round(float(yaw), 1), pitch=pitch_best,
                             lap=[round(float(x), 4) for x in lap]))
        out[cond] = dict(points=rows, chosen=_greedy(rows, nb))
    return out


def _best_window(bearing, w, half):
    """(yaw, summed weight) of the window of +-half degrees holding the most weight."""
    if not np.any(w > 0):
        return 0.0, 0.0
    best = (0.0, -1.0)
    for yaw in np.arange(-180.0, 180.0, 5.0):
        s = float(w[np.abs(wrap_deg(bearing - yaw)) <= half].sum())
        if s > best[1]:
            best = (float(yaw), s)
    return best


def _greedy(rows, nb):
    """Up to ATLAS_MAX point indices, each adding the most expected recognitions per lap over the ring buildings
    still uncovered (a building's remaining weight is exp(-sum of the laps already chosen))."""
    lap = np.array([r["lap"] for r in rows])
    rem = np.ones(nb)
    chosen = []
    for _ in range(ATLAS_MAX):
        gain = ((1.0 - np.exp(-lap)) * rem).sum(1)
        i = int(np.argmax(gain))
        if gain[i] < 0.02 * nb:
            break
        chosen.append(i)
        rem *= np.exp(-lap[i])
        if rem.max() < math.exp(-1.0):
            break
    return chosen


# ============================================================================= the strategies

# path      inner | outer | orbit | vantage | atlas | facewatch (hover mid-way along each inner street, facing the ring
#           building across it) | wrap | junctions | ringwrap | circuit (S12's swarm) |
#           i4 (S12's one-drone way, internal_4's) | sphere_i4 (SIMI's walk over the goal's junctions) |
#           wrap_inner (wrap for `dwell`, then circle the inner streets)
# view      single: course (look where it goes) | side (towards the ring: out of the inner circuit, in from the outer,
#           at the orbited building) | sweep (turn on the spot at `rate`) | best (the atlas' yaw); swarm (the rig's
#           yaw): course | pan (S12's random 45-135 deg every ~12 s) | still | spin (`rate` deg/s) | scan (60 deg
#           every `step_s`)
# head      sphere: traces (a recorded SIMI trace about the heading) | side (at the task's aim) | best (the atlas)
# stick     the stick on the go legs (0.85 = S13's circling one drone, ~7 m/s)
# gap       the orbit's standoff from the facade (m); dwell: a hover's seconds; dref: the swarm's d_ref
# alt, pitch  override ALT
STRATS = {
    # ---------------------------------------------------------------- one drone, the trials' camera
    "single": {
        "inner": dict(path="inner", view="course", stick=0.85),                 # S13's `single` at a goal
        "inner_side": dict(path="inner", view="side", stick=0.85, pitch=-10.0),
        "inner_side_s05": dict(path="inner", view="side", stick=0.5, pitch=-10.0),
        "inner_side_s03": dict(path="inner", view="side", stick=0.3, pitch=-10.0),
        "inner_s05": dict(path="inner", view="course", stick=0.5),
        "outer": dict(path="outer", view="course", stick=0.85),
        "outer_side": dict(path="outer", view="side", stick=0.85, pitch=-10.0),
        "outer_side_s05": dict(path="outer", view="side", stick=0.5, pitch=-10.0),
        "orbit9": dict(path="orbit", view="side", stick=0.85, gap=9.0, pitch=-15.0),
        "orbit9_s05": dict(path="orbit", view="side", stick=0.5, gap=9.0, pitch=-15.0),
        "orbit6_s05": dict(path="orbit", view="side", stick=0.5, gap=6.0, pitch=-25.0),
        "orbit13_s05": dict(path="orbit", view="side", stick=0.5, gap=13.0, pitch=-10.0),
        "orbit9_course": dict(path="orbit", view="course", stick=0.85, gap=9.0),
        "vantage15": dict(path="vantage", view="sweep", dwell=15.0, rate=30.0, stick=0.85),
        "vantage30": dict(path="vantage", view="sweep", dwell=30.0, rate=30.0, stick=0.85),
        "atlas20": dict(path="atlas", view="best", dwell=20.0, stick=0.85),
        "face20": dict(path="facewatch", view="side", dwell=20.0, stick=0.85, pitch=-10.0),
        "face40": dict(path="facewatch", view="side", dwell=40.0, stick=0.85, pitch=-10.0),
        "i4": dict(path="i4"),                                                    # internal_4's way (S12)
    },
    # ---------------------------------------------------------------- one drone, the 360 camera
    "sphere": {
        "inner": dict(path="inner", head="traces", stick=0.85),                 # S13's `sphere` at a goal
        "inner_side": dict(path="inner", head="side", stick=0.85),
        "inner_side_s05": dict(path="inner", head="side", stick=0.5),
        "inner_side_s03": dict(path="inner", head="side", stick=0.3),
        "inner_s05": dict(path="inner", head="traces", stick=0.5),
        "outer": dict(path="outer", head="traces", stick=0.85),
        "outer_side": dict(path="outer", head="side", stick=0.85),
        "outer_side_s05": dict(path="outer", head="side", stick=0.5),
        "orbit9": dict(path="orbit", head="side", stick=0.85, gap=9.0),
        "orbit9_s05": dict(path="orbit", head="side", stick=0.5, gap=9.0),
        "orbit9_traces": dict(path="orbit", head="traces", stick=0.5, gap=9.0),
        "orbit6_s05": dict(path="orbit", head="side", stick=0.5, gap=6.0),
        "vantage15": dict(path="vantage", head="side", dwell=15.0, stick=0.85),
        "vantage15_traces": dict(path="vantage", head="traces", dwell=15.0, stick=0.85),
        "atlas20": dict(path="atlas", head="best", dwell=20.0, stick=0.85),
        "face20": dict(path="facewatch", head="side", dwell=20.0, stick=0.85),
        "face40": dict(path="facewatch", head="side", dwell=40.0, stick=0.85),
        "i4": dict(path="i4"),                                                    # the single drone's way, 360
        "sphere_i4": dict(path="sphere_i4"),                                      # SIMI's way (S12)
        # exploratory (rule.json `extra`): all-round cover points, the head sweeping
        "atlas360_sweep": dict(path="atlas", atlas_cam="sphere360", head="sweep", dwell=30.0, stick=0.85),
        "vantage15_sweep": dict(path="vantage", head="sweep", dwell=15.0, stick=0.85),
    },
    # ---------------------------------------------------------------- the swarm
    "swarm": {
        "wrap": dict(path="wrap", view="pan"),                                    # S12/S13's wrap
        "wrap_still": dict(path="wrap", view="still"),
        "wrap_spin10": dict(path="wrap", view="spin", rate=10.0),
        "wrap_spin20": dict(path="wrap", view="spin", rate=20.0),
        "wrap_scan": dict(path="wrap", view="scan", step_s=6.0),
        "wrap_d16": dict(path="wrap", view="pan", dref=1.6),
        "wrap_d26": dict(path="wrap", view="pan", dref=2.6),
        "inner": dict(path="inner", view="course", stick=1.0),                  # S13's `street` at a goal
        "inner_s05": dict(path="inner", view="course", stick=0.5),
        "outer": dict(path="outer", view="course", stick=1.0),
        "circuit": dict(path="circuit"),                                          # S12's (ERKS's) search
        "junctions15": dict(path="junctions", view="pan", dwell=15.0),
        "junctions30": dict(path="junctions", view="pan", dwell=30.0),
        "ringwrap20": dict(path="ringwrap", view="pan", dwell=20.0),
        "wrap_inner": dict(path="wrap_inner", view="pan", dwell=30.0, stick=0.5),
        "atlas360_hold30": dict(path="atlas", atlas_cam="sphere360", view="pan", dwell=30.0, stick=1.0),   # exploratory
    },
}
BASELINE = {"single": "inner", "sphere": "inner", "swarm": "wrap"}     # S13's at-goal patterns
PEOPLE = {"single": "i4", "sphere": "sphere_i4", "swarm": "circuit"}   # S12's, built from internal_4


def strat(cond, name):
    """A strategy's spec; `name` may carry overrides after '@' (e.g. 'orbit9_s05@alt=3,pitch=0')."""
    base, _, over = name.partition("@")
    s = dict(STRATS[cond][base])
    for kv in filter(None, over.split(",")):
        key, val = kv.split("=")
        s[key] = float(val) if key not in ("view", "head", "path") else val
    return s


# ============================================================================= the pilot

class Task:
    """go to a point / hold on one, with the view (single: the camera; swarm: the rig) and the aim (sphere: the
    head's target when the strategy says where to look)."""

    def __init__(self, kind, p, stick=1.0, dur=0.0, view="course", aim=None, capture=V.CAPTURE_M, timeout=None,
                 yaw=None, pitch=None):
        self.kind, self.p, self.stick, self.dur, self.view = kind, np.asarray(p, float), stick, dur, view
        self.aim, self.capture, self.timeout, self.yaw, self.t0 = aim, capture, timeout, yaw, None
        self.pitch = pitch


class GoalPilot:
    """A strategy flown as a cyclic plan of Tasks (the plan is laid again from where the pilot is when it runs out)."""

    def __init__(self, cond, spec, g, k, rng, heading0):
        self.cond, self.s, self.g, self.k, self.rng = cond, spec, g, k, rng
        self.C = city()
        self.net = self.C["net"]
        self.q = deque()
        self.view = float(heading0)
        self.view_target = float(heading0)
        self.pan_next = 0.0
        self.scan_next = 0.0
        self.rate = 0.0                               # a continuous turn of the view (deg/s), set by the task
        self.cur = None
        self.cycles = 0
        self.sign = 1 if rng.random() < 0.5 else -1   # which way round the circuits go
        self.legacy = None
        path = spec["path"]
        if path in ("i4", "sphere_i4", "circuit"):
            style = {"i4": "single", "sphere_i4": "sphere", "circuit": "swarm"}[path]
            self.legacy = V.Pilot(style, self.C, [g], rng, heading0, pattern="circuit", fly_as=style)
            self.legacy.mode, self.legacy.goal = "goal", g

    # ---------------------------------------------------------------- plans
    def _order(self, js, c):
        """A circuit's junctions from the one nearest c, the strategy's way round."""
        if not js:
            return []
        i0 = int(np.argmin(np.linalg.norm(self.net.jpos[js] - c, axis=1)))
        r = js[i0:] + js[:i0]
        return [r[0]] + r[1:][::-1] if self.sign < 0 else r

    def plan(self, c):
        s, g, net = self.s, self.g, self.net
        path = s["path"]
        stick = float(s.get("stick", 0.85))
        self.cycles += 1
        if path in ("inner", "outer"):
            js = self._order(g[path], c)
            aim = "out" if path == "inner" else "in"
            for j in js + js[:1]:
                self.q.append(Task("go", net.jpos[j], stick, view=s.get("view", "course"), aim=(aim, None),
                                   timeout=40.0))
        elif path == "orbit":
            cen = np.array([p.mean(0) for p in g["polys"]])
            ang = np.arctan2(*(cen - g["centre"]).T[::-1])
            order = list(np.argsort(ang))
            i0 = int(np.argmin(np.linalg.norm(cen[order] - c, axis=1)))
            order = order[i0:] + order[:i0]
            if self.sign < 0:
                order = [order[0]] + order[1:][::-1]
            here = c
            gap = float(s.get("gap", 9.0))
            for b in order:
                pth, cum = V.offset_path(g["polys"][b], gap)
                i1 = int(np.argmin(np.linalg.norm(pth - here, axis=1)))
                n = max(int(cum[-1] / 6.0), 4)
                ss = cum[i1] + self.sign * np.linspace(0.0, cum[-1], n + 1)
                pts = V.path_at(pth, cum, ss)
                for p in pts:
                    self.q.append(Task("go", p, stick, view=s.get("view", "side"), aim=("face", cen[b]),
                                       timeout=20.0, capture=4.0))
                here = pts[-1]
        elif path in ("vantage", "junctions"):
            js = self._order(g["inner"], c)
            for j in js:
                p = net.jpos[j]
                self.q.append(Task("go", p, stick if path == "vantage" else 1.0, view="course", aim=("out", None),
                                   timeout=40.0, capture=5.0 if path == "vantage" else 8.0))
                self.q.append(Task("hold", p, HOLD_STICK, float(s["dwell"]), view=s.get("view", "sweep"),
                                   aim=("out", None)))
        elif path == "facewatch":
            F = g["faces"]
            i0 = int(np.argmin([np.linalg.norm(m - c) for m, _ in F]))
            order = F[i0:] + F[:i0]
            if self.sign < 0:
                order = [order[0]] + order[1:][::-1]
            for mid, b in order:
                cen = g["polys"][b].mean(0)
                self.q.append(Task("go", mid, stick, view="course", aim=("face", cen), timeout=40.0, capture=4.0))
                self.q.append(Task("hold", mid, HOLD_STICK, float(s["dwell"]), view=s.get("view", "side"),
                                   aim=("face", cen)))
        elif path == "atlas":
            A = atlas(self.k, s.get("atlas_cam", "single" if self.cond == "single" else "sphere"))
            pts = [A["points"][i] for i in A["chosen"]]
            if not pts:
                pts = A["points"][:1]
            P = np.array([r["p"] for r in pts])
            order, here, left = [], c, list(range(len(pts)))
            while left:
                i = min(left, key=lambda i: np.linalg.norm(P[i] - here))
                order.append(i)
                left.remove(i)
                here = P[i]
            for i in order:
                r = pts[i]
                self.q.append(Task("go", r["p"], stick, view="course", aim=("yaw", r["yaw"]), timeout=40.0,
                                   capture=8.0 if self.cond == "swarm" else 4.0))
                self.q.append(Task("hold", r["p"], HOLD_STICK, float(s["dwell"]),
                                   view=s.get("view", "best") if self.cond != "swarm" else s.get("view", "pan"),
                                   aim=("yaw", r["yaw"]), yaw=r["yaw"], pitch=r["pitch"] if self.cond == "single" else None))
        elif path == "wrap":
            if self.cycles == 1:
                self.q.append(Task("go", g["centre"], 1.0, view="course", timeout=60.0, capture=10.0))
            self.q.append(Task("hold", g["centre"], HOLD_STICK, 60.0, view=s.get("view", "pan")))
        elif path == "wrap_inner":
            if self.cycles == 1:
                self.q.append(Task("go", g["centre"], 1.0, view="course", timeout=60.0, capture=10.0))
                self.q.append(Task("hold", g["centre"], HOLD_STICK, float(s["dwell"]), view=s.get("view", "pan")))
            for j in self._order(g["inner"], c) + self._order(g["inner"], c)[:1]:
                self.q.append(Task("go", net.jpos[j], stick, view="course", timeout=40.0))
        elif path == "ringwrap":
            cen = [p.mean(0) for p in g["polys"]]
            ang = np.arctan2(*(np.array(cen) - g["centre"]).T[::-1])
            order = list(np.argsort(ang))
            i0 = int(np.argmin(np.linalg.norm(np.array(cen)[order] - c, axis=1)))
            order = order[i0:] + order[:i0]
            if self.sign < 0:
                order = [order[0]] + order[1:][::-1]
            for b in order:
                self.q.append(Task("go", cen[b], 1.0, view="course", timeout=40.0, capture=10.0))
                self.q.append(Task("hold", cen[b], HOLD_STICK, float(s["dwell"]), view=s.get("view", "pan")))
        else:
            raise ValueError(path)

    # ---------------------------------------------------------------- the command
    def command(self, c, t, gain):
        if self.legacy is not None:
            cmd, _ = self.legacy.command(c, t, gain)
            return cmd
        while True:
            if not self.q:
                self.plan(c)
            task = self.q[0]
            if task.t0 is None:
                task.t0 = t
                self._enter(task, t)
            d = task.p - c
            dd = float(np.linalg.norm(d))
            if task.kind == "go":
                if dd < task.capture or (task.timeout and t - task.t0 > task.timeout):
                    self.q.popleft()
                    continue
                cmd = d / max(dd, 1e-9) * task.stick
            else:
                if t - task.t0 > task.dur:
                    self.q.popleft()
                    continue
                cmd = d * gain
                s = float(np.linalg.norm(cmd))
                if s > task.stick:
                    cmd *= task.stick / s
            break
        self.cur = task
        self._view(task, c, t, d, dd)
        return cmd

    def _enter(self, task, t):
        self.rate = 0.0
        if task.view == "sweep":
            self.rate = float(self.s.get("rate", 30.0)) * (1 if self.rng.random() < 0.5 else -1)
        elif task.view == "spin":
            self.rate = float(self.s.get("rate", 10.0)) * self.sign
        elif task.view == "scan":
            self.scan_next = t

    def aim_bearing(self, c):
        """The world bearing the strategy aims at now (the side policy), or None."""
        task = self.cur
        if task is None or task.aim is None:
            return None
        kind, val = task.aim
        if kind == "out":
            v = c - self.g["centre"]
        elif kind == "in":
            v = self.g["centre"] - c
        elif kind == "face":
            v = np.asarray(val) - c
        else:
            return float(val)
        return math.degrees(math.atan2(v[0], v[1]))

    def _view(self, task, c, t, d, dd):
        v = task.view
        if v == "course":
            if task.kind == "go" and dd > 1.0:
                self.view_target = math.degrees(math.atan2(d[0], d[1]))
        elif v == "side":
            b = self.aim_bearing(c)
            if b is not None:
                self.view_target = b
        elif v == "best":
            self.view_target = float(task.yaw)
        elif v == "pan":
            if t >= self.pan_next:
                self.view_target = self.view + float(self.rng.choice([-1, 1]) * self.rng.uniform(45.0, 135.0))
                self.pan_next = t + float(self.rng.exponential(12.0))
        elif v == "scan":
            if t >= self.scan_next:
                self.view_target = self.view + 60.0 * self.sign
                self.scan_next = t + float(self.s.get("step_s", 6.0))
        elif v in ("sweep", "spin"):
            pass
        # "still": the view stays where it is

    def turn_view(self, dt):
        if self.legacy is not None:
            self.legacy.turn_view(dt)
            self.view = self.legacy.view
            return
        if self.cur is not None and self.cur.view in ("sweep", "spin") and self.rate:
            self.view = float(wrap_deg(self.view + self.rate * dt))
            self.view_target = self.view
            return
        e = float(wrap_deg(self.view_target - self.view))
        self.view = float(wrap_deg(self.view + np.clip(e, -V.YAW_RATE * dt, V.YAW_RATE * dt)))


# ============================================================================= one trial

def fly(cond, name, k, j, opts=None):
    """One trial: condition, strategy name, site k, draw j. A result dict."""
    opts = opts or {}
    t_wall = time.time()
    spec = strat(cond, name)
    C = city()
    g = site(k)
    fp = local_fp(k)
    hat, (p_arr, h_arr), seed = draw(k, j)
    rng = np.random.default_rng(seed ^ int.from_bytes(cond.encode(), "little"))
    m = model()
    swarm = cond == "swarm"
    kind = KIND[cond]
    alt, pitch = ALT[cond]
    alt = float(spec.get("alt", alt))
    pitch = float(spec.get("pitch", pitch))
    dref = float(spec.get("dref", D_REF))
    f_hat = V.sphere_factor(dict(sphere_stream=SPHERE_STREAM)) if kind == "sphere" else 1.0
    VAR = variants()
    names = list(VAR)
    if swarm:
        P0 = T.start_positions(C, D_REF, int(seed % 100000), {}, p_arr)
    else:
        P0 = p_arr[None].copy()
    sim = rep.ContactSim(m, C["rcity"], np.array(P0, float), np.zeros((len(P0), 2)), int(seed % 100000))
    pilot = GoalPilot(cond, spec, g, k, rng, h_arr)
    head = V.HeadPlayer(cond, rng)
    latch = display.FeedLatch(len(sim.P), pitch_deg=pitch) if swarm else None
    latch_every = max(1, int(round(LATCH_S / m.dt)))
    feeds = None
    if opts.get("tape"):                                 # a replay's tape (hatsearch_replays): it only reads
        opts["tape"](sim, pilot, latch)
    if swarm:
        while sim.t < SETTLE_S - 1e-9:
            sim.step(np.zeros(2), 0.0, dref)
            if sim.tick % latch_every == 0:
                feeds = latch.step(sim.P, sim.alive, pilot.view, LATCH_S)
    sim.contacts = sim.contact_ticks = 0
    sim.kills = []
    n0 = int(sim.alive.sum())
    t_off = sim.t
    gain = T.S.HOLD_GAIN / m.max_speed
    every = max(1, int(round(SAMPLE_S / m.dt)))
    Lam = {v: 0.0 for v in names}
    curve = {v: [0.0] for v in names}               # Lambda at every whole second
    first_vis, vis_s, dmin = None, 0.0, math.inf
    dist_m, wrapped, stopped, n_s = 0.0, 0.0, 0.0, 0
    prev_c = sim.P[sim.alive].mean(0)
    log = [] if opts.get("keep_log") else None
    reason = "cap"
    sec = 1
    while True:
        t = sim.t - t_off
        if t >= CAP_S - 1e-9:
            break
        if sim.alive.sum() < (V.MIN_ALIVE if swarm else 1):
            reason = "lost"
            break
        if all(Lam[v] >= STOP_LAMBDA for v in STOP_ON):
            reason = "done"
            break
        c = sim.P[sim.alive].mean(0)
        cmd = pilot.command(c, t, gain)
        pilot.turn_view(m.dt)
        sim.step(cmd, 0.0, dref)
        if swarm and sim.tick % latch_every == 0:
            feeds = latch.step(sim.P, sim.alive, pilot.view, LATCH_S)
        if sim.tick % every:
            continue
        t = sim.t - t_off
        c = sim.P[sim.alive].mean(0) if sim.alive.any() else c
        dist_m += float(np.linalg.norm(c - prev_c))
        prev_c = c
        n_s += 1
        v_now = float(np.linalg.norm(sim.V[sim.alive].mean(0))) if sim.alive.any() else 0.0
        stopped += SAMPLE_S if v_now < 1.0 else 0.0
        head.advance(SAMPLE_S)
        hrel = head("goal")
        if swarm:
            Pa = sim.P[sim.alive]
            if len(Pa) >= 3:
                ang = np.sort(np.arctan2(Pa[:, 1] - g["centre"][1], Pa[:, 0] - g["centre"][0]))
                gap = np.diff(np.r_[ang, ang[0] + 2 * math.pi]).max()
                wrapped += SAMPLE_S if gap < math.pi else 0.0
            if feeds is None or not len(feeds.pos):
                cams, yaws = np.zeros((0, 2)), np.zeros(0)
            else:
                cams, yaws = feeds.pos, feeds.yaw
            body, hd = pilot.view, hrel
        else:
            cams = sim.P[sim.alive][:1] + camera.CAMERA_FORWARD_M * np.array(
                [[math.sin(math.radians(pilot.view)), math.cos(math.radians(pilot.view))]])
            yaws = np.array([pilot.view])
            body = pilot.view
            if kind == "sphere":
                hpol = spec.get("head", "traces")
                b = pilot.aim_bearing(c) if hpol in ("side", "best") else None
                if hpol == "sweep":                      # the head turned steadily round the sphere
                    b = float(wrap_deg(pilot.view + float(spec.get("head_rate", 30.0)) * t))
                hd = b if b is not None else wrap_deg(pilot.view + hrel)
            else:
                hd = hrel
        hp = hat_pos(hat, t)
        allround = kind == "sphere"
        pt = pilot.cur.pitch if (pilot.cur is not None and pilot.cur.pitch is not None) else pitch
        d_head = V.hat_distance(fp, cams, alt, pt, yaws, hp, kind, body, hd, use_head=True, allround=allround)
        if kind == "single":
            d_scr = d_head
        else:
            d_scr = V.hat_distance(fp, cams, alt, pt, yaws, hp, kind, body, hd, use_head=False,
                                   allround=allround)
        if math.isfinite(d_head):
            vis_s += SAMPLE_S
            dmin = min(dmin, d_head)
            if first_vis is None:
                first_vis = t
        for v in names:
            haz, basis = VAR[v]
            d = d_head if basis == "head" else d_scr
            if math.isfinite(d):
                Lam[v] += float(V.hill(d * f_hat, *haz)) * SAMPLE_S
        if t >= sec - 1e-6:
            for v in names:
                curve[v].append(round(Lam[v], 4))
            sec += 1
        if log is not None and n_s % 5 == 0:
            log.append([round(t, 1), [[round(float(x), 1) for x in p] for p in sim.P[sim.alive]],
                        [round(float(x), 1) for x in hp], round(pilot.view, 1),
                        None if not math.isfinite(d_head) else round(d_head, 1)])
    t_end = sim.t - t_off
    res = {}
    for v in names:
        res[v] = _summary(curve[v], Lam[v], t_end, extrapolate=reason == "done")
    out = dict(cond=cond, strat=name, site=int(k), draw=int(j), seed=seed, reason=reason, t_end=round(t_end, 1),
               hat_b=hat["hat_b"], arrive=[round(float(x), 1) for x in p_arr], arrive_h=round(h_arr, 1),
               lost=int(n0 - sim.alive.sum()), loss_events=SC._loss_events(sim), contacts=int(sim.contacts),
               dist_m=round(dist_m, 1), speed=round(dist_m / max(t_end, 1e-9), 2),
               stopped=round(stopped / max(t_end, 1e-9), 3),
               wrapped=round(wrapped / max(t_end, 1e-9), 3) if swarm else None,
               first_vis=None if first_vis is None else round(first_vis, 1), vis_s=round(vis_s, 1),
               dmin=None if not math.isfinite(dmin) else round(dmin, 1),
               res=res, curve=[x for x in curve["press"][::2]], wall_s=round(time.time() - t_wall, 2))
    if log is not None:
        out["log"] = log
    return out


def _summary(curve, lam_end, t_end, extrapolate=True):
    """E[time to the press], P(press by 30/60/120/240 s), median, from Lambda's per-second curve."""
    L = np.asarray(curve, float)
    ts = np.arange(len(L), dtype=float)
    S = np.exp(-L)
    et = float(np.trapz(S, ts)) if len(L) > 1 else 0.0
    # the tail beyond the last whole second: at the last minute's rate, capped at CAP_S
    if t_end < CAP_S - 1e-6 and extrapolate:
        w = min(TAIL_WINDOW_S, ts[-1]) if len(ts) > 1 else 0.0
        i0 = int(max(len(L) - 1 - w, 0))
        r = (L[-1] - L[i0]) / max(ts[-1] - ts[i0], 1e-9)
        rest = CAP_S - ts[-1]
        if r > 1e-9:
            et += float(S[-1] * (1.0 - math.exp(-r * rest)) / r)
        else:
            et += float(S[-1] * rest)
    else:
        et += float(S[-1] * max(CAP_S - ts[-1], 0.0))

    def p_by(x):
        x = x - V.LATENCY_S
        if x <= 0:
            return 0.0
        if x <= ts[-1]:
            return float(1.0 - math.exp(-np.interp(x, ts, L)))
        return float(1.0 - S[-1])

    # the median press: Lambda = ln 2
    med = None
    above = np.flatnonzero(L >= math.log(2.0))
    if len(above):
        i = int(above[0])
        med = float(ts[i] if i == 0 else np.interp(math.log(2.0), L[i - 1:i + 1], ts[i - 1:i + 1])) + V.LATENCY_S
    return dict(et=round(et + V.LATENCY_S, 2), p30=round(p_by(30), 4), p60=round(p_by(60), 4),
                p120=round(p_by(120), 4), p240=round(p_by(240), 4), med=None if med is None else round(med, 1),
                lam=round(float(lam_end), 3), surv_end=round(float(S[-1]), 5))


# ============================================================================= runs

def job_id(j):
    return f"{j['cond']}|{j['strat']}|{j['site']}|{j['draw']}"


def run_job(j):
    try:
        r = fly(j["cond"], j["strat"], j["site"], j["draw"], j.get("opts"))
        r["job_id"] = job_id(j)
        r["stage"] = j.get("stage", "")
        return r
    except Exception as e:                       # noqa: BLE001 -- one trial's failure costs that row
        return dict(job_id=job_id(j), cond=j["cond"], strat=j["strat"], site=j["site"], draw=j["draw"],
                    error=repr(e), trace=traceback.format_exc()[-2000:])


def _done(path):
    out = set()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "error" not in r:
            out.add(r["job_id"])
    return out


def run(name, jobs, procs=None):
    from citysim.parallel import run_jobs
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "runs.jsonl"
    done = _done(path)
    todo = [j for j in jobs if job_id(j) not in done]
    print(f"[hatsearch] {name}: {len(todo)} of {len(jobs)} trials to fly", flush=True)
    t0 = time.time()

    def progress(n, total, r):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if n % 200 == 0 or n == total:
            el = time.time() - t0
            print(f"[hatsearch] {name} {n}/{total} ({el:.0f} s, ~{el / n * (total - n) / 60:.0f} min left)",
                  flush=True)

    run_jobs(run_job, todo, label=name, processes=procs, stall_s=1800.0, progress=progress)


def read(name):
    path = OUT / name / "runs.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "error" not in r:
            rows.append(r)
    return rows


def jobs_for(cond, strats, sites, draws, stage):
    """Rounds: every (condition, strategy) of a draw before the next draw, sites shuffled within a draw, so a stage
    stopped for time covers every cell equally."""
    out = []
    order = list(sites)
    for j in draws:
        rr = np.random.default_rng(1000 + j)
        sh = [order[i] for i in rr.permutation(len(order))]
        for k in sh:
            for s in strats:
                out.append(dict(cond=cond, strat=s, site=int(k), draw=int(j), stage=stage))
    return out


def interleave(*lists):
    """Merge job lists round-robin, so the swarm's slow trials are spread through the run."""
    out = []
    its = [iter(x) for x in lists]
    ratio = [max(len(x), 1) for x in lists]
    tot = sum(ratio)
    acc = [0.0] * len(lists)
    alive = [len(x) > 0 for x in lists]
    while any(alive):
        for i in range(len(lists)):
            if not alive[i]:
                continue
            acc[i] += ratio[i] / tot
            while acc[i] >= 1e-9 and alive[i]:
                try:
                    out.append(next(its[i]))
                except StopIteration:
                    alive[i] = False
                acc[i] -= 1.0
                if acc[i] < 1.0:
                    break
    return out


# ============================================================================= commands

def cmd_sites(a):
    rows = site_table()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sites.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=0)
    n = np.array([r["n_ring"] for r in rows])
    print(f"{len(rows)} sites; ring buildings {dict(zip(*np.unique(n, return_counts=True)))}")
    for key in ("patch", "zone", "r_g", "own_r", "ring_perim", "inner_n", "inner_len", "outer_n", "outer_len"):
        x = np.array([r[key] for r in rows], float)
        print(f"  {key:10s} min {x.min():7.1f}  median {np.median(x):7.1f}  max {x.max():7.1f}")


def _atlas_job(k):
    try:
        atlas(k)
        return dict(site=k, ok=True)
    except Exception as e:                       # noqa: BLE001
        return dict(site=k, error=repr(e), trace=traceback.format_exc()[-1500:])


def cmd_atlas(a):
    from citysim.parallel import run_jobs
    ks = [k for k in site_ids() if not atlas_path(k).exists()]
    print(f"[hatsearch] atlas: {len(ks)} sites to build", flush=True)
    res = run_jobs(_atlas_job, ks, label="atlas", processes=a.procs, stall_s=900.0)
    bad = [r for r in res if "error" in r]
    for r in bad[:5]:
        print(r["error"], r["trace"])
    print(f"[hatsearch] atlas: {len(ks) - len(bad)} built, {len(bad)} failed")


def cmd_one(a):
    r = fly(a.cond, a.strat, a.site, a.draw)
    r.pop("curve", None)
    print(json.dumps(r, indent=1))


def cmd_smoke(a):
    ks = site_ids()
    rr = np.random.default_rng(7)
    sites = [ks[i] for i in rr.choice(len(ks), a.n, replace=False)]
    jobs = []
    for cond in CONDITIONS:
        for s in STRATS[cond]:
            for k in sites:
                jobs.append(dict(cond=cond, strat=s, site=k, draw=0, stage="smoke"))
    run("smoke", jobs, a.procs)


SCREEN_DRAWS = (0,)
MAIN_DRAWS = (2, 3, 4, 5)
SHORTLIST_N = 3


def shortlist(rows_screen):
    """Per condition, from the screen: the SHORTLIST_N strategies with the lowest mean E[T] (press), plus the baseline
    and the people's way (rule.json)."""
    out = {}
    for cond in CONDITIONS:
        by = {}
        for r in rows_screen:
            if r["cond"] == cond and r["strat"] not in EXTRA.get(cond, ()):
                by.setdefault(r["strat"], []).append(r["res"]["press"]["et"])
        full = max(len(v) for v in by.values())
        ranked = sorted((s for s, v in by.items() if len(v) == full), key=lambda s: float(np.mean(by[s])))
        pick = [s for s in ranked if s not in (BASELINE[cond], PEOPLE[cond])][:SHORTLIST_N]
        out[cond] = dict(ranked=[(s, round(float(np.mean(by[s])), 2), len(by[s])) for s in ranked],
                         shortlist=pick + [BASELINE[cond], PEOPLE[cond]], winner=ranked[0])
    return out


ALT_VARIANTS = {"single": ("@alt=3,pitch=0", "@alt=12,pitch=-20"),
                "sphere": ("@alt=3", "@alt=12"),
                "swarm": ("@alt=4,pitch=-2", "@alt=12,pitch=-15")}


REFINE_DRAWS = (6, 7)
EXTRA = {"sphere": ["atlas360_sweep", "vantage15_sweep"], "swarm": ["atlas360_hold30"]}   # rule.json `extra`
LEGACY_PATHS = ("i4", "sphere_i4", "circuit")


def refine_variants(cond, name):
    """The strategy and its one-factor variants (rule.json's refine stage)."""
    spec = strat(cond, name)
    base, _, over = name.partition("@")

    def mk(**kw):
        parts = [q for q in over.split(",") if q and q.split("=")[0] not in kw]
        parts += [f"{k}={v}" for k, v in kw.items()]
        return base + "@" + ",".join(parts)

    out = [name]
    path = spec["path"]
    if path not in LEGACY_PATHS and "stick" in spec:
        for f in (0.6, 1.4):
            st = round(min(max(float(spec["stick"]) * f, 0.2), 1.0), 2)
            if abs(st - float(spec["stick"])) > 1e-6:
                out.append(mk(stick=st))
    if "dwell" in spec:
        for f in (0.5, 2.0):
            out.append(mk(dwell=round(float(spec["dwell"]) * f, 1)))
    if path == "orbit":
        for dg in (-3.0, 3.0):
            out.append(mk(gap=max(float(spec.get("gap", 9.0)) + dg, 3.0)))
    if cond == "single":
        p0 = float(spec.get("pitch", ALT["single"][1]))
        for dp in (-8.0, 8.0):
            out.append(mk(pitch=round(max(min(p0 + dp, 0.0), -40.0), 1)))
    if cond == "swarm" and path not in LEGACY_PATHS:
        for v in ("pan", "still", "spin"):
            if v != spec.get("view"):
                out.append(mk(view=v, rate=10.0) if v == "spin" else mk(view=v))
    if cond == "sphere" and path not in LEGACY_PATHS:
        h = spec.get("head", "traces")
        out.append(mk(head="traces" if h != "traces" else "side"))
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res


def main_winners():
    """Per condition, the lowest main mean E[T] (press) among the shortlist (the altitude variants are a sensitivity,
    not eligible)."""
    with open(OUT / "shortlist.json", encoding="utf-8") as f:
        sl = json.load(f)
    rows = read("main")
    out = {}
    for c in CONDITIONS:
        by = {}
        for r in rows:
            if r["cond"] == c and r["strat"] in sl[c]["shortlist"]:
                by.setdefault(r["strat"], []).append(r["res"]["press"]["et"])
        full = max(len(v) for v in by.values())
        out[c] = min((s for s, v in by.items() if len(v) == full), key=lambda s: float(np.mean(by[s])))
    return out


def stage_jobs(stage):
    ks = site_ids()
    if stage == "screen":
        lists = [jobs_for(c, [x for x in STRATS[c] if x not in EXTRA.get(c, ())], ks, SCREEN_DRAWS, stage)
                 for c in CONDITIONS]
        return interleave(*lists)
    if stage == "main":
        with open(OUT / "shortlist.json", encoding="utf-8") as f:
            sl = json.load(f)
        lists = []
        for c in CONDITIONS:
            names = list(sl[c]["shortlist"])
            w = sl[c]["winner"]
            names += [w + v if "@" not in w else w + "," + v[1:] for v in ALT_VARIANTS[c]]
            lists.append(jobs_for(c, names, ks, MAIN_DRAWS, stage))
        return interleave(*lists)
    if stage == "extra":
        lists = [jobs_for(c, names, ks, MAIN_DRAWS[:2], stage) for c, names in EXTRA.items()]
        return interleave(*lists)
    if stage == "refine":
        p = OUT / "refine.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rf = json.load(f)
        else:
            w = main_winners()
            rf = {c: dict(winner=w[c], variants=refine_variants(c, w[c])) for c in CONDITIONS}
            with open(p, "w", encoding="utf-8") as f:
                json.dump(rf, f, indent=1)
            print(json.dumps(rf, indent=1))
        lists = [jobs_for(c, rf[c]["variants"], ks, REFINE_DRAWS, stage) for c in CONDITIONS]
        return interleave(*lists)
    raise ValueError(stage)


def cmd_stage(a):
    if a.name == "main" and not (OUT / "shortlist.json").exists():
        sl = shortlist(read("screen"))
        with open(OUT / "shortlist.json", "w", encoding="utf-8") as f:
            json.dump(sl, f, indent=1)
        print(json.dumps({c: v["shortlist"] for c, v in sl.items()}, indent=1))
    run(a.name, stage_jobs(a.name), a.procs)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sites")
    p = sub.add_parser("atlas")
    p.add_argument("--procs", type=int, default=None)
    p = sub.add_parser("one")
    p.add_argument("cond")
    p.add_argument("strat")
    p.add_argument("--site", type=int, required=True)
    p.add_argument("--draw", type=int, default=0)
    p = sub.add_parser("smoke")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--procs", type=int, default=None)
    p = sub.add_parser("stage")
    p.add_argument("name")
    p.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    {"sites": cmd_sites, "atlas": cmd_atlas, "one": cmd_one, "smoke": cmd_smoke, "stage": cmd_stage}[a.cmd](a)


if __name__ == "__main__":
    main()
