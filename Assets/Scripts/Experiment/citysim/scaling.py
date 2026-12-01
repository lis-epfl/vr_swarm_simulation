"""S13 Density Scaling (the scaling study): how the trials' task time scales with how built-up the city is, for one
drone, a 360 drone, the swarm kept to the streets and the swarm flown through the blocks.

    python -B -m citysim.scaling levels                        # the density levels' layouts -> layouts/sweep~/scaling/
    python -B -m citysim.scaling smoke [--n 1] [--procs 24]    # every condition at every level, a session or two
    python -B -m citysim.scaling study STAGE [--n N]           # calib | main | held | walk -> scaling_study/<STAGE>/
    python -B -m citysim.scaling tables --name RUN             # the per-cell tables of a run

THE TASK is S12's (citysim.views), the trials' whole task: three goals drawn from the city's own buildings as BlockGoals
draws them at Play, each ring building walked round by 16 pedestrians, one of them in a hat; the clock runs from the
start line to the press on the third hat. What a pilot sees is S12's two hazards fitted to internal_4 (the crowd
noticed at ~0.08/s within ~280 m, the hat recognised at 0.57/s up close, half at 26 m), on the head basis.

THE DENSITY AXIS. Every building of the trial city's design (blockcity B, p 40, s 18, patch seeding, the sight-line
pass) stays where it is and changes size: below today's city each footprint is scaled about its own centre by f
(`s0.45` ... `s0.90`), above it the footpath between kerb and facade narrows from 3.5 m to w (`w2.80` ... `w1.50`:
the kerb polygon inset by w). The streets, the blocks, the building count, the goal sites and the walkers stay the same
at every level, so a session's goals, hats and random thresholds are the same at every level too (each building keeps
its base centre as its `c`, which is what BlockGoals' draw sorts by). Coverage runs from 0.035 to 0.256 of the arena
(today 0.172). The goal zone (where a goal's time switches from between to at) is the base city's at every level.

THE SEARCH BETWEEN GOALS is a coverage search, not a walk: the pilot keeps a map of the buildings it has looked at
(a building is searched once SEARCHED_FRAC of the walkers' loop round it has been within SEARCH_M on a screen the head
was facing, with a clear line: internal_4's pilots turned for a crowd a median 1 s after it first came within 120 m)
and flies to the nearest corner of a building it has not, preferring what lies ahead. Crowds are still noticed at the
fitted rate out to ~280 m, so a crowd can be noticed early or missed on a glance; once every building is searched and
goals remain, the map is cleared. Only interior buildings are searched (no goal's crowd stands outside them). S12's
walk (persistent, drawn to unexplored streets) is the sensitivity (`--search walk`).

THE CONDITIONS (COND below). One drone and the 360 drone fly identically (only the camera differs); the 360 drone
shows the sphere at the feeds' resolution (Sphere360Display preset MatchedToFeeds: 6016 px stream, x1.06 against a
feed) or at today's 2K stream (x3.12). The swarm flies today's law (ScenicPatchCityWorld's SwarmManager: S11's, with
the neighbour shield on).
  single     one drone, street routes; at a goal it circles the centre building on the streets round it
  sphere     the 360 drone at matched resolution, flown as `single`
  street     the swarm on street routes; at a goal it circles the centre building on the streets
  split      the swarm flown straight at each target (the formation splits round the buildings in the way); at a goal
             it wraps the centre building (to its centre and a hold there)
  sphere2k   the 360 drone on today's 2K stream
  wrap       the swarm on street routes, wrapping the centre building at a goal (internal_4's swarm pilots' way)
  single_i4  one drone searching a goal as internal_4's pilots did (S12's: round the ring buildings, stops)
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from citysim import REPO, blockcity, camera, display, streetnet  # noqa: E402
from citysim import geometry as geo  # noqa: E402
from citysim import swarmtune as T  # noqa: E402
from citysim import views as V  # noqa: E402
from citysim.los import wrap_deg  # noqa: E402

rep = T.rep
sp = T.sp
OUT = REPO / "experiment_results" / "scaling_study"
LAYOUT_SET = "scaling"
SCENE = "ScenicPatchCityWorld"            # the trial scene now: S11's law with the neighbour shield on (2026-11-20)
CITY_SEED = 1
HELD_SEEDS = (2, 3)
MIN_FOOTPATH_M = 1.5

# The density levels: (id, kind, value). `scale` scales each footprint about its centroid; `inset` is the kerb polygon
# inset by the value (the footpath width); `base` is the trial city as it is (inset 3.5).
#
# The extension (2026-11-23, the user's request: further in both directions): s0.15 and s0.30 below, and above the
# footpath narrowed to 0.75 m and to nothing (w0.75, w0.00), then each facade grown g metres past its kerb into the
# street (`grow`, g1.50 and g3.00: 15 and 12 m between facades across an 18 m street, bevelled at the corners). The
# streets' centrelines, the goals and the walkers' loops (1.1-1.5 m off the facade, now in the road) stay as before.
LEVELS = (("s0.15", "scale", 0.15), ("s0.30", "scale", 0.30),
          ("s0.45", "scale", 0.45), ("s0.60", "scale", 0.60), ("s0.75", "scale", 0.75), ("s0.90", "scale", 0.90),
          ("base", "base", 1.0), ("w2.80", "inset", 2.80), ("w2.15", "inset", 2.15), ("w1.50", "inset", 1.50),
          ("w0.75", "inset", 0.75), ("w0.00", "inset", 0.0), ("g1.50", "grow", 1.50), ("g3.00", "grow", 3.00))
LEVELS_FIRST = ("s0.45", "s0.60", "s0.75", "s0.90", "base", "w2.80", "w2.15", "w1.50")   # the first run's eight
LEVELS_EXT = ("s0.15", "s0.30", "w0.75", "w0.00", "g1.50", "g3.00")
LEVEL_IDS = tuple(x[0] for x in LEVELS)

# Conditions: the camera (`kind`), whose head traces and altitudes it flies with, the path rule between goals and the
# goal pattern; `stream` is the 360 display's stream width (Sphere360Display.streamWidth).
COND = {
    "single": dict(kind="single", swarm=False, path="street", goal="circle", band="single", head="single"),
    "sphere": dict(kind="sphere", swarm=False, path="street", goal="circle", band="single", head="sphere",
                   stream=6016),
    "street": dict(kind="swarm", swarm=True, path="street", goal="circle", band="swarm", head="swarm"),
    "split": dict(kind="swarm", swarm=True, path="direct", goal="wrap", band="swarm", head="swarm"),
    "sphere2k": dict(kind="sphere", swarm=False, path="street", goal="circle", band="single", head="sphere",
                     stream=2048),
    "wrap": dict(kind="swarm", swarm=True, path="street", goal="wrap", band="swarm", head="swarm"),
    "single_i4": dict(kind="single", swarm=False, path="street", goal="i4", band="single", head="single"),
}
MAIN_CONDS = ("single", "sphere", "street", "split")
ALL_CONDS = tuple(COND)
HEAD_COND = {"single": "single", "sphere": "sphere", "swarm": "swarm"}

CAP_S = 1800.0                    # task seconds (S12: 900, which a third of one drone's sessions reached)
SEARCH_M = 120.0                  # a building's loop is looked at within this (internal_4: the turn ~1 s after 120 m)
SEARCHED_FRAC = 0.35              # ... and searched once this share of its loop has been looked at
COVER_GAP_M = 1.3                 # the loop: the footprint grown by the walkers' mean gap
COVER_STEP_M = 4.0
COVER_EVERY_S = 1.0
TURN_PEN_M = 40.0                 # the coverage pilot's preference for what lies ahead: a target behind costs this
EXCLUDE_M = 12.0                  # a corner closer than this is where the pilot already is
MAX_TRIES = 3                     # set off for a building this often without its being searched: give up on it
CIRCLE_STICK = {"single": 0.85, "swarm": 1.0}
ID_RANGE_M = 80.0                 # the recorder's identify range: the hat's first view within it is logged beside
TIMELINE_S = 30.0


# ============================================================================= the density levels

def base_params(seed):
    return T.params(seed)


def level_path(seed, level):
    if level == "base":
        return blockcity.ensure(base_params(seed))
    return blockcity.LAYOUT_DIR / "sweep~" / LAYOUT_SET / f"{base_params(seed).ident()}_{level}.json"


def _level_def(level):
    for lid, kind, v in LEVELS:
        if lid == level:
            return kind, v
    raise ValueError(level)


def grow_convex(poly, g):
    """A convex polygon grown outward by g, every edge moved out by g and each corner bevelled (the hull of each vertex
    moved out along its two edges' normals), so a sharp corner does not reach into the junction."""
    from scipy.spatial import ConvexHull
    p = geo.ccw(poly)
    nrm, _ = geo.edges_halfplanes(p)
    pts = np.vstack([p + g * np.roll(nrm, 1, axis=0), p + g * nrm])
    h = ConvexHull(pts)
    return geo.ccw(pts[h.vertices])


def transform_poly(poly, kerb, kind, v):
    """One footprint at a level: scaled about its centroid (`scale`), or the kerb inset by v (`inset`)."""
    if kind == "base":
        return np.asarray(poly, float)
    if kind == "scale":
        c = geo.centroid(poly)
        return c + v * (np.asarray(poly, float) - c)
    if kind == "grow":
        return grow_convex(kerb, v)
    q = geo.offset_convex(kerb, v)
    if len(q) < 3:
        return np.asarray(poly, float)
    return geo.ccw(q)


def write_level(seed, level):
    """The layout of one level of one city: the base layout with every footprint transformed, each building keeping
    its base centre `c` (so BlockGoals' draw, which sorts by it, draws the same goals at every level)."""
    base = blockcity.ensure(base_params(seed))
    d = json.loads(Path(base).read_text(encoding="utf-8-sig"))
    if level == "base":
        return base
    kind, v = _level_def(level)
    kerbs = {b["building"]: blockcity.unflat(b["kerb_xz"]) for b in d["blocks"] if b["building"] >= 0}
    ax = d["layout"]["arena"]
    area = 0.0
    fp_min = math.inf
    for i, b in enumerate(d["boxes"]):
        p = blockcity.unflat(b["poly_xz"])
        q = transform_poly(p, kerbs[i], kind, v)
        b["poly_xz"] = blockcity.flat(geo.ccw(q))
        area += geo.area(q)
        nrm, off = geo.edges_halfplanes(geo.ccw(kerbs[i]))
        fp_min = min(fp_min, float((off[None, :] - q @ nrm.T).min()))
    rec = d["layout"]
    rec["id"] = f"{rec['id']}_{level}"
    rec["s13_level"] = dict(level=level, kind=kind, value=v, base=Path(base).name)
    rec["alpha_achieved"] = round(area / ((ax[1] - ax[0]) * (ax[3] - ax[2])), 4)
    rec["footpath_min_m"] = round(fp_min, 2)
    if kind == "inset":
        rec["inset_m"] = v
    if kind == "grow":
        rec["grow_m"] = v
    out = level_path(seed, level)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
    return out


def alpha_of(seed, level):
    d = json.loads(Path(level_path(seed, level)).read_text(encoding="utf-8-sig"))
    return float(d["layout"]["alpha_achieved"])


def cmd_levels(a):
    for seed in a.seeds:
        for lid, _, _ in LEVELS:
            p = write_level(seed, lid)
            d = json.loads(Path(p).read_text(encoding="utf-8-sig"))["layout"]
            print(f"[scaling] seed {seed} {lid:6s} alpha {d['alpha_achieved']:.4f} "
                  f"footpath min {d.get('footpath_min_m', 3.5)} -> {Path(p).name}", flush=True)


# ============================================================================= cities

_CITY = {}
_MODEL = {}


def city(seed, level):
    key = (seed, level)
    if key not in _CITY:
        path = level_path(seed, level)
        if not Path(path).exists():
            path = write_level(seed, level)
        L, blocks = blockcity.load(path)
        fp = blockcity.footprints(L)
        net = streetnet.Network(L, blocks, fp)
        C = dict(L=L, blocks=blocks, fp=fp, net=net, rcity=blockcity.replica_city(L), seed=seed, level=level)
        C["apsp"] = _all_pairs(net)
        _CITY[key] = C
    return _CITY[key]


def _all_pairs(net):
    """Street distances between every pair of junctions (the coverage pilot's metric)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(net.jpos)
    r, c, w = [], [], []
    for u, nb in net.adj.items():
        for v, length, _ in nb:
            r.append(u)
            c.append(v)
            w.append(max(length, 1e-3))
    return dijkstra(csr_matrix((w, (r, c)), shape=(n, n)), directed=False)


def model():
    if "m" not in _MODEL:
        from citysim import formation
        formation.check()
        _MODEL["m"] = rep.Model(dict(sp.resolve_swarm(SCENE)), dict(sp.resolve_airframe()), {})
    return _MODEL["m"]


# ============================================================================= the coverage map

class CoverMap:
    """The buildings the pilot has looked at: points on the walkers' loop round every interior building, each marked
    once it has been within SEARCH_M on a screen the head faced, with a clear line."""

    def __init__(self, C):
        L, net = C["L"], C["net"]
        pts, own, self.corners, self.bld = [], [], [], []
        for b in C["blocks"]:
            if b["building"] < 0 or not b.get("interior") or b["id"] not in net.blocks:
                continue
            poly = blockcity.building_poly(L.boxes[b["building"]])
            path, cum = V.offset_path(poly, COVER_GAP_M)
            n = max(int(cum[-1] // COVER_STEP_M), 6)
            pts.append(V.path_at(path, cum, (np.arange(n) + 0.5) / n * cum[-1]))
            own.append(np.full(n, len(self.bld)))
            self.bld.append(b["building"])
            self.corners.append(list(net.blocks[b["id"]]["corners"]))
        from scipy.spatial import cKDTree
        self.pts = np.vstack(pts)
        self.own = np.concatenate(own)
        self.n_pts = np.bincount(self.own)
        self.tree = cKDTree(self.pts)
        self.seen = np.zeros(len(self.pts), bool)
        self.searched = np.zeros(len(self.bld), bool)
        self.given_up = np.zeros(len(self.bld), bool)   # aimed at MAX_TRIES times and still not searched: left
        self.tries = np.zeros(len(self.bld), int)
        self.resets = 0
        j_of = {}
        for i, cs in enumerate(self.corners):
            for j in cs:
                j_of.setdefault(j, []).append(i)
        self.j_of = j_of

    def share_seen(self):
        return float(self.seen.mean())

    def update(self, fp, cams, yaws, height, pitch, kind, body, head):
        """Mark what the cameras show the head now."""
        if not len(cams):
            return
        for k in range(len(cams)):
            cam = cams[k]
            idx = np.asarray(self.tree.query_ball_point(cam, SEARCH_M), int)
            if not len(idx):
                continue
            idx = idx[~self.seen[idx]]
            if not len(idx):
                continue
            rel = self.pts[idx] - cam
            hd = np.hypot(rel[:, 0], rel[:, 1])
            bearing = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))
            ok = np.ones(len(idx), bool)
            if kind != "sphere":
                off = wrap_deg(bearing - yaws[k])
                elev = np.degrees(np.arctan2(camera.HAT_HEIGHT_M - height, np.maximum(hd, 1e-6)))
                ok &= (np.abs(off) <= camera.HFOV_DEG / 2) & (np.abs(elev - pitch) <= camera.VFOV_DEG / 2)
            if kind == "sphere":
                ok &= np.abs(wrap_deg(bearing - head)) <= V.HMD_HALF
            elif kind == "swarm":
                off = wrap_deg(bearing - yaws[k])
                ok &= np.abs(wrap_deg(wrap_deg(yaws[k] - body + off * V.SCREEN_SCALE) - head)) <= V.HMD_HALF
            idx = idx[ok]
            if not len(idx):
                continue
            near = fp.near(cam, SEARCH_M + 2.0)
            if len(near):
                sub = fp.subset(near)
                clear = ~sub.blocked(np.broadcast_to(cam, (len(idx), 2)), self.pts[idx])
                idx = idx[clear]
            self.seen[idx] = True
        self._recount()

    def _recount(self):
        frac = np.bincount(self.own, weights=self.seen.astype(float), minlength=len(self.bld)) / self.n_pts
        self.searched = (frac >= SEARCHED_FRAC) | self.given_up
        if self.searched.all():
            self.seen[:] = False
            self.given_up[:] = False
            self.tries[:] = 0
            self.searched[:] = False
            self.resets += 1

    def aimed(self, idx):
        """The pilot sets off for building(s) idx: the MAX_TRIES-th time without their being searched, it gives up
        on them (a side no street view reaches, or a swarm round a building, whose cameras face away from it)."""
        for i in idx:
            self.tries[i] += 1
            if self.tries[i] >= MAX_TRIES:
                self.given_up[i] = True
        self._recount()


# ============================================================================= the pilot

class CoverPilot(V.Pilot):
    """S12's pilot with the coverage search between goals (or S12's walk), a path rule (street routes or straight at
    the target) and a goal pattern (circle the centre building, wrap it, or internal_4's single-drone search)."""

    def __init__(self, cond, C, goals, rng, start_heading, cover, search="cover"):
        cfg = COND[cond]
        style = "swarm" if cfg["swarm"] else "single"
        super().__init__(style, C, goals, rng, start_heading, explore=True,
                         pattern="wrap" if cfg["goal"] == "wrap" else "circuit", fly_as=style)
        self.cfg, self.cover, self.search = cfg, cover, search
        self.apsp = C["apsp"]
        self.target = None            # (junction, [building indices in the cover map])
        self.circle = None
        self.replans = 0
        self.stuck = 0
        self._last_target = None

    # ---------------------------------------------------------------- between goals
    def _walk(self, c):
        if self.search == "walk":
            return super()._walk(c)          # S12's walk on the junction graph (each leg is a street either way)
        self._cover_plan(c, keep_current=False)

    def _cover_plan(self, c, keep_current=True):
        """Fly to the nearest corner of a building not yet searched (a target behind costs TURN_PEN_M)."""
        net, cov = self.net, self.cover
        cur = self.q[0] if (keep_current and self.q and getattr(self.q[0], "j", None) is not None) else None
        self.q.clear()
        un = ~cov.searched
        cand = sorted({j for i in np.flatnonzero(un) for j in cov.corners[i]})
        cand = np.array(cand, int)
        if not len(cand):
            self.q.append(V.Task("go", c + 10.0 * self._ahead(), 1.0, timeout=10.0))
            return
        pos = net.jpos[cand]
        rel = pos - c
        dist_c = np.hypot(rel[:, 0], rel[:, 1])
        keep = dist_c >= EXCLUDE_M
        if not keep.any():
            # every building left to search has its corners right here: look round, counted as an attempt on each
            self.stuck += 1
            cov.aimed([i for j in cand for i in cov.j_of.get(int(j), []) if not cov.searched[i]])
            self.q.append(V.Task("hold", c, 0.3, 3.0, view="pan"))
            return
        self.stuck = 0
        cand, pos, rel, dist_c = cand[keep], pos[keep], rel[keep], dist_c[keep]
        if self.cfg["path"] == "street":
            j0 = cur.j if cur is not None else net.nearest_junction(c)
            cost = self.apsp[j0, cand] + float(np.linalg.norm(net.jpos[j0] - c))
        else:
            j0 = None
            cost = dist_c.copy()
        ahead = self._ahead()
        cosang = (rel @ ahead) / np.maximum(dist_c, 1e-9)
        cost = cost + TURN_PEN_M * (1.0 - cosang) / 2.0
        best = int(np.argmin(cost))
        jt = int(cand[best])
        self.target = (jt, [i for i in cov.j_of.get(jt, []) if not cov.searched[i]])
        self.replans += 1
        if not (keep_current and cur is not None and self._last_target == jt):
            cov.aimed(self.target[1])
        self._last_target = jt
        if self.cfg["path"] == "street":
            if cur is not None:
                self.q.append(cur)
            js, _ = net.route(j0, jt)
            for j in (js[1:] if js and len(js) > 1 else [jt]):
                t = V.Task("go", net.jpos[j], 1.0, timeout=60.0)
                t.j = int(j)
                self.q.append(t)
        else:
            t = V.Task("go", net.jpos[jt], 1.0, timeout=60.0)
            t.j = None
            self.q.append(t)

    def _ahead(self):
        a = math.radians(self.view)
        return np.array([math.sin(a), math.cos(a)])

    def target_done(self):
        """Whether the building(s) the pilot is flying to have been searched on the way."""
        if self.target is None:
            return False
        return all(self.cover.searched[i] for i in self.target[1])

    # ---------------------------------------------------------------- to a goal
    def approach(self, g, c):
        if self.cfg["path"] == "direct":
            self.q.clear()
            self.mode, self.goal = "approach", g
            self.q.append(V.Task("go", g["centre"], 1.0, timeout=90.0, capture=12.0))
            return
        super().approach(g, c)

    # ---------------------------------------------------------------- at a goal
    def at_goal(self, g, c):
        self.circle = None
        super().at_goal(g, c)

    def _goal_plan(self, c):
        pat = self.cfg["goal"]
        if pat in ("wrap", "i4"):
            return super()._goal_plan(c)
        g, net = self.goal, self.net
        if self.circle is None:
            corners = np.array(net.blocks[g["block"]]["corners"])
            pos = net.jpos[corners]
            ang = np.arctan2(*(pos - g["centre"]).T[::-1])
            ring = [int(x) for x in corners[np.argsort(ang)]]
            here = c if c is not None else g["centre"]
            k = int(np.argmin(np.linalg.norm(net.jpos[ring] - here, axis=1)))
            ring = ring[k:] + ring[:k]
            if self.rng.random() < 0.5:
                ring = [ring[0]] + ring[1:][::-1]
            self.circle = ring
        stick = CIRCLE_STICK["swarm" if self.cfg["swarm"] else "single"]
        for j in self.circle:
            self.q.append(V.Task("go", net.jpos[j], stick, timeout=40.0))

    def resolved(self, c):
        super().resolved(c)
        self.target = None


# ============================================================================= one session

def session_seed(city_seed, k):
    return int.from_bytes(hashlib.sha256(f"scaling|{city_seed}|{k}".encode()).digest()[:8], "little")


def draw_goals(C0, C, seed):
    """The session's goals on the level's city, drawn as on the base city (the same blocks, hats and thresholds at
    every level), with the base city's goal zones. Returns (goals, rng positioned after the draw)."""
    r0 = np.random.default_rng(seed)
    g0 = V.draw_goals(C0, r0)
    r = np.random.default_rng(seed)
    g = V.draw_goals(C, r)
    for a, b in zip(g0, g):
        if a["block"] != b["block"] or a["hat_b"] != b["hat_b"]:
            raise RuntimeError("the level drew other goals than the base city")
        b["zone"] = a["zone"]
        b["zone_patch"] = a["patch"]
    return g, r


def fly(cond, city_seed, level, k, opts=None):
    """One session (city, level, goal draw k) flown in one condition: a result dict."""
    opts = opts or {}
    cfg = COND[cond]
    t_wall = time.time()
    C0 = city(city_seed, "base")
    C = city(city_seed, level)
    seed = session_seed(city_seed, k)
    goals, rng_g = draw_goals(C0, C, seed)
    E_rec = rng_g.exponential(1.0, len(goals))
    E_not = rng_g.exponential(1.0, len(goals))
    rng = np.random.default_rng(seed ^ int.from_bytes(cond.encode(), "little"))
    rec, on_head = V.rec_params(opts.get("rec_model", "pooled"), cfg["kind"], opts.get("rec_d50_scale", 1.0))
    notice = V.notice_params(opts.get("notice_key", "d_head|lat1.0"), opts.get("notice_d50_scale", 1.0))
    # `f_hat` in a condition overrides the stream's arithmetic (citysize's measured-sharpness 360 drone); no S13 condition has it
    f_hat = cfg["f_hat"] if "f_hat" in cfg else (
        V.sphere_factor(dict(sphere_stream=cfg["stream"])) if cfg["kind"] == "sphere" else 1.0)
    f_crowd = f_hat
    fp = C["fp"]
    m = model()
    L = C["L"]
    spawn = np.array(L.layout["spawn"], float)[[0, 2]]
    heading0 = float(L.layout.get("spawn_yaw", 90.0))
    east = np.array([math.sin(math.radians(heading0)), math.cos(math.radians(heading0))])
    swarm = cfg["swarm"]
    P0 = T.start_positions(C, V.D_REF, int(seed % 100000), {}, spawn) if swarm else spawn[None].copy()
    sim = rep.ContactSim(m, C["rcity"], np.array(P0, float), np.zeros((len(P0), 2)), int(seed % 100000))
    while swarm and sim.t < V.SETTLE_S - 1e-9:
        sim.step(np.zeros(2), 0.0, V.D_REF)
    sim.contacts = sim.contact_ticks = 0
    sim.kills = []
    n0 = int(sim.alive.sum())
    t_off = sim.t
    cover = CoverMap(C)
    pilot = CoverPilot(cond, C, goals, rng, heading0, cover, search=opts.get("search", "cover"))
    if opts.get("log_tasks"):
        pilot.tasks = []
    band = V.BAND[cfg["band"]]
    pilot.q.append(V.Task("go", spawn + 120.0 * east, 1.0, timeout=60.0))
    head = V.HeadPlayer(cfg["head"], rng)
    latch = display.FeedLatch(len(sim.P), pitch_deg=band["between"][1]) if swarm else None
    feeds = None
    if opts.get("tape"):
        opts["tape"](sim, pilot, latch)
    gain = T.S.HOLD_GAIN / m.max_speed
    line = None
    noticed = [None] * len(goals)
    zone_t = [None] * len(goals)
    rec_t = [None] * len(goals)
    rec_d = [math.nan] * len(goals)
    view_t = [None] * len(goals)                         # the hat first on a shown screen the head faced, within 80 m
    Lam = np.zeros(len(goals))
    Mu = np.zeros(len(goals))
    at_goal = [0.0] * len(goals)
    log = []
    rec_every = max(1, int(round(V.REC_EVERY_S / m.dt)))
    not_every = max(1, int(round(V.NOTICE_EVERY_S / m.dt)))
    cov_every = max(1, int(round(COVER_EVERY_S / m.dt)))
    latch_every = max(1, int(round(V.LATCH_S / m.dt)))
    reason = "cap"
    stats = dict(moving=0.0, stopped=0.0, inside_ring=0.0, wrapped=0.0, goal_dist=[], speed=[])
    dist = dict(between=0.0, goal=0.0)
    time_in = dict(between=0.0, goal=0.0)
    timeline = []
    prev_c = None
    while True:
        t = sim.t - t_off
        if line is not None and t - line >= CAP_S:
            break
        if sim.alive.sum() < (V.MIN_ALIVE if swarm else 1):
            reason = "lost"
            break
        if all(r is not None for r in rec_t):
            reason = "done"
            break
        c = sim.P[sim.alive].mean(0)
        cmd, _ = pilot.command(c, t, gain)
        pilot.turn_view(m.dt)
        sim.step(cmd, 0.0, V.D_REF)
        if line is None and float(((sim.P[sim.alive] - spawn) @ east).max()) >= V.LINE_M:
            line = t
        if swarm and sim.tick % latch_every == 0:
            feeds = latch.step(sim.P, sim.alive, pilot.view, V.LATCH_S)
        if line is None:
            prev_c = c
            continue
        phase = "goal" if pilot.mode == "goal" else "between"
        height, pitch = band[phase]
        if latch is not None:
            latch.pitch = pitch
        c_now = sim.P[sim.alive].mean(0) if sim.alive.any() else c
        if prev_c is not None:
            dist[phase] += float(np.linalg.norm(c_now - prev_c))
        time_in[phase] += m.dt
        prev_c = c_now
        for gi, g in enumerate(goals):
            if rec_t[gi] is None and np.linalg.norm(c - g["centre"]) <= g["zone"]:
                if zone_t[gi] is None:
                    zone_t[gi] = t
                if pilot.mode != "goal":
                    pilot.at_goal(g, c)
        if pilot.mode == "goal":
            at_goal[pilot.goal["index"]] += m.dt
        cov_tick = sim.tick % cov_every == 0
        if sim.tick % rec_every and not cov_tick:
            continue
        head.advance(V.REC_EVERY_S if sim.tick % rec_every == 0 else 0.0)
        hrel = head(phase)
        if swarm:
            if feeds is None:
                continue
            cams, yaws = feeds.pos, feeds.yaw
            body = pilot.view
            hd = hrel
            kind = "swarm"
        else:
            cams = sim.P[sim.alive][:1] + camera.CAMERA_FORWARD_M * np.array(
                [[math.sin(math.radians(pilot.view)), math.cos(math.radians(pilot.view))]])
            yaws = np.array([pilot.view])
            body = pilot.view
            kind = cfg["kind"]
            hd = wrap_deg(pilot.view + hrel) if kind == "sphere" else hrel
        allround = kind == "sphere"
        # ---- the coverage map (every COVER_EVERY_S, in every phase: the pilot sees on the way and at goals too)
        if cov_tick:
            cover.update(fp, cams, yaws, height, pitch, kind, body, hd)
            if pilot.mode == "search" and pilot.search == "cover" and pilot.target_done():
                pilot._cover_plan(c, keep_current=True)
            if int(round(t / COVER_EVERY_S)) % int(TIMELINE_S / COVER_EVERY_S) == 0:
                timeline.append([round(t - line, 1), round(cover.share_seen(), 4), int(cover.searched.sum()),
                                 cover.resets])
        if sim.tick % rec_every:
            continue
        dt_r = V.REC_EVERY_S
        v = float(np.linalg.norm(sim.V[sim.alive].mean(0)))
        if pilot.mode == "goal":
            g = pilot.goal
            stats["speed"].append(v)
            stats["goal_dist"].append(float(np.linalg.norm(c - g["centre"])))
            stats["moving" if v >= 1.0 else "stopped"] += dt_r
            stats["inside_ring"] += dt_r if np.linalg.norm(c - g["centre"]) < g["r_g"] else 0.0
            if swarm:
                Pa = sim.P[sim.alive]
                ang = np.sort(np.arctan2(Pa[:, 1] - g["centre"][1], Pa[:, 0] - g["centre"][0]))
                gap = np.diff(np.r_[ang, ang[0] + 2 * math.pi]).max() if len(ang) >= 3 else 2 * math.pi
                stats["wrapped"] += dt_r if gap < math.pi else 0.0
        pilot.mark_seen(c)
        # ---- recognition
        for gi, g in enumerate(goals):
            if rec_t[gi] is not None:
                continue
            hp = V.hat_pos(g, t)
            here = pilot.mode == "goal" and pilot.goal["index"] == gi
            far = np.min(np.linalg.norm(cams - hp, axis=1)) > V.R_HAT_MAX
            if far and not here:
                continue
            d = math.nan if far else V.hat_distance(fp, cams, height, pitch, yaws, hp, kind, body, hd,
                                                    use_head=on_head, allround=allround)
            if math.isfinite(d):
                Lam[gi] += float(V.hill(d * f_hat, *rec)) * dt_r
                if view_t[gi] is None and d <= ID_RANGE_M:
                    view_t[gi] = t
            if Lam[gi] >= E_rec[gi]:
                rec_t[gi] = t
                rec_d[gi] = d
                if pilot.mode in ("goal", "approach") and pilot.goal is not None and pilot.goal["index"] == gi:
                    pilot.resolved(c)
        # ---- noticing
        if sim.tick % not_every == 0:
            for gi, g in enumerate(goals):
                if noticed[gi] is not None or rec_t[gi] is not None:
                    continue
                pts, w = g["crowd"]
                if np.min(np.linalg.norm(cams[:, None, :] - pts[None, ::7], axis=2)) > V.R_CROWD_MAX:
                    continue
                d = V.crowd_distance(fp, cams, height, pitch, yaws, pts, w, kind, body, hd, allround=allround)
                if math.isfinite(d):
                    Mu[gi] += float(V.hill(d * f_crowd, *notice)) * V.NOTICE_EVERY_S
                if Mu[gi] >= E_not[gi]:
                    noticed[gi] = (t, d)
        if pilot.mode == "search":
            cand = [g for gi, g in enumerate(goals) if noticed[gi] is not None and rec_t[gi] is None]
            if cand:
                pilot.approach(min(cand, key=lambda g: np.linalg.norm(g["centre"] - c)), c)
        if int(round(t / V.REC_EVERY_S)) % 5 == 0:
            entry = [round(t, 1), round(float(c[0]), 1), round(float(c[1]), 1), pilot.mode,
                     pilot.goal["index"] if pilot.goal is not None else -1, int(sim.alive.sum()),
                     round(pilot.view, 1), round(float(hrel), 1)]
            if opts.get("keep_log"):
                entry.append([[round(float(x), 1) for x in p] for p in sim.P[sim.alive]])
                entry.append([[round(float(x), 1) for x in V.hat_pos(g, t)] for g in goals])
            log.append(entry)
    t_end = sim.t - t_off
    task = None
    if reason == "done":
        task = max(rec_t) + V.LATENCY_S - line
    out = dict(cond=cond, city_seed=city_seed, level=level, alpha=float(C["L"].layout.get("alpha_achieved", math.nan)),
               k=k, seed=seed, reason=reason, line=line, task_s=task, t_end=round(t_end - (line or 0.0), 1),
               lost=int(n0 - sim.alive.sum()), loss_events=_loss_events(sim), contacts=int(sim.contacts),
               wall_s=round(time.time() - t_wall, 1), goals=[],
               dist_between=round(dist["between"], 1), dist_goal=round(dist["goal"], 1),
               time_between=round(time_in["between"], 1), time_goal=round(time_in["goal"], 1),
               seen_share=round(cover.share_seen() + cover.resets, 4), resets=cover.resets, replans=pilot.replans,
               timeline=timeline)
    order = sorted(range(len(goals)), key=lambda i: rec_t[i] if rec_t[i] is not None else math.inf)
    prev = line
    for gi in order:
        g = goals[gi]
        press = rec_t[gi] + V.LATENCY_S if rec_t[gi] is not None else None
        z = zone_t[gi]
        row = dict(goal=gi, block=g["block"], patch=round(g["patch"], 1), r_g=round(g["r_g"], 1),
                   press=None if press is None else round(press - line, 2),
                   zone=None if z is None else round(z - line, 2),
                   noticed=None if noticed[gi] is None else round(noticed[gi][0] - line, 2),
                   notice_d=None if noticed[gi] is None else round(noticed[gi][1], 1),
                   rec_d=None if not math.isfinite(rec_d[gi]) else round(rec_d[gi], 1),
                   view=None if view_t[gi] is None else round(view_t[gi] - line, 2),
                   at_goal_s=round(at_goal[gi], 2),
                   between_s=None if (z is None or prev is None) else round(max(z - prev, 0.0), 2),
                   at_s=None if (z is None or press is None) else round(max(press - z, 0.0), 2))
        if press is not None:
            prev = press
        out["goals"].append(row)
    gd = np.array(stats["goal_dist"])
    spd = np.array(stats["speed"])
    tot = stats["moving"] + stats["stopped"]
    out["beh"] = dict(at_goal_s=round(tot, 1),
                      speed=round(float(spd.mean()), 2) if len(spd) else None,
                      stopped=round(stats["stopped"] / tot, 3) if tot else None,
                      inside_ring=round(stats["inside_ring"] / tot, 3) if tot else None,
                      wrapped=round(stats["wrapped"] / tot, 3) if (tot and swarm) else None,
                      goal_dist_med=round(float(np.median(gd)), 1) if len(gd) else None)
    if pilot.tasks is not None:
        if pilot.tasks:
            pilot.tasks[-1][5] = round(t_end, 2)
        out["tasks"] = pilot.tasks
    if opts.get("keep_log") or opts.get("log_tasks"):
        out["log"] = log
        out["goal_geo"] = [dict(centre=[float(x) for x in g["centre"]], block=g["block"], hat_b=g["hat_b"])
                           for g in goals]
    return out


def _loss_events(sim):
    """Losses as events (lesson 46): the replica's kill records, one per colliding pair, building entry or drone
    left isolated, counted by kind."""
    out = dict(drone=0, building=0, isolated=0)
    for _, kind, _ in getattr(sim, "kills", []) or []:
        out[kind] = out.get(kind, 0) + 1
    return out


# ============================================================================= runs

def job_id(j):
    return f"{j['cond']}|{j['city_seed']}|{j['level']}|{j['k']}|{j.get('variant', '')}"


def run_job(j):
    try:
        r = fly(j["cond"], j["city_seed"], j["level"], j["k"], j.get("opts"))
        r["variant"] = j.get("variant", "")
        r["job_id"] = job_id(j)
        return r
    except Exception as e:                       # noqa: BLE001 -- one session's failure costs that row
        return dict(job_id=job_id(j), cond=j["cond"], city_seed=j["city_seed"], level=j["level"], k=j["k"],
                    variant=j.get("variant", ""), error=repr(e), trace=traceback.format_exc()[-2000:])


def _done(path):
    if not path.exists():
        return set()
    out = set()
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
    print(f"[scaling] {name}: {len(todo)} of {len(jobs)} sessions to fly", flush=True)
    t0 = time.time()

    def progress(n, total, r):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if n % 25 == 0 or n == total:
            el = time.time() - t0
            print(f"[scaling] {n}/{total} ({el:.0f} s, ~{el / n * (total - n) / 3600:.1f} h left)", flush=True)

    # a worker this CPU kills (docs/cpu_instability_13900k.md) loses its job; the pool waits stall_s after the last
    # result, then flies what is left in a fresh pool (the longest session is ~4 min)
    run_jobs(run_job, todo, label=name, processes=procs, stall_s=900.0, retries=4, progress=progress)


def read(name):
    path = OUT / name / "runs.jsonl"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("job_id") in rows and "error" in r:
            continue
        rows[r["job_id"]] = r
    return list(rows.values())


# ============================================================================= the stages

K_CAL, K_MAIN, K_HELD = 100, 2000, 3000
N_MAIN, N_2K, N_HELD, N_WALK, N_START = 250, 50, 100, 75, 50
MAIN_SIX = ("single", "sphere", "street", "split", "wrap", "single_i4")


def jobs_for(conds, levels, ks, seeds, variant, opts=None, extra=None):
    """Rounds as replicates: every k flies every level and condition before the next k, so a run stopped early
    covers every cell equally. `extra(k)`: conditions added for that k (the 2K stream's smaller sample)."""
    out = []
    for k in ks:
        cs = tuple(conds) + (tuple(extra(k)) if extra else ())
        for seed in seeds:
            for level in levels:
                for cond in cs:
                    out.append(dict(cond=cond, city_seed=seed, level=level, k=k, variant=variant,
                                    opts=dict(opts or {})))
    return out


def stage_jobs(stage, n=None):
    if stage == "smoke":
        return jobs_for(ALL_CONDS, LEVEL_IDS, range(K_CAL - 10, K_CAL - 10 + (n or 1)), (CITY_SEED,), "smoke")
    if stage == "calib":
        # the people's ways at today's density: the swarm wrapping on streets, one drone as internal_4 flew it, against
        # internal_4's per-goal times; the coverage search and S12's walk
        ks = range(K_CAL, K_CAL + (n or 30))
        return (jobs_for(("wrap", "single_i4", "street", "single"), ("base",), ks, (CITY_SEED,), "cover") +
                jobs_for(("wrap", "single_i4"), ("base",), ks, (CITY_SEED,), "walk", dict(search="walk")))
    if stage == "main":
        n_main = n or N_MAIN
        return jobs_for(MAIN_SIX, LEVEL_IDS, range(K_MAIN, K_MAIN + n_main), (CITY_SEED,), "main",
                        extra=lambda k: ("sphere2k",) if k < K_MAIN + min(N_2K, n_main) else ())
    if stage == "held":
        return jobs_for(MAIN_CONDS, LEVEL_IDS, range(K_HELD, K_HELD + (n or N_HELD)), HELD_SEEDS, "main")
    if stage == "walk":
        return jobs_for(MAIN_CONDS, LEVEL_IDS, range(K_MAIN, K_MAIN + (n or N_WALK)), (CITY_SEED,), "walk",
                        dict(search="walk"))
    if stage == "start":
        return jobs_for(MAIN_CONDS, LEVEL_IDS, range(K_MAIN, K_MAIN + (n or N_START)), (CITY_SEED,), "start",
                        dict(rec_model="start"))
    raise ValueError(stage)


def cmd_study(a):
    jobs = stage_jobs(a.stage, a.n)
    if a.levels:
        jobs = [j for j in jobs if j["level"] in a.levels]
    if a.conds:
        jobs = [j for j in jobs if j["cond"] in a.conds]
    run(a.name or a.stage, jobs, a.procs)


def cmd_one(a):
    t0 = time.time()
    r = fly(a.cond, a.seed, a.level, a.k, dict(search=a.search))
    g = [(x["goal"], x["between_s"], x["at_s"], x["rec_d"]) for x in r["goals"]]
    print(json.dumps({k: v for k, v in r.items() if k not in ("goals", "timeline", "log")}), flush=True)
    print("goals", g, f"wall {time.time() - t0:.1f} s", flush=True)


def frames(rows):
    import pandas as pd
    ok = [r for r in rows if "error" not in r]
    S = pd.DataFrame([{k: v for k, v in r.items() if k not in ("goals", "beh", "log", "goal_geo", "timeline", "tasks")}
                      for r in ok])
    G = pd.DataFrame([dict(variant=r.get("variant", ""), cond=r["cond"], city_seed=r["city_seed"], level=r["level"],
                           k=r["k"], order=i, **{x: g.get(x) for x in ("goal", "between_s", "at_s", "rec_d",
                                                                        "notice_d", "press", "zone", "noticed",
                                                                        "view", "at_goal_s")})
                      for r in ok for i, g in enumerate(r["goals"])])
    B = pd.DataFrame([dict(variant=r.get("variant", ""), cond=r["cond"], level=r["level"], k=r["k"], **r["beh"])
                      for r in ok])
    return S, G, B


def rmst(task, cap=CAP_S):
    """Restricted mean task time: an unfinished session counts as the cap."""
    x = np.asarray([cap if (v is None or (isinstance(v, float) and math.isnan(v))) else min(v, cap) for v in task],
                   float)
    return float(x.mean()) if len(x) else math.nan


def cmd_tables(a):
    import pandas as pd
    S, G, B = frames(read(a.name))
    err = [r for r in read(a.name) if "error" in r]
    if err:
        print(f"[scaling] {len(err)} errored sessions; first: {err[0]['error']}")
    pd.set_option("display.width", 250)
    rows = []
    for (v, seed, level, cond), s in S.groupby(["variant", "city_seed", "level", "cond"]):
        g = G[(G.variant == v) & (G.city_seed == seed) & (G.level == level) & (G.cond == cond)]
        rows.append(dict(variant=v, seed=seed, level=level, alpha=round(float(s.alpha.iloc[0]), 3), cond=cond,
                         n=len(s), done=round(float((s.reason == "done").mean()), 2), rmst=round(rmst(s.task_s), 0),
                         between_gm=round(V._gmean(g.between_s), 1), at_gm=round(V._gmean(g.at_s), 1),
                         lost=round(float(s.lost.mean()), 2), contacts=round(float(s.contacts.mean()), 2),
                         wall=round(float(s.wall_s.mean()), 0)))
    df = pd.DataFrame(rows)
    order = {lid: i for i, lid in enumerate(LEVEL_IDS)}
    df = df.sort_values(["variant", "seed", "level", "cond"], key=lambda x: x.map(order) if x.name == "level" else x)
    print(df.to_string(index=False))
    df.to_csv(OUT / a.name / "cells.csv", index=False)


def cmd_calib(a):
    """The coverage pilot against internal_4 at today's density (S12's people's per-goal times)."""
    import pandas as pd
    human = pd.read_csv(V.HUMAN / "goal_times.csv")
    S, G, B = frames(read(a.name))
    out = []
    for cond, hc in (("wrap", "Swarm"), ("single_i4", "SingleDrone"), ("street", "Swarm"), ("single", "SingleDrone")):
        h = human[human.condition == hc]
        lo_b, hi_b = _boot_gm(h, "between_s")
        lo_a, hi_a = _boot_gm(h, "at_s")
        out.append(dict(source="people", variant="", cond=cond, n=len(h), between_gm=V._gmean(h.between_s),
                        between_ci=f"{lo_b:.0f}-{hi_b:.0f}", at_gm=V._gmean(h.at_s), at_ci=f"{lo_a:.0f}-{hi_a:.0f}"))
        for v in sorted(G.variant.unique()):
            g = G[(G.cond == cond) & (G.variant == v)]
            if not len(g):
                continue
            s = S[(S.cond == cond) & (S.variant == v)]
            out.append(dict(source="model", variant=v, cond=cond, n=len(g), between_gm=V._gmean(g.between_s),
                            at_gm=V._gmean(g.at_s), done=float((s.reason == "done").mean()),
                            rmst=rmst(s.task_s), lost=float(s.lost.mean())))
    df = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))
    df.to_csv(OUT / a.name / "calib.csv", index=False)


def _boot_gm(h, col, n=2000, seed=0):
    """95% bootstrap interval of the geometric mean over the people's runs (resampling runs, as S12's gate)."""
    rng = np.random.default_rng(seed)
    runs = sorted(h.run.unique()) if "run" in h.columns else None
    if not runs:
        x = h[col].to_numpy()
        bs = [V._gmean(rng.choice(x, len(x))) for _ in range(n)]
    else:
        by = {r: h[h.run == r][col].to_numpy() for r in runs}
        bs = []
        for _ in range(n):
            pick = rng.choice(runs, len(runs))
            bs.append(V._gmean(np.concatenate([by[r] for r in pick])))
    return float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("levels", help="write the density levels' layouts")
    s.add_argument("--seeds", type=int, nargs="+", default=[CITY_SEED, *HELD_SEEDS])
    s.set_defaults(fn=cmd_levels)
    s = sub.add_parser("study", help="a stage: smoke, calib, main, held, walk, start")
    s.add_argument("stage", choices=("smoke", "calib", "main", "held", "walk", "start"))
    s.add_argument("--n", type=int, default=None)
    s.add_argument("--name", default=None)
    s.add_argument("--procs", type=int, default=None)
    s.add_argument("--levels", nargs="+", choices=LEVEL_IDS, default=None, help="only these levels")
    s.add_argument("--conds", nargs="+", choices=ALL_CONDS, default=None, help="only these conditions")
    s.set_defaults(fn=cmd_study)
    s = sub.add_parser("one", help="one session, in this process")
    s.add_argument("cond", choices=ALL_CONDS)
    s.add_argument("--level", default="base", choices=LEVEL_IDS)
    s.add_argument("--seed", type=int, default=CITY_SEED)
    s.add_argument("--k", type=int, default=0)
    s.add_argument("--search", default="cover", choices=("cover", "walk"))
    s.set_defaults(fn=cmd_one)
    s = sub.add_parser("tables")
    s.add_argument("--name", required=True)
    s.set_defaults(fn=cmd_tables)
    s = sub.add_parser("calib")
    s.add_argument("--name", default="calib")
    s.set_defaults(fn=cmd_calib)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
