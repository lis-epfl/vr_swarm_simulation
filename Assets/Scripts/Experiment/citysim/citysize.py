"""City size: how the trials' task time, and the swarm's lead, change when the trial city is cut down to a smaller
district (2026-11-30, the user's question for the next trial series). S13's model (citysim.scaling: S12's task, the
coverage pilot, the hazards fitted to internal_4) flown on square cuts of the trial city's design.

    python -B -m citysim.citysize cuts                         # write the cut layouts, print their geometry
    python -B -m citysim.citysize study [--n 100] [--seeds 1] [--name main] [--procs 20]
    python -B -m citysim.citysize tables --name main

THE CUT. Every block whose centre lies within a square of half-width h round the city's centre is kept, with every
street that names it (practicecity.cut's rule: a street's side outside the cut becomes -1, edge, and a block on such a
street is not interior). Nothing is moved or reshaped, so the cut has the source's block size, street width, coverage
and building shapes; only the extent changes. The spawn keeps its distance west of the city's edge (91 m) on the same
line (z 0), and the start line, the first leg's run-in and BlockGoals' rule (100 m from the spawn, 150 m apart, one per
third of the spawn distances, rings not touching) are S13's. Outside the cut is open ground, as round the trial city.

THE CONDITIONS are S13's (`single`, `street`, `wrap`, `split`), plus the 360 drone at the preset the scenic scenes fly
since 2026-11-27 (MatchedToScreens115, a 3456 px stream), which is what the next series will fly: `sphere115m` at its
measured sharpness (the study's 360 drone; see CONDS below) and `sphere115` at the stream's arithmetic (a check).

This is S16 City Size (docs/studies/S16_city_size.md, manual docs/city_size/README.md); the page is built by
citysize_replays.py and citysize_results.py.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from citysim import REPO, blockcity, practicecity, streetnet  # noqa: E402
from citysim import geometry as geo  # noqa: E402
from citysim import layout as lay  # noqa: E402
from citysim import scaling as S  # noqa: E402
from citysim import views as V  # noqa: E402

OUT = REPO / "experiment_results" / "city_size"
CUT_DIR = blockcity.LAYOUT_DIR / "sweep~" / "citysize"
SPAWN_GAP_M = 91.0                     # the trial city: spawn x -456, arena edge -365

# size id -> half-width of the square the block centres must lie in (None: the whole city)
SIZES = {"full": None, "h300": 300.0, "h250": 250.0, "h200": 200.0, "h165": 165.0}
STUDY_SIZES = ("full", "h300", "h250", "h200")   # h165 (~370 m) cannot hold BlockGoals' three goals
SIZE_IDS = tuple(SIZES)

# S13's conditions, plus the 360 drone at the scenic scenes' preset now (MatchedToScreens115: 3456 x 1728).
# `sphere115` scales the hat by the stream's arithmetic (views.sphere_factor: x1.85 against a feed), which the
# measurement contradicts: through the stand-in eye the preset gives 8.8 px per world degree against the 1.15 screen's
# 8.6 (docs/single_drone_360_camera.md, "Measured again, 2026-11-27"), so the arithmetic overstates the sphere's loss
# about 1.9 times. `sphere115m` takes the measured ratio instead (8.6 / 8.8 against the screens the next series flies),
# and is the 360 drone the tables compare against. The single drone and the swarm keep the fits' screens (x1).
S.COND.setdefault("sphere115", dict(S.COND["sphere"], stream=3456))
S.COND.setdefault("sphere115m", dict(S.COND["sphere"], stream=3456, f_hat=8.6 / 8.8))
CONDS = ("single", "sphere115m", "street", "wrap", "split")
SPHERE_REF = "sphere115m"


# ============================================================================= the cuts

def block_xz(L, b):
    k = b["kerb_xz"]
    return blockcity.unflat(k).mean(axis=0) if k else practicecity.block_centre(L, b)


def cut_square(L, blocks, half, tag):
    """(Layout, blocks) of the source city cut to the blocks whose centre lies within the square |x|, |z| <= half."""
    keep = {b["id"] for b in blocks if b["kerb_xz"] and np.all(np.abs(block_xz(L, b)) <= half)}
    by_id = {b["id"]: b for b in blocks}
    old_boxes = sorted(by_id[k]["building"] for k in keep if by_id[k]["building"] >= 0)
    index = {old: new for new, old in enumerate(old_boxes)}
    boxes = [copy.deepcopy(L.boxes[i]) for i in old_boxes]
    streets = []
    for s in L.streets:
        if not any(k in keep for k in s["blocks"]):
            continue
        s = copy.deepcopy(s)
        sides = [k if k in keep else -1 for k in s["blocks"]]
        s["edge"] = bool(s["edge"] or -1 in sides)
        s["blocks"] = sides
        streets.append(s)
    edge = {k for s in streets if -1 in s["blocks"] for k in s["blocks"] if k >= 0}
    kept = []
    for b in blocks:
        if b["id"] not in keep:
            continue
        b = copy.deepcopy(b)
        b["building"] = index.get(b["building"], -1)
        b["interior"] = bool(b["interior"]) and b["id"] not in edge
        kept.append(b)
    pts = np.vstack([blockcity.unflat(s["xz"]) for s in streets])
    arena = [math.floor(pts[:, 0].min()), math.ceil(pts[:, 0].max()), math.floor(pts[:, 1].min()),
             math.ceil(pts[:, 1].max())]
    polys = [blockcity.building_poly(b) for b in boxes]
    built = sum(abs(geo.area(p)) for p in polys)
    src = L.layout
    rec = {k: v for k, v in src.items() if not isinstance(v, (list, dict))}
    rec.update(id=f"{src['id']}_{tag}", n_blocks=len(kept), n_interior_blocks=sum(b["interior"] for b in kept),
               n_buildings=len(boxes), n_plazas=sum(1 for b in kept if b["building"] < 0),
               alpha_achieved=round(built / ((arena[1] - arena[0]) * (arena[3] - arena[2])), 4),
               arena=[float(v) for v in arena], extent=blockcity.extent(polys),
               spawn=[float(arena[0] - SPAWN_GAP_M), 0.0, 0.0], spawn_yaw=src["spawn_yaw"], goals=[],
               params=src.get("params"), citysize=dict(source=src["id"], half=half))
    return lay.Layout(boxes=boxes, streets=streets, layout=rec, tiles=[]), kept


def cut_path(seed, size):
    if SIZES[size] is None:
        return S.level_path(seed, "base")
    return CUT_DIR / f"{S.base_params(seed).ident()}_{size}.json"


def write_cut(seed, size):
    path = cut_path(seed, size)
    if SIZES[size] is None or Path(path).exists():
        return path
    L0, b0 = blockcity.load(S.level_path(seed, "base"))
    L, b = cut_square(L0, b0, SIZES[size], size)
    for blk in b:
        assert practicecity.closed(L.streets, blk["id"]), f"block {blk['id']} is not closed by its streets"
    return blockcity.save(L, b, Path(path))


# ============================================================================= S13's session on a cut

_CITY = {}


def cut_city(seed, level):
    """scaling.city for a cut: `level` is a size id ("base" is the whole city, which fly() reads as C0)."""
    if level == "base":
        level = "full"
    key = (seed, level)
    if key not in _CITY:
        path = write_cut(seed, level)
        L, blocks = blockcity.load(path)
        fp = blockcity.footprints(L)
        net = streetnet.Network(L, blocks, fp)
        C = dict(L=L, blocks=blocks, fp=fp, net=net, rcity=blockcity.replica_city(L), seed=seed, level=level)
        C["apsp"] = S._all_pairs(net)
        _CITY[key] = C
    return _CITY[key]


def cut_goals(C0, C, seed):
    """BlockGoals' draw on the cut itself (S13 draws on the base city and keeps the goals across its levels)."""
    r = np.random.default_rng(seed)
    g = V.draw_goals(C, r)
    for b in g:
        b["zone_patch"] = b["patch"]
    return g, r


def _patch():
    S.city = cut_city
    S.draw_goals = cut_goals


def job_id(j):
    return f"{j['cond']}|{j['city_seed']}|{j['level']}|{j['k']}"


def run_job(j):
    _patch()
    try:
        r = S.fly(j["cond"], j["city_seed"], j["level"], j["k"], j.get("opts"))
        r["job_id"] = job_id(j)
        r["level"] = j["level"]
        r["alpha"] = float(cut_city(j["city_seed"], j["level"])["L"].layout.get("alpha_achieved", math.nan))
        return r
    except Exception as e:                       # noqa: BLE001 -- one session's failure costs that row
        return dict(job_id=job_id(j), cond=j["cond"], city_seed=j["city_seed"], level=j["level"], k=j["k"],
                    error=repr(e), trace=traceback.format_exc()[-2000:])


def run(name, jobs, procs=None):
    from citysim.parallel import run_jobs
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "runs.jsonl"
    done = S._done(path)
    todo = [j for j in jobs if job_id(j) not in done]
    print(f"[citysize] {name}: {len(todo)} of {len(jobs)} sessions to fly", flush=True)
    t0 = time.time()

    def progress(n, total, r):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in r.items() if k != "timeline"}) + "\n")
        if n % 25 == 0 or n == total:
            el = time.time() - t0
            print(f"[citysize] {n}/{total} ({el:.0f} s, ~{el / n * (total - n) / 3600:.1f} h left)", flush=True)

    run_jobs(run_job, todo, label=name, processes=procs, stall_s=900.0, retries=4, progress=progress)


def read(name):
    rows = {}
    for line in (OUT / name / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("job_id") in rows and "error" in r:
            continue
        rows[r["job_id"]] = r
    return list(rows.values())


K0 = 5000


def jobs(conds, sizes, n, seeds):
    """Rounds as replicates (every k flies every size and condition before the next k)."""
    return [dict(cond=c, city_seed=s, level=z, k=k) for k in range(K0, K0 + n) for s in seeds for z in sizes
            for c in conds]


# ============================================================================= geometry of the cuts

def geometry(seed, size, draws=400):
    """The cut's extent and what BlockGoals' rule draws in it: distances, and whether a goal's crowd stands within
    S12's noticing reach (R_CROWD_MAX) of the previous goal's centre."""
    _patch()
    C = cut_city(seed, size)
    L = C["L"]
    a = L.layout["arena"]
    spawn = np.array(L.layout["spawn"], float)[[0, 2]]
    cand = practicecity.candidates(L, C["blocks"])
    d_sp, d_pair, d_next = [], [], []
    fails = 0
    for i in range(draws):
        try:
            g, _ = cut_goals(None, C, S.session_seed(seed, K0 + i))
        except RuntimeError:
            fails += 1
            continue
        P = np.array([x["centre"] for x in g])
        d_sp.append(np.linalg.norm(P - spawn, axis=1).max())
        d_pair += [np.linalg.norm(P[i] - P[j]) for i in range(3) for j in range(i + 1, 3)]
        # the nearest other goal from each goal: what a pilot leaving it could notice next
        d_next += [min(np.linalg.norm(P[i] - P[j]) for j in range(3) if j != i) for i in range(3)]
    d_pair, d_next = np.array(d_pair), np.array(d_next)
    if not len(d_pair):
        return dict(seed=seed, size=size, side_x=a[1] - a[0], side_z=a[3] - a[2], buildings=len(L.boxes),
                    candidates=len(cand), draw_fail=1.0)
    return dict(seed=seed, size=size, side_x=a[1] - a[0], side_z=a[3] - a[2], draw_fail=round(fails / draws, 3),
                area_km2=round((a[1] - a[0]) * (a[3] - a[2]) / 1e6, 3), buildings=len(L.boxes),
                interior=L.layout["n_interior_blocks"], candidates=len(cand), alpha=L.layout["alpha_achieved"],
                spawn_far_med=round(float(np.median(d_sp))), pair_med=round(float(np.median(d_pair))),
                pair_min=round(float(d_pair.min())), next_med=round(float(np.median(d_next))),
                next_in_reach=round(float((d_next <= V.R_CROWD_MAX).mean()), 2))


# ============================================================================= tables

def _gm(x):
    x = np.asarray([v for v in list(x) if v is not None and np.isfinite(v) and v > 0], float)
    return float(np.exp(np.log(x).mean())) if len(x) else math.nan


def _paired(A, B, col, n=4000, seed=0):
    """Geometric mean of the per-session ratio A/B over the sessions both finished, with a bootstrap interval."""
    m = A.merge(B, on=["city_seed", "k"], suffixes=("_a", "_b"))
    m = m[(m[col + "_a"] > 0) & (m[col + "_b"] > 0)]
    if not len(m):
        return math.nan, math.nan, math.nan, 0
    lr = np.log(m[col + "_a"].to_numpy(float)) - np.log(m[col + "_b"].to_numpy(float))
    rng = np.random.default_rng(seed)
    bs = [lr[rng.integers(len(lr), size=len(lr))].mean() for _ in range(n)]
    return float(np.exp(lr.mean())), float(np.exp(np.percentile(bs, 2.5))), float(np.exp(np.percentile(bs, 97.5))), len(m)


def frames(rows):
    import pandas as pd
    ok = [r for r in rows if "error" not in r]
    sess = []
    for r in ok:
        gs = r["goals"]
        btw = sum(g["between_s"] or 0.0 for g in gs) if r["reason"] == "done" else math.nan
        at = sum(g["at_s"] or 0.0 for g in gs) if r["reason"] == "done" else math.nan
        # legs whose goal was noticed before the previous press (prev = the start line for the first goal)
        early, legs = 0, 0
        prev = 0.0
        for i, g in enumerate(gs):
            if i == 0 or g["press"] is None:
                prev = g["press"] if g["press"] is not None else prev
                continue
            legs += 1
            if g["noticed"] is not None and g["noticed"] <= prev:
                early += 1
            prev = g["press"]
        sess.append(dict(cond=r["cond"], city_seed=r["city_seed"], level=r["level"], k=r["k"], reason=r["reason"],
                         task=r["task_s"] if r["reason"] == "done" else math.nan, between=btw, atgoal=at,
                         lost=r["lost"], early=early, legs=legs, wall=r["wall_s"]))
    return pd.DataFrame(sess)


def cmd_tables(a):
    import pandas as pd
    rows = read(a.name)
    err = [r for r in rows if "error" in r]
    if err:
        print(f"[citysize] {len(err)} errored sessions; first: {err[0]['error']}")
    D = frames(rows)
    pd.set_option("display.width", 250)
    out = []
    for (seed, size, cond), s in D.groupby(["city_seed", "level", "cond"]):
        done = s[s.reason == "done"]
        out.append(dict(seed=seed, size=size, cond=cond, n=len(s), done=round(float((s.reason == "done").mean()), 2),
                        rmst=round(S.rmst([None if not np.isfinite(v) else v for v in s.task]), 0),
                        task_gm=round(_gm(done.task), 0), between_gm=round(_gm(done.between), 0),
                        at_gm=round(_gm(done.atgoal), 0),
                        at_share=round(float((done.atgoal / (done.atgoal + done.between)).median()), 2),
                        early=round(float(s.early.sum() / max(s.legs.sum(), 1)), 2),
                        lost=round(float(s.lost.mean()), 2)))
    T = pd.DataFrame(out)
    order = {z: i for i, z in enumerate(SIZE_IDS)}
    T = T.sort_values(["seed", "size", "cond"], key=lambda x: x.map(order) if x.name == "size" else x)
    print(T.to_string(index=False))
    T.to_csv(OUT / a.name / "cells.csv", index=False)
    rat = []
    for (seed, size), s in D.groupby(["city_seed", "level"]):
        base = s[(s.cond == "single") & (s.reason == "done")]
        for cond in sorted(set(s.cond) - {"single"}):
            o = s[(s.cond == cond) & (s.reason == "done")]
            for col in ("task", "between", "atgoal"):
                r, lo, hi, n = _paired(o, base, col)
                rat.append(dict(seed=seed, size=size, vs="single", cond=cond, measure=col, ratio=round(r, 3),
                                lo=round(lo, 3), hi=round(hi, 3), n=n))
        sph = s[(s.cond == SPHERE_REF) & (s.reason == "done")]
        for cond in ("street", "wrap", "split"):
            o = s[(s.cond == cond) & (s.reason == "done")]
            r, lo, hi, n = _paired(o, sph, "task")
            rat.append(dict(seed=seed, size=size, vs=SPHERE_REF, cond=cond, measure="task", ratio=round(r, 3),
                            lo=round(lo, 3), hi=round(hi, 3), n=n))
    R = pd.DataFrame(rat)
    R = R.sort_values(["seed", "vs", "measure", "cond", "size"], key=lambda x: x.map(order) if x.name == "size" else x)
    print(R.to_string(index=False))
    R.to_csv(OUT / a.name / "ratios.csv", index=False)


def cmd_cuts(a):
    import pandas as pd
    rows = []
    for seed in a.seeds:
        for size in SIZE_IDS:
            write_cut(seed, size)
            rows.append(geometry(seed, size, a.draws))
            print(rows[-1], flush=True)
    G = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    G.to_csv(OUT / "cuts.csv", index=False)
    pd.set_option("display.width", 250)
    print(G.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cuts")
    s.add_argument("--seeds", type=int, nargs="+", default=[1])
    s.add_argument("--draws", type=int, default=400)
    s = sub.add_parser("study")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seeds", type=int, nargs="+", default=[1])
    s.add_argument("--sizes", nargs="+", choices=SIZE_IDS, default=list(STUDY_SIZES))
    s.add_argument("--conds", nargs="+", choices=tuple(S.COND), default=list(CONDS))
    s.add_argument("--name", default="main")
    s.add_argument("--procs", type=int, default=None)
    s = sub.add_parser("tables")
    s.add_argument("--name", required=True)
    a = p.parse_args()
    if a.cmd == "cuts":
        cmd_cuts(a)
    elif a.cmd == "study":
        run(a.name, jobs(a.conds, a.sizes, a.n, a.seeds), a.procs)
    else:
        cmd_tables(a)


if __name__ == "__main__":
    main()
