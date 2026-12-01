"""S16 City Size: the page's Cities and flights tab data (lessons 30-31).

    python -B -m citysim.citysize_replays [--run main] [--jobs 16]
    -> experiment_results/city_size/replay/ (cities/, flights/, index.json)

The cities are the trial city's design at every district size (seed 1: the whole city and the three square cuts the
study flew). The flights are main-run sessions re-flown here with a tape and kept only if the re-flight's task time and
per-goal presses equal the stored row's (the replay is the study's own flight). Each flight carries its three goals
(the building's patch and its zone), each recognition as a press, and the start line.

The pick, chosen after the run was read (S16 fixed no rule before it; S13's rule, reused): at every size, the goal
draw all five conditions finished whose five task times lie nearest their cells' medians (the least sum of squared
log deviations). Every condition faced the same goals and hats in it.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

from citysim import citysize as CS  # noqa: E402
from citysim import playback as PB  # noqa: E402
from citysim import scaling as S  # noqa: E402
from citysim import scaling_replays as SR  # noqa: E402

OUT = CS.OUT / "replay"
SEED = 1
LABEL = {"single": "One drone", "sphere115m": "360 drone", "street": "Swarm in the streets",
         "wrap": "Swarm, streets + wrap", "split": "Swarm through the blocks"}


def city_id(size):
    return f"citysize_city{SEED}_{size}"


def side_m(L):
    a = L.layout["arena"]
    return math.sqrt((a[1] - a[0]) * (a[3] - a[2]))


def city_record(size):
    path = CS.cut_path(SEED, size)
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    blocks = [np.reshape(b["kerb_xz"], (-1, 2)) if len(b["kerb_xz"]) >= 6 else np.zeros((0, 2)) for b in d["blocks"]]
    flags = [(1 if b.get("interior") else 0) | (2 if b.get("building", 0) < 0 else 0) for b in d["blocks"]]
    blds = [np.reshape(b["poly_xz"], (-1, 2)) for b in d["boxes"] if b.get("type") == "ConvexPrism"]
    a = d["layout"]["arena"]
    side = math.sqrt((a[1] - a[0]) * (a[3] - a[2]))
    cid = city_id(size)
    note = (f"The trial city's design as a district of {side:.0f} m x {side:.0f} m ({len(blds)} buildings, "
            f"{d['layout']['alpha_achieved']:.1%} of the area built)"
            + (": today's trial city." if size == "full" else ", cut from the trial city."))
    return cid, PB.city_json(cid, list(map(float, a)), blocks, blds, flags, note=note)


def flight(cond, size, k, stored):
    """(flight JSON, ok) of session k flown in cond on the cut with a tape; ok if it re-flies as stored."""
    CS._patch()
    h = SR.Hook()
    r = S.fly(cond, SEED, size, k, dict(tape=h, keep_log=True))
    ok = SR._same(r, stored)
    rec = h.tape.record()
    off = h.t_off + (r["line"] or 0.0)
    geo = r["goal_geo"]
    goals, presses = [], []
    for g in r["goals"]:
        gg = geo[g["goal"]]
        found = None if g["press"] is None else round(g["press"] + off, 2)
        goals.append(dict(x=round(gg["centre"][0], 1), z=round(gg["centre"][1], 1), shape="disc",
                          half=round(g["patch"], 1), zone=S.V.ZONE_EXTRA_M, label=f"goal {g['goal'] + 1}", found=found))
        if found is not None:
            tt = found - off + (r["line"] or 0.0)
            lg = min(r["log"], key=lambda e: abs(e[0] - tt))
            presses.append(dict(t=found, x=lg[1], z=lg[2], outcome="correct",
                                label=f"goal {g['goal'] + 1}, recognised at {g['rec_d']:.0f} m" if g["rec_d"] else
                                f"goal {g['goal'] + 1}"))
    C = S.city(SEED, size)
    spawn = np.array(C["L"].layout["spawn"], float)[[0, 2]]
    hd = float(C["L"].layout.get("spawn_yaw", 90.0))
    start = dict(t=round(off, 2), x=round(float(spawn[0] + S.V.LINE_M * math.sin(math.radians(hd))), 1),
                 z=round(float(spawn[1] + S.V.LINE_M * math.cos(math.radians(hd))), 1), heading=hd)
    bands = [dict(label="at a goal (zone entry to its press)", tone="good",
                  spans=[[round(g["zone"] + off, 1), round(g["press"] + off, 1)] for g in r["goals"]
                         if g["zone"] is not None and g["press"] is not None])]
    summ = dict(time_s=r["task_s"], reason=r["reason"], lost=r["lost"], contacts=r["contacts"],
                at=[g["at_s"] for g in r["goals"]], between=[g["between_s"] for g in r["goals"]])
    fid = f"citysize_{cond}_{size}_{k}"
    f = PB.flight_json(rec, id=fid, title=LABEL[cond], city=city_id(size), cond=cond, source="replica",
                       source_label="the study's flight", summary=PB.rounded(summ), unit="session",
                       marks=dict(goals=goals, presses=presses, start=start), bands=bands,
                       span=300 if S.COND[cond]["swarm"] else 220)
    return f, ok


def _job(job):
    cond, size, k, stored = job
    try:
        f, ok = flight(cond, size, k, stored)
        return dict(cond=cond, size=size, k=k, f=f, ok=ok)
    except Exception as e:                            # noqa: BLE001
        return dict(cond=cond, size=size, k=k, error=repr(e), trace=traceback.format_exc()[-1500:])


def pick(run):
    """[(size, k)] by the module docstring's rule, and {(size, k): {cond: task_s}}."""
    rows = [r for r in CS.read(run) if "error" not in r and r["city_seed"] == SEED and r["cond"] in CS.CONDS]
    T = {}
    for r in rows:
        T.setdefault((r["level"], r["k"]), {})[r["cond"]] = r["task_s"]
    out = []
    for size in CS.STUDY_SIZES:
        med = {}
        for c in CS.CONDS:
            v = [t[c] for (z, _), t in T.items() if z == size and t.get(c) is not None]
            med[c] = float(np.median(v)) if v else math.nan
        best, bk = math.inf, None
        for (z, k), t in sorted(T.items()):
            if z != size or any(t.get(c) is None for c in CS.CONDS):
                continue
            s = sum(math.log(t[c] / med[c]) ** 2 for c in CS.CONDS)
            if s < best:
                best, bk = s, k
        if bk is not None:
            out.append((size, bk))
    return out, T


def goal_marks(size, k):
    """The three goals of session k on the cut: the goal building, its ring, the walkers' loops, the circle the
    circling conditions fly and the zone (the drawing on the Cities tab)."""
    CS._patch()
    C = S.city(SEED, size)
    goals, _ = S.draw_goals(None, C, S.session_seed(SEED, k))
    r = lambda a: [[round(float(x), 1), round(float(z), 1)] for x, z in np.asarray(a)]   # noqa: E731
    out = []
    for g in goals:
        corners = np.array(C["net"].blocks[g["block"]]["corners"])
        pos = C["net"].jpos[corners]
        ang = np.arctan2(*(pos - g["centre"]).T[::-1])
        loops = [S.V.offset_path(p, 1.3)[0][::2] for p in g["polys"]]
        out.append(dict(centre=r(g["own"]), ring=[r(p) for p in g["polys"]], loops=[r(p) for p in loops],
                        circle=r(pos[np.argsort(ang)]),
                        zone=[round(float(g["centre"][0]), 1), round(float(g["centre"][1]), 1), round(float(g["zone"]), 1)]))
    L = C["L"]
    spawn = np.array(L.layout["spawn"], float)[[0, 2]]
    return dict(goals=out, spawn=[round(float(spawn[0]), 1), round(float(spawn[1]), 1)],
                line=[round(float(spawn[0] + S.V.LINE_M), 1), round(float(spawn[1]), 1)],
                arena=list(map(float, L.layout["arena"])), side=int(round(side_m(L), -1)), k=k)


def cmd(a):
    from citysim import parallel
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cities").mkdir(exist_ok=True)
    (OUT / "flights").mkdir(exist_ok=True)
    for size in CS.STUDY_SIZES:
        cid, city = city_record(size)
        (OUT / "cities" / f"{cid}.json").write_text(json.dumps(city, separators=(",", ":")), encoding="utf-8")
    picks, T = pick(a.run)
    rows = {(r["cond"], r["level"], r["k"]): r for r in CS.read(a.run)
            if "error" not in r and r["city_seed"] == SEED}
    jobs = [(c, size, k, rows[(c, size, k)]) for size, k in picks for c in CS.CONDS if (c, size, k) in rows]
    res = parallel.run_jobs(_job, jobs, "citysize replays", processes=a.jobs)
    bad = [r for r in res if "error" in r or not r["ok"]]
    for r in bad:
        print("[citysize_replays] NOT the stored flight:", r.get("cond"), r.get("size"), r.get("k"), r.get("error", ""),
              r.get("trace", "")[-600:])
    got = {(r["cond"], r["size"], r["k"]): r["f"] for r in res if "error" not in r and r["ok"]}
    groups, marks = [], {}
    for size, k in picks:
        fl = []
        for c in CS.CONDS:
            f = got.get((c, size, k))
            if f is None:
                continue
            (OUT / "flights" / f"{f['id']}.json").write_text(json.dumps(f, separators=(",", ":")), encoding="utf-8")
            fl.append(dict(id=f["id"], cond=c, city=city_id(size), source="replica", title=LABEL[c]))
        m = marks[size] = goal_marks(size, k)
        if fl:
            times = ", ".join(f"{LABEL[c]} {T[(size, k)][c]:.0f} s" for c in CS.CONDS if T[(size, k)].get(c) is not None)
            lost = [f"{LABEL[r['cond']]} {r['lost']}" for (c, z, kk), r in rows.items()
                    if z == size and kk == k and c in CS.CONDS and r["lost"]]
            groups.append(dict(id=f"pick_{size}", title=f"{m['side']} m district: a typical session (goal draw {k})",
                               short=f"{m['side']} m", kind="session", first="wrap", level=size, flights=fl,
                               about=("A typical session in this district: the goal draw whose five task times lie "
                                      f"nearest their medians. Task times: {times}. "
                                      + (f"Drones lost: {', '.join(lost)}. " if lost else "No drone was lost. ")
                                      + "Every condition faced the same goals and hats.")))
    (OUT / "index.json").write_text(json.dumps(dict(groups=groups, picks=[list(p) for p in picks], marks=marks),
                                               indent=1), encoding="utf-8")
    print(f"[citysize_replays] {len(got)} flights in {len(groups)} groups; {len(bad)} not kept")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="main")
    ap.add_argument("--jobs", type=int, default=16)
    cmd(ap.parse_args())


if __name__ == "__main__":
    main()
