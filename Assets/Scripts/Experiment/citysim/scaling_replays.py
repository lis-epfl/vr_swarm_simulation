"""S13 Density Scaling: the page's Cities tab data (lessons 30-31).

    python -B -m citysim.scaling_replays [--run main] [--jobs 16]
    -> experiment_results/scaling_study/replay/ (cities/, flights/, index.json)

The cities are the trial city at every density level. The flights are main-run sessions re-flown here with a tape
and kept only if the re-flight's task time and per-goal presses equal the stored row's (the replay is the study's own
flight). Each flight carries its three goals (the building's patch and its zone), each recognition as a press, and
the start line. The picks follow rules fixed in rule.json before the main run was read:

  typical at s0.15, s0.45, base,     the goal draw all four main conditions finished whose four task times lie
  w1.50 and g3.00                    nearest their cells' medians (the least sum of squared log deviations); at base
                                     the two internal_4 ways (wrap, single_i4) are added
  lost                               the session where the swarm in the streets or through the blocks lost the most drones
                                     (the first such draw)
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

from citysim import playback as PB  # noqa: E402
from citysim import scaling as S  # noqa: E402

OUT = S.OUT / "replay"
DT = 0.2
LABEL = {"single": "One drone", "sphere": "360 drone", "street": "Swarm in the streets",
         "split": "Swarm through the blocks", "wrap": "Swarm, streets + wrap", "single_i4": "One drone, internal_4's way",
         "sphere2k": "360 drone, 2K stream"}
PICK_LEVELS = ("s0.15", "s0.45", "base", "w1.50", "g3.00")    # the extension (2026-11-23) added the two extremes,
#                                                         picked by the same rule


def city_id(seed, level):
    return f"scaling_city{seed}_{level}"


def city_record(seed, level):
    path = S.level_path(seed, level)
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    blocks = [np.reshape(b["kerb_xz"], (-1, 2)) if len(b["kerb_xz"]) >= 6 else np.zeros((0, 2)) for b in d["blocks"]]
    flags = [(1 if b.get("interior") else 0) | (2 if b.get("building", 0) < 0 else 0) for b in d["blocks"]]
    blds = [np.reshape(b["poly_xz"], (-1, 2)) for b in d["boxes"] if b.get("type") == "ConvexPrism"]
    a = d["layout"]["alpha_achieved"]
    cid = city_id(seed, level)
    note = (f"The trial city's design at level {level}: {a:.1%} of the area built"
            + (" (today's trial city)." if level == "base" else "."))
    return cid, PB.city_json(cid, list(map(float, d["layout"]["arena"])), blocks, blds, flags, note=note)


class Hook:
    """scaling.fly's tape hook: a playback.Tape on the simulation, with the swarm's headings and shown feeds from its
    feed latch (the pilot's view for one drone), and the clock offset (the swarm's settle)."""

    def __init__(self):
        self.tape, self.t_off, self.feeds = None, 0.0, None

    def __call__(self, sim, pilot, latch):
        self.t_off = float(sim.t)
        n = len(sim.P)
        if latch is not None:
            orig = latch.step

            def step(*a, **k):
                self.feeds = orig(*a, **k)
                return self.feeds
            latch.step = step
            heading = lambda: latch.yaw.copy()                                  # noqa: E731
            shown = lambda: (np.asarray(self.feeds.drones, int) if self.feeds is not None else np.zeros(0, int))  # noqa: E731
        else:
            heading = lambda: np.full(n, pilot.view)                            # noqa: E731
            shown = lambda: np.flatnonzero(sim.alive)                           # noqa: E731
        self.tape = PB.Tape(sim, DT, heading=heading, shown=shown, body=lambda: float(pilot.view))


def _same(a, b):
    def key(r):
        return (r["reason"], None if r["task_s"] is None else round(r["task_s"], 2),
                tuple((g["goal"], g["press"]) for g in r["goals"]))
    return key(a) == key(b)


def flight(cond, seed, level, k, opts, stored):
    """(flight JSON, ok) of session k flown in cond with a tape; ok if it re-flies as stored."""
    h = Hook()
    o = dict(opts, tape=h, keep_log=True)
    r = S.fly(cond, seed, level, k, o)
    ok = _same(r, stored)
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
    C = S.city(seed, level)
    spawn = np.array(C["L"].layout["spawn"], float)[[0, 2]]
    hd = float(C["L"].layout.get("spawn_yaw", 90.0))
    start = dict(t=round(off, 2), x=round(float(spawn[0] + S.V.LINE_M * math.sin(math.radians(hd))), 1),
                 z=round(float(spawn[1] + S.V.LINE_M * math.cos(math.radians(hd))), 1), heading=hd)
    bands = [dict(label="at a goal (zone entry to its press)", tone="good",
                  spans=[[round(g["zone"] + off, 1), round(g["press"] + off, 1)] for g in r["goals"]
                         if g["zone"] is not None and g["press"] is not None])]
    summ = dict(time_s=r["task_s"], reason=r["reason"], lost=r["lost"], contacts=r["contacts"],
                at=[g["at_s"] for g in r["goals"]], between=[g["between_s"] for g in r["goals"]])
    fid = f"scaling_{cond}_{level}_{k}"
    f = PB.flight_json(rec, id=fid, title=LABEL[cond], city=city_id(seed, level), cond=cond, source="replica",
                       source_label="the study's flight", summary=PB.rounded(summ), unit="session",
                       marks=dict(goals=goals, presses=presses, start=start), bands=bands,
                       span=300 if S.COND[cond]["swarm"] else 220)
    return f, ok


def _job(job):
    cond, seed, level, k, opts, stored = job
    try:
        f, ok = flight(cond, seed, level, k, opts, stored)
        return dict(cond=cond, level=level, k=k, f=f, ok=ok)
    except Exception as e:                            # noqa: BLE001
        return dict(cond=cond, level=level, k=k, error=repr(e), trace=traceback.format_exc()[-1500:])


def pick(run):
    """[(name, level, k, conds)] by the module docstring's rules, with each pick's task times."""
    rows = [r for r in S.read(run) if "error" not in r and r["city_seed"] == S.CITY_SEED]
    T = {}
    for r in rows:
        T.setdefault((r["level"], r["k"]), {})[r["cond"]] = r["task_s"]
        LOST[(r["cond"], r["level"], r["k"])] = (r["lost"], (r.get("loss_events") or {}).get("drone", 0))
    out = []
    for level in PICK_LEVELS:
        med = {}
        for c in S.MAIN_CONDS:
            v = [t[c] for (lv, _), t in T.items() if lv == level and t.get(c) is not None]
            med[c] = float(np.median(v)) if v else math.nan
        best, bk = math.inf, None
        for (lv, k), t in T.items():
            if lv != level or any(t.get(c) is None for c in S.MAIN_CONDS):
                continue
            s = sum(math.log(t[c] / med[c]) ** 2 for c in S.MAIN_CONDS)
            if s < best:
                best, bk = s, k
        if bk is not None:
            conds = list(S.MAIN_CONDS) + (["wrap", "single_i4"] if level == "base" else [])
            out.append((f"typical_{level}", level, bk, conds))
    worst = max((r for r in rows if S.COND[r["cond"]]["swarm"] and r["cond"] in S.MAIN_CONDS),
                key=lambda r: (r["lost"], -r["k"]), default=None)
    if worst is not None and worst["lost"] > 0:
        out.append(("lost", worst["level"], worst["k"], list(S.MAIN_CONDS)))
    return out, T


ABOUT = {
    "typical": "A typical session at this density: the goal draw whose four task times lie nearest their medians.",
    "lost": "The session where the swarm in the streets or through the blocks lost the most drones (the first such draw).",
}
LOST = {}


def lost_text(conds, level, k):
    """' Drones lost: ...' for the flights shown, from the stored rows (a colliding pair is two drones)."""
    bits = []
    for c in conds:
        n, pairs = LOST.get((c, level, k), (0, 0))
        if n:
            pl = "pairs" if pairs != 1 else "pair"
            bits.append(f"{LABEL[c]} {n}" + (f" ({pairs} colliding {pl})" if pairs else ""))
    return f" Drones lost: {', '.join(bits)}; none in the others." if bits else " No drone was lost."


def cmd(a):
    from citysim import parallel
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cities").mkdir(exist_ok=True)
    (OUT / "flights").mkdir(exist_ok=True)
    for lid in S.LEVEL_IDS:
        cid, city = city_record(S.CITY_SEED, lid)
        (OUT / "cities" / f"{cid}.json").write_text(json.dumps(city, separators=(",", ":")), encoding="utf-8")
    picks, T = pick(a.run)
    rows = {(r["cond"], r["level"], r["k"]): r for r in S.read(a.run)
            if "error" not in r and r["city_seed"] == S.CITY_SEED}
    jobs = []
    for name, level, k, conds in picks:
        for cond in conds:
            st = rows.get((cond, level, k))
            if st is not None:
                jobs.append((cond, S.CITY_SEED, level, k, {}, st))
    res = parallel.run_jobs(_job, jobs, "scaling replays", processes=a.jobs)
    bad = [r for r in res if "error" in r or not r["ok"]]
    for r in bad:
        print("[scaling_replays] NOT the stored flight:", r.get("cond"), r.get("level"), r.get("k"), r.get("error", ""),
              r.get("trace", "")[-600:])
    got = {(r["cond"], r["level"], r["k"]): r["f"] for r in res if "error" not in r and r["ok"]}
    groups = []
    for name, level, k, conds in picks:
        fl = []
        for cond in conds:
            f = got.get((cond, level, k))
            if f is None:
                continue
            (OUT / "flights" / f"{f['id']}.json").write_text(json.dumps(f, separators=(",", ":")), encoding="utf-8")
            fl.append(dict(id=f["id"], cond=cond, city=city_id(S.CITY_SEED, level), source="replica",
                           title=LABEL[cond]))
        if fl:
            times = ", ".join(f"{LABEL[c]} {T[(level, k)][c]:.0f} s" if T[(level, k)].get(c) is not None else
                              f"{LABEL[c]} not done" for c in conds)
            kind = name.split("_")[0]
            groups.append(dict(id=f"pick_{name}", title=f"{level}: {kind} (goal draw {k})", short=f"{level} {kind}",
                               kind="session", first="split", level=level, flights=fl,
                               about=ABOUT[kind] + f" Task times: {times}." + lost_text(conds, level, k)
                               + " Every condition faced the same goals and hats."))
    (OUT / "index.json").write_text(json.dumps(dict(groups=groups, picks=[list(p[:3]) for p in picks]), indent=1),
                                    encoding="utf-8")
    print(f"[scaling_replays] {len(got)} flights in {len(groups)} groups; {len(bad)} not kept")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="main")
    ap.add_argument("--jobs", type=int, default=16)
    cmd(ap.parse_args())


if __name__ == "__main__":
    main()
