"""S14 Hat Search Strategies: the page's Cities tab data (lessons 30-31).

    python -B -m citysim.hatsearch_replays [--jobs 16]
    -> experiment_results/hat_search/replay/ (cities/, flights/, index.json)

The city is the trial city. The flights are main-stage trials re-flown here with a tape (and the hat-wearer's track)
and kept only if the re-flight's expected time to the press equals the stored row's. The picks follow rules fixed
before the main stage was read (docs/hat_search/README.md):

  typical   the main-stage trial (site, draw) whose E[T] for the three conditions' final strategies lie nearest their
            medians (the least sum of squared log deviations)
  slow      the trial nearest the 90th percentile of that sum of log E[T]: a goal where every system took long
In each, every condition flies its final strategy, its baseline (S13's) and internal_4's way (S12's). The press is
marked where the chance of having recognised the hat reaches one half (the median of the exact expectation).

When the refinement replaced a main winner (final.json), the main stage never flew the final strategy, so the picks
come from the refinement's trials (`--stage auto`, the default), where every condition's final was flown. There the
finals are checked against their stored rows as above; S13's and internal_4's ways, which the refinement did not fly,
are flown on the same draw for the page and say so.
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

from citysim import hatsearch as H  # noqa: E402
from citysim import playback as PB  # noqa: E402
from citysim import scaling as SC  # noqa: E402

OUT = H.OUT / "replay"
DT = 0.2
CITY_ID = "hatsearch_trialcity"
CLABEL = {"single": "One drone", "sphere": "360 drone", "swarm": "Swarm"}


def label(cond, strat):
    from citysim.hatsearch_results import strat_name
    return f"{CLABEL[cond]}: {strat_name(cond, strat)}"


def city_record():
    path = SC.level_path(H.CITY_SEED, "base")
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    blocks = [np.reshape(b["kerb_xz"], (-1, 2)) if len(b["kerb_xz"]) >= 6 else np.zeros((0, 2)) for b in d["blocks"]]
    flags = [(1 if b.get("interior") else 0) | (2 if b.get("building", 0) < 0 else 0) for b in d["blocks"]]
    blds = [np.reshape(b["poly_xz"], (-1, 2)) for b in d["boxes"] if b.get("type") == "ConvexPrism"]
    note = ("The trial city (BlockShapedPatchCityWorld / ScenicPatchCityWorld's layout). Each of the 175 goal sites is "
            "a building with nobody round it and the ring of buildings across the streets from it.")
    return PB.city_json(CITY_ID, list(map(float, d["layout"]["arena"])), blocks, blds, flags, note=note)


class Hook:
    def __init__(self):
        self.tape, self.feeds = None, None

    def __call__(self, sim, pilot, latch):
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


def flight(cond, strat, k, j, stored):
    """(flight JSON, ok): trial (cond, strat, site k, draw j) re-flown with a tape; ok if E[T] is as stored."""
    h = Hook()
    r = H.fly(cond, strat, k, j, dict(tape=h))
    ok = None if stored is None else abs(r["res"]["press"]["et"] - stored["res"]["press"]["et"]) < 1e-6
    rec = h.tape.record()
    t0 = float(rec["t"][0])
    off = H.SETTLE_S if cond == "swarm" else 0.0          # the clock starts after the swarm's settle
    g = H.site(k)
    hat, (p_arr, h_arr), _ = H.draw(k, j)
    ts = np.asarray(rec["t"], float)
    hp = np.array([H.hat_pos(hat, max(t - off, 0.0)) for t in ts])
    walkers = [dict(xz=[int(round(v * 10)) for v in hp.ravel()], t0=round(float(ts[0]), 3), dt=round(float(rec["dt"]), 4),
                    label="the hat")]
    med = r["res"]["press"]["med"]
    found = None if med is None else round(med + off, 2)
    goals = [dict(x=round(float(g["centre"][0]), 1), z=round(float(g["centre"][1]), 1), shape="disc",
                  half=round(g["patch"], 1), zone=H.V.ZONE_EXTRA_M, label="the goal", found=found)]
    presses = []
    if found is not None:
        i = int(np.argmin(np.abs(ts - found)))
        P = rec["P"][i][rec["alive"][i]]
        c = P.mean(0) if len(P) else p_arr
        presses.append(dict(t=found, x=round(float(c[0]), 1), z=round(float(c[1]), 1), outcome="correct",
                            label="even odds the hat has been recognised"))
    bands = [dict(label="searching the goal (the clock running)", tone="good", spans=[[round(off, 1), round(float(ts[-1]), 1)]])]
    p = r["res"]["press"]
    summ = dict(expected_s=p["et"], median_s=p["med"], p60=p["p60"], lost=r["lost"], contacts=r["contacts"],
                speed=r["speed"])
    fid = f"hs_{cond}_{strat.replace('@', '_').replace('=', '').replace(',', '_')}_{k}_{j}"
    f = PB.flight_json(rec, id=fid, title=label(cond, strat), city=CITY_ID, cond=cond, source="replica",
                       source_label="the study's flight", summary=PB.rounded(summ), unit="trial",
                       marks=dict(goals=goals, presses=presses, walkers=walkers), bands=bands,
                       span=160 if cond == "swarm" else 130)
    return f, ok


def _job(job):
    cond, strat, k, j, stored = job
    try:
        f, ok = flight(cond, strat, k, j, stored)
        return dict(cond=cond, strat=strat, k=k, j=j, f=f, ok=ok, et=f["summary"]["expected_s"])
    except Exception as e:                            # noqa: BLE001
        return dict(cond=cond, strat=strat, k=k, j=j, error=repr(e), trace=traceback.format_exc()[-1500:])


def _write(path, text):
    """Replace a file by deleting it first: overwriting one in place fails on this machine's synced Documents folder
    now and then (Errno 22), while a fresh file never has."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    path.write_text(text, encoding="utf-8")


def final_strategies():
    """Per condition: (final, baseline, people's way), the final being refine.json's pick if the refine stage ran."""
    p = H.OUT / "final.json"
    with open(p, encoding="utf-8") as f:
        fin = json.load(f)
    return {c: [fin[c]["final"], H.BASELINE[c], H.PEOPLE[c]] for c in H.CONDITIONS}


def pick(stage, fin):
    rows = [r for r in H.read(stage)]
    E = {}
    for r in rows:
        E.setdefault((r["site"], r["draw"]), {})[(r["cond"], r["strat"])] = r
    keyset = [(c, fin[c][0]) for c in H.CONDITIONS]
    full = {t: v for t, v in E.items() if all(k in v for k in keyset)}
    if not full:
        return [], {}
    med = {k: float(np.median([math.log(v[k]["res"]["press"]["et"]) for v in full.values()])) for k in keyset}
    dev = {t: sum((math.log(v[k]["res"]["press"]["et"]) - med[k]) ** 2 for k in keyset) for t, v in full.items()}
    tot = {t: sum(math.log(v[k]["res"]["press"]["et"]) for k in keyset) for t, v in full.items()}
    typical = min(dev, key=dev.get)
    q90 = float(np.percentile(list(tot.values()), 90))
    slow = min(tot, key=lambda t: abs(tot[t] - q90))
    return [("typical", typical), ("slow", slow)], E


ROLE = ("the study's pick", "S13's way", "internal_4's way")

ABOUT = {"typical": "A typical trial: the goal and hat draw where the three conditions' final strategies each took close "
                    "to their median time.",
         "slow": "A slow trial: the draw nearest the 90th percentile of the three final strategies' summed (log) times, "
                 "a goal where every system took long."}


def cmd(a):
    from citysim import parallel
    stage = a.stage
    if stage == "auto":
        with open(H.OUT / "final.json", encoding="utf-8") as f:
            fj = json.load(f)
        stage = "refine" if any(fj[c]["final"] != fj[c]["main_winner"] for c in H.CONDITIONS) else "main"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cities").mkdir(exist_ok=True)
    (OUT / "flights").mkdir(exist_ok=True)
    _write(OUT / "cities" / f"{CITY_ID}.json", json.dumps(city_record(), separators=(",", ":")))
    fin = final_strategies()
    picks, E = pick(stage, fin)
    jobs = []
    for name, (k, j) in picks:
        for c in H.CONDITIONS:
            for s in fin[c]:
                jobs.append((c, s, k, j, E[(k, j)].get((c, s))))
    res = parallel.run_jobs(_job, jobs, "hatsearch replays", processes=a.jobs)
    bad = [r for r in res if "error" in r or r["ok"] is False]
    for r in bad:
        print("[hatsearch_replays] NOT the stored flight:", r.get("cond"), r.get("strat"), r.get("k"), r.get("j"),
              r.get("error", ""), r.get("trace", "")[-600:])
    got = {(r["cond"], r["strat"], r["k"], r["j"]): r for r in res if "error" not in r and r["ok"] is not False}
    ET = {key: r["et"] for key, r in got.items()}
    got = {key: r["f"] for key, r in got.items()}
    groups = []
    for name, (k, j) in picks:
        fl = []
        for c in H.CONDITIONS:
            for s in fin[c]:
                f = got.get((c, s, k, j))
                if f is None:
                    continue
                _write(OUT / "flights" / f"{f['id']}.json", json.dumps(f, separators=(",", ":")))
                role = ROLE[fin[c].index(s)]
                et = ET[(c, s, k, j)]
                stored = (c, s) in E[(k, j)]
                fl.append(dict(id=f["id"], cond=c, city=CITY_ID, source="replica", title=f"{CLABEL[c]}: {role}",
                               about=f"{label(c, s)}. Expected time to the press {et:.0f} s."
                                     + ("" if stored else " Flown on this draw for the page (the refinement did not "
                                                          "fly this strategy).")))
        times = "; ".join(f"{label(c, s)} {ET[(c, s, k, j)]:.0f} s"
                          for c in H.CONDITIONS for s in fin[c] if (c, s, k, j) in ET)
        groups.append(dict(id=f"pick_{name}", title=f"{name} trial: goal site {k}, draw {j}", short=name, kind="runs",
                           first=fl[0]["id"] if fl else None, flights=fl,
                           about=ABOUT[name] + f" Expected times to the press: {times}. Every flight faces the same hat "
                                               "and arrives from the same street."))
    _write(OUT / "index.json", json.dumps(dict(groups=groups, picks=[[n, k, j] for n, (k, j) in picks],
                                                    stage=stage), indent=1))
    print(f"[hatsearch_replays] {len(got)} flights in {len(groups)} groups; {len(bad)} not kept")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="auto", help="main, refine, or auto (refine if a refinement won)")
    ap.add_argument("--jobs", type=int, default=18)
    cmd(ap.parse_args())


if __name__ == "__main__":
    main()
