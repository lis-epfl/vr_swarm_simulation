"""S13 Density Scaling: the tilted-gimbal check (a diagnostic added after the extension's interim numbers were read).

    python -B -m citysim.scaling_tilt [--n 30] [--procs 30]     -> experiment_results/scaling_study/tilt/runs.jsonl

Every session flies at internal_4's median altitude and gimbal pitch for its phase (views.BAND): the swarm at 9.9 m and
-1.7 deg between goals and 7.2 m and -7.2 deg at a goal, one drone at 6.7 m and 0 deg, then 6.6 m and -4.3 deg. With a
46 deg vertical field of view, a hat 1.8 m up is below the bottom of the frame when it is nearer than ~17.5 m
horizontally (the swarm between goals), ~11.5 m (one drone between goals) or ~9 m (either at a goal). Once the facades
close in to 12-18 m, the walkers in the pilot's own street and across it are inside those distances. The check flies the
same sessions (main's goal draws k 2000..) with the gimbal tilted down, -10 deg between goals and -20 deg at a goal for
one drone and the swarm (the frame's bottom then reaches ~12.5 m, ~7.5 m and ~5-6 m), everything else as in `main`,
and compares each phase with main's rows of the same sessions. The 360 drone has no gimbal and is not flown.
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
import time  # noqa: E402
import traceback  # noqa: E402

from citysim import scaling as S  # noqa: E402
from citysim import views as V  # noqa: E402

NAME = "tilt"
TILT = {"between": -10.0, "goal": -20.0}
CONDS = ("single", "street", "split")
LEVELS = ("base", "w0.00", "g3.00")
_BAND0 = copy.deepcopy(V.BAND)


def tilted_band():
    b = copy.deepcopy(_BAND0)
    for k in ("swarm", "single"):
        for ph, pitch in TILT.items():
            b[k][ph] = (b[k][ph][0], pitch)
    return b


def run_job(j):
    try:
        V.BAND.clear()
        V.BAND.update(tilted_band())
        r = S.fly(j["cond"], j["city_seed"], j["level"], j["k"], {})
        r["variant"] = NAME
        r["job_id"] = S.job_id(j)
        r["band"] = V.BAND[S.COND[j["cond"]]["band"]]
        return r
    except Exception as e:                       # noqa: BLE001
        return dict(job_id=S.job_id(j), cond=j["cond"], city_seed=j["city_seed"], level=j["level"], k=j["k"],
                    variant=NAME, error=repr(e), trace=traceback.format_exc()[-2000:])


def main():
    from citysim.parallel import run_jobs
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    jobs = S.jobs_for(CONDS, LEVELS, range(S.K_MAIN, S.K_MAIN + a.n), (S.CITY_SEED,), NAME)
    d = S.OUT / NAME
    d.mkdir(parents=True, exist_ok=True)
    path = d / "runs.jsonl"
    done = S._done(path)
    todo = [j for j in jobs if S.job_id(j) not in done]
    print(f"[scaling_tilt] {len(todo)} of {len(jobs)} sessions to fly", flush=True)
    t0 = time.time()

    def progress(n, total, r):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if n % 25 == 0 or n == total:
            print(f"[scaling_tilt] {n}/{total} ({time.time() - t0:.0f} s)", flush=True)

    run_jobs(run_job, todo, label=NAME, processes=a.procs, stall_s=900.0, retries=4, progress=progress)


if __name__ == "__main__":
    main()
