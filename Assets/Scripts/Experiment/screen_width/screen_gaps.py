"""Neighbour gaps between the OUTER_CIRCLE screens in internal_4's swarm runs, by phase.

Each shown screen sits on the ring at its drone's yaw (ScreenSpawn.UpdateOuterCircleScreen), so the gap between two
neighbour screens' centres is the gap between their drones' yaws. All screens are flat quads at one radius, so where two
overlap each is visible up to the bisector: screen i shows min(W/2, gL/2) + min(W/2, gR/2) of its width W.
"""
import os, sys, json, math
import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP)
import analyse
from citysim import blockcity, layout as lay

ROOT = os.path.expandvars(r"%USERPROFILE%\AppData\LocalLow\UAVS@BERKELEY\DroneSim\experiment")
# S15 Screen Width: outputs in <repo>/experiment_results/screen_width
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiment_results", "screen_width"))
os.makedirs(OUT, exist_ok=True)
ZONE = 15.0


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def poly_centroid(P):
    x, z = P[:, 0], P[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    c = x * z1 - x1 * z
    A = c.sum() / 2
    return np.array([((x + x1) * c).sum() / (6 * A), ((z + z1) * c).sum() / (6 * A)])


def bearing_gap(cx, cz, X, Z, alive):
    """The largest bearing gap among the alive drones round the building centre (S11: wrapped while under 180)."""
    ok = alive
    if ok.sum() < 3:
        return 360.0
    ang = np.sort(np.degrees(np.arctan2(Z[ok] - cz, X[ok] - cx)))
    gaps = np.diff(np.append(ang, ang[0] + 360))
    return float(gaps.max())


def main():
    folder, manifest, runs = analyse.load_test(ROOT, "internal_4")
    runs = [r for r in runs if r.condition == "Swarm"]
    rows = []      # one per sample: phase, n shown, sorted gaps, head offsets
    for r in runs:
        L = lay.load(lay.resolve(r.city))
        by_name = {b.get("name"): b for b in L.boxes}
        legs = analyse.goal_legs(r, ZONE)
        d = r.drones
        T = np.sort(d.t.unique())
        ids = np.sort(d.droneId.unique())
        piv = {c: d.pivot_table(index="t", columns="droneId", values=c).reindex(index=T, columns=ids).to_numpy()
               for c in ("gtX", "gtZ", "yawDeg", "alive", "shown", "hull")}
        h = r.head.set_index("t").reindex(T, method="nearest")
        headYaw, bodyYaw = h.headYaw.to_numpy(), h.bodyYaw.to_numpy()
        start = r.start if r.start is not None else T[0]
        phase = np.full(len(T), "", dtype=object)
        gi_of = np.full(len(T), -1)
        phase[T >= start] = "transit"
        for leg in legs:
            m = (T >= leg["enter"]) & (T < leg["exit"])
            phase[m] = "goal"
            gi_of[m] = leg["gi"]
        # after the last answer: nothing to analyse
        last = max((leg["exit"] for leg in legs), default=T[-1])
        phase[T >= last] = ""
        centres = {}
        for k, g in enumerate(r.goals):
            b = by_name.get(g.get("centreBox"))
            centres[k] = poly_centroid(np.asarray(blockcity.building_poly(b), float)) if b is not None else \
                np.array([g["goalX"], g["goalZ"]])
        for i, t in enumerate(T):
            if not phase[i]:
                continue
            alive = piv["alive"][i] == 1
            shown = (piv["shown"][i] == 1) & alive
            yaw = piv["yawDeg"][i][shown]
            n = len(yaw)
            sub = phase[i]
            bgap, cdist = np.nan, np.nan
            if sub == "goal":
                c = centres[gi_of[i]]
                bgap = bearing_gap(c[0], c[1], piv["gtX"][i], piv["gtZ"][i], alive)
                cdist = float(np.hypot(np.nanmean(piv["gtX"][i][alive]) - c[0], np.nanmean(piv["gtZ"][i][alive]) - c[1]))
                sub = "goal_wrapped" if bgap < 180 else ("goal_partial" if bgap < 240 else "goal_open")
            if n >= 2:
                a = np.sort(yaw % 360.0)
                gaps = np.diff(np.append(a, a[0] + 360.0))
            else:
                gaps = np.array([])
            rows.append(dict(run=r.stem, pid=r.pid, t=t, phase=sub, n=n, bgap=bgap, cdist=cdist, nalive=int(alive.sum()),
                             nhull=int(((piv["hull"][i] == 1) & alive).sum()), gaps=gaps, yaws=yaw,
                             headYaw=headYaw[i], bodyYaw=bodyYaw[i], screenScale=r.session.get("screenScale")))
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(OUT, "screen_gaps.pkl"))
    print(df.groupby("phase").agg(samples=("n", "size"), n_shown=("n", "mean"), n_alive=("nalive", "mean"),
                                  n_hull=("nhull", "mean")))
    print(df.groupby(["pid", "phase"]).size().unstack())


if __name__ == "__main__":
    main()
