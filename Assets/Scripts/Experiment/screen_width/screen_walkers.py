"""At the goal: which walker-loop points (and the hat) that a shown camera sees are on a visible screen part, for each
screen width W. Overlapping flat screens are each visible up to the bisector with their neighbour, so screen i shows
the camera angles [-thL, +thR], th = atan(tan(min(W, g)/2) / tan(W/2) * tan(CAM_HALF)). Horizontal only; line of
sight through the layout's prisms; range 80 m (the recorder's identify range)."""
import os, sys, math
import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP)
import analyse
from citysim import discovery, blockcity, layout as lay
from citysim.los import Boxes

ROOT = os.path.expandvars(r"%USERPROFILE%\AppData\LocalLow\UAVS@BERKELEY\DroneSim\experiment")
# S15 Screen Width: outputs in <repo>/experiment_results/screen_width
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiment_results", "screen_width"))
os.makedirs(OUT, exist_ok=True)
Ws = np.array([40, 44, 48, 52, 56, 60, 64, 68, 74], float)
CAM_HALF = 37.2
RANGE = 80.0
EVERY = 5          # 2 Hz
HAT_Y = 1.85


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def poly_centroid(P):
    x, z = P[:, 0], P[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    c = x * z1 - x1 * z
    A = c.sum() / 2
    return np.array([((x + x1) * c).sum() / (6 * A), ((z + z1) * c).sum() / (6 * A)])


def bearing_gap(c, X, Z):
    if len(X) < 3:
        return 360.0
    ang = np.sort(np.degrees(np.arctan2(Z - c[1], X - c[0])))
    return float(np.diff(np.append(ang, ang[0] + 360)).max())


def main():
    folder, manifest, runs = analyse.load_test(ROOT, "internal_4")
    runs = [r for r in runs if r.condition == "Swarm"]
    rows = []
    for r in runs:
        boxes = analyse.load_city(r.city)[0]
        L = lay.load(lay.resolve(r.city))
        by_name = {b.get("name"): b for b in L.boxes}
        d = r.drones
        T = np.sort(d.t.unique())
        ids = np.sort(d.droneId.unique())
        piv = {c: d.pivot_table(index="t", columns="droneId", values=c).reindex(index=T, columns=ids).to_numpy()
               for c in ("gtX", "gtY", "gtZ", "yawDeg", "alive", "shown")}
        wk = r.walkers
        for leg in analyse.goal_legs(r, 15.0):
            g, gi = leg["goal"], leg["gi"]
            polys = analyse.goal_ring_polys(r, g)
            pts, _ = discovery.polygon_loop_points(polys, step=3.0)
            cb = by_name.get(g.get("centreBox"))
            centre = poly_centroid(np.asarray(blockcity.building_poly(cb), float))
            near = [b for b in boxes if math.hypot(b[1][0] - centre[0], b[1][2] - centre[1]) < 200]
            B = Boxes(near)
            hw = wk[wk.goalIndex == gi]
            ht, hx, hz = hw.t.to_numpy(), hw.hatX.to_numpy(), hw.hatZ.to_numpy()
            idx = np.flatnonzero((T >= leg["enter"]) & (T < leg["exit"]))[::EVERY]
            for i in idx:
                alive = piv["alive"][i] == 1
                sh = alive & (piv["shown"][i] == 1)
                if sh.sum() < 2:
                    continue
                bg = bearing_gap(centre, piv["gtX"][i][alive], piv["gtZ"][i][alive])
                phase = "wrapped" if bg < 180 else ("partial" if bg < 240 else "open")
                X, Y, Z, yaw = (piv[c][i][sh] for c in ("gtX", "gtY", "gtZ", "yawDeg"))
                order = np.argsort(yaw % 360)
                X, Y, Z, yaw = X[order], Y[order], Z[order], yaw[order] % 360
                gR = np.diff(np.append(yaw, yaw[0] + 360))
                gL = np.roll(gR, 1)
                k = int(np.argmin(np.abs(ht - T[i])))
                P = np.vstack([pts, [hx[k], hz[k]]])                       # last point: the hat
                dx, dz = P[None, :, 0] - X[:, None], P[None, :, 1] - Z[:, None]
                dist = np.hypot(dx, dz)
                off = wrap180(np.degrees(np.arctan2(dx, dz)) - yaw[:, None])
                cand = (dist <= RANGE) & (np.abs(off) <= CAM_HALF)
                incam = np.zeros_like(cand)
                a, b = np.nonzero(cand)
                if len(a):
                    p0 = np.c_[X[a], Y[a], Z[a]]
                    p1 = np.c_[P[b, 0], np.full(len(b), HAT_Y), P[b, 1]]
                    incam[a, b] = ~B.blocked(p0, p1)
                anycam = incam.any(0)
                out = dict(run=r.stem, pid=r.pid, t=T[i], gi=gi, phase=phase, n=int(sh.sum()),
                           seen=int(anycam[:-1].sum()), hat_seen=bool(anycam[-1]))
                tc = math.tan(math.radians(CAM_HALF))
                for W in Ws:
                    tw = math.tan(math.radians(W / 2))
                    thL = np.degrees(np.arctan(np.tan(np.radians(np.minimum(W, gL) / 2)) / tw * tc))
                    thR = np.degrees(np.arctan(np.tan(np.radians(np.minimum(W, gR) / 2)) / tw * tc))
                    onscr = incam & (off >= -thL[:, None]) & (off <= thR[:, None])
                    ns = onscr.sum(0)
                    kk = f"{W:.0f}"
                    out["lost" + kk] = int((anycam & (ns == 0))[:-1].sum())
                    out["dup" + kk] = int((ns >= 2)[:-1].sum())
                    out["hatlost" + kk] = bool(anycam[-1] and ns[-1] == 0)
                rows.append(out)
        print(r.stem, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(OUT, "screen_walkers.pkl"))


if __name__ == "__main__":
    main()
