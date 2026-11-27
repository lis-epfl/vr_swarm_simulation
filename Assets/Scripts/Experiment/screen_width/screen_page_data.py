"""Data for the screen-width page: curves (from the stored pickles), gap histograms, neighbour spacing and walker
distance at the goal (1 Hz), and three example moments with positions, buildings and walker-loop points."""
import os, sys, math, json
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
CAM_HALF = 37.2
RANGE = 80.0
EVERY = 10          # 1 Hz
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


def r1(x, k=1):
    return float(round(float(x), k))


# ---------------------------------------------------------------- curves from the stored pickles
G = pd.read_pickle(os.path.join(OUT, "screen_gaps.pkl"))
G = G[G.n >= 2].reset_index(drop=True)
R = pd.read_pickle(os.path.join(OUT, "screen_gaps_R.pkl"))
WK = pd.read_pickle(os.path.join(OUT, "screen_walkers.pkl"))
WS_R = [40, 44, 48, 52, 54, 56, 58, 60, 64, 68, 74]
WS_K = [40, 44, 48, 52, 56, 60, 64, 68, 74]

curves = {}
for ph in ("goal_wrapped", "goal_partial", "transit"):
    s = R[R.phase == ph]
    cnt = s.groupby("pid").size()
    keep = list(cnt[cnt >= 300].index)
    s = s[s.pid.isin(keep)]
    pm = s.groupby("pid").mean(numeric_only=True)
    out = dict(pilots=keep, W=WS_R)
    for m in ("brk", "brkx", "hid", "hid3_", "hidhead", "empty"):
        out[m] = [r1(100 * pm[m + str(W)].mean(), 2) for W in WS_R]
        out[m + "_pilot"] = {p: [r1(100 * pm.loc[p, m + str(W)], 2) for W in WS_R] for p in keep}
    curves[ph] = out
for ph in ("wrapped", "partial"):
    s = WK[WK.phase == ph]
    out = dict(W=WS_K)
    per = {}
    for pid, x in s.groupby("pid"):
        if len(x) < 60:
            continue
        per[pid] = dict(lost=[100 * x["lost%d" % W].sum() / max(x.seen.sum(), 1) for W in WS_K],
                        dup=[100 * x["dup%d" % W].sum() / max(x.seen.sum(), 1) for W in WS_K],
                        hat=[100 * x["hatlost%d" % W].sum() / max(x.hat_seen.sum(), 1) for W in WS_K],
                        n=len(x))
    out["pilots"] = list(per)
    for m in ("lost", "dup", "hat"):
        out[m] = [r1(np.mean([per[p][m][k] for p in per]), 2) for k in range(len(WS_K))]
        out[m + "_pilot"] = {p: [r1(v, 2) for v in per[p][m]] for p in per}
    out["samples"] = {p: per[p]["n"] for p in per}
    curves["walk_" + ph] = out

# gap histograms, pooled
hist = {}
edges = np.arange(0, 185, 5)
for ph in ("goal_wrapped", "goal_partial", "transit"):
    s = G[G.phase == ph]
    allg = np.concatenate(s.gaps.to_numpy())
    closed = np.concatenate([np.sort(x)[:-1] for x in s.gaps])
    def h(v):
        c, _ = np.histogram(np.minimum(v, 182.4), bins=edges)
        return [r1(100 * x / len(v), 2) for x in c]
    hist[ph] = dict(all=h(allg), closed=h(closed), edges=edges.tolist(), samples=int(len(s)),
                    n_median=float(s.n.median()),
                    q_all=[r1(x) for x in np.quantile(allg, [.1, .25, .5, .75, .9])],
                    q_closed=[r1(x) for x in np.quantile(closed, [.1, .25, .5, .75, .9])],
                    over_cam=r1(100 * (allg > 74.3).mean(), 2))

share = {}
gp = G[G.phase.str.startswith("goal")]
share["wrapped"] = r1(100 * (gp.bgap < 180).mean())
share["partial"] = r1(100 * ((gp.bgap >= 180) & (gp.bgap < 240)).mean())
share["per_pilot"] = {pid: dict(wrapped=r1(100 * (s.bgap < 180).mean()),
                                partial=r1(100 * ((s.bgap >= 180) & (s.bgap < 240)).mean()), samples=len(s))
                      for pid, s in gp.groupby("pid")}
share["n_shown_pilot"] = {pid: {ph: float(x) for ph, x in s.groupby("phase").n.median().items()}
                          for pid, s in G.groupby("pid")}


# ---------------------------------------------------------------- example moments
def pick(ph, n):
    s = G[(G.phase == ph) & (G.n == n) & (G.pid != "YUYU")]     # a typical pilot, not the one with the shield
    pooled = np.concatenate(G[G.phase == ph].gaps.to_numpy())
    Q = np.quantile(pooled, (np.arange(n) + 0.5) / n)
    sc = s.gaps.apply(lambda g: np.abs(np.sort(g) - Q).sum())
    row = s.loc[sc.idxmin()]
    return dict(run=row.run, t=float(row.t), phase=ph)


EX = {"goal_wrapped": pick("goal_wrapped", 8), "goal_partial": pick("goal_partial", 6), "transit": pick("transit", 6)}
print("examples", EX)


# ---------------------------------------------------------------- 1 Hz pass at the goals + examples
def main():
    folder, manifest, runs = analyse.load_test(ROOT, "internal_4")
    runs = [r for r in runs if r.condition == "Swarm"]
    pairs, wdist, examples = [], [], {}
    tc = math.tan(math.radians(CAM_HALF))
    for r in runs:
        boxes = analyse.load_city(r.city)[0]
        L = lay.load(lay.resolve(r.city))
        by_name = {b.get("name"): b for b in L.boxes}
        d = r.drones
        T = np.sort(d.t.unique())
        ids = np.sort(d.droneId.unique())
        piv = {c: d.pivot_table(index="t", columns="droneId", values=c).reindex(index=T, columns=ids).to_numpy()
               for c in ("gtX", "gtY", "gtZ", "yawDeg", "alive", "shown")}
        h = r.head.set_index("t").reindex(T, method="nearest")
        want = {ph: e for ph, e in EX.items() if e["run"] == r.stem}

        def snapshot(i, ph, polys=None, pts=None, centre=None, B=None):
            alive = piv["alive"][i] == 1
            sh = alive & (piv["shown"][i] == 1)
            cx, cz = np.nanmean(piv["gtX"][i][alive]), np.nanmean(piv["gtZ"][i][alive])
            near = []
            for b in L.boxes:
                if not blockcity.is_prism(b):
                    continue
                P = np.asarray(blockcity.building_poly(b), float)
                if np.hypot(*(P.mean(0) - [cx, cz])) < 110:
                    near.append([[r1(x - cx), r1(z - cz)] for x, z in P])
            dr = []
            for k in range(len(ids)):
                if not alive[k]:
                    continue
                dr.append(dict(x=r1(piv["gtX"][i][k] - cx, 2), z=r1(piv["gtZ"][i][k] - cz, 2),
                               yaw=r1(piv["yawDeg"][i][k] % 360, 2), shown=bool(sh[k])))
            ex = dict(phase=ph, run=r.stem, pid=r.pid, t=float(T[i]), headYaw=r1(h.headYaw.iloc[i]),
                      bodyYaw=r1(h.bodyYaw.iloc[i]), drones=dr, buildings=near)
            if centre is not None:
                ex["centre"] = [r1(centre[0] - cx), r1(centre[1] - cz)]
            if pts is not None:
                # per shown drone: loop points in its camera with a clear line (the analysis' own test)
                X, Y, Z, yaw = (piv[c][i][sh] for c in ("gtX", "gtY", "gtZ", "yawDeg"))
                dx, dz = pts[None, :, 0] - X[:, None], pts[None, :, 1] - Z[:, None]
                dist = np.hypot(dx, dz)
                off = wrap180(np.degrees(np.arctan2(dx, dz)) - yaw[:, None])
                cand = (dist <= RANGE) & (np.abs(off) <= CAM_HALF)
                incam = np.zeros_like(cand)
                a, b = np.nonzero(cand)
                if len(a):
                    p0 = np.c_[X[a], Y[a], Z[a]]
                    p1 = np.c_[pts[b, 0], np.full(len(b), HAT_Y), pts[b, 1]]
                    incam[a, b] = ~B.blocked(p0, p1)
                ex["points"] = [[r1(x - cx), r1(z - cz)] for x, z in pts]
                shown_idx = [k for k in range(len(ids)) if alive[k] and sh[k]]
                ex["incam"] = {}
                for j, k in enumerate(shown_idx):
                    ex["incam"][str(sum(1 for q in range(k) if alive[q]))] = \
                        [[int(p), r1(off[j, p], 2)] for p in np.flatnonzero(incam[j])]
            return ex

        for leg in analyse.goal_legs(r, 15.0):
            g, gi = leg["goal"], leg["gi"]
            polys = analyse.goal_ring_polys(r, g)
            pts, _ = discovery.polygon_loop_points(polys, step=3.0)
            cb = by_name.get(g.get("centreBox"))
            centre = poly_centroid(np.asarray(blockcity.building_poly(cb), float))
            near = [b for b in boxes if math.hypot(b[1][0] - centre[0], b[1][2] - centre[1]) < 200]
            B = Boxes(near)
            idx = np.flatnonzero((T >= leg["enter"]) & (T < leg["exit"]))
            for ph, e in want.items():
                if ph.startswith("goal"):
                    j = int(np.argmin(np.abs(T - e["t"])))
                    if abs(T[j] - e["t"]) < 1e-6 and leg["enter"] <= T[j] < leg["exit"]:
                        examples[ph] = snapshot(j, ph, pts=pts, centre=centre, B=B)
            for i in idx[::EVERY]:
                alive = piv["alive"][i] == 1
                sh = alive & (piv["shown"][i] == 1)
                if sh.sum() < 2:
                    continue
                bg = bearing_gap(centre, piv["gtX"][i][alive], piv["gtZ"][i][alive])
                phase = "wrapped" if bg < 180 else ("partial" if bg < 240 else "open")
                if phase == "open":
                    continue
                X, Y, Z, yaw = (piv[c][i][sh] for c in ("gtX", "gtY", "gtZ", "yawDeg"))
                o = np.argsort(yaw % 360)
                X, Y, Z, yaw = X[o], Y[o], Z[o], yaw[o] % 360
                gR = np.diff(np.append(yaw, yaw[0] + 360))
                Bd = np.hypot(np.roll(X, -1) - X, np.roll(Z, -1) - Z)
                for k in range(len(yaw)):
                    pairs.append((r.pid, phase, float(gR[k]), float(Bd[k]), bool(gR[k] == gR.max())))
                dx, dz = pts[None, :, 0] - X[:, None], pts[None, :, 1] - Z[:, None]
                dist = np.hypot(dx, dz)
                off = wrap180(np.degrees(np.arctan2(dx, dz)) - yaw[:, None])
                cand = (dist <= RANGE) & (np.abs(off) <= CAM_HALF)
                incam = np.zeros_like(cand)
                a, b = np.nonzero(cand)
                if len(a):
                    p0 = np.c_[X[a], Y[a], Z[a]]
                    p1 = np.c_[pts[b, 0], np.full(len(b), HAT_Y), pts[b, 1]]
                    incam[a, b] = ~B.blocked(p0, p1)
                dd = np.where(incam, dist, np.inf).min(0)
                for v in dd[np.isfinite(dd)]:
                    wdist.append((r.pid, phase, float(v)))
        if "transit" in want:
            e = want["transit"]
            j = int(np.argmin(np.abs(T - e["t"])))
            examples["transit"] = snapshot(j, "transit")
        print(r.stem, len(pairs), len(wdist), list(examples), flush=True)

    P = pd.DataFrame(pairs, columns=["pid", "phase", "gap", "B", "largest"])
    D = pd.DataFrame(wdist, columns=["pid", "phase", "dist"])
    spacing = {}
    for ph in ("wrapped", "partial"):
        s = P[(P.phase == ph) & ~P.largest]
        o = s[s.gap < 74.3]
        spacing[ph] = dict(B_q=[r1(x) for x in np.quantile(s.B, [.1, .25, .5, .75, .9])],
                           B_q_overlap=[r1(x) for x in np.quantile(o.B, [.1, .25, .5, .75, .9])],
                           pairs=int(len(s)))
        w = D[D.phase == ph].dist
        spacing[ph]["walker_q"] = [r1(x) for x in np.quantile(w, [.1, .25, .5, .75, .9])]
        c, e = np.histogram(np.minimum(w, 79.9), bins=np.arange(0, 82, 4))
        spacing[ph]["walker_hist"] = [r1(100 * x / len(w), 2) for x in c]
        spacing[ph]["walker_edges"] = e.tolist()
        # pairs as (gap, B) for the strip estimate in the page
        sub = s.sample(min(len(s), 1500), random_state=1)
        spacing[ph]["pairs_sample"] = [[r1(g), r1(b)] for g, b in zip(sub.gap, sub.B)]
    data = dict(curves=curves, hist=hist, share=share, spacing=spacing, examples=examples,
                ws_r=WS_R, ws_k=WS_K)
    with open(os.path.join(OUT, "screen_page_data.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(json.dumps(spacing["wrapped"]["B_q"]), json.dumps(spacing["wrapped"]["walker_q"]))
    print(json.dumps(spacing["partial"]["B_q"]), json.dumps(spacing["partial"]["walker_q"]))
    print(os.path.getsize(os.path.join(OUT, "screen_page_data.json")))


if __name__ == "__main__":
    main()
