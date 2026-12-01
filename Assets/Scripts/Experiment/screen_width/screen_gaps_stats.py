import os, sys, math
import numpy as np
import pandas as pd

# S15 Screen Width: outputs in <repo>/experiment_results/screen_width
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiment_results", "screen_width"))
os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle(os.path.join(OUT, "screen_gaps.pkl"))
df = df[df.n >= 2].reset_index(drop=True)
HEAD_HALF = 50.0          # half the head's horizontal view, deg (Quest Pro ~53)
CAM_HFOV = 74.3
Ws = np.array([40, 44, 48, 52, 54, 56, 58, 60, 64, 68, 74], float)
PHASES = ("goal_wrapped", "goal_partial", "goal_open", "transit")
MIN_SAMPLES = 300          # a pilot counts in a phase's pilot-weighted mean with at least 30 s of it


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def scale_of(W):
    return 2.25 * math.tan(math.radians(W / 2))


bins = np.arange(360) + 0.5
res = []
for row in df.itertuples():
    g = row.gaps
    a = np.sort(row.yaws % 360.0)
    n = len(g)
    gL = np.roll(g, 1)
    big = g.max()
    head = (row.headYaw - 90.0) % 360.0          # the head looks at the screen of drone yaw headYaw - 90
    in_head = np.abs(wrap180(a - head)) <= HEAD_HALF
    head_bins = np.abs(wrap180(bins - head)) <= HEAD_HALF
    d = np.abs(wrap180(bins[None, :] - a[:, None])).min(axis=0)
    out = dict(phase=row.phase, pid=row.pid, run=row.run, n=n, maxgap=big, bgap=row.bgap)
    for W in Ws:
        k = f"{W:.0f}"
        vis = np.minimum(W, gL) / 2 + np.minimum(W, g) / 2
        hid = 1 - vis / W
        out["brk" + k] = (g > W).sum() / n
        out["brkx" + k] = ((g > W).sum() - (big > W)) / max(n - 1, 1)
        out["hid" + k] = hid.mean()
        out["hid3_" + k] = (hid > 1 / 3).mean()
        out["hidhead" + k] = hid[in_head].mean() if in_head.any() else np.nan
        out["empty" + k] = (d[head_bins] > W / 2).mean()
    res.append(out)
R = pd.DataFrame(res)
R.to_pickle(os.path.join(OUT, "screen_gaps_R.pkl"))

print("== how well the goal building is surrounded, in the goal phase (largest bearing gap of the drones round it) ==")
gp = df[df.phase.str.startswith("goal")]
print("bearing gap quantiles q10/25/50/75/90:", np.round(np.quantile(gp.bgap, [.1, .25, .5, .75, .9]), 0))
print("share of goal time: wrapped (<180) {:.0%}, partial (180-240) {:.0%}, other {:.0%}".format(
    (gp.bgap < 180).mean(), ((gp.bgap >= 180) & (gp.bgap < 240)).mean(), (gp.bgap >= 240).mean()))
for pid, s in gp.groupby("pid"):
    print(f"  {pid}: goal samples {len(s):5d}  wrapped {(s.bgap < 180).mean():.0%}  partial "
          f"{((s.bgap >= 180) & (s.bgap < 240)).mean():.0%}")

print("\n== neighbour gaps between screen centres (deg), pooled ==")
for ph in PHASES:
    s = df[df.phase == ph]
    G = np.concatenate(s.gaps.to_numpy())
    G_nomax = np.concatenate([np.sort(x)[:-1] for x in s.gaps])
    print(f"{ph:13s} samples {len(s):6d}  shown n median {s.n.median():.0f} (IQR {s.n.quantile(.25):.0f}-"
          f"{s.n.quantile(.75):.0f})  gaps q10/25/50/75/90 {np.round(np.quantile(G, [.1,.25,.5,.75,.9]),0)}  "
          f"without largest q50/75/90 {np.round(np.quantile(G_nomax, [.5,.75,.9]),0)}  largest q50 "
          f"{np.median(s.gaps.apply(np.max)):.0f}  pairs > 74.3: {(G > CAM_HFOV).mean():.1%}")

cols = [("brk", "breaks/pair"), ("brkx", "breaks/pair excl. largest"), ("hid", "screen hidden"),
        ("hid3_", "screens >1/3 hidden"), ("hidhead", "hidden, head view"), ("empty", "head view empty")]
print("\n== by screen width W: each pilot weighted equally (pilots with >= 30 s of the phase) ==")
for ph in PHASES:
    s = R[R.phase == ph]
    keep = s.groupby("pid").size()
    keep = keep[keep >= MIN_SAMPLES].index
    s = s[s.pid.isin(keep)]
    pm = s.groupby("pid").mean(numeric_only=True)
    print(f"\n{ph}  ({len(s)} samples, pilots {', '.join(keep)})")
    print(" W  scale  " + "  ".join(f"{c[1]:>12s}" for c in cols) + "   (min-max over pilots: breaks excl. / hidden)")
    for W in Ws:
        k = f"{W:.0f}"
        vals = [pm[c[0] + k].mean() for c in cols]
        print(f"{W:3.0f}  {scale_of(W):4.2f}  " + "  ".join(f"{v:12.1%}" for v in vals) +
              f"   {pm['brkx'+k].min():.0%}-{pm['brkx'+k].max():.0%} / {pm['hid'+k].min():.0%}-{pm['hid'+k].max():.0%}")
