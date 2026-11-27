import os
import numpy as np
import pandas as pd

# S15 Screen Width: outputs in <repo>/experiment_results/screen_width
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiment_results", "screen_width"))
os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle(os.path.join(OUT, "screen_gaps.pkl"))
df = df[df.n >= 2].reset_index(drop=True)
R = pd.read_pickle(os.path.join(OUT, "screen_gaps_R.pkl"))


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


print("== shown screens per pilot and phase (median) ==")
print(df.groupby(["pid", "phase"]).n.median().unstack())
print("\n== wrapped, per pilot: breaks excl. largest / hidden ==")
w = R[R.phase == "goal_wrapped"]
for pid, s in w.groupby("pid"):
    if len(s) < 300:
        continue
    print(pid, "  ".join(f"W{W}: {s['brkx'+str(W)].mean():.0%}/{s['hid'+str(W)].mean():.0%}" for W in (48, 52, 56, 60, 64)))

print("\n== even spacing in heading order: how far each screen would move from its drone's heading ==")
for ph in ("goal_wrapped", "goal_partial", "transit"):
    s = df[df.phase == ph]
    sh = []
    for yaws in s.yaws:
        a = np.sort(yaws % 360.0)
        n = len(a)
        base = a - np.arange(n) * 360.0 / n
        c = np.degrees(np.angle(np.exp(1j * np.radians(base)).mean()))
        sh.append(np.abs(wrap180(base - c)))
    sh = np.concatenate(sh)
    print(f"{ph:13s} |shift| median {np.median(sh):.1f}  p75 {np.quantile(sh, .75):.1f}  p90 {np.quantile(sh, .9):.1f}")
