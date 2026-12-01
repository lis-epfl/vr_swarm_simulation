import os, math
import numpy as np
import pandas as pd

# S15 Screen Width: outputs in <repo>/experiment_results/screen_width
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiment_results", "screen_width"))
os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle(os.path.join(OUT, "screen_walkers.pkl"))
Ws = [40, 44, 48, 52, 56, 60, 64, 68, 74]


def scale_of(W):
    return 2.25 * math.tan(math.radians(W / 2))


print("samples (2 Hz) by phase and pilot:")
print(df.groupby(["pid", "phase"]).size().unstack().fillna(0).astype(int))
for ph in ("wrapped", "partial", "open", "all"):
    s = df if ph == "all" else df[df.phase == ph]
    print(f"\n== {ph}: walker-loop points a shown camera sees (range 80 m, clear line) ==")
    print(" W  scale | lost: on no visible screen part | on 2+ screens | hat lost (of samples with the hat in a camera)"
          " | lost per pilot min-max")
    for W in Ws:
        k = str(W)
        per = s.groupby("pid").apply(lambda x: pd.Series(dict(
            lost=x["lost" + k].sum() / max(x.seen.sum(), 1), dup=x["dup" + k].sum() / max(x.seen.sum(), 1),
            hat=x["hatlost" + k].sum() / max(x.hat_seen.sum(), 1), n=len(x))))
        per = per[per.n >= 60]                    # >= 30 s of the phase
        print(f"{W:3d}  {scale_of(W):4.2f} |   {per.lost.mean():6.1%}   |   {per.dup.mean():6.1%}   |   "
              f"{per.hat.mean():6.1%}   | {per.lost.min():.0%}-{per.lost.max():.0%}  ({len(per)} pilots)")
