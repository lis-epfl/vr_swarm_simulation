"""Patch the gap histograms (put gaps over 180 deg in the last bin) and inline the data into the page."""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "experiment_results", "screen_width"))
d = json.load(open(os.path.join(SP, "screen_page_data.json")))
G = pd.read_pickle(os.path.join(SP, "screen_gaps.pkl"))
G = G[G.n >= 2]
edges = np.arange(0, 185, 5)
for ph in ("goal_wrapped", "goal_partial", "transit"):
    s = G[G.phase == ph]
    allg = np.concatenate(s.gaps.to_numpy())
    closed = np.concatenate([np.sort(x)[:-1] for x in s.gaps])
    for key, v in (("all", allg), ("closed", closed)):
        c, _ = np.histogram(np.minimum(v, 179.99), bins=edges)
        d["hist"][ph][key] = [round(100 * x / len(v), 3) for x in c]
        assert abs(sum(d["hist"][ph][key]) - 100) < 0.05
tpl = open(os.path.join(HERE, "screen_width.tpl.html"), encoding="utf-8").read()
out = tpl.replace("/*DATA*/", json.dumps(d, separators=(",", ":")))
open(os.path.join(SP, "screen_width.html"), "w", encoding="utf-8").write(out)
print(len(out))
