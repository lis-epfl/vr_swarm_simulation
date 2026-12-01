"""S13 Density Scaling: the results page, citysim/scaling_results.html filled with the study's data.

    python -B -m citysim.scaling_results
    -> experiment_results/scaling_study/scaling_results.html (everything inlined), scaling_results_bare.html (the page
       alone, for publishing with scaling_results_files.json's replay files beside it)

Reads the runs under experiment_results/scaling_study (main, held, walk, start, calib) through scaling_stats, rule.json,
and the replay index (scaling_replays). Every number on the page is computed here; the prose that interprets them is
scaling_reading.READING, written after the runs were read, and the verdicts follow rule.json, written before.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from citysim import scaling as S  # noqa: E402
from citysim import scaling_stats as ST  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "scaling_results.html"
S4_TEMPLATE = HERE / "split_report.html"
VIEW_JS = HERE / "replay_view.js"
OUT = S.OUT

NAME = {"single": "One drone", "split": "Swarm through the blocks", "street": "Swarm in the streets",
        "sphere": "360 drone", "wrap": "Swarm, streets then wrap", "single_i4": "One drone, internal_4's way",
        "sphere2k": "360 drone, 2K stream"}
SHORT = {"single": "one drone", "split": "swarm (blocks)", "street": "swarm (streets)", "sphere": "360 drone",
         "wrap": "swarm (wrap)", "single_i4": "one drone (i4)", "sphere2k": "360 (2K)"}
ABOUT = {
    "single": "one drone, its forward camera on one screen; keeps to the streets and circles each goal building",
    "split": "ten drones flown straight at each target, so the formation splits round the buildings in the way; wraps each goal building",
    "street": "ten drones kept to the street routes; circles each goal building on the streets round it",
    "sphere": "one drone with a 360 camera shown on a sphere at the feeds' sharpness; flown exactly as one drone",
    "wrap": "ten drones on the street routes, wrapping each goal building (how internal_4's swarm pilots flew)",
    "single_i4": "one drone searching each goal as internal_4's pilots did: round the ring buildings, stops to look round",
    "sphere2k": "the 360 drone through today's 2K live stream (a third of the feeds' sharpness)",
}
# the legend order is the validated adjacent order of the palette (the page's tokens --k-*)
ORDER = ("single", "split", "street", "sphere", "wrap", "single_i4", "sphere2k")
MAIN4 = ("single", "split", "street", "sphere")


def s4_style():
    m = re.search(r"<style>(.*?)</style>", S4_TEMPLATE.read_text(encoding="utf-8"), re.S)
    return m.group(1)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def replay_files():
    rp = OUT / "replay"
    if not (rp / "index.json").exists():
        return {}
    return {f"replay/{f.relative_to(rp).as_posix()}": f for d in ("cities", "flights") for f in sorted((rp / d).glob("*.json"))}


def level_label(kind, v):
    if kind == "scale":
        return f"buildings at {v:g}× their size"
    if kind == "inset":
        return f"footpath {v:g} m (today 3.5 m)" if v > 0 else "built to the kerb, no footpath (18 m between facades)"
    if kind == "grow":
        return f"facades {v:g} m into the street ({18 - 2 * v:g} m between them)"
    return "today's trial city"


def series(D, conds):
    """{cond: [{level, alpha, est, lo, hi, n, ...cell}]} for the line charts."""
    out = {}
    for c in conds:
        if c not in D["cells"]:
            continue
        pts = []
        for lid, a in D["alphas"].items():
            x = D["cells"][c].get(lid)
            if not x:
                continue
            pts.append(dict(x, level=lid, alpha=a))
        out[c] = pts
    return out


def ratio_series(D):
    out = {}
    for c, by in D["ratios"].items():
        out[c] = [dict(level=lid, alpha=D["alphas"][lid], **r) for lid, r in by.items() if r]
    return out


def pair_series(D):
    out = {}
    for k, by in D["pairs"].items():
        out[k] = [dict(level=lid, alpha=D["alphas"][lid], **r) for lid, r in by.items() if r]
    return out


def section(res, var, seed):
    D = res["variants"].get(var, {}).get(str(seed))
    if not D:
        return None
    return dict(alphas=D["alphas"], series=series(D, ORDER), ratios=ratio_series(D), pairs=pair_series(D),
                slopes=D["slopes"], slope_ratios=D["slope_ratios"], seg_slopes=D.get("seg_slopes", {}),
                seg_slope_ratios=D.get("seg_slope_ratios", {}))


def calib_rows():
    p = OUT / "calib" / "calib.csv"
    if not p.exists():
        return []
    import pandas as pd
    df = pd.read_csv(p)
    rows = []
    for _, r in df.iterrows():
        rows.append(dict(source=r.source, variant=r.variant if isinstance(r.variant, str) else "", cond=r.cond,
                         between=r.between_gm, between_ci=r.get("between_ci"), at=r.at_gm, at_ci=r.get("at_ci"),
                         rmst=r.get("rmst")))
    return rows


def assemble():
    res = ST.results(["main", "held", "walk", "start"])
    rule = json.loads((OUT / "rule.json").read_text(encoding="utf-8"))
    levels = []
    for lid, kind, v in S.LEVELS:
        levels.append(dict(id=lid, kind=kind, value=v, label=level_label(kind, v)))
    main = section(res, "main:main", S.CITY_SEED)
    held = {str(s): section(res, "held:main", s) for s in S.HELD_SEEDS}
    held = {k: v for k, v in held.items() if v}
    walk = section(res, "walk:walk", S.CITY_SEED)
    start = section(res, "start:start", S.CITY_SEED)
    rp = OUT / "replay" / "index.json"
    replay = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    rule_ext = OUT / "rule_ext.json"
    return dict(levels=levels, main=main, held=held, walk=walk, start=start, calib=calib_rows(), rule=rule,
                rule_ext=json.loads(rule_ext.read_text(encoding="utf-8")) if rule_ext.exists() else None,
                tilt=ST.tilt_summary(), replay=replay, cap=S.CAP_S)


def page(A, reading):
    conds = [c for c in ORDER if A["main"] and c in A["main"]["series"]]
    return dict(
        cap=A["cap"], levels=A["levels"], today="base",
        conds=[dict(key=c, name=NAME[c], short=SHORT[c], about=ABOUT[c], main=c in MAIN4,
                    dash=c in ("single_i4", "sphere2k"), base={"single_i4": "single", "sphere2k": "sphere"}.get(c, c))
               for c in conds],
        main=A["main"], held=A["held"], walk=A["walk"], start=A["start"], calib=A["calib"], replay=A["replay"],
        rule=A["rule"], rule_ext=A.get("rule_ext"), tilt=A.get("tilt"), answer=reading["answer"], reading_short=reading["reading_short"], reading=reading["reading"],
        notes=reading.get("notes", {}), terms=TERMS, foot=FOOT)


TERMS = [
    ("The conditions", [(NAME[c], ABOUT[c]) for c in ORDER]),
    ("Density", [
        ("coverage", "the share of the city's area under buildings. Today's trial city is 17.2%."),
        ("levels s0.15 to s0.90", "every building kept where it is and scaled about its own centre to that fraction of its size: "
                                  "coverage 0.4%, 1.5%, 3.5%, 6.2%, 9.7%, 13.9%. At s0.15 a building is a kiosk a few metres "
                                  "across, its pedestrians circling it in the middle of an open block."),
        ("base", "today's trial city: 3.5 m footpaths, coverage 17.2%."),
        ("levels w2.80 to w1.50", "every building grown out over its footpath, leaving w metres between kerb and facade: "
                                  "coverage 19.9%, 22.7%, 25.6%. The streets stay 18 m wide; the gap between facades "
                                  "shrinks from 25 m to 21 m."),
        ("levels w0.75 and w0.00", "the footpath narrowed further, to 0.75 m and to nothing: coverage 29.2% and 33.0%, 19.5 m and "
                                   "18 m between facades. The pedestrians, 1.1-1.5 m off the facade, now walk in the road."),
        ("levels g1.50 and g3.00", "every facade grown 1.5 or 3 m past its kerb into the street (its corners bevelled): coverage "
                                   "41.1% and 49.8%, 15 m and 12 m between facades. The streets' centrelines, the goals and "
                                   "the routes are unchanged."),
        ("trial city, held-out cities", "the trial city is the layout BlockShapedPatchCityWorld and ScenicPatchCityWorld fly "
                                        "(seed 1). Cities 2 and 3 are the same design drawn from other seeds."),
    ]),
    ("The task and its measures", [
        ("task time", "from the first drone crossing the start line to the press on the third hat, as in the trials."),
        ("restricted mean", "the mean task time with any session not finished in 1800 s counted as 1800 s."),
        ("between goals, at a goal", "a goal's time splits where the pilot enters its zone (the goal's patch grown by 15 m): "
                                     "between is the search for it, at is the search for its hat. Geometric means per goal."),
        ("spotting, getting there", "between goals split where the goal's crowd is noticed: spotting runs from the previous hat's "
                                    "press (or the start line) until then, getting there from then until the zone. With the time "
                                    "at the goal they add up to the goal's whole time (means per goal)."),
        ("segment trends", "the extension's slopes, fitted separately over the low levels (s0.15 to s0.60), the first run's "
                           "eight (s0.45 to w1.50) and the high levels (w1.50 to g3.00), to show whether a trend continues, "
                           "levels off or turns beyond the first run's range."),
        ("ratio to one drone", "a condition's restricted mean over one drone's, over the same goal draws. Below 1: faster than one drone."),
        ("per 0.1 of coverage", "how much a time (or a ratio) is multiplied by when coverage rises by 0.1, fitted over the levels."),
        ("city looked at per minute", "the share of the walkers' loops round the city's buildings that came within 120 m on a screen "
                                      "the pilot faced, per minute of the session."),
        ("loss events", "drones lost, counted as events: a colliding pair is one event."),
    ]),
    ("The simulated pilot", [
        ("coverage search", "between goals the pilot flies to the nearest corner of a building it has not yet looked at. A building "
                            "counts as looked at once a third of the loop its pedestrians walk has been in view within 120 m. "
                            "After three tries the pilot leaves a building it cannot see round."),
        ("S12's walk", "the search S12 used: a walk on the streets that keeps its direction and is drawn towards streets not yet "
                       "flown. Here it is a sensitivity."),
        ("noticing, recognising", "a goal's crowd is noticed, and a hat recognised, at rates fitted to internal_4's pilots in S12 "
                                  "(about 0.08 per second for a crowd within ~280 m; a hat half as often at 26 m as up close)."),
        ("first-sight credit", "S12's other fit of hat recognition: credited to the start of the final sighting before the press, "
                               "rather than to the press. A sensitivity here."),
    ]),
]
FOOT = ("S13 Density Scaling. The 2D replica of the swarm law (ContactSim), ScenicPatchCityWorld's settings with the "
        "neighbour shield on, internal_4's fitted hazards and head traces (S12). Rules written before the runs: "
        "experiment_results/scaling_study/rule.json (the first eight levels) and rule_ext.json (the extension). Code: citysim/scaling.py, scaling_stats.py, scaling_replays.py, "
        "scaling_results.py.")


def write(data):
    text = json.dumps(clean(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    for ph in ("__DATA__", "/*__REPLAY_VIEW__*/", "<!--__RV_INLINE__-->", "/*__S4_STYLE__*/"):
        assert ph in html, ph
    html = html.replace("/*__S4_STYLE__*/", s4_style()).replace("/*__REPLAY_VIEW__*/", VIEW_JS.read_text(encoding="utf-8"))
    html = html.replace("__DATA__", text)
    files = replay_files()
    bare = html.replace("<!--__RV_INLINE__-->", "")
    inline = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in files.items()}
    full = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            "content=\"width=device-width,initial-scale=1,viewport-fit=cover\"></head><body>" +
            html.replace("<!--__RV_INLINE__-->", '<script id="rv-inline" type="application/json">' +
                         json.dumps(inline, separators=(",", ":")).replace("</", "<\\/") + "</script>") + "</body></html>")
    dest = OUT / "scaling_results.html"
    dest.write_text(full, encoding="utf-8")
    dest.with_name("scaling_results_bare.html").write_text(bare, encoding="utf-8")
    dest.with_name("scaling_results_files.json").write_text(json.dumps({k: str(v) for k, v in files.items()}, indent=1),
                                                            encoding="utf-8")
    (OUT / "page_data.json").write_text(json.dumps(clean({k: v for k, v in data.items() if k != "replay"}), indent=1,
                                                   allow_nan=False), encoding="utf-8")
    print(f"[scaling_results] {dest} ({len(full) / 1024:.0f} KB); bare {len(bare) / 1024:.0f} KB + {len(files)} replay files")
    return dest


def main():
    from citysim import scaling_reading
    A = assemble()
    write(page(A, scaling_reading.reading(A)))


if __name__ == "__main__":
    main()
