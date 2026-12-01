"""S16 City Size: the results page, citysim/citysize_results.html filled with the study's data.

    python -B -m citysim.citysize_results
    -> experiment_results/city_size/citysize_results.html (everything inlined), citysize_results_bare.html (the page
       alone, for publishing with citysize_results_files.json's replay files beside it)

Reads the runs under experiment_results/city_size (main: the trial city, 100 sessions a cell; held: two held-out
cities, 40 a cell), cuts.csv (the districts' geometry), the replay index (citysize_replays) and internal_4's trial
tables (experiment_results/trials/internal_4/tables). Every number on the page is computed here, and the prose that
reads them (reading()) is generated from them, so a rebuild cannot leave a stale figure. S16 fixed no rule before its
runs; the page says which criteria choose the size and that they do not use the swarm's ratio.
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

from citysim import REPO, blockcity  # noqa: E402
from citysim import citysize as CS  # noqa: E402
from citysim import scaling as S  # noqa: E402
from citysim import scaling_stats as ST  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "citysize_results.html"
S4_TEMPLATE = HERE / "split_report.html"
VIEW_JS = HERE / "replay_view.js"
OUT = CS.OUT
I4 = REPO / "experiment_results" / "trials" / "internal_4" / "tables"

NAME = {"single": "One drone", "sphere115m": "360 drone", "street": "Swarm in the streets",
        "wrap": "Swarm, streets then wrap", "split": "Swarm through the blocks", "sphere115": "360 drone, stream arithmetic"}
SHORT = {"single": "one drone", "sphere115m": "360 drone", "street": "swarm (streets)", "wrap": "swarm (wrap)",
         "split": "swarm (blocks)", "sphere115": "360 (arithmetic)"}
ABOUT = {
    "single": "one drone, its forward camera on one screen; keeps to the streets and circles each goal building",
    "sphere115m": "one drone with a 360 camera on a sphere round the pilot, as sharp as the screens (the measured preset the scenes fly); flown as one drone",
    "street": "ten drones kept to the street routes; circles each goal building on the streets round it",
    "wrap": "ten drones on the street routes that wrap each goal building (how internal_4's swarm pilots flew)",
    "split": "ten drones flown straight at each target, so the formation splits round the buildings; wraps each goal building",
    "sphere115": "the same 360 drone with its sharpness from the stream's pixel count (1.85x less sharp than a screen); a check, not a condition",
}
ORDER = ("single", "split", "street", "sphere115m", "wrap")         # the palette's validated adjacent order (S13's)
SIZES = CS.STUDY_SIZES
TODAY, PROPOSED = "full", "h300"
I4_MODEL = {"SingleDrone": "single", "Swarm": "wrap", "SingleSphere": "sphere115m"}
I4_NAME = {"SingleDrone": "One drone", "Swarm": "Swarm", "SingleSphere": "360 drone"}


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


def _gm(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v) and v > 0], float)
    return float(np.exp(np.log(x).mean())) if len(x) else math.nan


def replay_files():
    rp = OUT / "replay"
    if not (rp / "index.json").exists():
        return {}
    return {f"replay/{f.relative_to(rp).as_posix()}": f for d in ("cities", "flights") for f in sorted((rp / d).glob("*.json"))}


# ============================================================================= geometry

def geometry():
    """{seed: {size: row}} from cuts.csv, with the district's side (the square root of its area, to 10 m) and its
    street views (citysim.sightline, capped at the district's edge; cached in sight.json)."""
    import pandas as pd
    G = pd.read_csv(OUT / "cuts.csv")
    cache_p = OUT / "sight.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    out = {}
    for r in G.itertuples():
        if r.size not in SIZES:
            continue
        key = f"{r.seed}|{r.size}"
        if key not in cache:
            from citysim import sightline
            L, _ = blockcity.load(CS.cut_path(int(r.seed), r.size))
            cache[key] = sightline.stats(L.streets, [blockcity.building_poly(b) for b in L.boxes], L.layout["arena"])
            cache_p.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        side = math.sqrt(r.side_x * r.side_z)
        out.setdefault(str(r.seed), {})[r.size] = dict(
            size=r.size, side=float(side), side10=int(round(side, -1)), side_x=float(r.side_x), side_z=float(r.side_z),
            area_km2=float(r.area_km2), buildings=int(r.buildings), interior=int(r.interior), sites=int(r.candidates),
            alpha=float(r.alpha), far_med=float(r.spawn_far_med), pair_med=float(r.pair_med),
            next_med=float(r.next_med), **cache[key])
    return out


# ============================================================================= the cells

def early_share(rs):
    D = CS.frames(rs)
    return float(D.early.sum() / max(D.legs.sum(), 1)) if len(D) else math.nan


def cell(rs):
    st = ST.cell_stats({r["k"]: r for r in rs})
    D = CS.frames(rs)
    D = D[D.reason == "done"]
    st.update(between_run_gm=_gm(D.between), at_run_gm=_gm(D.atgoal))     # per session (three goals), as a trial's
    done = [r["task_s"] for r in rs if r["reason"] == "done"]
    st.update(task_gm=_gm(done), task_ci=ST._boot_ci(done, _gm), task_med=float(np.median(done)) if done else None,
              over10=float(np.mean([r["reason"] != "done" or r["task_s"] > 600 for r in rs])),
              early=early_share(rs), pairs_lost=sum((r.get("loss_events") or {}).get("drone", 0) for r in rs))
    return st


def paired(rows_a, rows_b, col):
    D = CS.frames(rows_a + rows_b)
    A, B = D[(D.cond == rows_a[0]["cond"]) & (D.reason == "done")], D[(D.cond == rows_b[0]["cond"]) & (D.reason == "done")]
    r, lo, hi, n = CS._paired(A, B, col)
    return dict(ratio=r, lo=lo, hi=hi, n=n)


def city(rows, seed, geo):
    """The cells and the paired ratios of one city."""
    by = {}
    for r in rows:
        if "error" in r or r["city_seed"] != seed:
            continue
        by.setdefault((r["level"], r["cond"]), []).append(r)
    conds = [c for c in ORDER + ("sphere115",) if any(c == k[1] for k in by)]
    cells, ratios, vs_sphere = {}, {}, {}
    for c in conds:
        pts = []
        for z in SIZES:
            if (z, c) in by:
                pts.append(dict(cell(by[(z, c)]), size=z, side=geo[z]["side"]))
        cells[c] = pts
    for c in conds:
        if c == "single":
            continue
        ratios[c] = {}
        for col in ("task", "between", "atgoal"):
            ratios[c][col] = [dict(paired(by[(z, c)], by[(z, "single")], col), size=z, side=geo[z]["side"])
                              for z in SIZES if (z, c) in by and (z, "single") in by]
    for c in ("street", "wrap", "split"):
        if c in conds and CS.SPHERE_REF in conds:
            vs_sphere[c] = [dict(paired(by[(z, c)], by[(z, CS.SPHERE_REF)], "task"), size=z, side=geo[z]["side"])
                            for z in SIZES if (z, c) in by and (z, CS.SPHERE_REF) in by]
    return dict(conds=conds, cells=cells, ratios=ratios, vs_sphere=vs_sphere, geo=geo)


# ============================================================================= internal_4

def _read(p):
    import pandas as pd
    return pd.read_csv(p, sep=";" if ";" in p.open(encoding="utf-8").readline() else ",")


def internal4(main):
    """internal_4's runs against the model at today's size, and each run projected onto the smaller districts: its time
    between goals scaled by the model's factor for its condition (that size over 730 m), its time at the goals kept."""
    R = _read(I4 / "runs.csv")
    R = R[~R.practice].copy()
    Lg = _read(I4 / "legs.csv")
    Lg = Lg[~Lg.practice]
    cell = {c: {p["size"]: p for p in main["cells"][c]} for c in main["cells"]}
    people = {}
    for c, g in R.groupby("condition"):
        people[c] = dict(n=int(len(g)), pilots=sorted(set(g.pid)), task=_gm(g.time_s), between=_gm(g.transit_s),
                         at=_gm(g.search_s), over10=float((g.time_s > 600).mean()),
                         order=sorted(int(o) for o in g.order), model=I4_MODEL.get(c))
    model = {c: dict(task=cell[c][TODAY]["task_gm"], between=cell[c][TODAY]["between_run_gm"],
                     at=cell[c][TODAY]["at_run_gm"], over10=cell[c][TODAY]["over10"])
             for c in ("single", "street", "wrap", "sphere115m", "split")}
    proj = {}
    for z in SIZES:
        row = {}
        for c, g in R.groupby("condition"):
            m = I4_MODEL.get(c)
            f = cell[m][z]["between_run_gm"] / cell[m][TODAY]["between_run_gm"]
            t = g.transit_s * f + g.search_s
            row[c] = dict(task=_gm(t), factor=f, over10=float((t > 600).mean()))
        row["swarm_single"] = row["Swarm"]["task"] / row["SingleDrone"]["task"]
        row["swarm_sphere"] = row["Swarm"]["task"] / row["SingleSphere"]["task"]
        proj[z] = row
    tr = Lg[Lg.phase == "transit"]
    long = tr[tr.dur_s > 300]
    lost = [dict(run=r.run, pid=r.pid, condition=r.condition, leg=int(r.leg), dur=float(r.dur_s),
                 straight=float(r.straight_m), path_ratio=float(r.act_path_ratio)) for r in long.itertuples()]
    legs_n = tr.groupby("condition").size().to_dict()
    ex = {}
    for c, g in tr.groupby("condition"):
        ex[c] = _gm(g[g.dur_s <= 300].dur_s)
    return dict(people=people, model=model, proj=proj, lost=lost, legs_n=legs_n, transit_wo_long=ex)


# ============================================================================= assemble

def assemble():
    geo = geometry()
    main_rows, held_rows = CS.read("main"), CS.read("held")
    main = city(main_rows, 1, geo["1"])
    held = {s: city(held_rows, int(s), geo[s]) for s in ("2", "3") if s in geo}
    rp = OUT / "replay" / "index.json"
    replay = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    return dict(geo=geo, main=main, held=held, i4=internal4(main), replay=replay, cap=S.CAP_S,
                n_main=len([r for r in main_rows if "error" not in r and r["cond"] in CS.CONDS]),
                n_held=len([r for r in held_rows if "error" not in r and r["cond"] in CS.CONDS]))


# ============================================================================= the reading (ASD-STE100)

def _f(x, nd=2):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _m(s):
    return f"{s / 60:.1f} min"


def reading(A):
    M, G1, i4 = A["main"], A["geo"]["1"], A["i4"]
    c = {k: {p["size"]: p for p in v} for k, v in M["cells"].items()}
    rt = {k: {col: {p["size"]: p for p in v} for col, v in d.items()} for k, d in M["ratios"].items()}
    vs = {k: {p["size"]: p for p in v} for k, v in M["vs_sphere"].items()}
    side = {z: G1[z]["side10"] for z in SIZES}
    held = A["held"]
    Hrt = {s: {k: {p["size"]: p for p in d["task"]} for k, d in H["ratios"].items()} for s, H in held.items()}
    conds5 = [k for k in CS.CONDS]

    def rng(vals, nd=2):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        return f"×{min(v):.{nd}f}–{max(v):.{nd}f}"

    wrap_all = [rt["wrap"]["task"][z]["ratio"] for z in SIZES] + [Hrt[s]["wrap"][z]["ratio"] for s in Hrt for z in SIZES
                                                                  if z in Hrt[s]["wrap"]]
    street_all = [rt["street"]["task"][z]["ratio"] for z in SIZES] + [Hrt[s]["street"][z]["ratio"] for s in Hrt
                                                                      for z in SIZES if z in Hrt[s]["street"]]
    wrap_p = [rt["wrap"]["task"][PROPOSED]["ratio"]] + [Hrt[s]["wrap"][PROPOSED]["ratio"] for s in Hrt]
    street_p = [rt["street"]["task"][PROPOSED]["ratio"]] + [Hrt[s]["street"][PROPOSED]["ratio"] for s in Hrt]
    sph_p = [rt["sphere115m"]["task"][PROPOSED]["ratio"]] + [Hrt[s]["sphere115m"][PROPOSED]["ratio"] for s in Hrt]
    wvs_p = [vs["wrap"][PROPOSED]["ratio"]] + [{p["size"]: p for p in held[s]["vs_sphere"]["wrap"]}[PROPOSED]["ratio"]
                                               for s in held]
    btw = {z: c["single"][z]["between_mean"] for z in SIZES}
    at = {z: c["single"][z]["at_mean"] for z in SIZES}
    at_w = {z: c["wrap"][z]["at_mean"] for z in SIZES}
    early = {z: [c[k][z]["early"] for k in conds5] for z in SIZES}
    med = {z: [c[k][z]["task_med"] for k in conds5] for z in SIZES}
    gm_drop = {k: 1 - c[k][PROPOSED]["task_gm"] / c[k][TODAY]["task_gm"] for k in conds5}
    pe, mo, pr = i4["people"], i4["model"], i4["proj"]
    p_at = pe["Swarm"]["at"] / pe["SingleDrone"]["at"]
    p_btw = pe["Swarm"]["between"] / pe["SingleDrone"]["between"]
    m_at = mo["wrap"]["at"] / mo["single"]["at"]
    m_btw = mo["wrap"]["between"] / mo["single"]["between"]
    lost = i4["lost"]
    lost_sw = [x for x in lost if x["condition"] == "Swarm"]
    who = sorted({x["pid"] for x in lost_sw})
    lost_legs = "; ".join(f"{x['pid']} {x['dur']:.0f} s, ×{x['path_ratio']:.1f}" for x in lost_sw)
    sph = pe.get("SingleSphere")
    g_p = G1[PROPOSED]
    # the criteria (neutral: none uses a ratio between systems)
    crit = {}
    for z in SIZES:
        g = G1[z]
        crit[z] = dict(sites=g["sites"], learn=18 / g["sites"], early_max=max(early[z]), far=g["far_med"],
                       med_max=max(med[z]), ok_sites=18 / g["sites"] <= 0.2, ok_early=max(early[z]) < 0.5,
                       ok_time=max(med[z]) <= 600)
    passing = [z for z in SIZES if crit[z]["ok_sites"] and crit[z]["ok_early"] and crit[z]["ok_time"]]
    pick = min(passing, key=lambda z: G1[z]["side"]) if passing else None

    answer = [
        f"<b>A square district of about {side[PROPOSED]} m ({g_p['area_km2']:.2f} km²) is the smallest flown size that "
        f"meets the size criteria.</b> These are about 100 goal sites, the next goal out of view in most transits, and a "
        f"typical trial under 10 minutes. Today's city is {side[TODAY]} m.",
        f"<b>A smaller district shortens only the time between goals.</b> At {side[PROPOSED]} m the model's task time is "
        f"{min(gm_drop.values()):.0%}–{max(gm_drop.values()):.0%} shorter. The time at a goal does not change.",
        f"<b>The swarm's lead over one drone stays.</b> At {side[PROPOSED]} m the swarm that wraps the goal building takes "
        f"{rng(wrap_p)} of one drone's time over three cities ({rng(wrap_all)} over all sizes). "
        f"internal_4 lost more time between goals than the model shows, so these values are for a pilot who does not "
        f"lose the way.",
    ]
    reading_short = (f"Recommendation: fly the next series in a {side[PROPOSED]} m district cut from the trial city's "
                     f"design. Choose the size by the four criteria on the page, not by the swarm's ratio.")
    rd = [
        f"<b>Only the time between goals changes.</b> One drone spends {_f(btw[TODAY], 0)} s between goals per goal at "
        f"{side[TODAY]} m, {_f(btw[PROPOSED], 0)} s at {side[PROPOSED]} m and {_f(btw['h200'], 0)} s at {side['h200']} m. "
        f"Its time at a goal is {_f(min(at.values()), 0)}–{_f(max(at.values()), 0)} s at every size, and the wrapping "
        f"swarm's is {_f(min(at_w.values()), 0)}–{_f(max(at_w.values()), 0)} s. The swarm gains its lead at the goals, "
        f"so the lead is a larger part of a shorter task.",
        f"<b>In the trial city, most of the change occurs between {side[TODAY]} m and {side[PROPOSED]} m.</b> The "
        f"wrapping swarm's ratio to "
        f"one drone is ×{_f(rt['wrap']['task'][TODAY]['ratio'])} at {side[TODAY]} m, "
        f"×{_f(rt['wrap']['task'][PROPOSED]['ratio'])} at {side[PROPOSED]} m, ×{_f(rt['wrap']['task']['h250']['ratio'])} "
        f"at {side['h250']} m and ×{_f(rt['wrap']['task']['h200']['ratio'])} at {side['h200']} m. Below "
        f"{side[PROPOSED]} m the lead does not increase.",
        f"<b>Below {side[PROPOSED]} m the task stops being a search.</b> The share of legs whose goal is noticed before "
        f"the previous hat is found is {min(early[TODAY]):.0%}–{max(early[TODAY]):.0%} at {side[TODAY]} m, "
        f"{min(early[PROPOSED]):.0%}–{max(early[PROPOSED]):.0%} at {side[PROPOSED]} m, "
        f"{min(early['h250']):.0%}–{max(early['h250']):.0%} at {side['h250']} m and "
        f"{min(early['h200']):.0%}–{max(early['h200']):.0%} at {side['h200']} m (range over the five systems). "
        f"Goal sites fall from {G1[TODAY]['sites']} to {G1[PROPOSED]['sites']}, {G1['h250']['sites']} and "
        f"{G1['h200']['sites']}. At {side['h200']} m a pilot who flies six trials meets 18 goals from "
        f"{G1['h200']['sites']} sites, so the pilot can learn them.",
        f"<b>The 360 drone at its measured sharpness is between one drone and the swarm.</b> It takes "
        f"{rng(sph_p)} of one drone's time at {side[PROPOSED]} m, and the wrapping swarm takes {rng(wvs_p)} of its time. "
        f"With the sharpness from the stream's pixel count, the 360 drone finished only "
        f"{min(c['sphere115'][z]['done'] for z in SIZES):.0%}–{max(c['sphere115'][z]['done'] for z in SIZES):.0%} of its "
        f"sessions in 30 minutes. The headset measurement contradicts that value, so the page uses the measurement.",
        f"<b>The two held-out cities agree that the lead stays, not that it grows.</b> The wrapping swarm's ratio to one "
        f"drone at {side[PROPOSED]} m is "
        + ", ".join(f"×{_f(Hrt[s]['wrap'][PROPOSED]['ratio'])} in city {s} (×{_f(Hrt[s]['wrap'][TODAY]['ratio'])} at "
                    f"{side[TODAY]} m)" for s in sorted(Hrt))
        + f", against ×{_f(rt['wrap']['task'][PROPOSED]['ratio'])} in the trial city "
        f"(×{_f(rt['wrap']['task'][TODAY]['ratio'])} at {side[TODAY]} m). "
        + (f"Only {' and '.join('city ' + s for s in sorted(Hrt) if Hrt[s]['wrap'][PROPOSED]['ratio'] < Hrt[s]['wrap'][TODAY]['ratio'])} "
           f"also shows the gain from {side[TODAY]} m to {side[PROPOSED]} m. "
           if any(Hrt[s]['wrap'][PROPOSED]['ratio'] >= Hrt[s]['wrap'][TODAY]['ratio'] for s in Hrt) else "")
        + f"The swarm in the streets is {rng(street_p)} of one drone at {side[PROPOSED]} m.",
        f"<b>The model is a lower bound for the swarm's time between goals.</b> In internal_4 the swarm took "
        f"×{_f(p_btw)} of one drone's time between goals, and the model gives ×{_f(m_btw)}. "
        f"{len(lost_sw)} swarm legs took more than 300 s ({', '.join(who)}); the model has no pilot who loses the way. "
        f"At the goals the two agree: ×{_f(p_at)} in internal_4, ×{_f(m_at)} in the model.",
    ]
    notes = dict(
        answer_intro=(f"The model flies the trials' whole task in the trial city's design, cut to four square districts. "
                      f"The cuts keep the blocks, the streets, the building shapes and the share of built area; only "
                      f"the extent changes. Each point is {A['main']['cells']['single'][0]['n']} sessions in the trial "
                      f"city, and every system meets the same goals and hats in each session."),
        ratio_text=(f"Below 1 the system is faster than one drone. The wrapping swarm is the swarm as internal_4's pilots "
                    f"flew it. Over all sizes and three cities it takes {rng(wrap_all)} of one drone's time, and the "
                    f"swarm in the streets {rng(street_all)}."),
        phase_text=(f"Between goals is the search for the next goal: from the previous hat's press (or the start line) to "
                    f"the next goal's zone. At a goal is the search for its hat. Only between goals gets shorter in a "
                    f"smaller district. The third chart shows why the step below {side[PROPOSED]} m changes the task: "
                    f"the next goal is often noticed before the pilot finds the hat of the current goal."),
        criteria_text=("These criteria choose the size. None of them uses a ratio between the systems, so the size "
                       "does not favour the swarm."),
        i4_intro=(f"The model's hazards come from internal_4's pilots (S12). This tab compares the model with internal_4 "
                  f"at today's size ({side[TODAY]} m) and moves internal_4's own runs to the smaller districts."),
        i4_lost=(f"The swarm's extra time between goals comes from a few legs. {len(lost_sw)} swarm legs took more than "
                 f"300 s, and {'no leg' if len(lost) == len(lost_sw) else f'{len(lost) - len(lost_sw)} legs'} of the "
                 f"other systems did. The long swarm legs: "
                 f"{lost_legs} (flown path over the straight line). "
                 f"The model has no pilot who loses the way, so its swarm ratio is the value for a pilot who does not."),
        i4_proj=(f"Each internal_4 run keeps its time at the goals. Its time between goals is multiplied by the model's "
                 f"factor for its condition and size. At {side[PROPOSED]} m one drone goes from "
                 f"{_f(pe['SingleDrone']['task'], 0)} s to {_f(pr[PROPOSED]['SingleDrone']['task'], 0)} s and the swarm "
                 f"from {_f(pe['Swarm']['task'], 0)} s to {_f(pr[PROPOSED]['Swarm']['task'], 0)} s. The swarm's ratio "
                 f"goes from ×{_f(pr[TODAY]['swarm_single'])} to ×{_f(pr[PROPOSED]['swarm_single'])}. This assumes "
                 f"that the lost legs get shorter in the same proportion. In a smaller district every point is nearer "
                 f"to the edge, so a lost pilot finds a reference sooner, but the data cannot show this."),
        i4_sphere=((f"<b>The 360 drone is a disagreement, and a smaller city does not remove it.</b> In internal_4 the "
                    f"360 drone was the fastest ({_f(sph['task'], 0)} s, {sph['n']} runs from "
                    f"{len(sph['pilots'])} pilots: {', '.join(sph['pilots'])}). The model predicts "
                    f"{_f(mo['sphere115m']['task'], 0)} s, and the swarm faster. Every 360 run was flown last "
                    f"(run {min(sph['order'])}–{max(sph['order'])} of the pilot's runs), with the most practice. "
                    f"Put the conditions in a balanced order in the next series.") if sph else ""),
        cities_intro=("The trial city's design as four square districts, drawn at one scale. The take-off point stays "
                      "91 m west of the district's west edge, and the start line is 30 m east of it."),
        goal_text=("The three goals of the typical session in this district. A goal is one building and the ring of "
                   "buildings across a street from it. The pedestrians walk round the ring buildings, and one of them "
                   "wears the hat."),
        flights_intro=("At each size, the session whose five task times lie nearest their medians, flown by every "
                       "system. Each flight was flown again here and is the study's own flight: it gives the same "
                       "task time and the same presses."),
        details_intro=("Every number behind the charts, the two held-out cities, the districts' geometry and the check "
                       "on the 360 drone's sharpness."),
        held_text=("Cities 2 and 3 are the same design from other seeds, cut the same way, with 40 sessions a cell and "
                   "without the swarm through the blocks. Each city is read alone."),
        sphere_text=(f"The 360 drone's sharpness decides its result. The stream has 3456 pixels round 360°, which "
                     f"makes a hat 1.85 times smaller than on a screen. Through a stand-in eye the preset measures "
                     f"8.8 px per world degree against 8.6 for the screen at scale 1.15, so the two are about equal. "
                     f"The page uses the measurement (sphere115m). The arithmetic (sphere115) is shown for comparison."),
    )
    paper = paper_text(A, side, rng(wrap_all), rng(street_all), crit)
    return dict(answer=answer, reading_short=reading_short, reading=rd, notes=notes, paper=paper,
                criteria=dict(rows={z: dict(crit[z], side=side[z]) for z in SIZES}, pick=pick))


def paper_text(A, side, wrap_rng, street_rng, crit):
    """The standalone size argument for a paper, filled from the proposed district's numbers."""
    G1 = A["geo"]["1"]
    g = G1[PROPOSED]
    c = {k: {p["size"]: p for p in v} for k, v in A["main"]["cells"].items()}
    meds = [c[k][PROPOSED]["task_med"] / 60 for k in CS.CONDS]
    early = crit[PROPOSED]["early_max"]
    areas = [G1[z]["area_km2"] for z in SIZES]
    paras = [
        ("Size of the search area.", f"The search area is a district of {side[PROPOSED]} m × {side[PROPOSED]} m "
         f"({g['area_km2']:.2f} km²) with {g['buildings']} buildings. Buildings cover {g['alpha']:.0%} of the ground. "
         f"We set the size from four requirements."),
        ("The task requires remote vision.", f"The farthest goal of a trial is a median of {g['far_med']:.0f} m from "
         f"the take-off point. All buildings are at least 50 m tall, above the 45 m flight ceiling. At such distances "
         f"a pilot cannot keep a small drone in direct view [1]. The pilot must find each goal through the drone "
         f"cameras."),
        ("No single view shows the district.", f"The longest clear view along a street is a median of "
         f"{g['view_median']:.0f} m, {g['view_median'] / side[PROPOSED]:.0%} of the district width. A camera with a "
         f"limited field of view shows only a small part of such an area at one time [2]. So the pilot must search."),
        ("The pilot cannot learn the goal positions.", f"Each trial draws three goals from {g['sites']} candidate "
         f"buildings. A pilot meets 18 goals in six trials, {18 / g['sites']:.0%} of the candidates. In "
         f"{1 - early:.0%} or more of the transits, the next goal is not in view when the pilot identifies the "
         f"current goal."),
        ("A trial fits in one battery and in a short VR exposure.", f"The predicted median trial lasts "
         f"{min(meds):.1f}–{max(meds):.1f} min, by condition. The simulated airframe class has a rated endurance of "
         f"34 min [3]. In a meta-analysis, nausea and disorientation scores were higher after 10 min or more in a "
         f"head-mounted display than after less than 10 min [4]. Most trials end before 10 min."),
        ("The result does not depend on the size.", f"We flew the task model on districts of "
         f"{min(areas):.2f}–{max(areas):.2f} km² and on three independent city layouts. The predicted swarm task time "
         f"was {wrap_rng.replace('×', '')} of the single-drone time when the swarm wraps the goal building, and "
         f"{street_rng.replace('×', '')} when it stays in the streets."),
    ]
    checks = [
        f"The street views are measured on the cut ({g['view_median']:.0f} m median), capped at the district's edge. "
        f"Measure them again on the final scene's layout with citysim.sightline.",
        "The last paragraph says the size depends only on the four requirements. That is true only if the size is "
        "chosen by them. Do not choose it by the swarm's ratio.",
        "The meta-analysis result is not significant for the total sickness score (p = 0.066). It is significant for "
        "nausea and disorientation, so the text names only those two.",
        "An urban reference can be added: a Barcelona superblock of 3 × 3 blocks is 400 m × 400 m (16 ha) [5].",
    ]
    sources = [
        ("EASA, Drones Class 0: basics and height limit of 120 m",
         "https://www.easa.europa.eu/en/document-library/general-publications/drones-class-0-basics-and-height-limit-120-m"),
        ("NASA NTRS 20140013151, the keyhole effect in rover teleoperation", "https://ntrs.nasa.gov/citations/20140013151"),
        ("DJI Mini 3 Pro specifications", "https://www.dji.com/support/product/mini-3-pro"),
        ("Saredakis et al. 2020, Frontiers in Human Neuroscience 14:96",
         "https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2020.00096/full"),
        ("Urban Land, Barcelona's experiment with superblocks",
         "https://urbanland.uli.org/planning-design/barcelonas-experiment-superblocks?p=8"),
    ]
    return dict(paras=paras, checks=checks, sources=sources)


TERMS = [
    ("The systems", [(NAME[c], ABOUT[c]) for c in ORDER + ("sphere115",)]),
    ("The districts", [
        ("district", "a square cut of the trial city's design. Every block whose centre is inside the square stays, with "
                     "its streets; nothing moves or changes shape. Outside the cut is open ground."),
        ("730 m (full)", "today's trial city, the layout that BlockShapedPatchCityWorld and ScenicPatchCityWorld fly."),
        ("640 m, 550 m, 460 m", "the cuts h300, h250 and h200: block centres within 300, 250 and 200 m of the city's "
                                "centre. A side is the square root of the district's area, to 10 m."),
        ("370 m (h165)", "not flown: the goal rule cannot place three goals in it."),
        ("goal sites", "the buildings that the goal rule can choose as a goal: interior, built, with a ring of "
                       "interior built buildings."),
        ("goal rule", "BlockGoals' rule: three goals at least 100 m from the take-off point and 150 m apart, one in each "
                      "third of the take-off distances, rings not touching."),
        ("street view", "from each interior street midpoint, the longest clear straight line between the buildings "
                        "(rays every 2°), capped at the district's edge (citysim.sightline)."),
        ("held-out cities", "cities 2 and 3: the same design drawn from other seeds, cut the same way."),
    ]),
    ("The measures", [
        ("task time", "from the first drone that crosses the start line to the press on the third hat, as in the trials. "
                      "The charts show the geometric mean of the finished sessions."),
        ("between goals, at a goal", "a goal's time splits where the pilot enters its zone (the goal's patch grown by "
                                     "15 m): between goals is the search for the goal, at a goal is the search for its "
                                     "hat. Mean seconds per goal."),
        ("next goal noticed early", "the share of the second and third legs whose goal's crowd is noticed before the "
                                    "previous hat's press."),
        ("ratio to one drone", "the geometric mean of the per-session ratio of task times, over the sessions that both "
                               "finished (the same goal draws), with a bootstrap 95% interval. Below 1: faster."),
        ("projected internal_4", "an internal_4 run with its time between goals multiplied by the model's factor for "
                                 "its condition and district (that size over 730 m), and its time at the goals kept."),
    ]),
    ("The simulated pilot", [
        ("model", "S13's model: the 2D replica of the swarm law (ContactSim) with ScenicPatchCityWorld's settings, a "
                  "coverage search between goals, and S12's noticing and recognition hazards fitted to internal_4."),
        ("coverage search", "between goals the pilot flies to the nearest corner of a building it has not looked at. "
                            "A building counts as looked at once a third of its pedestrians' loop has been in view "
                            "within 120 m."),
        ("noticing, recognising", "a goal's crowd is noticed, and a hat recognised, at rates fitted to internal_4's "
                                  "pilots (S12)."),
        ("sharpness of the 360 drone", "how far away the hat is recognised scales with the display's pixels per world "
                                       "degree. sphere115m takes the measured 8.6 / 8.8 against the screen; sphere115 "
                                       "takes the stream's arithmetic (×1.85 against a screen)."),
    ]),
]
FOOT = ("S16 City Size. S13's model on square cuts of the trial city's design: the 2D replica of the swarm law "
        "(ContactSim) with ScenicPatchCityWorld's settings, the coverage search, internal_4's fitted hazards (S12). "
        "No rule was fixed before the runs. Code: citysim/citysize.py, citysize_replays.py, citysize_results.py.")


def page(A, rd):
    conds = [c for c in ORDER if c in A["main"]["cells"]]
    return dict(cap=A["cap"], today=TODAY, proposed=PROPOSED, sizes=list(SIZES),
                conds=[dict(key=c, name=NAME[c], short=SHORT[c], about=ABOUT[c]) for c in conds + ["sphere115"]],
                main=A["main"], held=A["held"], geo=A["geo"], i4=A["i4"], replay=A["replay"],
                n_main=A["n_main"], n_held=A["n_held"], i4_name=I4_NAME, i4_model=I4_MODEL,
                answer=rd["answer"], reading_short=rd["reading_short"], reading=rd["reading"], notes=rd["notes"],
                paper=rd["paper"], criteria=rd["criteria"], terms=TERMS, foot=FOOT)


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
    dest = OUT / "citysize_results.html"
    dest.write_text(full, encoding="utf-8")
    dest.with_name("citysize_results_bare.html").write_text(bare, encoding="utf-8")
    dest.with_name("citysize_results_files.json").write_text(json.dumps({k: str(v) for k, v in files.items()}, indent=1),
                                                             encoding="utf-8")
    (OUT / "page_data.json").write_text(json.dumps(clean({k: v for k, v in data.items() if k != "replay"}), indent=1,
                                                   allow_nan=False), encoding="utf-8")
    print(f"[citysize_results] {dest} ({len(full) / 1024:.0f} KB); bare {len(bare) / 1024:.0f} KB + {len(files)} replay files")
    return dest


def main():
    A = assemble()
    write(page(A, reading(A)))


if __name__ == "__main__":
    main()
