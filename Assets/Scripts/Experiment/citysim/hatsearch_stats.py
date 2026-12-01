"""S14 Hat Search Strategies: every number, from the stages' runs.jsonl (citysim.hatsearch).

    python -B -m citysim.hatsearch_stats [--stages screen main refine]    # -> hat_search/results.json + a console report

Units are the goal sites: every interval resamples sites (a cluster bootstrap, B resamples), keeping each site's
trials together. A strategy's score is the mean over its trials of E[T] (each trial's expected time from the zone to
the press, exact over the recognition threshold, capped at hatsearch.CAP_S): a restricted mean. A ratio between two
strategies is taken on the trials they share (the same site and draw: the same hat and arrival), as the ratio of
the two sums.
"""
if __name__ == "__main__" and __package__ in (None, ""):
    import os.path as _p
    import sys as _s
    _s.path[0] = _p.dirname(_p.dirname(_p.abspath(__file__)))

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

from citysim import hatsearch as H  # noqa: E402

B = 2000
VARS = ("press", "start", "attend", "d50x0.75", "d50x1.33")
CURVE_DT = 2.0                      # hatsearch stores Lambda (press) every 2 s


def load(stages):
    rows = []
    for st in stages:
        p = H.OUT / st / "runs.jsonl"
        if not p.exists():
            continue
        for r in H.read(st):
            r["stage"] = st
            rows.append(r)
    return rows


def sites():
    with open(H.OUT / "sites.json", encoding="utf-8") as f:
        return {r["site"]: r for r in json.load(f)}


# ============================================================================= per strategy

def index(rows, var="press", key="et"):
    """{(stage, cond, strat): {(site, draw): value}}"""
    out = defaultdict(dict)
    for r in rows:
        v = r["res"][var][key] if key in r["res"][var] else None
        out[(r["stage"], r["cond"], r["strat"])][(r["site"], r["draw"])] = v
    return out


def _site_sums(d, keys):
    """Per site: (sum of values, count) over the given (site, draw) keys."""
    s = defaultdict(float)
    n = defaultdict(int)
    for k in keys:
        s[k[0]] += d[k]
        n[k[0]] += 1
    return s, n


def boot_mean(d, rng, b=B):
    """Mean of d's values with a site-cluster 95% interval."""
    keys = list(d)
    s, n = _site_sums(d, keys)
    ss = np.array(list(s.keys()))
    S = np.array([s[k] for k in ss])
    N = np.array([n[k] for k in ss])
    est = S.sum() / N.sum()
    idx = rng.integers(len(ss), size=(b, len(ss)))
    bs = S[idx].sum(1) / N[idx].sum(1)
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_ratio(da, db, rng, b=B):
    """Ratio of sums of da over db on their shared (site, draw) keys, with a site-cluster 95% interval."""
    keys = sorted(set(da) & set(db))
    if not keys:
        return None
    sa, _ = _site_sums(da, keys)
    sb, _ = _site_sums(db, keys)
    ss = sorted(sa)
    A = np.array([sa[k] for k in ss])
    Bv = np.array([sb[k] for k in ss])
    est = A.sum() / Bv.sum()
    idx = rng.integers(len(ss), size=(b, len(ss)))
    bs = A[idx].sum(1) / Bv[idx].sum(1)
    return dict(r=round(float(est), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                hi=round(float(np.percentile(bs, 97.5)), 4), n=len(keys), sites=len(ss))


def verdict(x):
    if x is None:
        return None
    if x["hi"] < 1.0:
        lab = "faster"
    elif x["lo"] > 1.0:
        lab = "slower"
    else:
        lab = "not separated"
    if 0.9 <= x["lo"] and x["hi"] <= 1 / 0.9:
        lab = "equivalent within 10%" if lab == "not separated" else lab + " (within 10%)"
    return lab


def pooled_survival(rows_c, t_max=H.CAP_S):
    """The mean over trials of exp(-Lambda(t)) on a 2 s grid (a trial's curve held at its last value past its stop)."""
    n = int(t_max / CURVE_DT) + 1
    acc = np.zeros(n)
    for r in rows_c:
        L = np.asarray(r["curve"], float)
        if len(L) < n:
            L = np.r_[L, np.full(n - len(L), L[-1] if len(L) else 0.0)]
        acc += np.exp(-L[:n])
    S = acc / max(len(rows_c), 1)
    return S


def median_from(S):
    i = np.flatnonzero(S <= 0.5)
    if not len(i):
        return None
    i = int(i[0])
    t = i * CURVE_DT if i == 0 else float(np.interp(0.5, [S[i], S[i - 1]], [i * CURVE_DT, (i - 1) * CURVE_DT]))
    return round(t + 1.0, 1)                             # the press latency


def strategy_table(rows, stage, rng):
    """Per (cond, strat) of a stage: the score, P(60 s), median, process measures, and every variant's mean."""
    out = {}
    groups = defaultdict(list)
    for r in rows:
        if r["stage"] == stage:
            groups[(r["cond"], r["strat"])].append(r)
    for (cond, s), rs in groups.items():
        row = dict(cond=cond, strat=s, n=len(rs), sites=len({r["site"] for r in rs}))
        for var in VARS:
            d = {(r["site"], r["draw"]): r["res"][var]["et"] for r in rs}
            m, lo, hi = boot_mean(d, rng, b=400)
            row[var] = dict(et=round(m, 2), lo=round(lo, 2), hi=round(hi, 2),
                            p60=round(float(np.mean([r["res"][var]["p60"] for r in rs])), 4),
                            p120=round(float(np.mean([r["res"][var]["p120"] for r in rs])), 4))
        S = pooled_survival(rs)
        row["median"] = median_from(S)
        row["surv"] = [round(float(x), 4) for x in S[::5]]          # every 10 s, for the page's curves
        row["speed"] = round(float(np.mean([r["speed"] for r in rs])), 2)
        row["stopped"] = round(float(np.mean([r["stopped"] for r in rs])), 3)
        row["dist"] = round(float(np.mean([r["dist_m"] for r in rs])), 0)
        row["vis_s"] = round(float(np.mean([r["vis_s"] for r in rs])), 1)
        row["first_vis"] = round(float(np.mean([r["first_vis"] if r["first_vis"] is not None else H.CAP_S
                                                for r in rs])), 1)
        row["never_vis"] = round(float(np.mean([r["first_vis"] is None for r in rs])), 4)
        row["capped"] = round(float(np.mean([r["res"]["press"]["surv_end"] > 0.05 for r in rs])), 4)
        if cond == "swarm":
            row["wrapped"] = round(float(np.mean([r["wrapped"] or 0.0 for r in rs])), 3)
            ev = [r["loss_events"] for r in rs]
            row["loss_events"] = int(sum(sum(e.values()) for e in ev))
            row["lost_drones"] = int(sum(r["lost"] for r in rs))
            row["contacts"] = int(sum(r["contacts"] for r in rs))
            row["swarm_lost"] = int(sum(r["reason"] == "lost" for r in rs))
        out[f"{cond}|{s}"] = row
    return out


# ============================================================================= comparisons

def ranking(table, cond, var="press"):
    rs = [v for v in table.values() if v["cond"] == cond]
    return sorted(rs, key=lambda v: v[var]["et"])


def comparisons(rows, stage, table, rng, ref=None):
    """Per condition: the winner against every other strategy of the stage (press, and every variant), the winner
    of each condition against the others', and the ranking under every variant. `ref` names each condition's winner
    where the rule fixes it (the main stage: the main winner, the altitude variants not being eligible; the refinement:
    the main winner its variants are measured against); otherwise the lowest mean wins."""
    idx = {var: index([r for r in rows if r["stage"] == stage], var) for var in VARS}
    out = dict(within={}, across={}, rank={})
    best = {}
    for cond in H.CONDITIONS:
        rk = ranking(table, cond)
        if not rk:
            continue
        w = (ref or {}).get(cond)
        if w is None or f"{cond}|{w}" not in table:
            w = rk[0]["strat"]
        best[cond] = w
        out["rank"][cond] = {var: [v["strat"] for v in ranking(table, cond, var)] for var in VARS}
        cmp_ = {}
        for v in rk:
            if v["strat"] == w:
                continue
            cmp_[v["strat"]] = {}
            for var in VARS:
                x = boot_ratio(idx[var][(stage, cond, w)], idx[var][(stage, cond, v["strat"])], rng)
                cmp_[v["strat"]][var] = dict(x, verdict=verdict(x)) if x else None
        out["within"][cond] = dict(winner=w, against=cmp_)
        base = H.BASELINE[cond]
        if base != w and (stage, cond, base) in idx["press"]:
            out["within"][cond]["vs_baseline"] = cmp_.get(base)
    conds = list(best)
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            res = {}
            for var in VARS:
                x = boot_ratio(idx[var][(stage, a, best[a])], idx[var][(stage, b, best[b])], rng)
                res[var] = dict(x, verdict=verdict(x)) if x else None
            out["across"][f"{a}|{b}"] = dict(a=best[a], b=best[b], ratio=res)
        # each condition's baseline too
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            x = boot_ratio(idx["press"][(stage, a, H.BASELINE[a])], idx["press"][(stage, b, H.BASELINE[b])], rng) \
                if (stage, a, H.BASELINE[a]) in idx["press"] and (stage, b, H.BASELINE[b]) in idx["press"] else None
            out["across"][f"{a}|{b}"]["baselines"] = dict(x, verdict=verdict(x)) if x else None
    out["best"] = best
    return out


def subgroups(rows, stage, table, rng):
    """The ranking within goal-geometry subgroups: ring size, the patch radius and the goal building in terciles."""
    st = sites()
    groups = {}
    nr = {k: v["n_ring"] for k, v in st.items()}
    groups["ring"] = {k: ("5" if n <= 5 else "6" if n == 6 else "7-8") for k, n in nr.items()}
    for key, lab in (("patch", "patch"), ("own_r", "goal building")):
        vals = np.array([st[k][key] for k in st])
        q1, q2 = np.percentile(vals, [100 / 3, 200 / 3])
        groups[lab] = {k: ("small" if st[k][key] <= q1 else "middle" if st[k][key] <= q2 else "large") for k in st}
    out = {}
    for gname, gmap in groups.items():
        out[gname] = {}
        for lev in sorted(set(gmap.values())):
            ks = {k for k, v in gmap.items() if v == lev}
            sub = [r for r in rows if r["stage"] == stage and r["site"] in ks]
            res = {}
            for cond in H.CONDITIONS:
                by = defaultdict(list)
                for r in sub:
                    if r["cond"] == cond:
                        by[r["strat"]].append(r["res"]["press"]["et"])
                if by:
                    res[cond] = sorted(((s, round(float(np.mean(v)), 1)) for s, v in by.items()), key=lambda x: x[1])
            out[gname][lev] = dict(sites=len(ks), ranking=res)
    return out


def per_site(rows, stage):
    """Per condition: which strategy is fastest at each site (mean over the site's draws), how often each wins, and
    the regret of flying one strategy everywhere against flying each site's best."""
    out = {}
    for cond in H.CONDITIONS:
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["stage"] == stage and r["cond"] == cond:
                by[r["site"]][r["strat"]].append(r["res"]["press"]["et"])
        if not by:
            continue
        strats = sorted({s for v in by.values() for s in v})
        ks = [k for k in by if all(s in by[k] for s in strats)]
        M = np.array([[np.mean(by[k][s]) for s in strats] for k in ks])
        wins = np.bincount(M.argmin(1), minlength=len(strats))
        oracle = float(M.min(1).mean())
        out[cond] = dict(strats=strats, sites=len(ks), wins={s: int(w) for s, w in zip(strats, wins)},
                         oracle=round(oracle, 2),
                         regret={s: round(float(M[:, i].mean() - oracle), 2) for i, s in enumerate(strats)},
                         site_best={int(k): strats[int(i)] for k, i in zip(ks, M.argmin(1))})
    return out


def extra_vs_main(rows, rng, final):
    """The exploratory strategies (stages `extra` and `post`, draws 2-3) against the main stage's strategies on the
    same trials: the ratio of each exploratory strategy's time to the main winner's and to the baseline's."""
    ex = [r for r in rows if r["stage"] in ("extra", "post")]
    if not ex:
        return None
    main = [r for r in rows if r["stage"] == "main"]
    out = {}
    for var in ("press", "start", "attend"):
        idx_m = index(main, var)
        idx_e = index(ex, var)
        for (st, c, s), d in idx_e.items():
            row = out.setdefault(f"{c}|{s}", dict(cond=c, strat=s, n=len(d), stage=st))
            m, lo, hi = boot_mean(d, rng, b=400)
            row[var] = dict(et=round(m, 2), lo=round(lo, 2), hi=round(hi, 2))
            for lab, ref in (("winner", (final or {}).get(c, {}).get("main_winner")), ("baseline", H.BASELINE[c])):
                if ref and ("main", c, ref) in idx_m:
                    x = boot_ratio(d, idx_m[("main", c, ref)], rng)
                    row.setdefault("vs", {}).setdefault(lab, {})[var] = dict(x, verdict=verdict(x), ref=ref) if x else None
    return out


def atlas_summary():
    """What one viewpoint can watch: per site and camera, from the atlas, the chance a walker going once round each
    ring building is recognised from the best single point (P_lap = 1 - exp(-Lambda_lap)), the number of ring
    buildings that point watches with P_lap >= 0.5, how many points the greedy cover takes, and the same for the goal
    block's corners (the junctions a pilot can find by eye)."""
    out = {}
    C = H.city()
    for cam in ("single", "sphere", "sphere360"):
        best_n, best_sum, n_pts, frac_any, corner_n, nb = [], [], [], [], [], []
        for k in H.site_ids():
            A = H.atlas(k, cam)
            lap = np.array([r["lap"] for r in A["points"]])
            P = 1.0 - np.exp(-lap)
            i = int(np.argmax(P.sum(1)))
            best_n.append(int((P[i] >= 0.5).sum()))
            best_sum.append(float(P[i].sum()))
            n_pts.append(len(A["chosen"]))
            nb.append(P.shape[1])
            frac_any.append(float((P.max(0) >= 0.5).mean()))
            g = H.site(k)
            pts = np.array([r["p"] for r in A["points"]])
            cj = C["net"].jpos[g["inner"]]
            near = [int(np.argmin(np.linalg.norm(pts - q, axis=1))) for q in cj]
            corner_n.append(max(int((P[j] >= 0.5).sum()) for j in near))
        out[cam] = dict(best_point_buildings=dict(zip(*[list(map(int, x)) for x in np.unique(best_n, return_counts=True)])),
                        best_point_mean=round(float(np.mean(best_n)), 2), best_point_share=round(float(np.mean(
                            np.array(best_n) / np.array(nb))), 3),
                        best_point_sum_p=round(float(np.mean(best_sum)), 2), greedy_points=dict(zip(*[list(map(int, x))
                            for x in np.unique(n_pts, return_counts=True)])),
                        any_point_covers=round(float(np.mean(frac_any)), 3),
                        best_corner_buildings_mean=round(float(np.mean(corner_n)), 2), ring_mean=round(float(np.mean(nb)), 2))
    return out


# ============================================================================= the final pick (rule.json)

def finalize(rows, rng):
    """Per condition: the main winner, and the refine stage's best variant if its ratio to the winner (on the refine
    stage's own trials) has an interval wholly below 1 (rule.json); written to final.json."""
    out = {}
    w = {}
    main_rows = [r for r in rows if r["stage"] == "main"]
    if not main_rows:
        return None
    with open(H.OUT / "shortlist.json", encoding="utf-8") as f:
        sl = json.load(f)
    for c in H.CONDITIONS:
        by = defaultdict(list)
        for r in main_rows:
            if r["cond"] == c and r["strat"] in sl[c]["shortlist"]:
                by[r["strat"]].append(r["res"]["press"]["et"])
        full = max(len(v) for v in by.values())
        w[c] = min((s for s, v in by.items() if len(v) == full), key=lambda s: float(np.mean(by[s])))
    ref_rows = [r for r in rows if r["stage"] == "refine"]
    for c in H.CONDITIONS:
        d = dict(main_winner=w[c], final=w[c], refine=None)
        rr = [r for r in ref_rows if r["cond"] == c]
        if rr:
            idx = index(rr, "press")
            base = idx.get(("refine", c, w[c]))
            cand = []
            for (st, cc, s), dd in idx.items():
                if s == w[c] or base is None:
                    continue
                x = boot_ratio(dd, base, rng)
                cand.append((float(np.mean(list(dd.values()))), s, x))
            cand.sort(key=lambda z: z[0])
            d["refine"] = [dict(strat=s, mean=round(m, 2), ratio=x) for m, s, x in cand]
            d["refine_base_mean"] = round(float(np.mean(list(base.values()))), 2) if base else None
            if cand and base is not None and cand[0][0] < float(np.mean(list(base.values()))) and                     cand[0][2] is not None and cand[0][2]["hi"] < 1.0:
                d["final"] = cand[0][1]
        out[c] = d
    with open(H.OUT / "final.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


# ============================================================================= main

def compute(stages):
    rows = load(stages)
    rng = np.random.default_rng(14)
    res = dict(stages={}, rule=json.load(open(H.OUT / "rule.json", encoding="utf-8")))
    mw = H.main_winners() if any(r["stage"] == "main" for r in rows) else None
    for st in stages:
        if st in ("extra", "post") or not any(r["stage"] == st for r in rows):
            continue
        tab = strategy_table(rows, st, rng)
        res["stages"][st] = dict(table=tab, cmp=comparisons(rows, st, tab, rng, mw if st in ("main", "refine") else None),
                                 subgroups=subgroups(rows, st, tab, rng), per_site=per_site(rows, st),
                                 n=sum(1 for r in rows if r["stage"] == st))
    if "main" in res["stages"]:
        res["final"] = finalize(rows, rng)
        res["extra"] = extra_vs_main(rows, rng, res["final"])
    res["atlas"] = atlas_summary()
    with open(H.OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


def report(res):
    for st, R in res["stages"].items():
        print(f"\n=== {st}: {R['n']} trials")
        for cond in H.CONDITIONS:
            rk = ranking(R["table"], cond)
            if not rk:
                continue
            print(f"  {cond} (winner {R['cmp']['best'][cond]})")
            for v in rk:
                x = (R["cmp"]["within"][cond]["against"].get(v["strat"]) or {}).get("press")
                extra = "" if x is None else f"  winner/this {x['r']:.3f} ({x['lo']:.3f}-{x['hi']:.3f}) {x['verdict']}"
                sw = f" wrap {v['wrapped']:.2f} loss {v['loss_events']}" if cond == "swarm" else ""
                print(f"    {v['strat']:26s} n {v['n']:4d}  E[T] {v['press']['et']:6.1f} ({v['press']['lo']:.1f}-"
                      f"{v['press']['hi']:.1f})  p60 {v['press']['p60']:.2f}  med {v['median']}  start "
                      f"{v['start']['et']:6.1f}  attend {v['attend']['et']:6.1f}  speed {v['speed']:.1f}{sw}{extra}")
        for k, v in R["cmp"]["across"].items():
            x = v["ratio"]["press"]
            print(f"  across {k}: {v['a']} / {v['b']} = {x['r']:.3f} ({x['lo']:.3f}-{x['hi']:.3f}) {x['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["screen", "main", "refine", "extra", "post"])
    a = ap.parse_args()
    report(compute(a.stages))


if __name__ == "__main__":
    main()
