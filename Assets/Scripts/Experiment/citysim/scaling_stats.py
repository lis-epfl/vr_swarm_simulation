"""S13 Density Scaling: the numbers of a run (citysim.scaling), for the figures, the page and the manual.

    python -B -m citysim.scaling_stats --runs main held walk start      # -> scaling_study/results.json + tables

Every comparison is paired: a session k faces the same goals, hats and random thresholds in every condition and at
every density level (scaling.draw_goals), so a ratio is taken over the sessions both cells flew and its interval
resamples sessions (the same resample for every level, which keeps a trend's levels paired too).

  rmst        restricted mean task time to the 1800 s cap (an unfinished session counts as the cap)
  ratio       rmst(condition) / rmst(single) over the common sessions, 95% bootstrap percentile interval
  slope       d log rmst / d alpha (per 0.1 of coverage): least squares over the levels, the same bootstrap
  verdict     a ratio's interval wholly below 0.9: at least 10% faster; wholly above 1/0.9: at least 10% slower;
              wholly inside [0.9, 1/0.9]: equivalent within 10%; otherwise undecided at this size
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

import numpy as np  # noqa: E402

from citysim import scaling as S  # noqa: E402

B_BOOT = 2000
EQ = 0.9
# The extension's segments (rule_ext.json): the trend below the first run's range, the first run's own eight levels
# (what `slopes` and `slope_ratios` are fitted over, as rule.json fixed), and above it.
SEGMENTS = {"low": ("s0.15", "s0.30", "s0.45", "s0.60"), "first": S.LEVELS_FIRST,
            "high": ("w1.50", "w0.75", "w0.00", "g1.50", "g3.00"), "all": S.LEVEL_IDS}


def verdict(lo, hi):
    if hi < EQ:
        return "faster"
    if lo > 1 / EQ:
        return "slower"
    if lo >= EQ and hi <= 1 / EQ:
        return "equivalent"
    return "undecided"


def poisson_ci(k, n, alpha=0.05):
    """Exact (Garwood) 95% interval of a rate k / n."""
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo / n, hi / n


def load(names):
    """{(variant, seed, level, cond): {k: row}} over the named runs (a run's variant names it inside)."""
    cells = {}
    for name in names:
        try:
            rows = S.read(name)
        except FileNotFoundError:
            continue
        for r in rows:
            if "error" in r:
                continue
            key = (f"{name}:{r.get('variant', '')}", r["city_seed"], r["level"], r["cond"])
            cells.setdefault(key, {})[r["k"]] = r
    return cells


def capped(r):
    t = r.get("task_s")
    return S.CAP_S if t is None else min(float(t), S.CAP_S)


def _boot_ci(x, fn=np.mean, seed=5):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 5:
        return [None, None]
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B_BOOT // 2)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _gm(x):
    return S.V._gmean(x)


PHASES = ("search", "approach", "at", "between")      # `between` = search + approach, the time from one press to the next zone


def phases(r):
    """Each answered goal's time in three parts that add up: `search` from the previous press (or the start line) to
    noticing this goal's crowd, `approach` from then to entering its zone, `at` from the zone to the press. A crowd
    noticed before the previous press puts all of `between` in `approach`; a zone entered unnoticed, all in `search`."""
    out, prev = [], 0.0
    for g in r["goals"]:
        if g.get("press") is None or g.get("zone") is None:
            break
        z, nt = g["zone"], g.get("noticed")
        nt = z if nt is None else min(max(nt, prev), z)
        out.append((max(nt - prev, 0.0), max(z - nt, 0.0), max(g["press"] - z, 0.0)))
        prev = g["press"]
    return out


def phase_means(rs, seed=7):
    """Mean seconds per answered goal in each phase, with a 95% interval resampling sessions (a ratio estimator:
    goals pooled within the resampled sessions)."""
    per = [phases(r) for r in rs]
    sums = np.array([[sum(p[i] for p in ps) for i in range(3)] for ps in per], float)
    sums = np.c_[sums, sums[:, 0] + sums[:, 1]]                      # `between`: searching + the approach
    cnt = np.array([len(ps) for ps in per], float)
    if cnt.sum() == 0:
        return {}
    est = sums.sum(0) / cnt.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rs), size=(B_BOOT // 2, len(rs)))
    bs = sums[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1)[:, None]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {f"{ph}_mean": float(est[i]) for i, ph in enumerate(PHASES)} | \
        {f"{ph}_ci": [float(lo[i]), float(hi[i])] for i, ph in enumerate(PHASES)}


def cell_stats(rows):
    rs = list(rows.values())
    T = np.array([capped(r) for r in rs])
    goals = [g for r in rs for g in r["goals"]]
    btw = [g["between_s"] for g in goals if g.get("between_s") is not None]
    at = [g["at_s"] for g in goals if g.get("at_s") is not None]
    nd = [g["notice_d"] for g in goals if g.get("notice_d") is not None]
    rd = [g["rec_d"] for g in goals if g.get("rec_d") is not None]
    sp_b = [r["dist_between"] / r["time_between"] for r in rs if r.get("time_between")]
    seen_min = [r["seen_share"] / max(r["t_end"], 1.0) * 60.0 for r in rs]
    ev = dict(drone=0, building=0, isolated=0)
    for r in rs:
        for kk, v in (r.get("loss_events") or {}).items():
            ev[kk] = ev.get(kk, 0) + v
    n = len(rs)
    ev_all = sum(ev.values())
    lo, hi = poisson_ci(ev_all, n)
    wrapped = [r["beh"]["wrapped"] for r in rs if r["beh"].get("wrapped") is not None]
    return dict(n=n, rmst=float(T.mean()), rmst_ci=_boot_ci(T), done=float(np.mean([r["reason"] == "done" for r in rs])),
                task_median=float(np.median(T)),
                between_gm=S.V._gmean(btw), at_gm=S.V._gmean(at),
                between_ci=_boot_ci(btw, _gm), at_ci=_boot_ci(at, _gm),
                between_mean=float(np.mean(btw)) if btw else None,
                at_mean=float(np.mean(at)) if at else None,
                notice_d_med=float(np.median(nd)) if nd else None, rec_d_med=float(np.median(rd)) if rd else None,
                notice_d_ci=_boot_ci(nd, np.median), rec_d_ci=_boot_ci(rd, np.median),
                speed_between=float(np.mean(sp_b)) if sp_b else None, speed_ci=_boot_ci(sp_b),
                seen_per_min=float(np.mean(seen_min)), seen_ci=_boot_ci(seen_min),
                lost=float(np.mean([r["lost"] for r in rs])), loss_events=ev, loss_events_per_session=ev_all / n,
                loss_ci=[lo, hi], contacts=float(np.mean([r["contacts"] for r in rs])),
                lost_sessions=float(np.mean([r["reason"] == "lost" for r in rs])),
                wrapped=float(np.mean(wrapped)) if wrapped else None,
                alpha=float(rs[0]["alpha"])) | phase_means(rs)


def boot_idx(ks, seed=13):
    rng = np.random.default_rng(seed)
    ks = np.asarray(sorted(ks))
    return ks, rng.integers(0, len(ks), size=(B_BOOT, len(ks)))


def ratio(cells, a, b):
    """rmst(a) / rmst(b) over their common sessions, with the bootstrap interval."""
    ks = sorted(set(cells[a]) & set(cells[b]))
    if len(ks) < 5:
        return None
    ta = np.array([capped(cells[a][k]) for k in ks])
    tb = np.array([capped(cells[b][k]) for k in ks])
    _, idx = boot_idx(ks)
    r = ta.mean() / tb.mean()
    bs = ta[idx].mean(1) / tb[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(ks), ratio=float(r), lo=float(lo), hi=float(hi), verdict=verdict(lo, hi))


def slope(cells, keys, alphas, denom=None):
    """d log rmst / d alpha (per 0.1 of coverage) over the levels `keys` (or of rmst / rmst(denom) when denom keys
    are given), with the bootstrap over the sessions every one of those cells flew."""
    ks = set.intersection(*[set(cells[k]) for k in keys + (denom or [])])
    ks = sorted(ks)
    if len(ks) < 5:
        return None
    x = np.asarray(alphas, float) / 0.1
    Y = np.array([[capped(cells[k][s]) for s in ks] for k in keys])            # (levels, sessions)
    D = np.array([[capped(cells[k][s]) for s in ks] for k in denom]) if denom else None
    _, idx = boot_idx(ks)

    def fit(y):
        X = np.c_[np.ones_like(x), x]
        return float(np.linalg.lstsq(X, y, rcond=None)[0][1])

    def series(sel):
        y = np.log(Y[:, sel].mean(1))
        if D is not None:
            y = y - np.log(D[:, sel].mean(1))
        return y

    est = fit(series(slice(None)))
    bs = np.array([fit(series(i)) for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(ks), slope=est, lo=float(lo), hi=float(hi),
                per_01=dict(factor=float(math.exp(est)), lo=float(math.exp(lo)), hi=float(math.exp(hi))))


def results(names):
    cells = load(names)
    variants = sorted({k[0] for k in cells})
    out = dict(cap_s=S.CAP_S, levels=[dict(id=lid, kind=kind, value=v) for lid, kind, v in S.LEVELS], variants={})
    for var in variants:
        seeds = sorted({k[1] for k in cells if k[0] == var})
        V_ = out["variants"][var] = {}
        for seed in seeds:
            conds = sorted({k[3] for k in cells if k[0] == var and k[1] == seed})
            levels = [lid for lid in S.LEVEL_IDS if any((var, seed, lid, c) in cells for c in conds)]
            alphas = {lid: cell_stats(cells[(var, seed, lid, conds[0])])["alpha"] for lid in levels
                      if (var, seed, lid, conds[0]) in cells}
            D = V_[str(seed)] = dict(alphas=alphas, cells={}, ratios={}, slopes={}, slope_ratios={}, pairs={},
                                     seg_slopes={}, seg_slope_ratios={})
            for c in conds:
                D["cells"][c] = {lid: cell_stats(cells[(var, seed, lid, c)]) for lid in levels
                                 if (var, seed, lid, c) in cells}
            for c in conds:
                if c == "single" or "single" not in conds:
                    continue
                D["ratios"][c] = {lid: ratio(cells, (var, seed, lid, c), (var, seed, lid, "single")) for lid in levels
                                  if (var, seed, lid, c) in cells and (var, seed, lid, "single") in cells}
            # the ladder: what each step adds
            for a, b in (("sphere", "single"), ("street", "single"), ("split", "street"), ("split", "sphere"),
                         ("street", "sphere"), ("wrap", "street"), ("split", "wrap"), ("single_i4", "single"),
                         ("sphere2k", "sphere"), ("wrap", "single_i4"), ("split", "single_i4")):
                if a in conds and b in conds:
                    D["pairs"][f"{a}/{b}"] = {lid: ratio(cells, (var, seed, lid, a), (var, seed, lid, b))
                                              for lid in levels if (var, seed, lid, a) in cells and
                                              (var, seed, lid, b) in cells}
            for c in conds:
                for seg, seg_lv in SEGMENTS.items():
                    keys = [(var, seed, lid, c) for lid in levels if lid in seg_lv and (var, seed, lid, c) in cells]
                    s_ = slope(cells, keys, [alphas[k[2]] for k in keys]) if len(keys) >= 3 else None
                    lv = [lid for lid in levels if lid in seg_lv and (var, seed, lid, c) in cells and
                          (var, seed, lid, "single") in cells]
                    r_ = (slope(cells, [(var, seed, lid, c) for lid in lv], [alphas[lid] for lid in lv],
                                denom=[(var, seed, lid, "single") for lid in lv])
                          if (c != "single" and "single" in conds and len(lv) >= 3) else None)
                    if seg == "first":                     # the first run's slopes, over its eight levels
                        if s_:
                            D["slopes"][c] = s_
                        if r_:
                            D["slope_ratios"][c] = r_
                    # a segment needs every one of its levels flown (the low and high segments only exist once the
                    # extension has flown them)
                    full = len(keys) == len(seg_lv)
                    if s_ and full:
                        D["seg_slopes"].setdefault(c, {})[seg] = s_
                    if r_ and len(lv) == len(seg_lv):
                        D["seg_slope_ratios"].setdefault(c, {})[seg] = r_
    return out


def tilt_summary():
    """The tilted-gimbal check (scaling_tilt) against main's rows of the same sessions: per condition and level, the
    sessions both flew, each one's restricted mean and phases, and the paired ratio of task times (tilted / main)."""
    try:
        rows = S.read("tilt")
    except FileNotFoundError:
        return None
    main = {(r["cond"], r["level"], r["k"]): r for r in S.read("main") if "error" not in r and r["city_seed"] == S.CITY_SEED}
    by = {}
    for r in rows:
        if "error" in r:
            continue
        m = main.get((r["cond"], r["level"], r["k"]))
        if m is not None:
            by.setdefault((r["cond"], r["level"]), []).append((m, r))
    out = {}
    for (cond, level), pairs in by.items():
        ms, ts = [p[0] for p in pairs], [p[1] for p in pairs]
        cells = {"main": {k: v for k, v in enumerate(ms)}, "tilt": {k: v for k, v in enumerate(ts)}}
        r_ = ratio(cells, "tilt", "main")
        out.setdefault(cond, {})[level] = dict(
            n=len(pairs), alpha=float(ms[0]["alpha"]), ratio=r_,
            main=dict(rmst=float(np.mean([capped(x) for x in ms])), **phase_means(ms)),
            tilt=dict(rmst=float(np.mean([capped(x) for x in ts])), **phase_means(ts)))
    return out


def print_tables(res):
    for var, by_seed in res["variants"].items():
        for seed, D in by_seed.items():
            print(f"\n=== {var}  city {seed}")
            conds = list(D["cells"])
            print("level   alpha " + " ".join(f"{c:>11s}" for c in conds))
            for lid, a in D["alphas"].items():
                row = []
                for c in conds:
                    x = D["cells"][c].get(lid)
                    row.append(f"{x['rmst']:6.0f}({x['n']:3d})" if x else " " * 11)
                print(f"{lid:6s} {a:6.3f} " + " ".join(row))
            print("ratios to one drone (95%):")
            for c, by in D["ratios"].items():
                s = "  ".join(f"{lid}:{r['ratio']:.2f}[{r['lo']:.2f},{r['hi']:.2f}]" for lid, r in by.items() if r)
                print(f"  {c:10s} {s}")
            print("slope of log rmst per 0.1 of coverage (x factor):")
            for c, s_ in D["slopes"].items():
                if s_:
                    print(f"  {c:10s} x{s_['per_01']['factor']:.2f} [{s_['per_01']['lo']:.2f},{s_['per_01']['hi']:.2f}]")
            print("slope of the ratio to one drone per 0.1 of coverage:")
            for c, s_ in D["slope_ratios"].items():
                if s_:
                    print(f"  {c:10s} x{s_['per_01']['factor']:.2f} [{s_['per_01']['lo']:.2f},{s_['per_01']['hi']:.2f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["main", "held", "walk", "start"])
    p.add_argument("--out", default="results.json")
    a = p.parse_args()
    res = results(a.runs)
    (S.OUT / a.out).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print_tables(res)


if __name__ == "__main__":
    main()
