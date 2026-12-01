"""S13 Density Scaling: the page's prose, read from the numbers (scaling_results.assemble). The sentences that
interpret were written after the main run was read (2026-11-21) and revised for the extension's levels after its runs
were read (2026-11-24); every number in them comes from A, so a rebuild
cannot leave a stale figure in the text. A claim that the numbers stop supporting is not rewritten by this file:
re-read the results and change the sentence."""
import sys

sys.dont_write_bytecode = True

import math  # noqa: E402

import numpy as np  # noqa: E402

from citysim import scaling as S  # noqa: E402

NAME = {"single": "one drone", "split": "the swarm through the blocks", "street": "the swarm in the streets",
        "sphere": "the 360 drone", "wrap": "the swarm wrapping from the streets",
        "single_i4": "one drone flown internal_4's way", "sphere2k": "the 360 drone on the 2K stream"}
SWARMS = ("split", "street", "wrap")


def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _pc(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def _cell(M, c, lid):
    for p in (M or {}).get("series", {}).get(c, []):
        if p["level"] == lid:
            return p
    return None


def _ratio(M, c, lid):
    for p in (M or {}).get("ratios", {}).get(c, []):
        if p["level"] == lid:
            return p
    return None


def _pair(M, k, lid):
    for p in (M or {}).get("pairs", {}).get(k, []):
        if p["level"] == lid:
            return p
    return None


def _rs(x):
    """'0.50× (0.47–0.54)'"""
    return f"{_f(x['ratio'])}× ({_f(x['lo'])}–{_f(x['hi'])})" if x else "–"


def _r(x):
    return f"{_f(x['ratio'])}×" if x else "–"


def _slope(M, c, ratio=False):
    s = (M or {}).get("slope_ratios" if ratio else "slopes", {}).get(c)
    return s["per_01"] if s else None


def _ss(s):
    return f"×{_f(s['factor'])} ({_f(s['lo'])}–{_f(s['hi'])})" if s else "–"


def _complete(M, n):
    """Every main condition flown n sessions at every level."""
    if not M:
        return False
    return all(len(M["series"].get(c, [])) == len(S.LEVEL_IDS) and all(p["n"] >= n for p in M["series"][c])
               for c in S.MAIN_CONDS)


def goal_geometry(k=None, gi=0):
    """One goal of a main-run session drawn at every level: the centre building, the ring buildings, the walkers'
    loops, the circle the circling conditions fly and the zone."""
    k = S.K_MAIN if k is None else k
    seed = S.session_seed(S.CITY_SEED, k)
    out = {}
    win = None
    for lid in S.LEVEL_IDS:
        C0, C = S.city(S.CITY_SEED, "base"), S.city(S.CITY_SEED, lid)
        goals, _ = S.draw_goals(C0, C, seed)
        g = goals[gi]
        net = C["net"]
        corners = np.array(net.blocks[g["block"]]["corners"])
        pos = net.jpos[corners]
        ang = np.arctan2(*(pos - g["centre"]).T[::-1])
        circle = pos[np.argsort(ang)]
        loops = [S.V.offset_path(p, 1.3)[0][::2] for p in g["polys"]]
        r = lambda a: [[round(float(x), 1), round(float(z), 1)] for x, z in np.asarray(a)]   # noqa: E731
        out[lid] = dict(centre=r(g["own"]), ring=[r(p) for p in g["polys"]], loops=[r(p) for p in loops],
                        circle=r(circle), zone=[round(float(g["centre"][0]), 1), round(float(g["centre"][1]), 1),
                                                round(float(g["zone"]), 1)])
        if win is None:
            cx, cz = g["centre"]
            win = [float(cx) - 120, float(cx) + 120, float(cz) - 120, float(cz) + 120]
    return dict(levels=out, window=win, k=k, goal=gi)


def walker_offsets(k=None, n_sessions=4):
    """The nearest tenth of the walkers' loop points to the circle flown round the goal, per level (m), over the first
    sessions' goals: how close the circling conditions pass the pedestrians."""
    k0 = S.K_MAIN if k is None else k

    def seg(p, a, b):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        return float(np.linalg.norm(p - (a + t * ab)))

    out = {lid: [] for lid in S.LEVEL_IDS}
    for kk in range(k0, k0 + n_sessions):
        for gi in range(3):
            G = goal_geometry(k=kk, gi=gi)
            for lid, g in G["levels"].items():
                c = np.array(g["circle"])
                c = np.vstack([c, c[:1]])
                d = [min(seg(p, c[i], c[i + 1]) for i in range(len(c) - 1)) for lp in g["loops"] for p in np.array(lp)]
                out[lid].append(float(np.percentile(d, 10)))
    return {lid: float(np.median(v)) for lid, v in out.items()}


def _trend(v):
    """A ratio slope's reading by the study's rule: 'up' (the lead shrinks), 'down' (it grows) or 'flat'."""
    if v is None:
        return None
    return "up" if v["lo"] > 1 else "down" if v["hi"] < 1 else "flat"


def _spread(vs):
    """'×1.27–1.41' over a list of per-0.1 slopes."""
    vs = [v for v in vs if v]
    if not vs:
        return "–"
    a, b = min(v["factor"] for v in vs), max(v["factor"] for v in vs)
    return f"×{_f(a)}" if f"{a:.2f}" == f"{b:.2f}" else f"×{_f(a)}–{_f(b)}"


def _lv(M):
    """The levels a section flew, in order."""
    return [lid for lid in S.LEVEL_IDS if lid in (M or {}).get("alphas", {})]


def _seg(M, c, seg):
    s = (M or {}).get("seg_slope_ratios", {}).get(c, {}).get(seg)
    return s["per_01"] if s else None


def _seg_t(M, c, seg):
    s = (M or {}).get("seg_slopes", {}).get(c, {}).get(seg)
    return s["per_01"] if s else None


TREND_WORD = {"up": "keeps shrinking", "flat": "stops changing", "down": "grows again"}


def _crossing(M, c, margin=1 / 0.9):
    """The first level (in order) at which c's ratio to one drone has its interval wholly above `margin`."""
    for lid in _lv(M):
        r = _ratio(M, c, lid)
        if r and r["lo"] > margin:
            return lid
    return None


def _standing(r):
    """How a ratio to one drone stands: by its interval against 0.9, 1 and 1/0.9."""
    if not r:
        return "–"
    if r["hi"] < 0.9:
        return "stays at least 10% faster than one drone"
    if r["hi"] < 1:
        return "stays ahead of one drone, by less than 10%"
    if r["lo"] > 1 / 0.9:
        return "falls at least 10% behind one drone"
    if r["lo"] > 1:
        return "falls behind one drone"
    return "draws level with one drone"


def _last_faster(M, c):
    """The last level (in order) at which c is still at least 10% faster than one drone."""
    out = None
    for lid in _lv(M):
        r = _ratio(M, c, lid)
        if r and r["hi"] < 0.9:
            out = lid
    return out


def _loss_split_at(level):
    """The swarm through the blocks' mean time at a goal at `level`, in main's sessions that lost no drone and in those
    that lost some (the trial city)."""
    try:
        rows = [r for r in S.read("main") if "error" not in r and r["city_seed"] == S.CITY_SEED
                and r["level"] == level and r["cond"] == "split"]
    except FileNotFoundError:
        return None
    a0 = [g["at_s"] for r in rows if r["lost"] == 0 for g in r["goals"] if g.get("at_s") is not None]
    a1 = [g["at_s"] for r in rows if r["lost"] > 0 for g in r["goals"] if g.get("at_s") is not None]
    if not a0 or not a1:
        return None
    return float(np.mean(a0)), float(np.mean(a1))


def _city_bits(M, lo, hi):
    sl = {c: _slope(M, c, ratio=True) for c in ("split", "street", "sphere")}
    a = M["alphas"]
    return sl, (f"from {_pc(a[lo])} built to {_pc(a[hi])} the swarm through the blocks takes {_r(_ratio(M, 'split', lo))} "
                f"of one drone's time and then {_r(_ratio(M, 'split', hi))}, the swarm in the streets "
                f"{_r(_ratio(M, 'street', lo))} and {_r(_ratio(M, 'street', hi))}, the 360 drone "
                f"{_r(_ratio(M, 'sphere', lo))} and {_r(_ratio(M, 'sphere', hi))}. Over the first run's eight levels, per "
                f"0.1 of coverage, one drone's time grows {_ss(_slope(M, 'single'))}, and the ratios to it "
                f"{_ss(sl['split'])} through the blocks, {_ss(sl['street'])} in the streets and {_ss(sl['sphere'])} for "
                f"the 360 drone.")


def _seg_bits(M):
    out = []
    for c in ("split", "street", "sphere"):
        lo_, hi_ = _seg(M, c, "low"), _seg(M, c, "high")
        if lo_ or hi_:
            out.append(f"{NAME[c]} {_ss(lo_)} below the first run's range and {_ss(hi_)} above it")
    return "; ".join(out)


def _held_text(A, lo, hi):
    H = A.get("held") or {}
    if not H:
        return "Not flown yet."
    bits, sw, sp = [], True, []
    for s, M in sorted(H.items()):
        lv = _lv(M)
        f_lv = [x for x in lv if x in S.LEVELS_FIRST]
        sl, txt = _city_bits(M, f_lv[0], f_lv[-1])
        sw &= all(_trend(sl[c]) == "up" for c in ("split", "street"))
        sp.append(_trend(sl["sphere"]))
        n_new = min((p["n"] for c in S.MAIN_CONDS for p in M["series"].get(c, []) if p["level"] in S.LEVELS_EXT),
                    default=0)
        ext = ""
        if lv[0] != f_lv[0] or lv[-1] != f_lv[-1]:
            ext = (f" With the new levels ({n_new} sessions a cell), from {_pc(M['alphas'][lv[0]])} to "
                   f"{_pc(M['alphas'][lv[-1]])}: through the blocks {_r(_ratio(M, 'split', lv[0]))} → "
                   f"{_r(_ratio(M, 'split', lv[-1]))}, in the streets {_r(_ratio(M, 'street', lv[0]))} → "
                   f"{_r(_ratio(M, 'street', lv[-1]))}, the 360 drone {_r(_ratio(M, 'sphere', lv[0]))} → "
                   f"{_r(_ratio(M, 'sphere', lv[-1]))}; the ratios' trends per 0.1: {_seg_bits(M)}.")
        bits.append(f"City {s}: {txt}{ext}")
    head = ("In both, the swarm's lead over one drone shrinks with coverage over the first run's range, flown either "
            "way, as in the trial city. " if sw else "The swarm's trend does not hold in every city. ")
    nflat = sum(t != "up" for t in sp)
    head += ("So does the 360 drone's, by less than in the trial city. " if nflat == 0 else
             "The 360 drone's lead shrinks less than in the trial city, and its interval reaches 1 in "
             + ("both. " if nflat == len(sp) else "one of them. "))
    return head + "</p><p>" + "</p><p>".join(bits)


def _sens_text(A, lo, hi):
    out = []
    for key, what in (("walk", "With S12's walk instead of the coverage search"),
                      ("start", "With a hat credited at its first sight instead of at the press")):
        M = A.get(key)
        if not M:
            out.append(f"{what}: not flown yet.")
            continue
        lv = _lv(M)
        sl, txt = _city_bits(M, lv[0], lv[-1])
        sw = all(_trend(sl[c]) == "up" for c in ("split", "street"))
        tail = ("The swarm's lead shrinks with density here too, flown either way" if sw else
                "Here the swarm's trend is not clear flown both ways")
        tail += ("; so does the 360 drone's." if _trend(sl["sphere"]) == "up" else
                 "; the 360 drone's ratio does not clearly change.")
        out.append(f"{what} (the first run's eight levels only), {txt} {tail}")
    return "</p><p>".join(out)


def reading(A):
    M = A["main"]
    lv = _lv(M)
    lo, base, hi = lv[0], "base", lv[-1]
    f_lv = [x for x in lv if x in S.LEVELS_FIRST]
    flo, fhi = f_lv[0], f_lv[-1]                  # the first run's range: s0.45 .. w1.50
    a = M["alphas"]
    c = lambda cond, lid: _cell(M, cond, lid) or {}   # noqa: E731
    R = lambda cond, lid: _ratio(M, cond, lid)          # noqa: E731
    P = lambda k, lid: _pair(M, k, lid)                 # noqa: E731
    sl = {x: _slope(M, x) for x in S.COND}
    sr = {x: _slope(M, x, ratio=True) for x in S.COND}
    sw_f = [sl[x]["factor"] for x in SWARMS if sl.get(x)]
    saved = lambda x: 1 - R(x, base)["ratio"] if R(x, base) else None   # noqa: E731
    off = walker_offsets()
    seg = {x: {s: _seg(M, x, s) for s in ("low", "first", "high")} for x in S.COND}
    segw = {x: {s: TREND_WORD.get(_trend(seg[x][s])) for s in ("low", "high")} for x in S.COND}
    n_ext = min((p["n"] for x in S.MAIN_CONDS for p in M["series"].get(x, []) if p["level"] in S.LEVELS_EXT), default=0)
    cross_street, cross_split = _crossing(M, "street"), _crossing(M, "split")
    last_fast_split = _last_faster(M, "split")
    wr = lambda cond, lid: c(cond, lid).get("wrapped")   # noqa: E731
    above1_street = next((lid for lid in lv if R("street", lid) and R("street", lid)["lo"] > 1), None)

    def ph(cond, lid, f):
        return c(cond, lid).get(f"{f}_mean")

    def btw(cond, lid):
        return ph(cond, lid, "between")

    up = [lid for lid in lv if lv.index(lid) >= lv.index(base)]
    ss_up = [P("split/street", lid)["ratio"] for lid in up if P("split/street", lid)]

    def seen_ratio(lid):
        s, o = c("split", lid).get("seen_per_min"), c("single", lid).get("seen_per_min")
        return s / o if s and o else None

    sp2k = c("sphere2k", base)
    done2k = max((c("sphere2k", lid).get("done") or 0) for lid in lv)
    losses = {x: (c(x, lo).get("loss_events_per_session"), c(x, base).get("loss_events_per_session"),
                  c(x, fhi).get("loss_events_per_session"), c(x, hi).get("loss_events_per_session"))
              for x in ("street", "split", "wrap")}
    contacts = {x: (c(x, lo).get("contacts"), c(x, fhi).get("contacts"), c(x, hi).get("contacts"))
                for x in ("street", "split", "wrap")}
    lost_sess = {x: max(c(x, lid).get("lost_sessions") or 0 for lid in lv) for x in SWARMS}
    done_hi = {x: c(x, hi).get("done") for x in S.COND}
    H = [A["held"][s] for s in sorted(A.get("held") or {})]
    hsl = {x: [_slope(Mh, x) for Mh in H] for x in ("single", "split", "street")}
    hsr = {x: [_slope(Mh, x, ratio=True) for Mh in H] for x in ("split", "street", "sphere")}
    hseg = {x: {s: [_seg(Mh, x, s) for Mh in H] for s in ("low", "high")} for x in ("split", "street", "sphere")}
    sens_sp = {k: _slope(A.get(k), "sphere", ratio=True) for k in ("walk", "start")}
    sw_all = [sl[x] for x in SWARMS if sl.get(x)] + hsl["split"] + hsl["street"]
    nd = lambda cond, lid: c(cond, lid).get("notice_d_med")     # noqa: E731

    T = A.get("tilt") or {}

    def tl(cond, lid, k):
        x = T.get(cond, {}).get(lid)
        return (x["main"].get(k), x["tilt"].get(k)) if x else (None, None)

    loss_at = _loss_split_at(hi)
    if T.get("split", {}).get(hi):
        a0, a1 = tl("split", hi, "at_mean")
        s0, s1 = tl("street", hi, "search_mean")
        rr = T["split"][hi]["ratio"]
        rs_ = T["street"][hi]["ratio"] if T.get("street", {}).get(hi) else None
        r1 = T["single"][hi]["ratio"] if T.get("single", {}).get(hi) else None
        helped = rr and rr["hi"] < 1
        tilt_sentence = (
            f"Every session flies at internal_4's median altitude and gimbal pitch, at which a hat 1.8 m up drops out of "
            f"the bottom of the frame when it is nearer than about 9 m at a goal, and once the facades are 12 m apart the "
            f"walkers across the street are that near; so the camera's pitch was the first suspect. A check flew the "
            f"same 30 sessions again with the gimbal tilted down (−20° at a goal, −10° between goals, rule_ext.json). "
            + (f"It shortens the swarm's time at a goal at {_pc(a[hi])} ({_f(a0, 0)} → {_f(a1, 0)} s; task time "
               f"{_rs(rr)})." if helped else
               f"It does not explain it: through the blocks the swarm's time at a goal at {_pc(a[hi])} went "
               f"{_f(a0, 0)} → {_f(a1, 0)} s and its task time {_rs(rr)}, and one drone's task time {_rs(r1)}. ")
            + (f"Tilting does help the swarm kept to the streets ({_rs(rs_)}), mostly in spotting ({_f(s0, 0)} → "
               f"{_f(s1, 0)} s a goal). " if rs_ and rs_["hi"] < 1 else "")
            + (f"Nor is it mostly the drones the swarm loses: at {_pc(a[hi])} it spends {_f(loss_at[0], 0)} s at a goal "
               f"in sessions that lost none and {_f(loss_at[1], 0)} s in those that lost some, against "
               f"{_f(ph('split', fhi, 'at'), 0)} s at {_pc(a[fhi])}. The likeliest cause left, not tested, is the ring "
               f"itself: with 12 m between facades the cameras round the goal building see the ring buildings' walkers "
               f"only on the faces turned towards them, through ever narrower gaps." if loss_at else ""))
    else:
        tilt_sentence = "(The tilted-gimbal check has not been flown.)"

    def held_agree(x, s):
        """Whether both held-out cities' segment trends read as the trial city's."""
        t0 = _trend(seg[x][s])
        ts = [_trend(v) for v in hseg[x][s]]
        return bool(ts) and all(t == t0 for t in ts)

    answer = [
        f"Over the whole range, from {_pc(a[lo])} of the city built to {_pc(a[hi])}, the swarm's lead over one drone is "
        f"largest in the sparse cities and shrinks as the city fills in, but not at one rate. Below {_pc(a[flo])} it "
        f"{segw['split']['low'] or 'is not measured'}: flown through the blocks the swarm takes {_rs(R('split', lo))} of "
        f"one drone's time at {_pc(a[lo])} and {_r(R('split', flo))} at {_pc(a[flo])}, in the streets "
        f"{_r(R('street', lo))} and {_r(R('street', flo))}. From {_pc(a[flo])} to {_pc(a[fhi])} it shrinks, as the "
        f"first run found, and above it the shrinking slows ({_ss(seg['split']['first'])} per 0.1 through the blocks "
        f"over the first run's range, {_ss(seg['split']['high'])} above it; in two held-out cities "
        f"{_spread(hseg['split']['high'])}). Flown through the blocks the swarm goes {_r(R('split', fhi))} → "
        f"{_rs(R('split', hi))} and {_standing(R('split', hi))} in the densest city (at least 10% faster up to "
        f"{_pc(a[last_fast_split]) if last_fast_split else '–'} built; {', '.join(_r(_ratio(Mh, 'split', hi)) for Mh in H)} "
        f"in the held-out cities); kept to the streets it "
        + (f"falls behind one drone, at least 10% slower from {_pc(a[cross_street])} built ({_rs(R('street', hi))} at "
           f"{_pc(a[hi])}; {', '.join(_r(_ratio(Mh, 'street', hi)) for Mh in H)} in the held-out cities)."
           if cross_street else f"ends at {_rs(R('street', hi))}."),
        f"What changes is spotting the next goal. In a sparse city every system notices a goal's crowd far off (a "
        f"median {_f(nd('single', lo), 0)} m for one drone), so spotting and getting there take about "
        f"{_f(btw('single', lo), 0)} s a goal whatever flies, and the swarm's lead comes from its time at the goal. As "
        f"the buildings grow, a crowd is seen only from nearer and nearer ({_f(nd('single', hi), 0)} m in the densest "
        f"city), spotting becomes most of each goal's time, and ten cameras looking at walls spot it little sooner than "
        f"one drone ({_f(ph('split', hi, 'search'), 0)} s against {_f(ph('single', hi, 'search'), 0)} s through the "
        f"blocks). In the narrowest streets the swarm also flies slower and collides more, kept to the streets most of "
        f"all.",
        f"At today's density ({_pc(a[base])} built) the swarm through the blocks takes {_rs(R('split', base))} of one "
        f"drone's time, the swarm in the streets {_rs(R('street', base))}, the 360 drone {_rs(R('sphere', base))}.",
    ]
    reading_short = (
        f"For the trials: the swarm's advantage belongs to the city as much as to the swarm. In today's trial city it "
        f"saves about {_f(100 * saved('split'), 0)}% of the task flown through the blocks and about "
        f"{_f(100 * saved('street'), 0)}% kept to the streets. A sparser city would grow both, up to about "
        f"{_f(100 * (1 - R('split', lo)['ratio']), 0)}%; a denser one would shrink both, and in a city of narrow "
        f"streets a swarm kept to them would be slower than one drone.")

    read = [
        f"<b>The first run's range is settled, and the extension reads its ends.</b> Over the first run's eight levels "
        f"(250 sessions a cell) every system's ratio to one drone rises with coverage with its interval clear of 1: per "
        f"0.1 of coverage the swarm through the blocks {_ss(sr['split'])}, in the streets {_ss(sr['street'])}, the 360 "
        f"drone {_ss(sr['sphere'])}. The extension ({n_ext} sessions a cell at its six new levels) fits the same slope "
        f"over each end alone (rule_ext.json): below {_pc(a[flo])} the swarm through the blocks "
        f"{_ss(seg['split']['low'])}, in the streets {_ss(seg['street']['low'])}, the 360 drone "
        f"{_ss(seg['sphere']['low'])}; above {_pc(a[fhi])} {_ss(seg['split']['high'])}, {_ss(seg['street']['high'])} "
        f"and {_ss(seg['sphere']['high'])}. Read by the rule, through the blocks the lead "
        f"{segw['split']['low'] or '–'} below and {segw['split']['high'] or '–'} above; in the streets it "
        f"{segw['street']['low'] or '–'} below and {segw['street']['high'] or '–'} above; the 360 drone's "
        f"{segw['sphere']['low'] or '–'} below and {segw['sphere']['high'] or '–'} above.",
        f"<b>Below {_pc(a[flo])} built the lead stops growing, because noticing has a range.</b> A crowd is noticed "
        f"at up to about 280 m whatever stands in the way (the fitted hazard falls off steeply there), and in a sparse "
        f"city almost nothing stands in the way: a crowd is first noticed at a median {_f(nd('single', lo), 0)} m by "
        f"one drone at {_pc(a[lo])} and {_f(nd('single', flo), 0)} m at {_pc(a[flo])}. Spotting the next goal takes "
        f"one drone {_f(ph('single', lo, 'search'), 0)} s and the swarm through the blocks "
        f"{_f(ph('split', lo, 'search'), 0)} s, and getting there {_f(ph('single', lo, 'approach'), 0)} s and "
        f"{_f(ph('split', lo, 'approach'), 0)} s, the flight over that range; neither can shrink further. What is left "
        f"is the time at the goal: one drone {_f(ph('single', lo, 'at'), 0)} s, the swarm through the blocks "
        f"{_f(ph('split', lo, 'at'), 0)} s. One drone is slow there because it circles on the streets while the "
        f"walkers circle small buildings deep in their blocks (the nearest tenth of their loops about "
        f"{_f(off[lo], 0)} m from its circle at {_pc(a[lo])}, {_f(off[base], 0)} m today), out to the side of a "
        f"forward camera; the swarm, ten cameras round the goal, is not.",
        f"<b>Above {_pc(a[fhi])} spotting is nearly all of the time between goals.</b> A crowd is noticed at a median "
        f"{_f(nd('single', fhi), 0)} m at {_pc(a[fhi])} and {_f(nd('single', hi), 0)} m at {_pc(a[hi])} (one drone; "
        f"the swarm through the blocks {_f(nd('split', fhi), 0)} and {_f(nd('split', hi), 0)} m): seen only from its "
        f"own street, once the facades close in. Getting there falls to {_f(ph('single', hi, 'approach'), 0)} s and "
        f"spotting grows to {_f(ph('single', hi, 'search'), 0)} s per goal for one drone and "
        f"{_f(ph('split', hi, 'search'), 0)} s through the blocks. The swarm's breadth is gone: its cameras look at "
        f"{_f(seen_ratio(lo), 1)} times as much of the pedestrian loops per minute as one drone at {_pc(a[lo])}, "
        f"{_f(seen_ratio(fhi), 1)} times at {_pc(a[fhi])} and {_f(seen_ratio(hi), 1)} times at {_pc(a[hi])}"
        + (" (less than one drone)" if (seen_ratio(hi) or 2) < 1 else "")
        + f", because ten cameras between close facades look at the same walls and it flies slower, "
          f"{_f(c('split', hi).get('speed_between'), 1)} m/s between goals against one drone's "
          f"{_f(c('single', hi).get('speed_between'), 1)}. The 360 drone, which sees both ways down a street at once, "
          f"spots the next goal in {_f(ph('sphere', hi, 'search'), 0)} s.",
        f"<b>Kept to narrow streets the swarm breaks down.</b> In the streets its drone-drone loss events per session "
        f"go from {_f(losses['street'][2], 2)} at {_pc(a[fhi])} to {_f(losses['street'][3], 2)} at {_pc(a[hi])}, and "
        f"its building contacts from {_f(contacts['street'][1], 1)} to {_f(contacts['street'][2], 1)}; it finished "
        f"{_pc(done_hi['street'], 0)} of its sessions at {_pc(a[hi])} against one drone's {_pc(done_hi['single'], 0)}"
        + (f", and in {_pc(lost_sess['street'], 0)} of them it fell under four drones" if lost_sess['street'] else "")
        + f". Through the blocks the same city costs {_f(losses['split'][3], 2)} loss events and "
          f"{_f(contacts['split'][2], 1)} contacts a session. The law was tuned for today's 25 m between facades "
          f"(S6-S11); at 12 m the formation, 31 m across at hover, cannot fit a street.",
        f"<b>Flying through the blocks and wrapping keep the swarm ahead of the swarm in the streets at every "
        f"density, but not of one drone.</b> Against the swarm kept to the streets it takes "
        f"{_r(P('split/street', lo))} of the time in the sparsest city and {_f(min(ss_up))}–{_f(max(ss_up))}× from "
        f"today's density up. Against one drone, what carried it through the first run's range was the wrap at the "
        f"goal: {_f(ph('split', base, 'at'), 0)} s at a goal today and {_f(ph('split', fhi, 'at'), 0)} s at "
        f"{_pc(a[fhi])}, against one drone's {_f(ph('single', base, 'at'), 0)} and {_f(ph('single', fhi, 'at'), 0)} s. "
        f"Above that its time at a goal rises, {_f(ph('split', 'w0.00', 'at'), 0)} s at {_pc(a['w0.00'])}, "
        f"{_f(ph('split', 'g1.50', 'at'), 0)} s at {_pc(a['g1.50'])} and {_f(ph('split', hi, 'at'), 0)} s at "
        f"{_pc(a[hi])} (one drone {_f(ph('single', hi, 'at'), 0)} s), although the formation still has the goal "
        f"building wrapped for {_pc(wr('split', fhi), 0)} to {_pc(wr('split', hi), 0)} of that time. "
        + tilt_sentence + " With spotting already level, little is left of its lead.",
        f"<b>In the densest city the 360 drone catches the swarm, in the trial city at least.</b> Its lead over one "
        f"drone does not change above {_pc(a[fhi])} ({_ss(seg['sphere']['high'])} per 0.1): {_rs(R('sphere', hi))} at "
        f"{_pc(a[hi])}, where the swarm through the blocks takes {_rs(P('split/sphere', hi))} of its time; it sees "
        f"both ways down a street at once. In a sparse city the order is the other way round (the swarm through the "
        f"blocks {_r(P('split/sphere', lo))} of the 360 drone's time at {_pc(a[lo])}). This does not reproduce: in "
        f"the held-out cities the swarm through the blocks takes "
        f"{' and '.join(_rs(_pair(Mh, 'split/sphere', hi)) for Mh in H)} of the 360 drone's time at {_pc(a[hi])}, "
        f"level or faster, so which of the two is quicker in the densest city is not settled.",
        f"<b>One drone's curve depends on how it searches a goal.</b> Circling on the streets its task time is "
        f"{_f(c('single', lo).get('rmst'), 0)} s at {_pc(a[lo])}, {_f(c('single', base).get('rmst'), 0)} s today and "
        f"{_f(c('single', hi).get('rmst'), 0)} s at {_pc(a[hi])}. Flown internal_4's way (round the ring buildings, "
        f"stopping to look) it is {_r(P('single_i4/single', lo))} of circling in the sparsest city and "
        f"{_r(P('single_i4/single', hi))} in the densest; against that pilot the swarm through the blocks goes "
        f"{_r(P('split/single_i4', lo))} → {_r(P('split/single_i4', hi))}.",
        f"<b>The held-out cities.</b> Over the first run's range two more cities of the same design agree for both "
        f"swarms (ratio slopes {_spread(hsr['split'])} through the blocks, {_spread(hsr['street'])} in the streets), "
        f"and so do both checks on the method below. At the new levels ({min((p['n'] for Mh in H for p in Mh['series'].get('single', []) if p['level'] in S.LEVELS_EXT), default=0)} sessions a cell) "
        + ("their trends at both ends read as the trial city's for both swarms."
           if all(held_agree(x, s) for x in ("split", "street") for s in ("low", "high")) else
           "their trends at the ends do not all read as the trial city's: "
           + "; ".join(f"{NAME[x]} {'below' if s == 'low' else 'above'} the first run's range "
                       f"{TREND_WORD.get(_trend(seg[x][s]), '–')} in the trial city ({_ss(seg[x][s])}) and "
                       f"{' / '.join(TREND_WORD.get(_trend(v), '–') for v in hseg[x][s])} in the held-out cities "
                       f"({', '.join(_ss(v) for v in hseg[x][s])})"
                       for x in ("split", "street") for s in ("low", "high") if not held_agree(x, s))
           + ". A held-out cell has 40 sessions against the trial city's 150, so its intervals are wider; what all three "
             "cities agree on is the level each ratio reaches: the swarm through the blocks within about 10% of one "
             "drone in the densest city and the swarm in the streets slower than it.")
        + f" The 360 drone's lead shrinks less there over the first run's range ({_spread(hsr['sphere'])}) and does not "
          f"clearly shrink in either check ({_spread(list(sens_sp.values()))}).",
        f"<b>On today's 2K stream the 360 drone did not finish.</b> At most {_pc(done2k, 0)} of its sessions found all "
        f"three hats in 30 minutes at any of the first run's densities (today's restricted mean "
        f"{_f(sp2k.get('rmst'), 0)} s), because a hat a third as sharp is recognised only close up (a median "
        f"{_f(sp2k.get('rec_d_med'), 0)} m, against {_f(c('sphere', base).get('rec_d_med'), 0)} m at the feeds' "
        f"sharpness). It was not flown at the new levels.",
        "<b>What this cannot say.</b> The rates of noticing a crowd and recognising a hat were fitted to internal_4's "
        "pilots in today's city and are used unchanged at every density; only what is in view changes, so the ends of "
        "the range are the furthest extrapolation. Above 25.6% the pedestrians walk in the road (1.1-1.5 m off a "
        "facade that has reached the kerb or passed it), and the swarm law was tuned for today's streets. The coverage "
        "search is one strategy (S12's walk is the check below, over the first run's levels), and the replica has no "
        "altitude, so a dense city's taller views over the roofs are not modelled.",
    ]

    notes = dict(
        answer_intro=(f"Task time from the start line to the third hat, for one drone, the 360 drone and the swarm "
                      f"flown two ways, at {len(lv)} densities of the trial city's design: every building kept where "
                      f"it stands and resized, from {_pc(a[lo])} of the city's area built to {_pc(a[hi])}. Today's "
                      f"trial city is {_pc(a[base])}. The first run flew {_pc(a[flo])} to {_pc(a[fhi])} (250 sessions "
                      f"a cell); the extension added {len([x for x in lv if x in S.LEVELS_EXT])} levels beyond both "
                      f"ends ({n_ext} sessions a cell). Simulated sessions, every condition facing the same goals and "
                      f"hats at every density."),
        ratio_text=(f"Below 1 a system is faster than one drone. Every ratio is lowest in the sparse cities and rises "
                    f"through the first run's range. By the densest city the swarm through the blocks stays ahead, "
                    f"{_rs(R('split', hi))}, while the swarm in the streets takes {_rs(R('street', hi))}."),
        scaling_intro=("One drone's task time changes much less across the densities than any swarm's. The tables "
                       "below fit how fast each grows, over the first run's range and over each end."),
        slope_text=(f"Per 0.1 of coverage over the first run's eight levels (a little more than the step from today's "
                    f"city to its densest), one drone's task time is multiplied by {_f(sl['single']['factor'])} and the "
                    f"swarms' by {_f(min(sw_f))}–{_f(max(sw_f))}. Each swarm's ratio to one drone grows by about the "
                    f"same factor: the denser the city, the less the swarm gains."),
        segment_text=(f"The same fit over each end of the range alone. Below {_pc(a[flo])}: through the blocks "
                      f"{_ss(seg['split']['low'])}, in the streets {_ss(seg['street']['low'])}. Above {_pc(a[fhi])}: "
                      f"through the blocks {_ss(seg['split']['high'])}, in the streets {_ss(seg['street']['high'])}. "
                      f"A segment fits fewer levels and fewer sessions than the first run, so its interval is wider."),
        phase_text=(f"A goal's time is the time between goals (from the last hat's press until the pilot reaches this "
                    f"goal) and the time at the goal (until its hat's press). Between goals splits where the goal's "
                    f"crowd is noticed: spotting it, then getting there. In a sparse city a crowd is noticed far off "
                    f"(one drone at a median {_f(nd('single', lo), 0)} m at {_pc(a[lo])}), so spotting is short "
                    f"({_f(ph('single', lo, 'search'), 0)} s per goal) and getting there takes "
                    f"{_f(ph('single', lo, 'approach'), 0)} s; in the densest it is noticed at "
                    f"{_f(nd('single', hi), 0)} m, spotting takes {_f(ph('single', hi, 'search'), 0)} s and getting "
                    f"there {_f(ph('single', hi, 'approach'), 0)} s. Between goals one drone goes "
                    f"{_f(btw('single', lo), 0)} → {_f(btw('single', hi), 0)} s per goal and the swarm through the "
                    f"blocks {_f(btw('split', lo), 0)} → {_f(btw('split', hi), 0)} s. At a goal one drone takes "
                    f"{_f(ph('single', lo, 'at'), 0)} s in the sparsest city, {_f(ph('single', base, 'at'), 0)} s "
                    f"today and {_f(ph('single', hi, 'at'), 0)} s in the densest; the swarm through the blocks, which "
                    f"wraps the goal building, {_f(ph('split', lo, 'at'), 0)}, {_f(ph('split', base, 'at'), 0)} and "
                    f"{_f(ph('split', hi, 'at'), 0)} s; circling on the streets instead, the swarm "
                    f"{_f(ph('street', lo, 'at'), 0)}, {_f(ph('street', base, 'at'), 0)} and "
                    f"{_f(ph('street', hi, 'at'), 0)} s."),
        see_text=(f"The distance a crowd is first noticed at falls alike for every system, from about "
                  f"{_f(nd('split', lo), 0)} m to about {_f(nd('split', hi), 0)} m. The swarm looks at "
                  f"{_f(seen_ratio(lo), 1)} times as much of the city's pedestrian loops per minute as one drone in the "
                  f"sparsest city, {_f(seen_ratio(base), 1)} times today and {_f(seen_ratio(hi), 1)} times in the "
                  f"densest, and between goals it slows more than one drone as the buildings grow "
                  f"({_f(c('split', lo).get('speed_between'), 1)} → {_f(c('split', hi).get('speed_between'), 1)} m/s, "
                  f"against {_f(c('single', lo).get('speed_between'), 1)} → "
                  f"{_f(c('single', hi).get('speed_between'), 1)}). Hats are recognised a few metres closer in a "
                  f"denser city, by every system."),
        ladder_text=(f"Seeing every way at once (the 360 drone ÷ one drone) is worth {_r(P('sphere/single', lo))} in "
                     f"the sparsest city, {_r(P('sphere/single', base))} today and {_r(P('sphere/single', hi))} in the "
                     f"densest; ten distributed cameras on the streets (the swarm in the streets ÷ one drone) "
                     f"{_r(P('street/single', lo))}, {_r(P('street/single', base))} and {_r(P('street/single', hi))}; "
                     f"flying through the blocks and wrapping (÷ the swarm in the streets) {_r(P('split/street', lo))}, "
                     f"{_r(P('split/street', base))} and {_r(P('split/street', hi))}, the step that keeps the swarm "
                     f"ahead once the city fills in."),
        loss_text=(f"Drone-drone loss events per session rise with the buildings' size: in the streets "
                   f"{_f(losses['street'][0], 3)} in the sparsest city, {_f(losses['street'][1], 3)} today, "
                   f"{_f(losses['street'][2], 3)} at {_pc(a[fhi])} and {_f(losses['street'][3], 2)} at {_pc(a[hi])}; "
                   f"through the blocks {_f(losses['split'][0], 3)}, {_f(losses['split'][1], 3)}, "
                   f"{_f(losses['split'][2], 3)} and {_f(losses['split'][3], 2)}, with the neighbour shield on. "
                   + (f"The swarm in the streets fell under four drones in up to {_pc(lost_sess['street'], 1)} of a "
                      f"level's sessions." if lost_sess['street'] else "No session fell under four drones.")),
        cities_intro=("The trial city's design at every density (each building resized where it stands), and the "
                      "study's own flights replayed: a typical session in the sparsest and densest cities, at the ends "
                      "of the first run's range and today, and the session where a swarm lost the most drones."),
        goal_text=("One goal of the main run's first session (goal draw 2000), drawn at the chosen density: the goal "
                   "building, the ring of buildings round it with their walkers' loops, the circle flown round it on the "
                   "streets, and its zone. The goal and its walkers are the same at every density; only the buildings' "
                   "size changes."),
        flights_intro=("Each flight is re-flown from its session's seed with a tape and kept only if it reproduces the "
                       "stored session exactly. Pick a session, then a condition."),
        details_intro="The two held-out cities, the two sensitivities, every cell of the trial city, and the calibration "
                      "against internal_4.",
        held_text=_held_text(A, lo, hi),
        tilt_text=(tilt_sentence + " The primary results keep internal_4's pitch at every density." if T else ""),
        sens_text=_sens_text(A, lo, hi),
        calib_text=("Before the main run the model was checked against internal_4 at today's density, each system "
                    "flown the way internal_4's pilots flew it. It was read before the main run and recorded in "
                    "rule.json; nothing was changed after it."),
        goal=goal_geometry(),
    )
    return dict(answer=answer, reading_short=reading_short, reading=read, notes=notes)
