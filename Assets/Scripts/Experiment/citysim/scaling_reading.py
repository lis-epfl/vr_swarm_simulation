"""S13 Density Scaling: the page's prose, read from the numbers (scaling_results.assemble). The sentences that
interpret were written after the main run was read (2026-11-21); every number in them comes from A, so a rebuild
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


def _city_bits(M, lo, hi):
    sl = {c: _slope(M, c, ratio=True) for c in ("split", "street", "sphere")}
    return sl, (f"the swarm through the blocks takes {_r(_ratio(M, 'split', lo))} of one drone's time in the sparsest "
                f"city and {_r(_ratio(M, 'split', hi))} in the densest, the swarm in the streets "
                f"{_r(_ratio(M, 'street', lo))} and {_r(_ratio(M, 'street', hi))}, the 360 drone "
                f"{_r(_ratio(M, 'sphere', lo))} and {_r(_ratio(M, 'sphere', hi))}. Per 0.1 of coverage one drone's "
                f"time grows {_ss(_slope(M, 'single'))}, and the ratios to it {_ss(sl['split'])} through the blocks, "
                f"{_ss(sl['street'])} in the streets and {_ss(sl['sphere'])} for the 360 drone.")


def _held_text(A, lo, hi):
    H = A.get("held") or {}
    if not H:
        return "Not flown yet."
    bits, sw, sp = [], True, []
    for s, M in sorted(H.items()):
        sl, txt = _city_bits(M, lo, hi)
        sw &= all(_trend(sl[c]) == "up" for c in ("split", "street"))
        sp.append(_trend(sl["sphere"]))
        bits.append(f"City {s}{'' if _complete(M, 100) else ' (still running)'}: {txt}")
    head = ("In both, the swarm's lead over one drone shrinks with coverage, flown either way, as in the trial city. "
            if sw else "The swarm's trend does not hold in every city. ")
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
        sl, txt = _city_bits(M, lo, hi)
        sw = all(_trend(sl[c]) == "up" for c in ("split", "street"))
        tail = ("The swarm's lead shrinks with density here too, flown either way" if sw else
                "Here the swarm's trend is not clear flown both ways")
        tail += ("; so does the 360 drone's." if _trend(sl["sphere"]) == "up" else
                 "; the 360 drone's ratio does not clearly change.")
        out.append(f"{what}{'' if _complete(M, 1) else ' (still running)'}, {txt} {tail}")
    return "</p><p>".join(out)


def reading(A):
    M = A["main"]
    lv = [lid for lid in S.LEVEL_IDS if lid in M["alphas"]]
    lo, base, hi = lv[0], "base", lv[-1]
    a = M["alphas"]
    c = lambda cond, lid: _cell(M, cond, lid) or {}   # noqa: E731
    R = lambda cond, lid: _ratio(M, cond, lid)          # noqa: E731
    P = lambda k, lid: _pair(M, k, lid)                 # noqa: E731
    sl = {x: _slope(M, x) for x in S.COND}
    sr = {x: _slope(M, x, ratio=True) for x in S.COND}
    sw_f = [sl[x]["factor"] for x in SWARMS if sl.get(x)]
    saved = lambda x: 1 - R(x, base)["ratio"] if R(x, base) else None   # noqa: E731
    off = walker_offsets()

    def ph(cond, lid, f):
        return c(cond, lid).get(f"{f}_mean")

    def btw(cond, lid):
        return ph(cond, lid, "search") + ph(cond, lid, "approach")

    up = [lid for lid in lv if lv.index(lid) >= lv.index(base)]
    ss_up = [P("split/street", lid)["ratio"] for lid in up if P("split/street", lid)]

    def seen_ratio(lid):
        s, o = c("split", lid).get("seen_per_min"), c("single", lid).get("seen_per_min")
        return s / o if s and o else None

    sp2k = c("sphere2k", base)
    done2k = max((c("sphere2k", lid).get("done") or 0) for lid in lv)
    losses = {x: (c(x, lo).get("loss_events_per_session"), c(x, base).get("loss_events_per_session"),
                  c(x, hi).get("loss_events_per_session")) for x in ("street", "split")}
    contacts = {x: (c(x, lo).get("contacts"), c(x, hi).get("contacts")) for x in ("street", "split")}
    lost_sess = max(c(x, lid).get("lost_sessions") or 0 for x in SWARMS for lid in lv)
    H = [A["held"][s] for s in sorted(A.get("held") or {})]
    hsl = {x: [_slope(Mh, x) for Mh in H] for x in ("single", "split", "street")}
    hsr = {x: [_slope(Mh, x, ratio=True) for Mh in H] for x in ("split", "street", "sphere")}
    sens_sp = {k: _slope(A.get(k), "sphere", ratio=True) for k in ("walk", "start")}
    sw_all = [sl[x] for x in SWARMS if sl.get(x)] + hsl["split"] + hsl["street"]

    answer = [
        f"As the city fills in, the swarm's lead over one drone shrinks. Flown through the blocks it takes "
        f"{_rs(R('split', lo))} of one drone's task time in the sparsest city ({_pc(a[lo])} built) and "
        f"{_rs(R('split', hi))} in the densest ({_pc(a[hi])}); kept to the streets {_rs(R('street', lo))} and "
        f"{_rs(R('street', hi))}, no lead at all. The 360 drone goes from {_r(R('sphere', lo))} to {_r(R('sphere', hi))}, and "
        f"changes less in two other cities of the same design.",
        f"One drone's time hardly moves with density (×{_f(sl['single']['factor'])} per 0.1 of coverage, "
        f"{_spread(hsl['single'])} in two other cities of the same design) while every swarm's grows "
        f"({_spread(sw_all)} in all three). Both take longer to reach each goal in a denser city, the "
        f"swarm more so: it then notices the next goal no sooner than one drone does and flies more slowly among the "
        f"bigger buildings. One drone meanwhile finds each hat faster as the walkers come nearer the street it circles "
        f"on, which keeps its total nearly flat.",
        f"At today's density ({_pc(a[base])} built) the swarm through the blocks takes {_rs(R('split', base))} of one "
        f"drone's time, the swarm in the streets {_rs(R('street', base))}, the 360 drone {_rs(R('sphere', base))}.",
    ]
    reading_short = (
        f"For the trials: the swarm's advantage belongs to the city as much as to the swarm. In today's trial city it "
        f"saves about {_f(100 * saved('split'), 0)}% of the task flown through the blocks and about "
        f"{_f(100 * saved('street'), 0)}% kept to the streets; a denser city would shrink both, a sparser one grow them.")

    read = [
        f"<b>The direction is settled.</b> With 250 sessions a cell, every system's ratio to one drone rises with "
        f"coverage with its interval clear of 1 (all but the 360 drone on the 2K stream, which sits at the cap), which "
        f"the rule written before the run calls the advantage shrinking: "
        f"per 0.1 of coverage the swarm through the blocks {_ss(sr['split'])}, in the streets {_ss(sr['street'])}, the "
        f"360 drone {_ss(sr['sphere'])}. The swarm flown through the blocks stays at least 10% faster than one drone at "
        f"every density; kept to the streets it is equivalent to one drone by {_pc(a['w2.15'])} built. Two more cities "
        f"of the same design, with their own streets and goals, agree for both swarms (ratio slopes "
        f"{_spread(hsr['split'])} through the blocks, {_spread(hsr['street'])} in the streets), and so do both "
        f"checks on the method below. The 360 drone's lead shrinks less there ({_spread(hsr['sphere'])}) and "
        f"does not clearly shrink in either check ({_spread(list(sens_sp.values()))}"
        f"{' in both' if _spread(list(sens_sp.values())).count('–') == 0 else ''}), so that part of the result "
        f"belongs more to the trial city.",
        f"<b>Most of the swarm's lead is lost between goals.</b> In the sparsest city it notices the next goal's "
        f"crowd {_f(ph('split', lo, 'search'), 0)} s into the search against one drone's {_f(ph('single', lo, 'search'), 0)} "
        f"s (means per goal), because its ten cameras see across the open blocks; in the densest, "
        f"{_f(ph('split', hi, 'search'), 0)} s against {_f(ph('single', hi, 'search'), 0)} s. It looks at "
        f"{_f(seen_ratio(lo), 1)} times as much of the city's pedestrian loops per minute as one drone in the sparsest "
        f"city and {_f(seen_ratio(hi), 1)} times in the densest, and between goals its speed falls from "
        f"{_f(c('split', lo).get('speed_between'), 1)} to {_f(c('split', hi).get('speed_between'), 1)} m/s (one drone's "
        f"from {_f(c('single', lo).get('speed_between'), 1)} to {_f(c('single', hi).get('speed_between'), 1)}). At a "
        f"goal, wrapping keeps most of its lead at every density: {_f(ph('split', lo, 'at'), 0)} s and "
        f"{_f(ph('split', hi, 'at'), 0)} s against one drone's {_f(ph('single', lo, 'at'), 0)} s and "
        f"{_f(ph('single', hi, 'at'), 0)} s.",
        f"<b>One drone's flat curve is partly how it was flown.</b> It circles each goal on the streets, and the "
        f"buildings' size decides how near that circle passes the walkers: the nearest tenth of the walkers' loops lie "
        f"about {_f(off[lo], 0)} m from it in the sparsest city and {_f(off[hi], 0)} m in the densest, out to the side "
        f"of a forward camera. A pilot could cut in over a sparse city's open blocks. Flown internal_4's way (round the "
        f"ring buildings, stopping to look) one drone is {_r(P('single_i4/single', lo))} of circling in the sparsest "
        f"city and {_r(P('single_i4/single', hi))} in the densest, and its time grows {_ss(sl['single_i4'])} per 0.1; "
        f"against it the swarm's lead still shrinks (wrapping from the streets {_r(P('wrap/single_i4', lo))} → "
        f"{_r(P('wrap/single_i4', hi))}, through the blocks {_r(P('split/single_i4', lo))} → "
        f"{_r(P('split/single_i4', hi))}).",
        f"<b>What keeps the swarm ahead in a dense city is flying through the blocks and wrapping.</b> Against the "
        f"swarm kept to the streets it takes {_r(P('split/street', lo))} of the time in the sparsest city and "
        f"{_f(min(ss_up))}–{_f(max(ss_up))}× from today's density up, and most of that is the "
        f"wrap at the goal (wrapping from the streets ÷ circling on them: {_r(P('wrap/street', lo))} → "
        f"{_r(P('wrap/street', hi))}).",
        f"<b>The price in drones grows with density.</b> Drone-drone loss events per session go from "
        f"{_f(losses['street'][0], 3)} to {_f(losses['street'][2], 3)} in the streets and from "
        f"{_f(losses['split'][0], 3)} to {_f(losses['split'][2], 3)} through the blocks (today "
        f"{_f(losses['street'][1], 3)} and {_f(losses['split'][1], 3)}), with the neighbour shield on, and building "
        f"contacts from {_f(contacts['street'][0], 2)} to {_f(contacts['street'][1], 1)} and "
        f"{_f(contacts['split'][0], 2)} to {_f(contacts['split'][1], 1)} per session. "
        + ("No session fell under four drones. " if lost_sess == 0 else "")
        + "These are the replica's; S9 found Unity losing about 1.75 times as many as its replica twins.",
        f"<b>On today's 2K stream the 360 drone did not finish.</b> At most {_pc(done2k, 0)} of its sessions found all "
        f"three hats in 30 minutes at any density (today's restricted mean {_f(sp2k.get('rmst'), 0)} s), because a "
        f"hat a third as sharp is recognised only close up (a median {_f(sp2k.get('rec_d_med'), 0)} m, against "
        f"{_f(c('sphere', base).get('rec_d_med'), 0)} m at the feeds' sharpness). At the feeds' sharpness it is "
        f"{_r(R('sphere', base))} of one drone today. Which stream is modelled decides where the 360 drone stands, as "
        f"in S12.",
        "<b>What this cannot say.</b> The rates of noticing a crowd and recognising a hat were fitted to internal_4's "
        "pilots in today's city and are used unchanged at every density; only what is in view changes. If people notice "
        "a crowd differently against open lawns, or glimpsed between close facades, the curves move. The coverage "
        "search is one strategy (S12's walk is the check below), and the replica has no altitude, so a dense city's "
        "taller views over the roofs are not modelled. Densities above 25.6% need narrower streets or larger blocks, "
        "which change what the swarm can fly (S5).",
    ]

    notes = dict(
        answer_intro=(f"Task time from the start line to the third hat, for one drone, the 360 drone and the swarm "
                      f"flown two ways, at eight densities of the trial city's design: every building kept where it "
                      f"stands and resized, from {_pc(a[lo])} of the city's area built to {_pc(a[hi])}. Today's trial "
                      f"city is {_pc(a[base])}. Simulated sessions, every condition facing the same goals and hats at "
                      f"every density."),
        ratio_text=(f"Below 1 a system is faster than one drone. Every ratio rises with coverage: by the densest city "
                    f"the swarm in the streets takes one drone's time, {_rs(R('street', hi))}, while the swarm through "
                    f"the blocks stays ahead, {_rs(R('split', hi))}."),
        scaling_intro=("One drone's task time is nearly flat across the densities while every swarm's climbs. The "
                       "charts below take each goal's time apart to show where the difference comes from."),
        slope_text=(f"Per 0.1 of coverage (a little more than the step from today's city to the densest), one drone's "
                    f"task time is multiplied by {_f(sl['single']['factor'])} and the swarms' by {_f(min(sw_f))}–"
                    f"{_f(max(sw_f))}. Each swarm's ratio to one drone grows by about the same factor, so the slopes "
                    f"say what the ratios do: the denser the city, the less the swarm gains."),
        phase_text=(f"Each goal's time is searching (until its crowd is noticed), the approach (from then to its "
                    f"zone) and the time at the goal. In a sparse city a crowd is noticed far off (one drone at a "
                    f"median {_f(c('single', lo).get('notice_d_med'), 0)} m, against "
                    f"{_f(c('single', hi).get('notice_d_med'), 0)} m in the densest), so searching is short and the "
                    f"approach longer; in a dense city the search is what takes the time. Between goals one drone's "
                    f"time doubles from the sparsest city to the densest "
                    f"({_f(btw('single', lo), 0)} → {_f(btw('single', hi), 0)} s per goal) and the swarm through the "
                    f"blocks' grows more ({_f(btw('split', lo), 0)} → {_f(btw('split', hi), 0)} s). At a goal one "
                    f"drone gets faster ({_f(ph('single', lo, 'at'), 0)} → {_f(ph('single', hi, 'at'), 0)} s) as the "
                    f"growing buildings bring the walkers nearer its circle. The swarm through the blocks searches "
                    f"{_f(ph('split', lo, 'search'), 0)} s per goal in the sparsest city against one drone's "
                    f"{_f(ph('single', lo, 'search'), 0)}, but {_f(ph('split', hi, 'search'), 0)} against "
                    f"{_f(ph('single', hi, 'search'), 0)} in the densest, and spends about "
                    f"{_f(np.mean([ph('split', lid, 'at') for lid in lv]), 0)} s at a goal at every density. Circling "
                    f"on the streets instead, the swarm's time at a goal grows "
                    f"({_f(ph('street', lo, 'at'), 0)} → {_f(ph('street', hi, 'at'), 0)} s)."),
        see_text=(f"The distance a crowd is first noticed at falls alike for every system, from about "
                  f"{_f(c('split', lo).get('notice_d_med'), 0)} m to about {_f(c('split', hi).get('notice_d_med'), 0)} m. "
                  f"What the swarm loses is breadth and speed: it looks at {_f(seen_ratio(lo), 1)} times as much of the "
                  f"city's pedestrian loops per minute as one drone in the sparsest city and {_f(seen_ratio(hi), 1)} "
                  f"times in the densest, and between goals it slows more than one drone as the buildings grow "
                  f"({_f(c('split', lo).get('speed_between'), 1)} → {_f(c('split', hi).get('speed_between'), 1)} m/s, "
                  f"against {_f(c('single', lo).get('speed_between'), 1)} → "
                  f"{_f(c('single', hi).get('speed_between'), 1)}). Hats are recognised a few metres closer in a "
                  f"denser city, by every system."),
        ladder_text=(f"Seeing every way at once (the 360 drone ÷ one drone) is worth {_r(P('sphere/single', lo))} in "
                     f"the sparsest city and {_r(P('sphere/single', hi))} in the densest; ten distributed cameras on "
                     f"the streets (the swarm in the streets ÷ one drone) {_r(P('street/single', lo))} and "
                     f"{_r(P('street/single', hi))}, the largest gain in a sparse city and none in the densest; flying "
                     f"through the blocks and wrapping (÷ the swarm in the streets) {_r(P('split/street', lo))} and "
                     f"{_r(P('split/street', hi))}, the step that keeps the swarm ahead once the city fills in."),
        loss_text=(f"Drone-drone loss events per session rise with the buildings' size, from "
                   f"{_f(losses['street'][0], 3)} to {_f(losses['street'][2], 3)} in the streets and from "
                   f"{_f(losses['split'][0], 3)} to {_f(losses['split'][2], 3)} through the blocks, with the neighbour "
                   f"shield on." + (" No session fell under four drones." if lost_sess == 0 else "")),
        cities_intro=("The trial city's design at every density (each building resized where it stands), and the "
                      "study's own flights replayed: a typical session in the sparsest city, today's and the densest, "
                      "and the session where a swarm lost the most drones."),
        goal_text=("One goal of the main run's first session (goal draw 2000), drawn at the chosen density: the goal "
                   "building, the ring of buildings round it with their walkers' loops, the circle flown round it on the "
                   "streets, and its zone. The goal and its walkers are the same at every density; only the buildings' "
                   "size changes."),
        flights_intro=("Each flight is re-flown from its session's seed with a tape and kept only if it reproduces the "
                       "stored session exactly. Pick a session, then a condition."),
        details_intro="The two held-out cities, the two sensitivities, every cell of the trial city, and the calibration "
                      "against internal_4.",
        held_text=_held_text(A, lo, hi),
        sens_text=_sens_text(A, lo, hi),
        calib_text=("Before the main run the model was checked against internal_4 at today's density, each system "
                    "flown the way internal_4's pilots flew it. It was read before the main run and recorded in "
                    "rule.json; nothing was changed after it."),
        goal=goal_geometry(),
    )
    return dict(answer=answer, reading_short=reading_short, reading=read, notes=notes)
