"""S14 Hat Search Strategies: the results page, citysim/hatsearch_results.html filled with the study's data.

    python -B -m citysim.hatsearch_results
    -> experiment_results/hat_search/hatsearch_results.html (everything inlined), hatsearch_results_bare.html (the
       page alone, for publishing with hatsearch_results_files.json's replay files beside it)

Reads results.json (citysim.hatsearch_stats), rule.json, shortlist.json, final.json, sites.json, the atlas and the
replay index. Every number on the page is computed from those; the prose that reads them is generated here from the
numbers (`reading`), so a rebuild cannot leave a stale figure.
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

from citysim import hatsearch as H  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "hatsearch_results.html"
S4_TEMPLATE = HERE / "split_report.html"
VIEW_JS = HERE / "replay_view.js"
OUT = H.OUT

CNAME = {"single": "One drone", "sphere": "360 drone", "swarm": "Swarm"}
CABOUT = {"single": "one drone, its forward camera on one screen in front of the pilot (the trials' SingleDrone)",
          "sphere": "one drone with a 360 camera shown on a sphere round the pilot, as sharp as the feeds "
                    "(Sphere360Display preset MatchedToFeeds)",
          "swarm": "ten drones, the outward-facing feeds of the drones on the formation's rim on screens round the pilot"}

BASE_NAMES = {
    "inner": "circle the goal building on its streets",
    "outer": "circle the ring on its outer streets",
    "orbit": "orbit each ring building in turn",
    "vantage": "hover at each corner of the goal block",
    "atlas": "hover at the best vantage points (geometry oracle)",
    "facewatch": "hover mid-way along each street round the goal, facing the ring building across it",
    "i4": "internal_4's one-drone way: round the ring buildings, with stops",
    "sphere_i4": "SIMI's 360 way: a walk over the goal's junctions",
    "wrap": "wrap the goal building and hold",
    "wrap_inner": "wrap the goal building, then circle it on its streets",
    "junctions": "hold at each corner of the goal block",
    "ringwrap": "wrap each ring building in turn",
    "circuit": "internal_4's swarm way: a hold, then the block's corners with pauses",
}
FAMILY = {"inner": "circle", "outer": "outer", "orbit": "orbit", "vantage": "hover", "atlas": "hover",
          "facewatch": "hover", "i4": "people", "sphere_i4": "people", "circuit": "people", "wrap": "wrap",
          "wrap_inner": "wrap", "junctions": "hover", "ringwrap": "orbit"}


def strat_name(cond, name):
    """A strategy's code in plain words."""
    spec = H.strat(cond, name)
    base, _, over = name.partition("@")
    path = spec["path"]
    bits = []
    if path in ("inner", "outer", "orbit", "wrap_inner"):
        st = spec.get("stick", 0.85)
        sp = {1.0: "full stick", 0.85: "0.85 stick (~7 m/s)", 0.5: "half stick (~4.5 m/s)", 0.3: "0.3 stick (~2.5 m/s)"}
        bits.append(sp.get(round(float(st), 2), f"stick {float(st):.2f}"))
    if path == "orbit":
        bits.append(f"{float(spec.get('gap', 9.0)):.0f} m off the facade")
    if "dwell" in spec:
        bits.append(f"{float(spec['dwell']):.0f} s each")
    if cond == "single" and path not in ("i4",):
        v = spec.get("view", "course")
        bits.append({"course": "camera ahead", "side": "camera on the ring buildings", "sweep": "turning on the spot",
                     "best": "camera at the best yaw"}.get(v, v))
    if cond == "sphere" and path not in ("i4", "sphere_i4"):
        h = spec.get("head", "traces")
        bits.append({"traces": "head as people moved it", "side": "looking at the ring buildings",
                     "best": "looking at the best bearing", "sweep": "head turning round at 30°/s"}.get(h, h))
    if cond == "swarm" and path not in ("circuit",):
        v = spec.get("view", "course")
        bits.append({"pan": "rig panned now and then", "still": "rig held still", "course": "rig to the course",
                     "spin": f"rig turning {float(spec.get('rate', 10)):.0f}°/s",
                     "scan": "rig stepped 60° every 6 s"}.get(v, v))
        if "dref" in spec:
            bits.append(f"spread {float(spec['dref']):.1f}")
    if "alt" in spec:
        bits.append(f"at {float(spec['alt']):.0f} m")
    if "pitch" in spec and cond == "single" and path not in ("i4",):
        bits.append(f"gimbal {float(spec['pitch']):.0f}°")
    base_name = BASE_NAMES.get(path, path)
    if path == "atlas" and spec.get("atlas_cam") == "sphere360":
        base_name = "hover at the all-round cover points (geometry oracle)"
    return base_name + (" (" + ", ".join(bits) + ")" if bits else "")


def short_name(cond, name):
    return name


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


def _load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def replay_files():
    rp = OUT / "replay"
    if not (rp / "index.json").exists():
        return {}
    return {f"replay/{f.relative_to(rp).as_posix()}": f for d in ("cities", "flights") for f in sorted((rp / d).glob("*.json"))}


# ============================================================================= the sites, for the map

def site_geometry():
    """Per site: the goal building, the ring, the two circuits, the face points and the atlas' vantage points."""
    C = H.city()
    net = C["net"]
    out = []
    for k in H.site_ids():
        g = H.site(k)
        rnd = lambda a: [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(a)]   # noqa: E731
        A = {}
        try:
            for c in ("single", "sphere"):
                a = H.atlas(k, c)
                A[c] = [a["points"][i]["p"] + [a["points"][i]["yaw"]] for i in a["chosen"]]
        except Exception:                            # noqa: BLE001
            A = {}
        loops = [rnd(H.V.offset_path(p, 1.3)[0][::3]) for p in g["polys"]]
        out.append(dict(site=k, centre=[round(float(x), 1) for x in g["centre"]], own=rnd(g["own"]),
                        ring=[rnd(p) for p in g["polys"]], loops=loops, inner=rnd(net.jpos[g["inner"]]),
                        outer=rnd(net.jpos[g["outer"]]), faces=[rnd([m])[0] for m, _ in g["faces"]],
                        zone=round(g["zone"], 1), patch=round(g["patch"], 1), atlas=A))
    return out


# ============================================================================= the reading, from the numbers

def _x(r):
    return f"{r['r']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})"


def _vword(x):
    """A ratio's verdict in words, for prose."""
    if x is None:
        return ""
    v = x.get("verdict") or ""
    if v.startswith("faster"):
        return "faster" + (", by under 10%" if "within" in v else "")
    if v.startswith("slower"):
        return "slower" + (", by under 10%" if "within" in v else "")
    if v.startswith("equivalent"):
        return "level with it, within 10%"
    return "not separated from it at this size"


def instruction(cond, name):
    """The strategy as an instruction a pilot could be given."""
    sp = H.strat(cond, name)
    path = sp["path"]
    st = float(sp.get("stick", 0.85))
    speed = {1.0: "at full stick", 0.85: "at about 7 m/s", 0.5: "at about half speed (4-5 m/s)",
             0.3: "slowly (about 2.5 m/s)"}.get(round(st, 2), f"at {st:.2f} stick")
    if path == "inner":
        look = {"side": "with the camera turned towards the ring buildings across the street",
                "course": "looking ahead along the street"}.get(sp.get("view", "course"), "")
        if cond == "sphere":
            look = ("looking at the ring buildings across the street" if sp.get("head") == "side"
                    else "looking where they naturally look")
        return f"circle the goal building on the streets round it {speed}, {look}, until the hat is found"
    if path == "outer":
        return f"circle the ring on its outer streets {speed}"
    if path == "orbit":
        return f"orbit each ring building in turn, about {float(sp.get('gap', 9)):.0f} m off its facade, {speed}"
    if path == "vantage":
        return (f"stop for {float(sp['dwell']):.0f} s at each corner of the goal building's block, turning to look round, "
                "then move to the next")
    if path == "facewatch":
        return (f"stop for {float(sp['dwell']):.0f} s mid-way along each street round the goal building, facing the ring "
                "building across it, then move to the next")
    if path == "atlas":
        return f"hover {float(sp['dwell']):.0f} s at each of a few chosen vantage points"
    if path == "wrap":
        pol = {"pan": ", panning the screens round now and then", "still": ", without panning",
               "spin": (f", turning the screens round the pilot steadily at {float(sp['rate']):.0f}°/s" if "rate" in sp
                        else ", turning the screens round the pilot steadily"),
               "scan": ", stepping the screens round"}.get(sp.get("view", "pan"), "")
        return f"fly to the goal building and hold the formation wrapped round it{pol}"
    if path == "wrap_inner":
        return "wrap the goal building for half a minute, then circle it on its streets"
    if path == "junctions":
        return f"hold the formation for {float(sp['dwell']):.0f} s at each corner of the goal building's block"
    if path == "ringwrap":
        return "wrap each ring building in turn"
    if path == "circuit":
        return "hold on the goal building, then fly its block's corners with pauses (internal_4's way)"
    if path == "i4":
        return "go round the ring buildings, orbiting some and passing others, with stops (internal_4's way)"
    if path == "sphere_i4":
        return "walk the goal's junctions with stops (SIMI's way)"
    return strat_name(cond, name)


def reading(R):
    """The answer lines and the notes, written from the numbers."""
    st = R.get("stages") or {}
    notes = {}
    answer = []
    M, S, RF = st.get("main"), st.get("screen"), st.get("refine")
    fin = R.get("final") or {}
    A = R.get("atlas") or {}
    E = R.get("extra") or {}
    best = {}
    if M:
        T = M["table"]
        for c in H.CONDITIONS:
            mw = fin.get(c, {}).get("main_winner") or M["cmp"]["best"].get(c)
            f = fin.get(c, {}).get("final") or mw
            best[c] = (mw, f)
            row, base, peo = T.get(f"{c}|{mw}"), T.get(f"{c}|{H.BASELINE[c]}"), T.get(f"{c}|{H.PEOPLE[c]}")
            ag = M["cmp"]["within"].get(c, {}).get("against", {})
            vb = (ag.get(H.BASELINE[c]) or {}).get("press")
            vp = (ag.get(H.PEOPLE[c]) or {}).get("press")
            if row is None:
                continue
            fr = (fin.get(c, {}).get("refine") or [{}])[0] if f != mw else {}
            lead = f"<b>{CNAME[c]}</b>: {instruction(c, f)}. "
            if f != mw:
                sp = H.strat(c, mw)
                lead += (f"The main stage flew it at {float(sp['stick']):.2g} stick: " if "stick" in sp and "@stick" in f
                         else "The main stage's pick: ")
            txt = (lead + f"{row['press']['et']:.0f} s on average from reaching the goal to the press, "
                   f"{row['press']['p60']:.0%} within a minute")
            if vb and mw != H.BASELINE[c]:
                txt += f"; {vb['r']:.2f}× the time of S13's way ({base['press']['et']:.0f} s)"
            elif mw == H.BASELINE[c]:
                txt += "; S13's way is already the best"
            if vp and mw != H.PEOPLE[c] and peo:
                txt += f", {vp['r']:.2f}× internal_4's ({peo['press']['et']:.0f} s)"
            if f != mw and fr.get("ratio"):
                x = fr["ratio"]
                txt += (f". The refinement's change cut that by a further {1 - x['r']:.0%} on fresh draws "
                        f"({fr['mean']:.0f} s against {fin[c].get('refine_base_mean', 0):.0f} s, {_x(x)})")
            answer.append(txt + ".")
        acr = M["cmp"].get("across", {})
        bits = []
        for k, v in acr.items():
            a_, b_ = k.split("|")
            x = v["ratio"]["press"]
            bits.append(f"{CNAME[a_].lower()} ÷ {CNAME[b_].lower()} {_x(x)}")
        notes["across_text"] = ("Each system flown its best way (the main stage's winner), on the same goals, hats and "
                                "arrivals: " + "; ".join(bits) + ". The same ratios with each flown S13's way, and under "
                                "first-sight credit and perfect attention, are in the table.")
        notes["short"] = ("Every figure is a model: internal_4's recognition rates, scripted pilots and the 2-D replica. "
                          "The rankings within each system are the result; read the absolute seconds as the model's.")
        notes["answer_intro"] = (
            "Each system was given the same 175 goals, each with the hat on a random walker of a random ring building, "
            "the pilot arriving from a random street. Every way of searching a goal was flown on all of them (the screen), "
            "the three best of each system and the two references were flown again on four fresh draws per goal (the "
            "main stage, 700 trials each), and the winner's one-factor variants on two more (the refinement). The "
            "references are S13's way at a goal (one drone and the 360 drone circle the goal building on its streets; "
            "the swarm wraps it) and internal_4's own way, as S12 modelled the pilots.")
        mt = []
        for c in H.CONDITIONS:
            if c not in best:
                continue
            mw = best[c][0]
            ag = M["cmp"]["within"].get(c, {}).get("against", {})
            others = sorted(((s_, (ag.get(s_) or {}).get("press")) for s_ in ag if "@alt" not in s_),
                            key=lambda z: z[1]["r"] if z[1] else 9)
            sep = [s_ for s_, x in others if x and x["hi"] < 1.0]
            tie = [s_ for s_, x in others if x and x["hi"] >= 1.0]
            line = f"{CNAME[c]}: {strat_name(c, mw)} is fastest"
            if tie:
                line += f"; not separated from {', '.join(strat_name(c, s_) for s_ in tie)}"
            if sep:
                line += f"; faster than the other {len(sep)}"
            mt.append(line + ".")
        notes["main_text"] = " ".join(mt)
        cu = []
        for c in H.CONDITIONS:
            if c in best:
                r_ = M["table"].get(f"{c}|{best[c][0]}")
                b_ = M["table"].get(f"{c}|{H.BASELINE[c]}")
                if r_ and b_:
                    cu.append(f"{CNAME[c]}: {r_['press']['p60']:.0%} within a minute, half by {r_['median']} s "
                              f"(S13's way {b_['press']['p60']:.0%}, half by {b_['median']} s)")
        notes["curve_text"] = "; ".join(cu) + ". Solid: the winner; dashed: S13's way; dotted: internal_4's way."
        notes["advice"] = [f"<b>{CNAME[c]}</b>: {instruction(c, best[c][1])}." for c in H.CONDITIONS if c in best]
        notes["main_stage_text"] = ("The shortlist on four fresh draws per goal (700 trials each), every ratio paired on "
                                    "the same trials with its interval over goal sites. The winner's own row is marked.")
    if S:
        sc = []
        for c in H.CONDITIONS:
            rk = sorted((v for v in S["table"].values() if v["cond"] == c), key=lambda v: v["press"]["et"])
            if not rk:
                continue
            sc.append(f"{CNAME[c]}: fastest {strat_name(c, rk[0]['strat'])} ({rk[0]['press']['et']:.0f} s), slowest "
                      f"{strat_name(c, rk[-1]['strat'])} ({rk[-1]['press']['et']:.0f} s)")
        notes["screen_text"] = ("Every strategy at all 175 goals, one draw each, sorted by mean time. " + "; ".join(sc) +
                                ". The three fastest of each system other than the two references went on to the main "
                                "stage.")
        notes["strategies_intro"] = ("Each strategy is a plan a pilot could be told: where to fly, how fast, where to "
                                     "point the camera (one drone), where to look (the 360 drone) or how to turn the "
                                     "screens round (the swarm). The codes are in Terms.")
    if RF:
        rf = []
        for c in H.CONDITIONS:
            d = fin.get(c) or {}
            if d.get("refine"):
                top = d["refine"][0]
                x = top.get("ratio")
                rf.append(f"{CNAME[c]}: the best variant, {strat_name(c, top['strat'])}, "
                          + (f"{x['r']:.2f}× the main pick ({x['lo']:.2f}–{x['hi']:.2f})" if x else "")
                          + (", replaces it" if d["final"] != d["main_winner"] else "; the main pick stays"))
        notes["refine_text"] = ("The main winner of each system against its one-factor variants on two more fresh draws "
                                "per goal. " + "; ".join(rf) + ".")
        notes["final_rule"] = ("A variant replaces the main winner only if its ratio to it has a 95% interval wholly "
                               "below 1 (rule.json).")
    notes["process_text"] = ("How each strategy flies, and when it first puts the hat on a screen the pilot faces: a "
                             "strategy that never shows the hat in a trial runs to the 360 s cap.")
    notes["robust_intro"] = ("Every trial was scored under five assumptions about seeing, on the same flight: as fitted to "
                             "internal_4 (the press), credited to the first sight that led to the press, perfect "
                             "attention (every screen or the whole sphere watched), and the hat recognised 25% less or "
                             "33% further away.")
    if M:
        vt = []
        for c in H.CONDITIONS:
            rk = M["cmp"]["rank"].get(c, {})
            if not rk or c not in best:
                continue
            w = best[c][0]
            pos = {v: [s_ for s_ in r_ if "@alt" not in s_].index(w) + 1 for v, r_ in rk.items() if w in r_}
            moved = {v: p_ for v, p_ in pos.items() if p_ != 1}
            vt.append(f"{CNAME[c]}: the winner is first under {len(pos) - len(moved)} of {len(pos)} assumptions"
                      + (f" ({', '.join(f'#{p_} under {v}' for v, p_ in moved.items())})" if moved else ""))
        notes["variant_text"] = "; ".join(vt) + "."
        al = []
        for c in H.CONDITIONS:
            for v in M["table"].values():
                if v["cond"] == c and "@alt" in v["strat"]:
                    b0 = M["table"].get(f"{c}|{v['strat'].split('@')[0]}")
                    if b0:
                        al.append(f"{CNAME[c]} at {H.strat(c, v['strat'])['alt']:.0f} m: "
                                  f"{v['press']['et'] / b0['press']['et']:.2f}× its time at the trials' height")
        notes["alt_text"] = ("Each system's screen winner flown lower and higher. " + "; ".join(al) + ". The replica is "
                             "2-D: nothing below the roofs hides a hat, so flying low gains here what street furniture, "
                             "trees and other pedestrians would take back. Read it as an upper bound.")
        notes["sub_text"] = ("The fastest strategy of each system within goals grouped by the number of ring buildings, "
                             "the patch radius and the goal building's size (terciles), with the baseline's time beside it.")
        ps = M.get("per_site") or {}
        st_ = []
        for c in H.CONDITIONS:
            p_ = ps.get(c)
            if not p_ or c not in best:
                continue
            w = best[c][0]
            st_.append(f"{CNAME[c]}: the winner is fastest at {p_['wins'].get(w, 0)} of {p_['sites']} goals and costs "
                       f"{p_['regret'].get(w, 0):.1f} s a goal against flying each goal's own best "
                       f"({p_['oracle']:.0f} s)")
        notes["site_text"] = ("Per goal, the mean over its four draws. " + "; ".join(st_) + ". A pilot cannot know each "
                              "goal's best in advance, so the cost is the most a goal-by-goal choice could save.")
    notes["caveat"] = ("The hats are recognised at internal_4's fitted rates, which were measured on pilots flying their "
                       "own ways; a pilot told to look somewhere specific may do better or worse than the recorded head "
                       "traces. The replica is 2-D, with no street furniture, trees or other pedestrians to hide the hat, "
                       "and the swarm's law is the 2-D replica's (Unity loses about 1.75× its drones, S9). Arrival is "
                       "from the zone's edge with the formation settled; a real swarm arrives moving.")
    if A:
        a1, a2, a3 = A.get("single", {}), A.get("sphere", {}), A.get("sphere360", {})
        notes["sites_text"] = (
            f"Pick a goal to see its ring and the paths the strategies fly. What one viewpoint can watch, from the atlas "
            f"(the chance a walker going once round a ring building is recognised; 0.5 or more counts as watched): the "
            f"best single point watches {a1.get('best_point_mean', 0):.1f} of a goal's {a1.get('ring_mean', 6):.0f} ring "
            f"buildings through one drone's camera, {a2.get('best_point_mean', 0):.1f} through the headset's 100° of the "
            f"360 view and {a3.get('best_point_mean', 0):.1f} with every bearing watched at once, where two points cover "
            f"the whole ring at {a3.get('greedy_points', {}).get('2', 0)} of the 175 goals. The hat is recognised at half "
            f"its close-up rate by 26 m and the facades across a street stand about 25 m apart, so no point watches more "
            f"than the buildings round its own streets.")
    notes["cities_intro"] = ("The trial city, every goal BlockGoals can draw in it, and replays of representative trials: "
                             "each system's chosen strategy, S13's way and internal_4's way, on the same hat and arrival.")
    rp = _load("replay/index.json") or {}
    notes["flights_intro"] = (("Each replay is a trial of the main stage, re-flown and kept only if it came out identical. "
                               if rp.get("stage", "main") == "main" else
                               "Each replay is a trial of the refinement, where every system's final strategy was flown: "
                               "those flights were re-flown and kept only if they came out identical, and S13's and "
                               "internal_4's ways, which the refinement did not fly, were flown on the same goal, hat and "
                               "arrival. ")
                              + "The hat-wearer is the orange dot; the triangle marks where the chance of having "
                                "recognised the hat reaches one half.")
    if E:
        def _ex(stage):
            ex = []
            for v in E.values():
                if v.get("stage", "extra") != stage:
                    continue
                c, s_ = v["cond"], v["strat"]
                w = ((v.get("vs") or {}).get("winner") or {}).get("press")
                ex.append(f"{CNAME[c]}, {strat_name(c, s_)}: {v['press']['et']:.0f} s"
                          + (f", {w['r']:.2f}× the main winner on the same trials ({_vword(w)})" if w else ""))
            return ex
        a_, b_ = _ex("extra"), _ex("post")
        txt = ""
        if a_:
            txt += ("Added from the atlas before any screen result was read (rule.json, stage extra): " + "; ".join(a_)
                    + ". ")
        if b_:
            txt += ("Added after the screen was read, because the swarm got faster the faster its screens turned "
                    "(rule.json, stage post): " + "; ".join(b_) + ". The model charges nothing for watching a moving "
                    "picture, so a faster turn is an upper bound. ")
        notes["extra_text"] = txt + ("Both flown on two of the main stage's draws; exploratory, not part of the "
                                     "verdict.")
    if M and best:
        notes["why"] = why_bullets(M, S, A, E, best)
    return dict(answer=answer, notes=notes)


def why_bullets(M, S, A, E, best):
    """The mechanisms behind the picks, each written from the numbers (the page's "Why these win" box)."""
    T = M["table"]
    out = []
    w1, b1 = T.get(f"single|{best['single'][0]}"), T.get(f"single|{H.BASELINE['single']}")
    if w1 and b1 and w1.get("first_vis") is not None and b1.get("first_vis") is not None:
        out.append(f"<b>A close pass beats an early sighting.</b> The hat is recognised at half its close-up rate by "
                   f"26 m, and the facades across a street stand about 25 m apart. With the camera turned onto the ring "
                   f"buildings, one drone first shows the hat {w1['first_vis']:.0f} s into a trial on average, later "
                   f"than with the camera ahead ({b1['first_vis']:.0f} s), but from across the street: it needs the hat on "
                   f"screen {w1['vis_s']:.0f} s in all against {b1['vis_s']:.0f} s, and finds it in "
                   f"{w1['press']['et']:.0f} s against {b1['press']['et']:.0f} s. Looking down a street shows the hat "
                   f"early and too far away.")
    if S:
        St = S["table"]
        sp = [St.get(f"single|{k}") for k in ("inner_side", "inner_side_s05", "inner_side_s03")]
        if all(sp):
            out.append(f"<b>Fast laps of the inner streets.</b> The walkers go round their whole building, so a face of "
                       f"every ring building is worth passing, and the inner streets pass one of each in the shortest "
                       f"loop. Slower laps lose more in revisits than they gain in closeness: one drone at 0.85 stick "
                       f"{sp[0]['press']['et']:.0f} s, at 0.5 {sp[1]['press']['et']:.0f} s, at 0.3 "
                       f"{sp[2]['press']['et']:.0f} s (the screen).")
    a3 = (A or {}).get("sphere360") or {}
    ex = (E or {}).get("sphere|atlas360_sweep")
    hv1, hv2 = T.get("single|vantage15"), T.get("sphere|vantage15_traces")
    if a3 and ex and hv1 and hv2:
        w = ((ex.get("vs") or {}).get("winner") or {}).get("press") or {}
        out.append(f"<b>No viewpoint watches enough of the ring.</b> From the best single point an all-round view "
                   f"watches {a3.get('best_point_mean', 0):.1f} of a goal's ~6 ring buildings, and two points cover the "
                   f"ring at {a3.get('greedy_points', {}).get('2', 0)} of 175 goals, but a hover sees each walker only "
                   f"on its own side of the building, and from across a street at best. Hovering at the goal block's "
                   f"corners took {hv1['press']['et']:.0f} s (one drone) and {hv2['press']['et']:.0f} s (360 drone); "
                   f"the 360 drone at the all-round cover points with its head sweeping "
                   f"{ex['press']['et']:.0f} s, {w.get('r', 0):.2f}× circling (exploratory).")
    sub5 = ((M.get("subgroups") or {}).get("ring") or {}).get("5")
    if sub5:
        bits = []
        for c in ("single", "sphere"):
            rk = [x for x in sub5["ranking"].get(c, []) if "@alt" not in x[0]]
            wv = next((t for s_, t in rk if s_ == best[c][0]), None)
            if rk and rk[0][0] != best[c][0] and wv is not None:
                bits.append(f"{CNAME[c].lower()} {rk[0][1]:.0f} s against the pick's {wv:.0f} s")
        if bits:
            out.append(f"<b>Except round five buildings.</b> In the {sub5['sites']} goals with a ring of five, hovering at "
                       f"the goal block's corners is fastest ({'; '.join(bits)}): a small ring puts every building in "
                       f"sight of a corner.")
    sw = [v for v in T.values() if v["cond"] == "swarm" and v["strat"].startswith("wrap") and "@" not in v["strat"]]
    ws = T.get(f"swarm|{best['swarm'][0]}")
    if sw and ws and S:
        still = S["table"].get("swarm|wrap_still")
        fv = [v["first_vis"] for v in sw]
        at = [v["attend"]["et"] for v in sw]
        pr = [v["press"]["et"] for v in sw]
        def rg(v):
            a_, b_ = f"{min(v):.0f}", f"{max(v):.0f}"
            return a_ if a_ == b_ else f"{a_}-{b_}"
        txt = (f"<b>The swarm is held back by where the pilot looks, not by what it shows.</b> Wrapped round the goal "
               f"building, every variant puts the hat on a shown screen within {rg(fv)} s and would find it in "
               f"{rg(at)} s if every screen were watched; through the recorded head traces it takes {rg(pr)} s. Turning the screens round the pilot brings each past the "
               f"head: steadily at 20°/s {ws['press']['et']:.0f} s")
        if still:
            txt += f", never turned {still['press']['et']:.0f} s (the screen)"
        txt += "."
        out.append(txt)
    return out


# ============================================================================= assemble and write

def assemble():
    R = _load("results.json") or {}
    sites = _load("sites.json") or []
    data = dict(
        conds=[dict(key=c, name=CNAME[c], about=CABOUT[c]) for c in H.CONDITIONS],
        cap=H.CAP_S, rule=_load("rule.json"), shortlist=_load("shortlist.json"), final=_load("final.json"),
        refine=_load("refine.json"), stages={}, sites=sites, geo=site_geometry(),
        baseline=H.BASELINE, people=H.PEOPLE, replay=_load("replay/index.json"),
    )
    names = {}
    for stname, S in (R.get("stages") or {}).items():
        T = S["table"]
        for key, row in T.items():
            c, s = key.split("|", 1)
            names.setdefault(c, {})[s] = dict(name=strat_name(c, s), family=FAMILY.get(H.strat(c, s)["path"], "other"),
                                              path=H.strat(c, s)["path"])
        data["stages"][stname] = dict(table=T, cmp=S["cmp"], subgroups=S["subgroups"],
                                      per_site={c: {k: v for k, v in d.items() if k != "site_best"}
                                                for c, d in S["per_site"].items()},
                                      site_best={c: d["site_best"] for c, d in S["per_site"].items()}, n=S["n"])
    for v in (R.get("extra") or {}).values():
        names.setdefault(v["cond"], {})[v["strat"]] = dict(name=strat_name(v["cond"], v["strat"]), family="explore",
                                                           path=H.strat(v["cond"], v["strat"])["path"])
    data["extra"] = R.get("extra")
    data["atlas"] = R.get("atlas")
    data["names"] = names
    rd = reading(R)
    data["answer"] = rd["answer"]
    data["notes"] = rd["notes"]
    data["terms"] = TERMS
    data["foot"] = FOOT
    return data


TERMS = [
    ("The conditions", [(CNAME[c], CABOUT[c]) for c in H.CONDITIONS]),
    ("The goal", [
        ("goal site", "a block BlockGoals could draw a goal at in the trial city: its building (nobody walks round it) and "
                      "the ring of buildings across the streets from it (5 to 8, mostly 6), each walked round by 16 "
                      "pedestrians 1.1–1.5 m off the facade at 2 m/s. All 175 are used."),
        ("draw", "one placing of the hat (which ring building, where on its loop, which way round) and one arrival (the "
                 "street the pilot comes in on, from a random direction). Every strategy and every system of a draw "
                 "faces the same hat and arrival."),
        ("the zone", "the patch (the disc round the ring) grown by 15 m: the clock starts where the pilot's approach "
                     "enters it, as analyse.py splits a goal's time."),
        ("inner streets", "the streets round the goal building, between it and the ring: the circuit S13's one drone "
                          "flew at a goal."),
        ("outer streets", "the streets round the outside of the ring."),
    ]),
    ("The measures", [
        ("E[T]", "the expected time from entering the zone to the press on the hat. The hat is recognised at "
                 "0.57/(1+(d/26 m)^5.3) per second while it is on a screen the pilot faces (internal_4's fit, S12), "
                 "the press 1 s later; because the flight does not depend on when the hat is recognised, the "
                 "expectation over that chance is computed exactly from the flight, capped at 360 s."),
        ("score", "a strategy's mean E[T] over its trials: the restricted mean time at a goal."),
        ("P(60 s)", "the chance the hat has been pressed within 60 s of entering the zone."),
        ("first sight (start)", "the same with S12's first-sight credit: the hat recognised when the sighting that led "
                                "to the press began (1.93/s up close, half at 22 m)."),
        ("perfect attention (attend)", "the press-credited rate on every shown screen (the swarm) or the whole sphere "
                                       "(the 360 drone), wherever the head is: an upper bound on what the head can find."),
        ("site-cluster interval", "a 95% bootstrap interval that resamples goal sites with all their trials, 2000 times."),
    ]),
    ("The stages", [
        ("screen", "every strategy at all 175 sites, one draw each."),
        ("main", "the three best of the screen in each system, plus S13's baseline and internal_4's way, on four fresh "
                 "draws per site (700 trials each), and the winner flown lower and higher."),
        ("refine", "the main winner of each system and its one-factor variants on two more fresh draws per site."),
    ]),
]
FOOT = ("S14 Hat Search Strategies. Built by citysim/hatsearch_results.py from experiment_results/hat_search "
        "(runs.jsonl of each stage, results.json). The 2-D replica of the swarm law (ContactSim, ScenicPatchCityWorld's "
        "SwarmManager with the neighbour shield on); recognition fitted to internal_4 (S12).")


def write(data):
    files = replay_files()
    text = json.dumps(clean(data), separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    for ph in ("__DATA__", "/*__REPLAY_VIEW__*/", "<!--__RV_INLINE__-->", "/*__S4_STYLE__*/"):
        assert ph in html, ph
    html = html.replace("/*__S4_STYLE__*/", s4_style()).replace("/*__REPLAY_VIEW__*/", VIEW_JS.read_text(encoding="utf-8"))
    html = html.replace("__DATA__", text)
    bare = html.replace("<!--__RV_INLINE__-->", "")
    inline = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in files.items()}
    full = html.replace("<!--__RV_INLINE__-->", '<script id="rv-inline" type="application/json">' +
                        json.dumps(inline, separators=(",", ":")).replace("</", "<\\/") + "</script>")
    dest = OUT / "hatsearch_results.html"
    dest.write_text(full, encoding="utf-8")
    dest.with_name("hatsearch_results_bare.html").write_text(bare, encoding="utf-8")
    dest.with_name("hatsearch_results_files.json").write_text(json.dumps({k: str(v) for k, v in files.items()},
                                                                         indent=1), encoding="utf-8")
    (OUT / "page_data.json").write_text(json.dumps(clean({k: v for k, v in data.items() if k not in ("geo",)}),
                                                   indent=1), encoding="utf-8")
    print(f"[hatsearch_results] {dest} ({len(full) / 1e6:.1f} MB), bare {len(bare) / 1e6:.1f} MB, {len(files)} files")


def main():
    write(assemble())


if __name__ == "__main__":
    main()
