"""Every claim the User Trial pages' prose (docs/trials/concise/*.md) makes about the data, as a test. trials_concise.py
runs the series' list at each build and stops on a claim that no longer holds, naming it. A claim's text quotes, or
closely follows, the sentence it backs; text in [brackets] says what exactly is tested.

Each function takes the build's context (trials_concise.build: D the page data, runs the counted runs, all_runs every
recording, setups every setting per pilot column, pp per pilot, learn the learning rate, losses, stats, goals, ident,
leg(pid, cond, rep), answers, measures) and returns [(claim, holds)].
"""
import math

MEASURES = ("total", "search", "transit")


# ----------------------------------------------------------------------------- helpers

def _h(ctx):
    runs = ctx["runs"]
    tot = ctx["measures"]["total"]

    def rs(pid, cond=None):
        return sorted((r for r in runs if r["pid"] == pid and (cond is None or r["cond"] == cond)), key=lambda r: r["order"])

    def ratio(pid, m="total"):
        return ctx["pp"][pid]["ratio"]["single"][m]

    def cmp(m, b="single"):
        return ctx["stats"][m]["cmp"][b]

    def mean(pid, cond, col):
        v = [r[col] for r in rs(pid, cond)]
        return sum(v) / len(v)

    def most_at_goals(pid):
        """the difference between the conditions (arithmetic means, in seconds) is mostly at the goals"""
        return (mean(pid, "single", "search_s") - mean(pid, "swarm", "search_s") >
                0.5 * (mean(pid, "single", tot) - mean(pid, "swarm", tot)) > 0)

    def longer_than_others(pid, cond, but):
        mine = [r[tot] for r in rs(pid, cond)]
        others = [r[tot] for r in runs if r["cond"] == cond and r["pid"] != pid and (r["pid"], r["rep"]) != but]
        return min(mine) > max(others)

    def top(cond, col, k):
        return [r["pid"] for r in sorted((r for r in runs if r["cond"] == cond), key=lambda r: -r[col])[:k]]

    def seq(pid):
        return [r["cond"] for r in rs(pid)]

    def dates(pid, cond=None):
        return sorted({r["date"] for r in rs(pid, cond)})

    def leg_ok(v):
        """the longest leg between goals is the run's last, and over half of the run's time between goals"""
        return v is not None and v[1] == v[2] and v[0] > 0.5 * v[3]

    def loss(pid, rep, cond="swarm"):
        return [x for x in ctx["losses"] if x["pid"] == pid and any(r["run"] == x["run"] and r["rep"] == rep and r["cond"] == cond
                                                                       for r in runs)]

    def allin(d):
        return d["lo"] < 1 < d["hi"]

    def clear(c):
        return c["tested"] and not allin(c) and not (c["boot_lo"] is not None and c["boot_lo"] < 1 < c["boot_hi"])

    def learn_none():
        return all(ctx["learn"][m] is not None and allin(ctx["learn"][m]["rep"]) and allin(ctx["learn"][m]["order"]["term"])
                   and allin(ctx["learn"][m]["first"]["term"]) for m in MEASURES)
    return dict(rs=rs, ratio=ratio, cmp=cmp, mean=mean, most_at_goals=most_at_goals, longer_than_others=longer_than_others,
                top=top, seq=seq, dates=dates, leg_ok=leg_ok, loss=loss, allin=allin, clear=clear, learn_none=learn_none)


def _setting(ctx, key):
    S = ctx["setups"]
    return {x["key"]: dict(zip(S["pilots"], x["vals"])) for x in S["rows"]}.get(key, {}) if S else {}


# ----------------------------------------------------------------------------- internal_4

def internal_4(ctx):
    H = _h(ctx)
    rs, ratio, cmp, top, seq, dates, loss, allin = (H[k] for k in ("rs", "ratio", "cmp", "top", "seq", "dates", "loss", "allin"))
    runs, pp, learn, leg = ctx["runs"], ctx["pp"], ctx["learn"], ctx["leg"]
    conds = lambda pid: {r["cond"] for r in rs(pid)}
    first = lambda pid: rs(pid)[0]["cond"] if rs(pid) else None
    scene, wrap, shield = _setting(ctx, "scene"), _setting(ctx, "wrap rule"), _setting(ctx, "neighbour shield")
    eye, sphere = _setting(ctx, "screens below eye level (m)"), _setting(ctx, "360 sphere")
    swarm_pilots = sorted({r["pid"] for r in runs if r["cond"] == "swarm"})
    alxd = rs("ALXD", "swarm")
    alxe = [x for x in ctx["ident"] if x["pid"] == "ALXE"]
    alxe_single = [x for x in alxe if x["condition"] == "SingleDrone"]
    alxe_later = [x for x in alxe if x["condition"] != "SingleDrone"]
    both = [p for p in pp if ratio(p) is not None]
    more = sorted((x["pid"], x["cond"], x["rep"]) for x in learn["total"]["rep"]["pairs"] if x["ratio"] > 1)
    s2p_swarm = {p: x["s2p"].get("swarm") for p, x in pp.items() if x["s2p"].get("swarm") is not None}
    sph = cmp("total", "sphere")
    return [
        # the Results tab
        ("At the goals, the swarm used less time than the single drone", cmp("search")["ratio"] < 1),
        ("The 95% interval [time at the goals] is below ×1", cmp("search")["hi"] < 1),
        ("The pilot bootstrap interval is also below ×1", cmp("search")["boot_hi"] < 1),
        ("Between the goals, the swarm used more time than the single drone", cmp("transit")["ratio"] > 1),
        ("But the 95% interval [between the goals] includes ×1", allin(cmp("transit"))),
        ("ALXD flew only the swarm", conds("ALXD") == {"swarm"}),
        ("ALXD has the two swarm runs with the most time between the goals", top("swarm", "transit_s", 2) == ["ALXD", "ALXD"]),
        ("the path of ALXD was about four times the straight line [both runs within 3.5-4.5]",
         len(alxd) == 2 and all(3.5 <= r["act_path_ratio"] <= 4.5 for r in alxd)),
        ("For the total time, the swarm used less time than the single drone", cmp("total")["ratio"] < 1),
        ("The 95% interval [total time] includes ×1", allin(cmp("total"))),
        ("less time at the goals and more time between the goals", cmp("search")["ratio"] < 1 < cmp("transit")["ratio"]),
        ("ALXE flew only one swarm run, as the last of five runs",
         len(rs("ALXE", "swarm")) == 1 and len(seq("ALXE")) == 5 and seq("ALXE")[-1] == "swarm"),
        ("[ALXD] has two of the three longest runs in that condition", top("swarm", "time_s", 3).count("ALXD") == 2),
        ("[ALXE] has two of the three longest runs in that condition", top("single", "time_s", 3).count("ALXE") == 2),
        ("ERKS, ALEX and ALXE flew the single drone first", all(first(p) == "single" for p in ("ERKS", "ALEX", "ALXE"))),
        ("YEGO and YUYU flew the swarm first", first("YEGO") == "swarm" and first("YUYU") == "swarm"),
        ("Four pilots flew the 360 sphere, two runs each: ERKS, ALEX, YUYU and ALXE",
         sorted({r["pid"] for r in runs if r["cond"] == "sphere"}) == ["ALEX", "ALXE", "ERKS", "YUYU"]
         and all(len(rs(p, "sphere")) == 2 for p in ("ALEX", "ALXE", "ERKS", "YUYU"))),
        ("They flew these runs in the scenic city. ERKS, ALEX and YUYU flew them after their other runs",
         all(scene.get(f"{p} · sphere") == "ScenicPatchCityWorld" for p in ("ALEX", "ALXE", "ERKS", "YUYU")) and
         all(seq(p)[-2:] == ["sphere", "sphere"] for p in ("ALEX", "ERKS", "YUYU"))),
        ("ALXE flew them after the single-drone runs, and before the swarm run",
         seq("ALXE") == ["single", "single", "sphere", "sphere", "swarm"]),
        ("The 95% interval [swarm ÷ 360 sphere, total] is above ×1, and the pilot bootstrap interval is also above ×1",
         sph is not None and sph["tested"] and sph["lo"] > 1 and sph["boot_lo"] > 1),
        ("[ALXE] also used less time with the sphere [swarm ÷ sphere above 1]", pp["ALXE"]["ratio"]["sphere"]["total"] > 1),
        # the Setup tab
        ("ERKS and ALEX flew in BlockShapedPatchCityWorld", all(scene.get(p) == "BlockShapedPatchCityWorld" for p in ("ERKS", "ALEX"))),
        ("YEGO, ALXD, ALXE and YUYU flew in ScenicPatchCityWorld",
         all(scene.get(p) == "ScenicPatchCityWorld" for p in ("YEGO", "ALXD", "ALXE", "YUYU"))),
        ("The screens of ERKS were 0.3 m below eye level; the other pilots' at eye level",
         eye.get("ERKS") == "0.3" and all(eye.get(p) == "0" for p in ("ALEX", "YEGO", "ALXD", "ALXE", "YUYU"))),
        ("ERKS flew the swarm with the wrap rule off; the other pilots with Hold",
         wrap.get("ERKS", "").startswith("Off") and all(wrap.get(p) == "Hold" for p in swarm_pilots if p != "ERKS")),
        ("Only YUYU and ALXE flew the swarm with the neighbour shield on [first run of each swarm pilot; the shield exists from 20 November]",
         [p for p in swarm_pilots if shield.get(p) == "on"] == ["ALXE", "YUYU"] and
         all(r["date"] < "20261120" for r in runs if r["cond"] == "swarm" and r["pid"] not in ("YUYU", "ALXE"))),
        ("The sphere of ERKS used the preset MatchedToFeeds [4096 cube, 6016 × 3008 stream]",
         "4096" in sphere.get("ERKS · sphere", "") and "6016" in sphere.get("ERKS · sphere", "")),
        ("The spheres of ALEX, YUYU and ALXE used the preset MatchedToScreens115 [4096 cube, 3456 × 1728 stream]",
         all("4096" in sphere.get(f"{p} · sphere", "") and "3456" in sphere.get(f"{p} · sphere", "") for p in ("ALEX", "YUYU", "ALXE"))),
        ("The answer times of [ALXE's single-drone runs] come from the flight data [all six inferred]",
         sum(x["inferred"] for x in alxe_single) == 6),
        ("In the single-drone runs, the recorder received only two C2 pushes of ALXE [one outside every zone, one a false alarm]",
         sum(x["presses"] for x in alxe_single) == 2 and sum(x["out_of_zone"] for x in alxe_single) == 1
         and sum(x["false_alarms"] for x in alxe_single) == 1),
        ("In the runs of 1 December, the recorder received the pushes and scored each one [no inferred answer, every goal correct]",
         len(alxe_later) == 3 and not any(x["inferred"] for x in alxe_later) and all(x["correct"] == x["goals"] for x in alxe_later)),
        ("[The answers card] every goal answered correctly", all(a["correct"] == a["goals"] for a in ctx["answers"].values())),
        ("SIMI is not in the data [archived]", not any(r["pid"] == "SIMI" for r in ctx["all_runs"])),
        # the Pilots tab
        ("ERKS flew two single-drone runs, three swarm runs and one more single-drone run on 6 November; the two 360 sphere runs on 25 November",
         seq("ERKS") == ["single", "single", "swarm", "swarm", "swarm", "single", "sphere", "sphere"] and
         dates("ERKS", "sphere") == ["20261125"] and dates("ERKS", "single") == dates("ERKS", "swarm") == ["20261106"]),
        ("[ERKS] The swarm used less time at the goals and more time between the goals", ratio("ERKS", "search") < 1 < ratio("ERKS", "transit")),
        ("In the third swarm run [of ERKS], the way to the last goal ... was most of the time between the goals",
         H["leg_ok"](leg("ERKS", "swarm", 3))),
        ("ALEX flew two single-drone runs, then two swarm runs, on 10 November; two 360 sphere runs on 30 November",
         seq("ALEX") == ["single", "single", "swarm", "swarm", "sphere", "sphere"] and
         dates("ALEX", "sphere") == ["20261130"] and dates("ALEX", "single") == dates("ALEX", "swarm") == ["20261110"]),
        ("[ALEX's sphere runs] Every answer was correct",
         all(x["correct"] == x["goals"] for x in ctx["ident"] if x["pid"] == "ALEX" and x["condition"] == "SingleSphere") and
         sum(x["condition"] == "SingleSphere" for x in ctx["ident"] if x["pid"] == "ALEX") == 2),
        ("[ALEX] Both swarm runs used less time than both single-drone runs",
         max(r["time_s"] for r in rs("ALEX", "swarm")) < min(r["time_s"] for r in rs("ALEX", "single"))),
        ("[ALEX] Most of the difference was at the goals", H["most_at_goals"]("ALEX")),
        ("In the second swarm run [of ALEX], two drones collided, and the swarm continued with eight drones",
         len(loss("ALEX", 2)) == 2 and all(x["reason"] in ("CollidingWithAnotherDrone", "ExternallyKilled") for x in loss("ALEX", 2))
         and len({x["t"] for x in loss("ALEX", 2)}) == 1),
        ("YEGO flew two swarm runs first, then two single-drone runs, on 18 November",
         seq("YEGO") == ["swarm", "swarm", "single", "single"] and dates("YEGO") == ["20261118"]),
        ("[YEGO] Both swarm runs used less time than both single-drone runs",
         max(r["time_s"] for r in rs("YEGO", "swarm")) < min(r["time_s"] for r in rs("YEGO", "single"))),
        ("[YEGO] Most of the difference was at the goals", H["most_at_goals"]("YEGO")),
        ("In the second single-drone run [of YEGO], the way to the last goal ... more than half of the time between the goals",
         H["leg_ok"](leg("YEGO", "single", 2))),
        ("ALXD flew only the swarm, two runs, on 19 November", seq("ALXD") == ["swarm", "swarm"] and dates("ALXD") == ["20261119"]),
        ("[ALXD] Each of these runs used more time than all the swarm runs of the other pilots, except the first run of YUYU",
         H["longer_than_others"]("ALXD", "swarm", ("YUYU", 1))),
        ("[ALXD] Most of the time was between the goals", pp["ALXD"]["sum_transit"] > pp["ALXD"]["sum_search"]),
        ("In the first run [of ALXD], one drone ... hit a building [one loss, a crash with no partner]",
         len(loss("ALXD", 1)) == 1 and loss("ALXD", 1)[0]["reason"] == "Crashed" and not loss("ALXD", 2)),
        ("ALXE flew two single-drone runs on 23 November ... On 1 December, ALXE flew two 360 sphere runs, then one swarm run",
         seq("ALXE") == ["single", "single", "sphere", "sphere", "swarm"] and dates("ALXE", "single") == ["20261123"]
         and dates("ALXE", "sphere") == dates("ALXE", "swarm") == ["20261201"]),
        ("[ALXE] Every answer of these three runs was correct", all(x["correct"] == x["goals"] for x in alxe_later)),
        ("[ALXE] less time at the goals and less time between the goals", ratio("ALXE", "search") < 1 and ratio("ALXE", "transit") < 1),
        ("[ALXE] Each of these runs used more time than all the single-drone runs of the other pilots, except the first run of YUYU",
         H["longer_than_others"]("ALXE", "single", ("YUYU", 1))),
        ("[ALXE] More of the time was at the goals than between the goals", pp["ALXE"]["sum_search"] > pp["ALXE"]["sum_transit"]),
        ("YUYU flew two swarm runs first, then two single-drone runs, on 25 November; two 360 sphere runs on 30 November",
         seq("YUYU") == ["swarm", "swarm", "single", "single", "sphere", "sphere"] and
         dates("YUYU", "sphere") == ["20261130"] and dates("YUYU", "single") == dates("YUYU", "swarm") == ["20261125"]),
        ("[YUYU's sphere runs] Every answer was correct",
         all(x["correct"] == x["goals"] for x in ctx["ident"] if x["pid"] == "YUYU" and x["condition"] == "SingleSphere") and
         sum(x["condition"] == "SingleSphere" for x in ctx["ident"] if x["pid"] == "YUYU") == 2),
        ("YUYU is the only pilot who used more time with the swarm", [p for p in both if ratio(p) > 1] == ["YUYU"]),
        ("[YUYU] The swarm used more time at the goals and less time between the goals", ratio("YUYU", "search") > 1 > ratio("YUYU", "transit")),
        ("[YUYU's median first view → answer with the swarm] is the longest of all the swarm pilots", max(s2p_swarm, key=s2p_swarm.get) == "YUYU"),
        ("[YUYU] In each condition, the second run used about half the time of the first run [0.4-0.6]",
         all(0.4 <= pp["YUYU"]["second"][c] <= 0.6 for c in ("swarm", "single"))),
        ("ALEX and YEGO used about half the time with the swarm [0.4-0.6]", all(0.4 <= ratio(p) <= 0.6 for p in ("ALEX", "YEGO"))),
        ("ERKS used about the same time in the two conditions [0.9-1.1]", 0.9 <= ratio("ERKS") <= 1.1),
        ("ALXE used about one third of the time with the swarm, in one swarm run [0.28-0.40]",
         0.28 <= ratio("ALXE") <= 0.40 and len(rs("ALXE", "swarm")) == 1),
        ("the five pilots who flew both are ERKS, ALEX, YEGO, YUYU and ALXE", sorted(both) == ["ALEX", "ALXE", "ERKS", "YEGO", "YUYU"]),
        ("Each pilot has only one, two or three runs in each condition", all(len(rs(p, c)) in (1, 2, 3) for p in pp for c in pp[p]["conds"])),
        ("At the goals, the swarm used less time for ERKS, ALEX, YEGO and ALXE, and more time for YUYU",
         all(ratio(p, "search") < 1 for p in ("ERKS", "ALEX", "YEGO", "ALXE")) and ratio("YUYU", "search") > 1),
        ("Between the goals, the swarm used more time for ERKS, ALEX and YEGO, and less time for YUYU and ALXE",
         all(ratio(p, "transit") > 1 for p in ("ERKS", "ALEX", "YEGO")) and all(ratio(p, "transit") < 1 for p in ("YUYU", "ALXE"))),
        ("The data does not show a clear learning rate [every interval, every measure, every method includes ×1]", H["learn_none"]()),
        ("The other ... used more time ... the second swarm run of ALEX and of YEGO, and the third swarm and single-drone runs of ERKS",
         more == [("ALEX", "swarm", 2), ("ERKS", "single", 3), ("ERKS", "swarm", 3), ("YEGO", "swarm", 2)]),
        ("[the swarm ratio with pilot and run order] is less than the pooled ratio on the Results tab",
         learn["total"]["order"]["swarm"]["factor"] < cmp("total")["ratio"]),
        ("[the swarm ratio with pilot and run order] the interval is below ×1", learn["total"]["order"]["swarm"]["hi"] < 1),
        ("the one swarm run of ALXE ... ALXE flew it last", len(rs("ALXE", "swarm")) == 1 and seq("ALXE")[-1] == "swarm"),
    ]


# ----------------------------------------------------------------------------- internal_1 .. internal_3

def _common(ctx, n_pilots_total):
    """[the Summary's pilot count] and every recording's pilot"""
    return [("[the Summary] {n} pilots flew".format(n=n_pilots_total), len({r["pid"] for r in ctx["all_runs"]}) == n_pilots_total)]


def internal_1(ctx):
    H = _h(ctx)
    rs, cmp = H["rs"], H["cmp"]
    allr = ctx["all_runs"]
    eric = sorted((r for r in allr if r["pid"] == "ERIC"), key=lambda r: r["order"])
    trials = lambda pid, cond: sorted({r["trial"] for r in allr if r["pid"] == pid and r["cond"] == cond})
    restarts = {(x["pid"], x["trial"], x["condition"]): x["n"] for x in ctx["D"]["restarts"]}
    return _common(ctx, 2) + [
        ("[Summary] on 6 and 7 July", ctx["D"]["dates"] == ["20260706", "20260707"]),
        ("The recorder did not record the answers [no answers, no presses]",
         all(a["modes"] == ["none recorded"] and a["presses"] == 0 for a in ctx["answers"].values()) and not ctx["D"]["timed"]),
        ("Only ... recordings of ERIC reached all three goal zones", {r["pid"] for r in ctx["runs"]} == {"ERIC"}),
        ("The two swarm recordings of ERIC were shorter than the two single-drone recordings",
         len(rs("ERIC", "swarm")) == 2 and len(rs("ERIC", "single")) == 2 and
         max(r["durationSec"] for r in rs("ERIC", "swarm")) < min(r["durationSec"] for r in rs("ERIC", "single"))),
        ("there is no statistical test", not cmp("total")["tested"]),
        ("ERIC flew three single-drone trials, then three swarm trials",
         trials("ERIC", "single") == [1, 2, 3] and trials("ERIC", "swarm") == [4, 6, 7] and
         max(r["order"] for r in eric if r["cond"] == "single") < min(r["order"] for r in eric if r["cond"] == "swarm")),
        ("The first trial in each condition was practice [ERIC]",
         all(r["practice"] == (r["trial"] in (1, 4)) for r in eric)),
        ("ERIC started some swarm trials again", restarts.get(("ERIC", 6, "Swarm"), 1) > 1 and restarts.get(("ERIC", 7, "Swarm"), 1) > 1),
        ("Two single-drone recordings and two swarm recordings reached all three goal zones [counted]",
         len(rs("ERIC", "single")) == 2 and len(rs("ERIC", "swarm")) == 2),
        ("The swarm recordings used less time at the goals and between the goals",
         H["ratio"]("ERIC", "search") < 1 and H["ratio"]("ERIC", "transit") < 1),
        ("There are not enough recordings to measure a learning rate", all(ctx["learn"][m] is None for m in MEASURES)),
        ("In each condition, the second counted recording of ERIC was longer than the first",
         all(ctx["pp"]["ERIC"]["second"][c] > 1 for c in ("single", "swarm"))),
        ("ERIP flew one single-drone trial and one swarm trial. Both trials were practice",
         trials("ERIP", "single") == [1] and trials("ERIP", "swarm") == [4] and all(r["practice"] for r in allr if r["pid"] == "ERIP")),
        ("ERIP started the single-drone trial five times", restarts.get(("ERIP", 1, "SingleDrone")) == 5),
        ("One practice recording has the label SingleDrone (ERIP_t1_SingleDrone_20260706_222450)",
         any(r["run"] == "ERIP_t1_SingleDrone_20260706_222450" and r["practice"] for r in allr)),
    ]


def internal_2(ctx):
    H = _h(ctx)
    rs, ratio, cmp, seq, allin = H["rs"], H["ratio"], H["cmp"], H["seq"], H["allin"]
    allr, L = ctx["all_runs"], ctx["learn"]
    loss = H["loss"]
    pano = ctx["D"]["panorama"] or []
    order_all = lambda pid: [r["cond"] for r in sorted((r for r in allr if r["pid"] == pid), key=lambda r: r["order"])]
    return _common(ctx, 2) + [
        ("[Summary] on 23 September", ctx["D"]["dates"] == ["20260923"]),
        ("Each pilot flew three runs in each condition. The first run in each condition was practice",
         all(order_all(p).count(c) == 3 for p in ("AABB", "AABC") for c in ("single", "swarm")) and
         all(r["practice"] == (r["order"] == min(x["order"] for x in allr if x["pid"] == r["pid"] and x["cond"] == r["cond"])) for r in allr)),
        ("AABB flew the swarm first, and AABC flew the single drone first",
         order_all("AABB")[0] == "swarm" and order_all("AABC")[0] == "single"),
        ("The pilots said the answers, and the experimenter entered them after the run",
         all(a["modes"] == ["entered afterwards"] for a in ctx["answers"].values())),
        ("For the total time, the swarm used less time than the single drone. The 95% interval includes ×1",
         cmp("total")["ratio"] < 1 and allin(cmp("total"))),
        ("At the goals and between the goals, the difference was small [within ×0.9 to ×1.1]. Both of these intervals also include ×1",
         all(0.9 <= cmp(m)["ratio"] <= 1.1 and allin(cmp(m)) for m in ("search", "transit"))),
        ("AABB used the same time in the two conditions [within 5%]", 0.95 <= ratio("AABB") <= 1.05),
        ("AABC used less time with the swarm", ratio("AABC") < 0.95),
        ("AABC flew the swarm second", seq("AABC") == ["single", "single", "swarm", "swarm"]),
        ("The swarm lost drones in both counted swarm runs of AABB", bool(loss("AABB", 1)) and bool(loss("AABB", 2))),
        ("Each loss was a collision between two drones at the smallest spread (d_ref 0.4)",
         all(x["reason"] in ("CollidingWithAnotherDrone", "ExternallyKilled") and x["spread"] == 0.4 for x in ctx["losses"])),
        ("AABB flew three swarm runs, then three single-drone runs", order_all("AABB") == ["swarm"] * 3 + ["single"] * 3),
        ("AABC flew three single-drone runs, then three swarm runs", order_all("AABC") == ["single"] * 3 + ["swarm"] * 3),
        ("[AABC] Both counted swarm runs used less time than both counted single-drone runs",
         max(r["time_s"] for r in rs("AABC", "swarm")) < min(r["time_s"] for r in rs("AABC", "single"))),
        ("[AABC] The swarm lost no drones in the counted runs", not any(x["pid"] == "AABC" for x in ctx["losses"])),
        ("Each pilot has only two counted runs in each condition", all(len(rs(p, c)) == 2 for p in ("AABB", "AABC") for c in ("single", "swarm"))),
        ("[learning] Neither value is clear [repeat ratio and per-run change, total time]",
         L["total"] is not None and allin(L["total"]["rep"]) and allin(L["total"]["order"]["term"])),
        ("For three of the four counted swarm runs, the part of the run with the panorama can be anything from 0% to 100%",
         len(pano) == 4 and sum(1 for x in pano if x["lo"] == 0 and x["hi"] == 100) == 3),
        ("The answers have no times [the phases are cut by the zones]", ctx["D"]["phase_rule"] == "zone"),
    ]


def internal_3(ctx):
    H = _h(ctx)
    rs, ratio, cmp, seq, allin = H["rs"], H["ratio"], H["cmp"], H["seq"], H["allin"]
    L, losses, pp = ctx["learn"], ctx["losses"], ctx["pp"]
    pano = ctx["D"]["panorama"] or []
    mean = H["mean"]
    return _common(ctx, 2) + [
        ("[Summary] on 1 October", ctx["D"]["dates"] == ["20261001"]),
        ("Each pilot flew two runs in each condition", all(len(rs(p, c)) == 2 for p in ("BBAA", "BBCC") for c in ("single", "swarm"))),
        ("BBAA flew the single drone first, and BBCC flew the swarm first",
         seq("BBAA") == ["single", "single", "swarm", "swarm"] and seq("BBCC") == ["swarm", "swarm", "single", "single"]),
        ("all the runs count [no practice recorded]", len(ctx["runs"]) == len(ctx["all_runs"])),
        ("For the total time, the swarm used less time than the single drone. The 95% interval includes ×1",
         cmp("total")["ratio"] < 1 and allin(cmp("total"))),
        ("At the goals, the swarm used a little more time [×1.0 to ×1.15]", 1 < cmp("search")["ratio"] <= 1.15),
        ("Between the goals, it used less time. Both of these intervals also include ×1",
         cmp("transit")["ratio"] < 1 and allin(cmp("search")) and allin(cmp("transit"))),
        ("BBAA used less time with the swarm. BBCC used more time with the swarm", ratio("BBAA") < 1 < ratio("BBCC")),
        ("Each pilot used less time in the condition that the pilot flew second [BBAA flew the swarm second, BBCC the single drone]",
         ratio("BBAA") < 1 and ratio("BBCC") > 1),
        ("BBCC flew the swarm at the smallest spread (d_ref 0.4) [every loss of BBCC]",
         all(x["spread"] == 0.4 for x in losses if x["pid"] == "BBCC") and any(x["pid"] == "BBCC" for x in losses)),
        ("BBAA flew at d_ref 1.0 and lost one pair of drones",
         [x["spread"] for x in losses if x["pid"] == "BBAA"] == [1.0, 1.0] and len({x["t"] for x in losses if x["pid"] == "BBAA"}) == 1),
        ("[every loss is a pair: two drones at one moment, in every run]",
         all(sum(1 for y in losses if y["run"] == x["run"] and y["t"] == x["t"]) == 2 for x in losses)),
        ("the stitched panorama was on the screen for only ... of each run [the record has no gaps]",
         len(pano) == 4 and all(x["lo"] == x["hi"] for x in pano) and max(x["hi"] for x in pano) < 15),
        ("[BBAA] The swarm used less time at the goals and between the goals", ratio("BBAA", "search") < 1 and ratio("BBAA", "transit") < 1),
        ("[BBAA] Both swarm runs used less time than both single-drone runs",
         max(r["time_s"] for r in rs("BBAA", "swarm")) < min(r["time_s"] for r in rs("BBAA", "single"))),
        ("[BBCC] The extra time was at the goals [the extra at the goals is more than the extra in total]",
         mean("BBCC", "swarm", "search_s") - mean("BBCC", "single", "search_s") >
         mean("BBCC", "swarm", "time_s") - mean("BBCC", "single", "time_s") > 0),
        ("[BBCC first view → answer] swarm longer than single", pp["BBCC"]["s2p"]["swarm"] > pp["BBCC"]["s2p"]["single"]),
        ("The two pilots agree only between the goals: the swarm used less time there for both pilots",
         ratio("BBAA", "transit") < 1 and ratio("BBCC", "transit") < 1 and (ratio("BBAA", "search") < 1) != (ratio("BBCC", "search") < 1)),
        ("For the total time, no value is clear", L["total"] is not None and allin(L["total"]["rep"]) and allin(L["total"]["order"]["term"])
         and allin(L["total"]["first"]["term"])),
        ("One value is clear. In the model, the time at the goals changed ... (95% interval below ×1)", L["search"]["order"]["term"]["hi"] < 1),
        ("The repeat runs do not show this clearly at the goals", allin(L["search"]["rep"])),
        ("[the only clear learning value is that one]",
         sum(not allin(L[m][k] if k == "rep" else L[m][k]["term"]) for m in MEASURES for k in ("rep", "order", "first")) == 1),
        ("The model has only 4 degrees of freedom", L["search"]["order"]["df"] == 4),
        ("The answers [pushes, outcomes not keyed]", all(a["modes"] == ["presses, outcomes not keyed"] for a in ctx["answers"].values())),
    ]


# ----------------------------------------------------------------------------- the index

def index(ctx):
    S = {s["test"]: s for s in ctx["series"]}
    allin = lambda c: c["lo"] < 1 < c["hi"]
    tested = [(t, m, s["cmp"][m]["single"]) for t, s in S.items() for m in MEASURES if s["cmp"][m].get("single")]
    return [
        ("[the series] internal_1 to internal_4", sorted(S) == ["internal_1", "internal_2", "internal_3", "internal_4"]),
        ("Only internal_4 shows a clear difference: at the goals, the swarm used less time than the single drone",
         S["internal_4"]["cmp"]["search"]["single"]["hi"] < 1 and
         [(t, m) for t, m, c in tested if c["tested"] and not allin(c)] == [("internal_4", "search")]),
        ("In internal_1 there is no statistical test", not any(c["tested"] for t, m, c in tested if t == "internal_1")),
        ("internal_1 has no task times", not S["internal_1"]["timed"]),
        ("each earlier series had two pilots", all(len(S[t]["all_pilots"]) == 2 for t in ("internal_1", "internal_2", "internal_3"))),
        ("internal_4 had six pilots", len(S["internal_4"]["pilots"]) == 6),
    ]


CLAIMS = {"internal_1": internal_1, "internal_2": internal_2, "internal_3": internal_3, "internal_4": internal_4, "index": index}
