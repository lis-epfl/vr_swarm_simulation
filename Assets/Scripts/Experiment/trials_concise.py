"""The User Trial pages: one results page per trial series and an index of them. Every run of a condition is pooled (the
runs are not paired by pilot), a Pilots tab shows each pilot and the learning rate, and the prose is in ASD-STE100
Simplified Technical English. These are the published trial pages since 2026-11-26; trials_report.py makes their data.

    python -B trials_concise.py page internal_4     # one series' page
    python -B trials_concise.py index               # the User Trial Index, from the series pages' data.json
    python -B trials_concise.py all                 # every series in docs/trials/concise/, then the index
        -> experiment_results/trials/<test>_concise/<test>_concise.html (replays inlined, to open as a file),
           <test>_concise_bare.html (what the artifact is published from), <test>_concise_files.json (the replay files
           to publish beside it) and data.json; experiment_results/trials/index_concise/trials_index(_bare).html

A page reads its series' analysis (experiment_results/trials/<test>/data.json and its replay files, written by
`trials_report.py page <test>`: analyse.py's numbers, every run timed from the start line), so run that first whenever
the runs change. The prose is docs/trials/concise/<test>.md (its own folder, so that trials_report's series glob does
not read it); the terms all pages share are docs/trials/concise/_terms.md, and the index's prose index.md. Numbers in
the prose are `{{name}}` placeholders filled here, and every claim the prose makes about the data is a test in
trials_concise_claims.py: a build whose data no longer supports a sentence stops and names it. The prose is also
checked for the STE rules a program can check (ste_lint).

The statistics, per measure (total time, time at the goals, time between the goals) and per comparison (swarm against
the single drone, swarm against the 360 sphere):
- the ratio of the geometric means of the two conditions' runs, every run one observation;
- a Welch t test on the log run times: p and the ratio's 95% interval;
- a pilot bootstrap interval: pilots drawn with replacement (BOOT draws), each with all their runs, the 2.5 and 97.5
  percentiles of the ratio; draws in which a condition has no run are skipped and counted.
Both tests need runs of at least two pilots in each condition; a comparison with fewer has its ratio only. A series
without task times (internal_1) is measured on the recordings' lengths, over the recordings that reached every goal zone.
"""
import sys

sys.dont_write_bytecode = True   # nothing under Assets/ may grow a __pycache__

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats as sst  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trials_report as TR  # noqa: E402
import trials_concise_claims as CL  # noqa: E402
from citysim.swarmtune_report import _clean  # noqa: E402

DOCS = TR.DOCS / "concise"
TEMPLATE = HERE / "trials_concise.html"
INDEX_TEMPLATE = HERE / "trials_concise_index.html"
INDEX_OUT = TR.OUT / "index_concise"
COND = {"SingleDrone": "single", "Swarm": "swarm", "SingleSphere": "sphere"}
COND_NAME = {"single": "single drone", "swarm": "swarm", "sphere": "360 sphere"}
ORDER = ["single", "swarm", "sphere"]
MEASURE_COLS = {"total": "time_s", "search": "search_s", "transit": "transit_s"}   # 'total' is durationSec untimed
SMOOTH = ["stick_tv_per_min", "adj_per_min", "mean_hold_s", "course_turn_per_min", "cmd_straightness", "act_path_ratio"]
SWARM_KEYS = {"wrap rule", "neighbour shield", "avoidance shape", "adaptive spread", "d_ref"}   # trials_report.setups' names
BOOT = 20_000
BOOT_MIN_PILOTS = 4
SEED = 0
LEARN_MIN_PAIRS, LEARN_MIN_DF = 4, 4     # below either, no learning rate is measured


# ============================================================================= the prose

def fill_placeholders(text, values, where):
    def sub(m):
        if m.group(1) not in values:
            raise KeyError(f"{where} asks for {{{{{m.group(1)}}}}}, which the builder does not give")
        return values[m.group(1)]
    return re.sub(r"\{\{([\w.]+)\}\}", sub, text)


def read_notes(path, values):
    """A prose file, its {{placeholders}} filled: title, meta lines (- **Key:** value), and the sections by name; the
    Terms and Pilots sections as their ### subsections, the note sections as lists. Also the raw sections, for the lint."""
    lines = fill_placeholders(path.read_text(encoding="utf-8"), values, path.name).splitlines()
    title = lines[0].lstrip("# ").strip()
    head, sec = TR.sections(lines[1:], 2)
    meta = {}
    for ln in head:
        m = re.match(r"^- \*\*(.+?):\*\*\s*(.*)$", ln.strip())
        if m:
            meta[m.group(1).strip().lower()] = m.group(2).strip()
    notes = dict(title=title, meta=meta, raw=sec)
    for name, body in sec.items():
        low = name.lower()
        if low in ("terms", "pilots"):
            _, items = TR.sections(body, 3)
            notes[low] = {k: TR.html_of(v) for k, v in items.items()}
        elif low.startswith("changes since") or low.startswith("the starting setup"):
            notes["changes_title"] = name
            notes["changes"] = [TR.inline(i) for k, x in TR.blocks(body) if k == "ul" for i in x]
        elif low in ("setup notes", "data notes"):
            notes[low.replace(" ", "_")] = [TR.inline(i) for k, x in TR.blocks(body) if k == "ul" for i in x]
        else:
            notes[low.replace(" ", "_")] = TR.html_of(body)
    return notes


def shared_terms(tags):
    """The shared terms (docs/trials/concise/_terms.md) a series needs: '### Name [tag, tag]' is kept only when the series
    has every tag; a term with no tags is always kept."""
    _, items = TR.sections((DOCS / "_terms.md").read_text(encoding="utf-8").splitlines(), 3)
    out = []
    for head, body in items.items():
        m = re.match(r"^(.*?)\s*\[([^\]]*)\]\s*$", head)
        name, need = (m.group(1), {t.strip() for t in m.group(2).split(",") if t.strip()}) if m else (head, set())
        if need <= tags:
            out.append(dict(term=name, html=TR.html_of(body), raw=body))
    return out


def excluded_of(test):
    """The pilots the prose's meta line leaves out (read before the placeholders can be filled)."""
    for ln in (DOCS / f"{test}.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^- \*\*Excluded pilots:\*\*\s*(.*)$", ln.strip())
        if m:
            return [p.strip() for p in m.group(1).split(",") if p.strip() and p.strip().lower() != "none"]
    return []


# ASD-STE100 writing rules the builder can test: sentence length (25 words at most in descriptive text) and words the
# STE dictionary does not approve, with the word to use instead. It cannot test that every word is in the dictionary.
STE_MAX_WORDS = 25
STE_AVOID = {"however": "but", "although": "but", "though": "but", "since": "because / after", "therefore": "(two sentences)",
             "thus": "(two sentences)", "hence": "(two sentences)", "would": "can / will", "could": "can",
             "should": "must", "may": "can", "might": "can", "whether": "if", "due": "because of",
             "approximately": "about", "via": "through", "e.g.": "for example", "i.e.": "(a sentence)",
             "etc": "(a list)", "significant": "clear", "significantly": "clearly", "quick": "fast",
             "quicker": "less time", "sooner": "less time", "get": "(another verb)", "got": "(another verb)"}
# nouns that end in -ing, and 'learning' as part of the technical name 'learning rate'
ING_OK = {"building", "ceiling", "bring", "string", "spring", "thing", "nothing", "something", "during", "ring", "learning",
          "recording", "stitching", "anything", "heading"}   # nouns: a recording, image stitching


def ste_lint(name, text):
    """[(where, problem)] for one block of prose (Markdown inline marks and code spans removed)."""
    out = []
    plain = re.sub(r"`[^`]*`", "X", text)
    plain = re.sub(r"[*_]", "", plain)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", plain):
        words = re.findall(r"[A-Za-z0-9×÷°%.,'-]+", s)
        words = [w for w in words if re.search(r"[A-Za-z0-9]", w)]
        if len(words) > STE_MAX_WORDS:
            out.append((name, f"{len(words)} words: {s.strip()[:90]}..."))
        for w in words:
            lw = w.lower().strip(".,'")
            if lw in STE_AVOID:
                out.append((name, f"'{w}' (use {STE_AVOID[lw]}): {s.strip()[:90]}"))
            if re.fullmatch(r"[a-z]+ing", lw) and lw not in ING_OK:
                out.append((name, f"'-ing' form '{w}': {s.strip()[:90]}"))
    return out


def lint_sections(sections):
    out = []
    for name, body in sections.items():
        for k, x in TR.blocks(body if isinstance(body, list) else body.splitlines()):
            for t in ([x] if k == "p" else x):
                if not t.startswith("###"):
                    out += ste_lint(name, t)
    return out


# ============================================================================= the statistics

def compare(runs, col, a="swarm", b="single", rng_seed=SEED):
    """Condition a against condition b on one per-run measure, every run one observation (see the module docstring)."""
    xs = [(r["pid"], math.log(r[col])) for r in runs if r["cond"] == a and r.get(col) is not None and r[col] > 0]
    ys = [(r["pid"], math.log(r[col])) for r in runs if r["cond"] == b and r.get(col) is not None and r[col] > 0]
    if not xs or not ys:
        return None
    x, y = np.array([v for _, v in xs]), np.array([v for _, v in ys])
    pa, pb = sorted({p for p, _ in xs}), sorted({p for p, _ in ys})
    d = float(x.mean() - y.mean())
    out = dict(a=a, b=b, ratio=math.exp(d), gm_a=math.exp(x.mean()), gm_b=math.exp(y.mean()), n_a=len(x), n_b=len(y),
               pilots_a=pa, pilots_b=pb, tested=len(pa) >= 2 and len(pb) >= 2 and len(x) >= 2 and len(y) >= 2,
               p=None, lo=None, hi=None, df=None, boot_lo=None, boot_hi=None, boot_n=None, boot_skipped=None)
    if not out["tested"]:
        few = a if len(pa) < 2 or len(x) < 2 else b
        out["why"] = f"{'one pilot' if len(pa if few == a else pb) < 2 else 'one run'} in the {COND_NAME[few]}"
        return out
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
    tcrit = float(sst.t.ppf(0.975, df))
    p = float(sst.ttest_ind(x, y, equal_var=False).pvalue)
    out.update(p=p, df=df, lo=math.exp(d - tcrit * se), hi=math.exp(d + tcrit * se))
    # the pilot bootstrap: each pilot's sum of logs and count of runs per condition, pilots drawn with replacement. With
    # fewer than BOOT_MIN_PILOTS it can only return the spread of those pilots' own ratios, so it is left out
    pilots = sorted(set(pa) | set(pb))
    if len(pilots) < BOOT_MIN_PILOTS:
        return out
    sa = np.array([sum(v for p_, v in xs if p_ == p) for p in pilots])
    na = np.array([sum(1 for p_, _ in xs if p_ == p) for p in pilots])
    sb = np.array([sum(v for p_, v in ys if p_ == p) for p in pilots])
    nb = np.array([sum(1 for p_, _ in ys if p_ == p) for p in pilots])
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(pilots), (BOOT, len(pilots)))
    SA, NA, SB, NB = sa[idx].sum(1), na[idx].sum(1), sb[idx].sum(1), nb[idx].sum(1)
    ok = (NA > 0) & (NB > 0)
    diff = SA[ok] / NA[ok] - SB[ok] / NB[ok]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    out.update(boot_lo=math.exp(lo), boot_hi=math.exp(hi), boot_n=int(ok.sum()), boot_skipped=int((~ok).sum()))
    return out


def describe(runs, col, cond):
    v = np.array([r[col] for r in runs if r["cond"] == cond and r.get(col) is not None and r[col] > 0], float)
    if not len(v):
        return None
    return dict(n=len(v), pilots=sorted({r["pid"] for r in runs if r["cond"] == cond}), median=float(np.median(v)),
                gm=float(np.exp(np.log(v).mean())), mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def order_text(rs):
    """A pilot's conditions in the order flown, runs of one condition in a row grouped: 'single drone ×2 → swarm ×3'."""
    parts = []
    for c in [r["cond"] for r in sorted(rs, key=lambda r: r["order"])]:
        if parts and parts[-1][0] == c:
            parts[-1][1] += 1
        else:
            parts.append([c, 1])
    return " → ".join(f"{COND_NAME[c]}{f' ×{k}' if k > 1 else ''}" for c, k in parts)


def fmt_ratio(r):
    return f"×{r:.2f}"


def gmean(v):
    v = [x for x in v if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def per_pilot(runs, goals, measures):
    """Each pilot on their own: per measure their swarm ÷ single drone (and ÷ 360 sphere) ratio of geometric means where
    they flew both, the median time from first view to answer per condition, the second run ÷ the first per condition."""
    out = {}
    for p in sorted({r["pid"] for r in runs}):
        rs = sorted((r for r in runs if r["pid"] == p), key=lambda r: r["order"])
        of = lambda c, col: [r[col] for r in rs if r["cond"] == c]
        conds = [c for c in ORDER if any(r["cond"] == c for r in rs)]
        ratio = {b: {m: (gmean(of("swarm", col)) / gmean(of(b, col)) if "swarm" in conds and b in conds and gmean(of(b, col))
                         and gmean(of("swarm", col)) else None)
                     for m, col in measures.items()} for b in ("single", "sphere")}
        s2p = {}
        for c in conds:
            v = [g["sight_to_press"] for g in goals if g["pid"] == p and g["cond"] == c and g.get("sight_to_press") is not None]
            s2p[c] = float(np.median(v)) if v else None
        tot = measures["total"]
        second = {c: (of(c, tot)[1] / of(c, tot)[0] if len(of(c, tot)) >= 2 else None) for c in conds}
        out[p] = dict(conds=conds, ratio=ratio, s2p=s2p, second=second,
                      sum_search=sum(r["search_s"] or 0 for r in rs), sum_transit=sum(r["transit_s"] or 0 for r in rs))
    return out


def fe_model(runs, col, term):
    """log(measure) = one value per pilot + one per condition (single drone the base) + b * term, by least squares.
    term 'order': the run's place in the pilot's own order, minus 1 (a constant change per run flown);
    term 'first': 1 for the pilot's first run, else 0. Returns the term's factor and the swarm's, each with its 95%
    interval and p (t, df = runs - parameters); None with too few runs."""
    runs = [r for r in runs if r.get(col) is not None and r[col] > 0]
    pids = sorted({r["pid"] for r in runs})
    cs = [c for c in ("swarm", "sphere") if any(r["cond"] == c for r in runs)]
    first = {p: min(r["order"] for r in runs if r["pid"] == p) for p in pids}     # a practice run before it is not counted
    X, y = [], []
    for r in runs:
        t = r["order"] - 1 if term == "order" else float(r["order"] == first[r["pid"]])
        X.append([float(r["pid"] == p) for p in pids] + [float(r["cond"] == c) for c in cs] + [float(t)])
        y.append(math.log(r[col]))
    X, y = np.array(X), np.array(y)
    df = len(y) - X.shape[1]
    if df < LEARN_MIN_DF or np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    cov = (e @ e / df) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    h = float(sst.t.ppf(0.975, df))

    def coef(i):
        return dict(factor=math.exp(b[i]), lo=math.exp(b[i] - h * se[i]), hi=math.exp(b[i] + h * se[i]),
                    p=float(2 * sst.t.sf(abs(b[i] / se[i]), df)))
    return dict(term=coef(-1), swarm=coef(len(pids) + cs.index("swarm")) if "swarm" in cs else None, df=df, n=len(y))


def learning(runs, measures):
    """The learning rate, per measure: each repeat run against the run before it in the same condition (one-sample t on
    the log ratios), and the two fixed-effect models (fe_model). None per measure when there are too few runs."""
    out = {}
    for m, col in measures.items():
        pairs, curves = [], []
        for p in sorted({r["pid"] for r in runs}):
            for c in ORDER:
                s = sorted((r for r in runs if r["pid"] == p and r["cond"] == c and r.get(col)), key=lambda r: r["order"])
                for k in range(1, len(s)):
                    pairs.append(dict(pid=p, cond=c, rep=k + 1, order=s[k]["order"], ratio=s[k][col] / s[k - 1][col]))
                if len(s) >= 2:
                    curves.append(dict(pid=p, cond=c, rel=[r[col] / s[0][col] for r in s], orders=[r["order"] for r in s]))
        order, first = fe_model(runs, col, "order"), fe_model(runs, col, "first")
        if len(pairs) < LEARN_MIN_PAIRS or order is None or first is None:
            out[m] = None
            continue
        lr = np.log([x["ratio"] for x in pairs])
        n = len(lr)
        se = float(lr.std(ddof=1)) / math.sqrt(n)
        h = float(sst.t.ppf(0.975, n - 1))
        rep = dict(pairs=pairs, n=n, n_less=int((lr < 0).sum()), ratio=math.exp(lr.mean()), lo=math.exp(lr.mean() - h * se),
                   hi=math.exp(lr.mean() + h * se), p=float(sst.ttest_1samp(lr, 0).pvalue))
        out[m] = dict(rep=rep, order=order, first=first, curves=curves)
    return out


# ============================================================================= the page

def build(test, strict=True):
    full = TR.OUT / test / "data.json"
    if not full.exists():
        raise SystemExit(f"{full} is missing: run `trials_report.py page {test}` first")
    F = json.loads(full.read_text(encoding="utf-8"))
    timed = bool(F["timed"])
    measures = dict(MEASURE_COLS, total=F["total_col"])
    drop = set(excluded_of(test))
    keep = lambda pid: pid not in drop
    # every recording of the kept pilots (the Data tab), and the ones the statistics use: no practice, and in a series
    # without task times only the recordings that reached every goal zone (the others are restarts and false starts)
    all_runs = [dict(r, cond=COND[r["condition"]]) for r in F["runs"] if keep(r["pid"])]
    for r in all_runs:
        r["counted"] = not r["practice"] and (timed or r["goalsReached"] >= r["nGoals"])
    runs = [r for r in all_runs if r["counted"]]
    for r in runs:      # the run's place among the pilot's counted runs in the same condition, 1 = their first
        r["rep"] = 1 + sum(x["pid"] == r["pid"] and x["cond"] == r["cond"] and x["order"] < r["order"] for x in runs)
    stems = {r["run"] for r in runs}
    # pilots in the order they first flew (a run's stem ends in its date and time, YYYYMMDD_HHMMSS)
    first_flown = lambda rs, p: min(r["run"][-15:] for r in rs if r["pid"] == p)
    pilots = sorted({r["pid"] for r in runs}, key=lambda p: (first_flown(all_runs, p), p))
    all_pilots = sorted({r["pid"] for r in all_runs}, key=lambda p: (first_flown(all_runs, p), p))
    goals = [g for g in F["goals"] if g["run"] in stems]
    ident = [x for x in F["identify"] if x["run"] in stems]
    losses = [x for x in F["losses"] if x["run"] in stems]

    stats = {}
    for m, col in measures.items():
        rs = runs if m == "total" else [r for r in runs if r["goalsReached"] >= r["nGoals"]]
        stats[m] = dict(col=col, n_complete=len(rs), per={c: describe(rs, col, c) for c in ORDER},
                        cmp={b: compare(rs, col, "swarm", b) for b in ("single", "sphere")})
    smooth = {k: dict(mean={c: (float(np.mean(v)) if (v := [r[k] for r in runs if r["cond"] == c and r.get(k) is not None]) else None)
                            for c in ORDER}, cmp=compare(runs, k, "swarm", "single")) for k in SMOOTH}

    answers = {}
    for c in ORDER:
        xs = [x for x in ident if COND[x["condition"]] == c]
        if not xs:
            continue
        s2p = [g["sight_to_press"] for g in goals if g["cond"] == c and g.get("sight_to_press") is not None]
        answers[c] = dict(runs=len(xs), goals=sum(x["goals"] for x in xs), correct=sum(x["correct"] for x in xs),
                          presses=sum(x["presses"] for x in xs), false_alarms=sum(x["false_alarms"] for x in xs),
                          overrides=sum(x["overrides"] for x in xs), inferred=sum(x["inferred"] for x in xs),
                          out_of_zone=sum(x["out_of_zone"] for x in xs), sight_to_press=float(np.median(s2p)) if s2p else None,
                          n_sight=len(s2p), modes=sorted({x["mode"] for x in xs}))

    pilot_rows = []
    for p in all_pilots:
        rs, recs = [r for r in runs if r["pid"] == p], [r for r in all_runs if r["pid"] == p]
        pilot_rows.append(dict(pid=p, dates=sorted({r["date"] for r in recs}), n={c: sum(r["cond"] == c for r in rs) for c in ORDER},
                               order=order_text(rs) if rs else "", recordings=len(recs),
                               practice=sum(r["practice"] for r in recs), other=sum(not r["practice"] and not r["counted"] for r in recs)))

    # each pilot's setup (trials_report.setups): the excluded pilots' columns out, a swarm setting n/a where no swarm
    # flew, then only the rows that still differ, the commit left out
    setups = setups_all = None
    if F.get("setups"):
        S = F["setups"]
        cols = [i for i, p in enumerate(S["pilots"]) if p.split(" · ")[0] not in drop]
        no_swarm = {i for i in cols if " · " in S["pilots"][i] or
                    not any(r["pid"] == S["pilots"][i] and r["cond"] == "swarm" for r in runs)}
        rows = []
        for x in S["rows"]:
            vals = [("n/a" if x["key"] in SWARM_KEYS and i in no_swarm else x["vals"][i]) for i in cols]
            if x["key"] != "commit" and len({v for v in vals if v != "n/a"}) > 1:
                rows.append(dict(key=x["key"], vals=vals))
        setups = dict(pilots=[S["pilots"][i] for i in cols], rows=rows)
        setups_all = dict(pilots=setups["pilots"], rows=[dict(key=x["key"], vals=[x["vals"][i] for i in cols]) for x in S["rows"]])

    panorama = [x for x in (F.get("panorama") or []) if x["run"] in stems] or None
    restarts = [x for x in F.get("restarts", []) if keep(x["pid"]) and x["n"] > 1]

    # the replays: every recording of the kept pilots, the descriptions in STE
    files_all = json.loads((TR.OUT / test / f"{test}_files.json").read_text(encoding="utf-8"))
    groups = []
    for g in F["replay"]["groups"]:
        if not keep(g["id"]):
            continue
        flights = []
        for f in g["flights"]:
            m = re.search(r": (\d+|\?) drone\(s\), recorded ([\d:]+)\.", f.get("about", ""))
            n = m.group(1) if m else "?"
            about = (f"{f['id']}: {n} drone{'' if n == '1' else 's'}, recorded for {m.group(2)} (minutes:seconds)." if m else f["id"])
            if "(practice)" in f.get("title", ""):
                about += " A practice run: not in the statistics."
            flights.append(dict(f, about=about))
        groups.append(dict(g, flights=flights,
                           about=f"The runs of {g['id']}, in the order flown. The clock starts at Play. The task starts at the start line."))
    used = {f["id"] for g in groups for f in g["flights"]} | {f["city"] for g in groups for f in g["flights"]}
    files = {k: Path(v) for k, v in files_all.items() if Path(k).stem in used}
    missing = [k for k, v in files.items() if not v.exists()]
    if missing:
        raise SystemExit(f"replay files missing (rebuild the series with trials_report.py): {missing[:3]}")

    # the Pilots tab: each pilot on their own, and the learning rate
    pp = per_pilot(runs, goals, measures)
    learn = learning(runs, measures)

    def leg(pid, cond, rep):
        """(seconds, leg, last leg, the run's time between the goals) of the longest leg between goals in one run"""
        r = next((r for r in runs if r["pid"] == pid and r["cond"] == cond and r["rep"] == rep), None)
        gs = [g for g in goals if r and g["run"] == r["run"]]
        if not gs:
            return None
        g = max(gs, key=lambda g: g["transit"])
        return g["transit"], g["leg"], max(x["leg"] for x in gs), r["transit_s"]

    # the placeholders the prose may use
    values = dict(n_pilots=str(len(pilots)), n_runs=str(len(runs)), n_recordings=str(len(all_runs)),
                  n_practice=str(sum(r["practice"] for r in all_runs)))
    for p in pilots:
        values[f"lost.{p}"] = str(sum(1 for x in losses if x["pid"] == p))
    if panorama:
        values.update({"pano.min": f"{round(min(x['lo'] for x in panorama))}%", "pano.max": f"{round(max(x['hi'] for x in panorama))}%"})
    for m in measures:
        for b in ("single", "sphere"):
            c = stats[m]["cmp"][b]
            if c is None:
                continue
            pre = m if b == "single" else f"sphere.{m}"
            values[f"{pre}.ratio"] = fmt_ratio(c["ratio"])
            values[f"{pre}.pct"] = f"{round(100 * abs(1 - c['ratio']))}%"
            if c["tested"]:
                values.update({f"{pre}.lo": fmt_ratio(c["lo"]), f"{pre}.hi": fmt_ratio(c["hi"]), f"{pre}.p": f"{c['p']:.3f}"})
    for p, x in pp.items():
        for b in ("single", "sphere"):
            for m, v in x["ratio"][b].items():
                if v is not None:
                    values[f"p.{p}.{b}.{m}"] = fmt_ratio(v)
        for c, v in x["s2p"].items():
            if v is not None:
                values[f"p.{p}.s2p.{c}"] = f"{round(v)} s"
        for c, v in x["second"].items():
            if v is not None:
                values[f"p.{p}.second.{c}"] = fmt_ratio(v)
        day = lambda s: dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        for c in x["conds"]:
            mine = [r["date"] for r in runs if r["pid"] == p and r["cond"] == c]
            before = [r["date"] for r in runs if r["pid"] == p and r["cond"] != c and r["date"] <= min(mine)]
            if before:
                values[f"gap.{p}.{c}"] = str((day(min(mine)) - day(max(before))).days)
    for r in runs:
        lg = leg(r["pid"], r["cond"], r["rep"])
        if lg:
            values[f"leg.{r['pid']}.{r['cond']}.{r['rep']}"] = f"{round(lg[0])} s"
    for m in measures:
        L = learn[m]
        if not L:
            continue
        rep, o, f = L["rep"], L["order"]["term"], L["first"]["term"]
        values.update({f"learn.rep.{m}": fmt_ratio(rep["ratio"]), f"learn.rep.{m}.lo": fmt_ratio(rep["lo"]),
                       f"learn.rep.{m}.hi": fmt_ratio(rep["hi"]), f"learn.rep.{m}.p": f"{rep['p']:.2f}",
                       f"learn.rep.{m}.n": str(rep["n"]), f"learn.rep.{m}.less": str(rep["n_less"]),
                       f"learn.rep.{m}.more": str(rep["n"] - rep["n_less"]),
                       f"learn.order.{m}": fmt_ratio(o["factor"]), f"learn.order.{m}.lo": fmt_ratio(o["lo"]),
                       f"learn.order.{m}.hi": fmt_ratio(o["hi"]),
                       f"learn.order.{m}.less_pct": f"{round(100 * (1 - o['lo']))}%",
                       f"learn.order.{m}.more_pct": f"{round(100 * (o['hi'] - 1))}%",
                       f"learn.first.{m}": fmt_ratio(f["factor"]), f"learn.first.{m}.lo": fmt_ratio(f["lo"]),
                       f"learn.first.{m}.hi": fmt_ratio(f["hi"])})
        s = L["order"]["swarm"]
        if s:
            values.update({f"learn.swarm.{m}": fmt_ratio(s["factor"]), f"learn.swarm.{m}.lo": fmt_ratio(s["lo"]),
                           f"learn.swarm.{m}.hi": fmt_ratio(s["hi"])})
    notes = read_notes(DOCS / f"{test}.md", values)
    raw = notes.pop("raw")

    # the shared terms this series needs
    tags = {"timed" if timed else "untimed", F["phase_rule"]}
    tags |= {c for c in ORDER if any(r["cond"] == c for r in runs)}
    if any(x["overrides"] for x in ident):
        tags.add("override")
    if any(x["inferred"] for x in ident):
        tags.add("inferred")
    if any(x["presses"] for x in ident):
        tags.add("pushes")
    if panorama:
        tags.add("panorama")
    if any(r["practice"] for r in all_runs):
        tags.add("practice")
    if any(L for L in learn.values()):
        tags.add("learning")
    terms = shared_terms(tags)
    terms += [dict(term=k, html=v) for k, v in (notes.pop("terms", None) or {}).items()]

    names = series_list()
    i = names.index(test) if test in names else -1
    pg = TR.pages()
    nav = dict(prev=names[i - 1] if i > 0 else None, next=names[i + 1] if 0 <= i < len(names) - 1 else None)
    data = dict(built=time.strftime("%Y-%m-%d %H:%M"), source_built=F["built"], test=test, notes=notes, terms=[dict(term=t["term"], html=t["html"]) for t in terms],
                excluded=sorted(drop), pilots=pilots, all_pilots=all_pilots, dates=sorted({r["date"] for r in all_runs}),
                n_runs=len(runs), n_recordings=len(all_runs), timed=timed, phase_rule=F["phase_rule"],
                total_def=("The total time is the time from the start line to the end of the recording. The experimenter "
                           "stopped the recording at the last answer." if timed and set(F["time_sources"]) == {"duration"} else None),
                city=[notes["meta"]["city"]] if notes["meta"].get("city") else F["city"], zone=F["zone"], range=F["range"], runs=runs, all_runs=all_runs, stats=stats, smooth=smooth,
                answers=answers, identify_runs=ident, losses=losses, pilot_rows=pilot_rows, setups=setups,
                panorama=panorama, restarts=restarts, pages=pg, index=pg.get("index"), hub=TR.HUB_URL, nav=nav,
                replay=dict(groups=groups), boot=BOOT, per_pilot=pp, learning=learn,
                goals=[{k: g[k] for k in ("run", "pid", "order", "cond", "hat", "leg", "search", "transit", "sight_to_press")}
                       for g in goals])

    # the claims, then the STE lint of the prose (and of the shared terms it uses)
    ctx = dict(D=data, runs=runs, all_runs=all_runs, setups=setups_all, pp=pp, learn=learn, losses=losses, stats=stats,
               goals=goals, ident=ident, leg=leg, answers=answers, measures=measures)
    if test not in CL.CLAIMS:
        print(f"[trials_concise] {test}: no claims in trials_concise_claims.py -- every sentence about the data is untested")
        if strict:
            raise SystemExit("[trials_concise] add the claims (or pass --force)")
    bad = [s for s, ok in (CL.CLAIMS[test](ctx) if test in CL.CLAIMS else []) if not ok]
    for s in bad:
        print(f"[trials_concise] CLAIM NO LONGER HOLDS: {s}")
    lint = lint_sections(raw) + lint_sections({f"term {t['term']}": t["raw"] for t in terms if "raw" in t})
    for where, msg in lint:
        print(f"[trials_concise] STE ({where}): {msg}")
    if bad and strict:
        raise SystemExit("[trials_concise] revise the prose (or pass --force to build anyway)")

    dest = TR.OUT / f"{test}_concise"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "data.json").write_text(json.dumps(_clean(data), indent=1), encoding="utf-8")
    (dest / f"{test}_concise_files.json").write_text(json.dumps({k: str(v) for k, v in files.items()}, indent=1), encoding="utf-8")
    full_html, bare = TR.fill(TEMPLATE, data, files)
    name = f"<title>{html.escape(test)} Trial Results</title>"
    full_html, bare = (x.replace("<title>Pooled trial results</title>", name, 1) for x in (full_html, bare))
    (dest / f"{test}_concise.html").write_text(full_html, encoding="utf-8")
    (dest / f"{test}_concise_bare.html").write_text(bare, encoding="utf-8")
    size = len(bare.encode("utf-8")) + sum(v.stat().st_size for v in files.values())
    print(f"[trials_concise] {test}: {len(runs)} counted runs of {len(pilots)} pilots ({len(all_runs)} recordings; "
          f"{', '.join(sorted(drop)) or 'nobody'} left out); bare {len(bare) / 1024:.0f} KB + {len(files)} replay files, "
          f"{size / 1e6:.1f} MB in all; {len(bad)} failed claims, {len(lint)} STE notes")
    return data


def series_list():
    """The series with prose in docs/trials/concise/, in number order."""
    return sorted((p.stem for p in DOCS.glob("internal_*.md")), key=lambda s: int(re.sub(r"\D", "", s) or 0))


# ============================================================================= the index

def build_index(strict=True):
    series = []
    for t in series_list():
        p = TR.OUT / f"{t}_concise" / "data.json"
        if not p.exists():
            raise SystemExit(f"{p} is missing: build the page first (`trials_concise.py page {t}`)")
        d = json.loads(p.read_text(encoding="utf-8"))
        st = d["stats"]
        series.append(dict(test=t, title=d["notes"]["title"], summary=d["notes"].get("summary", ""), dates=d["dates"],
                           city=d["city"], pilots=d["pilots"], all_pilots=d["all_pilots"], n_runs=d["n_runs"],
                           n_recordings=d["n_recordings"], timed=d["timed"],
                           conds=[c for c in ORDER if any(r["cond"] == c for r in d["runs"])],
                           cmp={m: st[m]["cmp"] for m in MEASURE_COLS},
                           lost=dict(drones=sum(1 for x in d["losses"] if x["condition"] == "Swarm"),
                                     runs=sum(1 for r in d["runs"] if r["cond"] == "swarm")),
                           learn=(d["learning"].get("total") or {}).get("rep")))
    values = {}
    for s in series:
        for m, c in s["cmp"].items():
            for b in ("single", "sphere"):
                x = c.get(b)
                if not x:
                    continue
                pre = f"{s['test']}.{m}" if b == "single" else f"{s['test']}.sphere.{m}"
                values[f"{pre}.ratio"] = fmt_ratio(x["ratio"])
                if x["tested"]:
                    values.update({f"{pre}.lo": fmt_ratio(x["lo"]), f"{pre}.hi": fmt_ratio(x["hi"]), f"{pre}.p": f"{x['p']:.3f}"})
    notes = read_notes(DOCS / "index.md", values)
    raw = notes.pop("raw")
    bad = [s for s, ok in CL.CLAIMS["index"](dict(series=series)) if not ok]
    for s in bad:
        print(f"[trials_concise] index: CLAIM NO LONGER HOLDS: {s}")
    lint = lint_sections(raw)
    for where, msg in lint:
        print(f"[trials_concise] index STE ({where}): {msg}")
    if bad and strict:
        raise SystemExit("[trials_concise] revise docs/trials/concise/index.md (or pass --force)")
    data = dict(built=time.strftime("%Y-%m-%d %H:%M"), series=series, notes=notes, pages=TR.pages(), hub=TR.HUB_URL)
    full_html, bare = TR.fill(INDEX_TEMPLATE, data, {})
    INDEX_OUT.mkdir(parents=True, exist_ok=True)
    (INDEX_OUT / "trials_index.html").write_text(full_html, encoding="utf-8")
    (INDEX_OUT / "trials_index_bare.html").write_text(bare, encoding="utf-8")
    print(f"[trials_concise] index: {INDEX_OUT / 'trials_index.html'} ({len(series)} series); {len(bad)} failed claims, "
          f"{len(lint)} STE notes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("page", help="one series' page")
    p.add_argument("test")
    p.add_argument("--force", action="store_true", help="build even when a claim in the prose no longer holds")
    p = sub.add_parser("index", help="the User Trial Index")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("all", help="every series, then the index")
    p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "page":
        build(a.test, strict=not a.force)
    elif a.cmd == "index":
        build_index(strict=not a.force)
    else:
        for t in series_list():
            build(t, strict=not a.force)
        build_index(strict=not a.force)


if __name__ == "__main__":
    main()
