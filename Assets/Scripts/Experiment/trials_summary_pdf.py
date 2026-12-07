"""A one-page PDF summary of a trial series for a reader outside the project: the total task time per condition, the
time at the goals and between the goals, an image of the city, a top-down map with one swarm run's drone tracks and a
box of it enlarged (the drones going around buildings), and the main changes since the series before. Made for
internal_4 (2026-12-02, the user's request); the text is in TEXT below. The share of the time between the goals with a
building inside the swarm (S11's wrap test, a post hoc measure; 2026-12-03, the user's main point about the swarm) is
computed here from the replay files.

    python -B trials_summary_pdf.py                  # internal_4
        -> experiment_results/trials/internal_4_summary/internal_4_summary.pdf (+ .html, + .png preview)

It reads the series page's data (experiment_results/trials/internal_4_concise/data.json, written by
`trials_concise.py page internal_4`) and that page's replay files (the city and one flight), so rebuild the page first
when the runs change. The charts are matplotlib SVGs inside an HTML page that Edge prints to an A4 PDF. A comparison
with p < 0.05 (the same Welch t test on log run times as the page) gets a bracket with stars on its chart.
"""
import sys

sys.dont_write_bytecode = True   # nothing under Assets/ may grow a __pycache__

import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import stats as sst  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TRIALS = REPO / "experiment_results" / "trials"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

TEST = "internal_4"
DATA = TRIALS / f"{TEST}_concise" / "data.json"
OUT = TRIALS / f"{TEST}_summary"
# what a drone's camera shows in ScenicPatchCityWorld: a frame of the single-drone briefing video's feed
# (D:\claude_scenic_bench\video_shots\single4\search_w12_front.mp4 at about 25 s, a headless render)
CITY_IMAGE = OUT / "city_drone_view.png"
# the run whose drone tracks the map draws: a swarm run near both swarm medians (6.9 min against 6.7; a building inside
# the formation for 53% of the time between the goals, against 50%)
MAP_RUN = "ALEX_t2_Swarm_20261110_150123"
# the map's enlarged box: that run's pass east across three buildings, between its first and second goal, with the
# drones drawn at two moments (s on the session clock); the box is centred between the two moments' centroids
DETAIL = dict(t=(162.0, 198.0), snaps=(173.5, 188.5), width=150.0)
N_LOST = 3   # the swarm runs in which the pilot got lost between the goals (the user's reading): the longest between them

COND = ["single", "swarm", "sphere"]
NAME = {"single": "Single drone", "swarm": "Swarm", "sphere": "360 drone"}
COL = {"single": "#d55181", "swarm": "#2a78d6", "sphere": "#199e70"}
INK, INK2, MUTED, GRID = "#1f2328", "#59636e", "#8b949e", "#e4e7eb"
MEAS = {"total": "time_s", "search": "search_s", "transit": "transit_s"}

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.fonttype": "none",
                     "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})

D = json.loads(DATA.read_text(encoding="utf-8"))
RUNS, PILOTS, ST = D["runs"], D["pilots"], D["stats"]
PID = {p: f"P{i + 1}" for i, p in enumerate(PILOTS)}     # pilots by the order they first flew


# ============================================================================ numbers
def pfmt(p):
    return f"{p:.2g}" if p >= 0.01 else f"{p:.3f}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ratio(m, b):
    """'×0.79 (p = 0.22)': swarm ÷ condition b, the ratio of the geometric means and the Welch p on log times."""
    c = ST[m]["cmp"][b]
    return f"×{c['ratio']:.2f} (p = {pfmt(c['p'])})"


def rp(m, b):
    """('×0.79', 'p = 0.22'): the two halves of ratio(), for running text."""
    c = ST[m]["cmp"][b]
    return f"×{c['ratio']:.2f}", f"p = {pfmt(c['p'])}"


def vals(c, m):
    return [r for r in RUNS if r["cond"] == c and r.get(MEAS[m]) is not None]


def nice_top(v, step):
    return math.ceil(v / step) * step


YTOP = {"total": nice_top(max(r["time_s"] for r in RUNS) / 60, 5),
        "parts": nice_top(max(max(r["search_s"], r["transit_s"]) for r in RUNS) / 60, 2)}
YSTEP = {"total": 5, "parts": 2}

n_runs = len(RUNS)
n_pilots = len(PILOTS)
ans = D["answers"]
found, goals = sum(a["correct"] for a in ans.values()), sum(a["goals"] for a in ans.values())
lost = len(D["losses"])
# the swarm runs lost between the goals, and how far they stand from the others
_sw = sorted(vals("swarm", "transit"), key=lambda r: -r["transit_s"])
LOST, KEPT = _sw[:N_LOST], _sw[N_LOST:]


def welch(a, b):
    """(ratio of the geometric means, Welch p on log times): the page's test (trials_concise.compare), for a subset."""
    la, lb = np.log(np.asarray(a, float)), np.log(np.asarray(b, float))
    return math.exp(la.mean() - lb.mean()), float(sst.ttest_ind(la, lb, equal_var=False).pvalue)


# the whole task without the lost swarm runs, against all the single-drone runs (a post hoc check)
KEPT_R, KEPT_P = welch([r["time_s"] for r in KEPT], [r["time_s"] for r in vals("single", "total")])


# ============================================================================ the box charts
def draw(ax, m, fs, counts=True):
    """All runs of each condition (minutes): a box over the runs, a dot per run (a pilot's runs in one lane), ◆ the
    geometric mean, and a bracket with stars over each swarm comparison with p < 0.05."""
    key = "total" if m == "total" else "parts"
    top, step = YTOP[key], YSTEP[key]
    bw, dot = 0.56, (0.78 * fs) ** 2
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", labelsize=fs * 0.92, length=0, pad=3)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.set_yticks(np.arange(0, top + 1e-9, step))
    ax.set_xlim(-0.55, len(COND) - 0.45)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_ylabel("minutes", fontsize=fs * 0.9, color=INK2, labelpad=4)
    hi = {}
    for i, c in enumerate(COND):
        rs = vals(c, m)
        v = np.array([r[MEAS[m]] for r in rs]) / 60
        hi[c] = v.max()
        pids = [p for p in PILOTS if any(r["pid"] == p for r in rs)]
        colr = COL[c]
        med, q1, q3 = (float(np.quantile(v, x)) for x in (.5, .25, .75))
        iqr = q3 - q1
        wlo, whi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        x0 = i - bw / 2
        ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc=colr, alpha=0.16, ec="none", zorder=2))
        ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc="none", ec=colr, lw=1.3, zorder=3))
        for a, b in ((q3, whi), (q1, wlo)):
            ax.plot([i, i], [a, b], color=INK2, lw=1, zorder=2)
            ax.plot([i - bw * .2, i + bw * .2], [b, b], color=INK2, lw=1, zorder=2)
        ax.plot([x0, x0 + bw], [med, med], color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
        for k, pid in enumerate(pids):
            lane = i + ((k + 0.5) / len(pids) - 0.5) * bw * 0.8
            pr = sorted([r for r in rs if r["pid"] == pid], key=lambda r: r["order"])
            for j, r in enumerate(pr):
                ax.scatter(lane + (j - (len(pr) - 1) / 2) * 0.035, r[MEAS[m]] / 60, s=dot, color=colr,
                           edgecolors="white", linewidths=0.8, zorder=5)
        ax.scatter(i + bw / 2 + 0.09, ST[m]["per"][c]["gm"] / 60, s=dot * 0.9, marker="D", color=INK, zorder=6)
        ax.annotate(NAME[c], (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -fs * 1.0),
                    textcoords="offset points", ha="center", va="top", fontsize=fs, color=INK, fontweight="semibold")
        if counts:
            ax.annotate(f"{len(rs)} runs · {len(pids)} pilots", (i, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -fs * 2.35), textcoords="offset points", ha="center", va="top",
                        fontsize=fs * 0.82, color=MUTED)
    # the significant comparisons: a bracket from the swarm to the other condition, stars over it
    ytop, level = top, 0
    for b in ("single", "sphere"):
        p = ST[m]["cmp"][b]["p"]
        if not stars(p):
            continue
        xa, xb = sorted([COND.index("swarm"), COND.index(b)])
        y = max(hi["swarm"], hi[b]) + top * (0.05 + 0.1 * level)
        h = top * 0.02
        ax.plot([xa + .04, xa + .04, xb - .04, xb - .04], [y - h, y, y, y - h], color=INK, lw=0.9,
                solid_joinstyle="miter")
        ax.text((xa + xb) / 2, y - top * 0.005, stars(p), ha="center", va="bottom", fontsize=fs * 1.35, color=INK,
                fontweight="bold")
        ytop, level = max(ytop, y + top * 0.08), level + 1
    ax.set_ylim(0, ytop * 1.02)


def svg_of(fig, w_mm, h_mm):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    return re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', f'width="{w_mm}mm" height="{h_mm}mm"', s, count=1)


def chart(m, w_mm, h_mm, fs, margins=(11, 2.5, 3, 10.5), counts=True):
    """One box chart as an inline SVG of exactly w x h mm; margins (left, right, top, bottom) in mm."""
    l, r, t, b = margins
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    ax = fig.add_axes([l / w_mm, b / h_mm, 1 - (l + r) / w_mm, 1 - (t + b) / h_mm])
    draw(ax, m, fs, counts)
    return svg_of(fig, w_mm, h_mm)


# ============================================================================ the map
def unpack(s, dtype):
    return np.frombuffer(base64.b64decode(s), dtype)


def polys(d):
    n = unpack(d["n"], "<u2").astype(int)
    xz = unpack(d["xz"], "<i2").reshape(-1, 2) / 10.0
    return np.split(xz, np.cumsum(n)[:-1])


REPLAY = TRIALS / TEST / "replay"
_CITIES = {}


def flight(run):
    """(replay record, drone positions (frames, n, 2) in m, alive (frames, n), t on the session clock (s))."""
    f = json.loads((REPLAY / "flights" / f"{run}.json").read_text(encoding="utf-8"))
    P = unpack(f["xz"], "<i2").reshape(f["frames"], f["n"], 2) / 10.0
    alive = np.arange(f["frames"])[:, None] < np.asarray(f["alive_to"])[None, :]
    return f, P, alive, f["t0"] + np.arange(f["frames"]) * f["dt"]


def city_of(f):
    """(blocks, buildings, building centres) of a flight's city."""
    if f["city"] not in _CITIES:
        c = json.loads((REPLAY / "cities" / f"{f['city']}.json").read_text(encoding="utf-8"))
        b = polys(c["buildings"])
        _CITIES[f["city"]] = polys(c["blocks"]), b, np.array([p.mean(0) for p in b]), c["arena"]
    return _CITIES[f["city"]]


def between_goals(f, t):
    """The time between the goals: the task (start line to the last answer) less each goal's zone entry to its answer,
    the page's phases."""
    s = f["summary"]
    m = (t >= s["start"]) & (t < s["start"] + s["time_s"])
    for band in f["bands"]:
        for a, b in band["spans"]:
            m &= ~((t >= a) & (t < b))
    return m


def building_inside(P, alive, frames, centres):
    """Per frame, the index of a building inside the formation, else -1. Inside is S11's wrap test: the building's centre
    no farther from the drones' centroid than the farthest drone, and no gap of 180 deg or more between the bearings of
    the drones round it (three drones at least)."""
    hit = np.full(len(P), -1)
    for i in frames:
        D = P[i, alive[i]]
        if len(D) < 3:
            continue
        c = D.mean(0)
        far = np.linalg.norm(D - c, axis=1).max()
        for k in np.flatnonzero(np.linalg.norm(centres - c, axis=1) < far):
            a = np.sort(np.arctan2(D[:, 1] - centres[k, 1], D[:, 0] - centres[k, 0]))
            if np.diff(np.r_[a, a[0] + 2 * np.pi]).max() < np.pi:
                hit[i] = k
                break
    return hit


def inside_shares():
    """{swarm run: share of its time between the goals with a building inside the formation} (a post hoc measure)."""
    out = {}
    for r in vals("swarm", "total"):
        f, P, alive, t = flight(r["run"])
        m = between_goals(f, t)
        out[r["run"]] = float((building_inside(P, alive, np.flatnonzero(m), city_of(f)[2])[m] >= 0).mean())
    return out


INSIDE = inside_shares()
IN_MED, IN_LO, IN_HI = (float(g(list(INSIDE.values()))) for g in (np.median, np.min, np.max))


def detail_box(P, alive, t, aspect):
    """(x0, x1, z0, z1) of the enlarged box: DETAIL's width, height = width * aspect, centred between the drones'
    centroids at the two moments."""
    c = np.mean([P[i, alive[i]].mean(0) for i in (int(np.argmin(np.abs(t - s))) for s in DETAIL["snaps"])], axis=0)
    w = DETAIL["width"]
    return c[0] - w / 2, c[0] + w / 2, c[1] - w * aspect / 2, c[1] + w * aspect / 2


def city_map(w_mm, h_mm, box_aspect, fs=6.2):
    """Top-down map: the blocks, the buildings, the ground tracks of one swarm run's drones, its goals, where drones
    were lost, and the box that the detail map enlarges."""
    f, P, alive, t = flight(MAP_RUN)
    cen = (P * alive[..., None]).sum(1) / np.maximum(alive.sum(1), 1)[:, None]
    s = f["summary"]
    keep = t <= s["start"] + s["time_s"] + 1e-6
    blocks, buildings, _, arena = city_of(f)
    allb = np.vstack(blocks)
    x0, x1 = allb[:, 0].min(), allb[:, 0].max()
    z0, z1 = allb[:, 1].min(), allb[:, 1].max()
    pad = 14
    xlo = min(x0, cen[keep, 0].min()) - 2.5 * pad
    # the city square with its edge streets: the arena's z extent, and as much again west as south of the blocks
    # (the arena's x extent also holds the take-off ground west of the city)
    ax0, ax1, az0, az1 = arena
    size = (ax1 - (x0 - (z0 - az0)), az1 - az0)
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    m = 3.2   # mm round the map for the landmark labels
    ax = fig.add_axes([m / w_mm, m / h_mm, 1 - 2 * m / w_mm, 1 - 2 * m / h_mm])
    ax.set_aspect("equal")
    ax.axis("off")
    for p in blocks:
        ax.add_patch(Polygon(p, closed=True, fc="#eceae5", ec="none", zorder=1))
    for p in buildings:
        ax.add_patch(Polygon(p, closed=True, fc="#a3a9b0", ec="none", zorder=2))
    for d in range(P.shape[1]):     # each drone's ground track, while it flew
        k = keep & alive[:, d]
        ax.plot(P[k, d, 0], P[k, d, 1], color=COL["swarm"], lw=0.3, alpha=0.75, zorder=4, solid_joinstyle="round",
                solid_capstyle="round")
    for x, z in {(round(L["x"]), round(L["z"])) for L in f["losses"]}:
        ax.scatter(x, z, s=16, marker="x", color=INK, linewidths=0.9, zorder=6)
    bx0, bx1, bz0, bz1 = detail_box(P, alive, t, box_aspect)
    ax.add_patch(Rectangle((bx0, bz0), bx1 - bx0, bz1 - bz0, fc="none", ec=INK, lw=0.7, zorder=9))
    ax.scatter(*cen[0], s=22, marker="s", color=INK, zorder=6)
    ax.annotate("Start", cen[0], xytext=(0, -3.5), textcoords="offset points", ha="center", va="top",
                fontsize=fs * 0.9, color=INK, fontweight="semibold")
    gs = sorted(f["marks"]["goals"], key=lambda g: g["found"])
    for k, g in enumerate(gs):
        ax.scatter(g["x"], g["z"], s=62, color="white", edgecolors=INK, linewidths=1.0, zorder=7)
        ax.text(g["x"], g["z"], str(k + 1), ha="center", va="center", fontsize=fs * 0.95, color=INK,
                fontweight="bold", zorder=8)
    # a scale bar in the empty ground west of the city, where the take-off point is
    sx, sz = xlo + 6, z0 + 4
    ax.plot([sx, sx + 100], [sz, sz], color=INK, lw=1.2, solid_capstyle="butt", zorder=9)
    ax.text(sx + 50, sz + 7, "100 m", ha="center", va="bottom", fontsize=fs * 0.88, color=INK2)
    ax.set_xlim(xlo, x1 + pad)
    ax.set_ylim(z0 - pad, z1 + pad)
    # the compass directions and the landmark on each side, outside the map
    lab = dict(fontsize=fs * 0.88, color=INK2, transform=ax.transAxes, clip_on=False)
    ax.text(0.5, 1.01, "north: lake", ha="center", va="bottom", **lab)
    ax.text(0.5, -0.01, "south: mountains", ha="center", va="top", **lab)
    ax.text(1.01, 0.5, "east: wind turbines", ha="left", va="center", rotation=-90, **lab)
    ax.text(-0.01, 0.5, "west: TV mast", ha="right", va="center", rotation=90, **lab)
    return svg_of(fig, w_mm, h_mm), f, size, len(buildings)


def detail_map(w_mm, h_mm):
    """The map's box enlarged: each drone's track over DETAIL's span, the drones at its two moments with the ring they
    formed, and in blue the buildings that were inside the formation in that span."""
    f, P, alive, t = flight(MAP_RUN)
    blocks, buildings, centres, _ = city_of(f)
    x0, x1, z0, z1 = detail_box(P, alive, t, h_mm / w_mm)
    span = (t >= DETAIL["t"][0]) & (t <= DETAIL["t"][1])
    hit = building_inside(P, alive, np.flatnonzero(span), centres)
    ins = set(hit[span][hit[span] >= 0].tolist())
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="white", ec="none", zorder=0))
    for p in blocks:
        ax.add_patch(Polygon(p, closed=True, fc="#eceae5", ec="none", zorder=1))
    for k, p in enumerate(buildings):
        blue = k in ins
        ax.add_patch(Polygon(p, closed=True, fc="#a9c6ee" if blue else "#a3a9b0", ec=COL["swarm"] if blue else "none",
                             lw=0.7, zorder=2))
    for d in range(P.shape[1]):
        k = span & alive[:, d]
        ax.plot(P[k, d, 0], P[k, d, 1], color=COL["swarm"], lw=0.5, alpha=0.8, zorder=3, solid_capstyle="round")
    for s in DETAIL["snaps"]:
        i = int(np.argmin(np.abs(t - s)))
        D = P[i, alive[i]]
        c = D.mean(0)
        ring = D[np.argsort(np.arctan2(D[:, 1] - c[1], D[:, 0] - c[0]))]
        ax.add_patch(Polygon(ring, closed=True, fc=COL["swarm"], alpha=0.10, ec="none", zorder=4))
        ax.add_patch(Polygon(ring, closed=True, fc="none", ec="#123d7a", lw=0.45, alpha=0.7, zorder=4))
        ax.scatter(D[:, 0], D[:, 1], s=5, color="#123d7a", edgecolors="white", linewidths=0.35, zorder=5)
    # the direction of flight: an arrow along the centroid's track just after the second moment
    i2 = int(np.argmin(np.abs(t - DETAIL["snaps"][1])))
    a, b = (P[j, alive[j]].mean(0) for j in (i2 + int(2.5 / f["dt"]), i2 + int(6.0 / f["dt"])))
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=6), zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(z0, z1)
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="none", ec=INK, lw=0.9, zorder=9))
    return svg_of(fig, w_mm, h_mm), len(ins)


def city_image_uri(width_px=1400, aspect=2.15):
    """The drone view, cropped from the top to width / height = aspect (the walkers are in the lower part)."""
    im = Image.open(CITY_IMAGE).convert("RGB")
    h = min(im.height, round(im.width / aspect))
    im = im.crop((0, im.height - h, im.width, im.height))
    im = im.resize((width_px, round(im.height * width_px / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


# ============================================================================ the text
TEXT = dict(
    title=f"User trial {TEST}: swarm, single drone and 360 drone",
    sub="Task: in a VR city, find three walkers with a hat, one at each goal.",
    meta=(f"{n_pilots} pilots · {n_runs} runs · {found} / {goals} hats found · "
          f"{lost} drone{'s' if lost != 1 else ''} lost"),
    cap_main=("Each dot is one run. Box: middle half of the runs; line: median; ◆: geometric mean; *: p < 0.05. "
              f"<b>Swarm ÷ single drone {ratio('total', 'single')}</b>. Swarm ÷ 360 drone {ratio('total', 'sphere')}."),
    cap_search=("From the first approach within 15 m of the goal area to the correct answer. "
                f"<b>Swarm ÷ single drone {ratio('search', 'single')}</b>. Swarm ÷ 360 drone {ratio('search', 'sphere')}."),
    cap_transit=("The rest of the task time. "
                 f"Swarm ÷ single drone {ratio('transit', 'single')}. Swarm ÷ 360 drone {ratio('transit', 'sphere')}."),
    cap_image="A street crossing with walkers.",
    result=[
        ("Whole task", f"the swarm used {rp('total', 'single')[0]} of the single-drone time, not significant "
                       f"({rp('total', 'single')[1]}). In {N_LOST} of the {len(_sw)} swarm runs, the pilot got lost "
                       f"in the city between the goals. These runs pull the swarm time up. "
                       f"Without them, the swarm used ×{KEPT_R:.2f} of the single-drone time "
                       f"(<b>p = {pfmt(KEPT_P)}</b>, post hoc)."),
        ("At the goals", f"the swarm is significantly faster than the single drone ({rp('search', 'single')[0]}, "
                         f"{rp('search', 'single')[1]})."),
        ("Around buildings", f"between the goals, a building was inside the swarm for half of the time (median "
                             f"{100 * IN_MED:.0f}%, {100 * IN_LO:.0f}–{100 * IN_HI:.0f}% per run): the drones went "
                             f"around it on both sides (map)."),
        ("360 drone", f"the fastest of the three (swarm ÷ 360 drone {rp('total', 'sphere')[0]}, "
                      f"{rp('total', 'sphere')[1]}). But 3 of its 4 pilots flew it last, with the most practice."),
    ],
    next=[
        ("City", "make the city a little smaller, so that the pilots get lost less often between the goals."),
        ("Resolution", "increased for the swarm and the single drone."),
        ("Main study", "perform it, with the smaller city and the higher resolution."),
    ],
    changes=[
        ("City", "a new high-density city on randomly placed Voronoi cells, optimised for no long straight views, "
                 "with landmarks around it."),
        ("Swarm", "ten drones; a virtual obstacle in the centre keeps the shape convex; an adaptive spread that "
                  "increases to surround buildings; migration vectors redirected to slide around buildings and "
                  "neighbours."),
        ("Display", "no stitching, due to the high parallax of the new design."),
        ("360 drone", "new condition, to decouple the 360° view from the distributed perspective."),
        ("Task", "remains the same."),
    ],
)

CSS = """
@page { size: A4 portrait; margin: 0 }
* { box-sizing: border-box; }
html, body { margin: 0; background: #fff; }
body { font-family: "Segoe UI", system-ui, sans-serif; color: #1f2328; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.sheet { width: 210mm; height: 297mm; padding: 12mm 14mm; position: relative; overflow: hidden; }
h1 { font-size: 16.5pt; font-weight: 600; margin: 0 0 1mm; letter-spacing: -.01em; }
.sub { font-size: 9pt; color: #59636e; margin: 0; }
.meta { font-size: 7pt; color: #8b949e; margin: .8mm 0 0; letter-spacing: .01em; }
h3 { font-size: 10pt; font-weight: 600; margin: 0 0 .6mm; }
h4 { font-size: 8.4pt; font-weight: 600; margin: 0 0 1mm; }
.cap { font-size: 7.2pt; color: #59636e; line-height: 1.36; margin: .6mm 0 0; }
.cap b { color: #1f2328; font-weight: 600; }
.rule { height: .25mm; background: #d0d7de; margin: 3.2mm 0 3.5mm; }
.row { display: flex; gap: 4mm; }
.side { background: #f6f8fa; border-radius: 2mm; padding: 3.2mm; }
.side img { display: block; width: 100%; border-radius: 1mm; }
.side .cap { font-size: 6.6pt; line-height: 1.3; margin-bottom: 2.2mm; }
.side .cap.tight { margin-bottom: 1.2mm; }
.side svg { display: block; }
.chg { font-size: 6.7pt; line-height: 1.28; color: #1f2328; margin-bottom: .9mm; }
.chg b { font-weight: 600; }
.take { background: #eef4fc; border-left: .9mm solid #2a78d6; border-radius: 1.2mm; padding: 2.6mm 3.6mm 2.2mm; margin: 3mm 0 0; }
.take h3 { margin-bottom: 1.2mm; }
.take .cols { display: grid; grid-template-columns: 1.75fr 1fr; gap: 6mm; }
.take h5 { font-size: 7.4pt; font-weight: 600; color: #59636e; text-transform: uppercase; letter-spacing: .05em; margin: 0 0 .8mm; }
.take ul { margin: 0; padding-left: 3.6mm; }
.take li { font-size: 7.6pt; line-height: 1.33; margin-bottom: .7mm; }
.take li b { font-weight: 600; }
"""


def page():
    lw, rw = 124, 54
    sw = (lw - 4) / 2
    side_w = rw - 6.4                      # inside the side panel's padding
    det_h = 25.0
    mp, run, (wx, wz), nb = city_map(side_w, side_w * 0.86, det_h / side_w)
    dmp, _ = detail_map(side_w, det_h)
    rs = next(r for r in RUNS if r["run"] == MAP_RUN)
    n_lost = len(run["losses"])
    cap_map = (f"{wx:.0f} m × {wz:.0f} m, {nb} buildings. Blue: the ten drone tracks of one swarm run "
               f"({PID[rs['pid']]}, {rs['time_s'] / 60:.1f} min). 1–3: its goals, in order"
               + (f"; ×: {n_lost} drones lost" if n_lost else "") + ".")
    cap_det = (f"The box, enlarged ({DETAIL['t'][1] - DETAIL['t'][0]:.0f} s). Dots: the drones at two moments. "
               f"Blue: inside the swarm.")
    T = TEXT
    items = "".join(f'<div class="chg"><b>{k}:</b> {v}</div>' for k, v in T["changes"])
    li = lambda xs: "<ul>" + "".join(f"<li><b>{k}:</b> {v}</li>" for k, v in xs) + "</ul>"
    take = (f'<div class="take"><h3>Takeaways</h3><div class="cols"><div><h5>Result</h5>{li(T["result"])}</div>'
            f'<div><h5>Next</h5>{li(T["next"])}</div></div></div>')
    body = f"""<div class="sheet">
<h1>{T['title']}</h1><p class="sub">{T['sub']}</p><p class="meta">{T['meta']}</p>{take}<div class="rule"></div>
<div class="row">
 <div style="width:{lw}mm">
  <h3>Total task time</h3>{chart('total', lw, 92, 8.4)}
  <p class="cap">{T['cap_main']}</p>
  <div class="row" style="margin-top:4mm">
   <div style="width:{sw}mm"><h3>Time at the goals</h3>{chart('search', sw, 64, 7.4, (10, 1.5, 3, 7), False)}
    <p class="cap">{T['cap_search']}</p></div>
   <div style="width:{sw}mm"><h3>Time between the goals</h3>{chart('transit', sw, 64, 7.4, (10, 1.5, 3, 7), False)}
    <p class="cap">{T['cap_transit']}</p></div>
  </div>
 </div>
 <div style="width:{rw}mm" class="side">
  <h4>Main changes since previous study</h4>{items}
  <h4 style="margin-top:3mm">Drone view</h4><img src="{city_image_uri()}" alt="A drone camera image of a street crossing"><p class="cap">{T['cap_image']}</p>
  <h4>Map</h4>{mp}<p class="cap tight">{cap_map}</p>{dmp}<p class="cap">{cap_det}</p>
 </div>
</div></div>"""
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{TEST} summary</title><style>{CSS}</style></head><body>{body}</body></html>"


def edge(html_path, pdf, png):
    with tempfile.TemporaryDirectory() as prof:
        base = [EDGE, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                f"--user-data-dir={prof}", "--run-all-compositor-stages-before-draw", "--virtual-time-budget=3000"]
        url = html_path.resolve().as_uri()
        subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", url], check=True, timeout=180,
                       capture_output=True)
        subprocess.run(base + ["--hide-scrollbars", "--force-device-scale-factor=2", "--window-size=794,1123",
                               f"--screenshot={png}", url], check=True, timeout=180, capture_output=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h = OUT / f"{TEST}_summary.html"
    h.write_text(page(), encoding="utf-8")
    edge(h, OUT / f"{TEST}_summary.pdf", OUT / f"{TEST}_summary_preview.png")
    print(f"[trials_summary_pdf] {OUT / f'{TEST}_summary.pdf'}")


if __name__ == "__main__":
    main()
