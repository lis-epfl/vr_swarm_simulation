"""internal_4 one-page summary: design options (graph styles A-D, page layouts 1-3), printed to PDF with Edge."""
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats as sst  # noqa: E402

REPO = Path(r"C:\Users\jarvis\Documents\vr_swarm_simulation")
DATA = REPO / "experiment_results/trials/internal_4_concise/data.json"
OUT = REPO / "experiment_results/trials/internal_4_summary/options"
SCRATCH = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

D = json.loads(DATA.read_text(encoding="utf-8"))
RUNS, PILOTS, ST = D["runs"], D["pilots"], D["stats"]
COND = ["single", "swarm", "sphere"]
NAME = {"single": "Single drone", "swarm": "Swarm", "sphere": "360 drone"}
COL = {"single": "#d55181", "swarm": "#2a78d6", "sphere": "#199e70"}
INK, INK2, MUTED, GRID = "#1f2328", "#59636e", "#8b949e", "#e4e7eb"
MEAS = {"total": "time_s", "search": "search_s", "transit": "transit_s"}
PID = {p: f"P{i + 1}" for i, p in enumerate(PILOTS)}
MARK = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "svg.fonttype": "none",
                     "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def vals(c, m):
    return [r for r in RUNS if r["cond"] == c and r.get(MEAS[m]) is not None]


def q(v, p):
    return float(np.quantile(v, p))


def gm_ci(v):
    lv = np.log(v)
    n, mu, se = len(lv), lv.mean(), lv.std(ddof=1) / math.sqrt(len(lv))
    t = sst.t.ppf(0.975, n - 1)
    return math.exp(mu), math.exp(mu - t * se), math.exp(mu + t * se)


def pfmt(p):
    return f"{p:.2g}" if p >= 0.01 else f"{p:.3f}"


def nice_top(v, step):
    return math.ceil(v / step) * step


YTOP = {"total": nice_top(max(r["time_s"] for r in RUNS) / 60, 5),
        "parts": nice_top(max(max(r["search_s"], r["transit_s"]) for r in RUNS) / 60, 2)}
YSTEP = {"total": 5, "parts": 2}


def draw(ax, m, style, fs, counts=True):
    """One box chart of measure m (minutes) in style A/B/C/D on ax."""
    key = "total" if m == "total" else "parts"
    top, step = YTOP[key], YSTEP[key]
    bw, dot = 0.56, (0.78 * fs) ** 2
    accent = (lambda c: COL[c] if c == "swarm" else "#6e7781") if style == "B" else (lambda c: COL[c])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=fs * 0.92, length=0, pad=3)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.set_yticks(np.arange(0, top + 1e-9, step))
    ax.set_xlim(-0.55, len(COND) - (0.2 if style == "B" else 0.45))
    if style in ("A", "C", "D"):
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
    else:
        ax.spines["left"].set_position(("outward", 4))
        ax.spines["left"].set_bounds(0, top)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=3, color=MUTED)
    ax.set_ylabel("minutes", fontsize=fs * 0.9, color=INK2, labelpad=4)
    ytop = top
    for i, c in enumerate(COND):
        rs = vals(c, m)
        v = np.array([r[MEAS[m]] for r in rs]) / 60
        pids = [p for p in PILOTS if any(r["pid"] == p for r in rs)]
        colr = accent(c)
        lane = lambda pid: i + ((pids.index(pid) + 0.5) / len(pids) - 0.5) * bw * 0.8
        med, q1, q3 = q(v, .5), q(v, .25), q(v, .75)
        iqr = q3 - q1
        wlo, whi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        x0 = i - bw / 2
        if style == "A":
            ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc=colr, alpha=0.16, ec="none", zorder=2))
            ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc="none", ec=colr, lw=1.3, zorder=3))
            for a, b in ((q3, whi), (q1, wlo)):
                ax.plot([i, i], [a, b], color=INK2, lw=1, zorder=2)
                ax.plot([i - bw * .2, i + bw * .2], [b, b], color=INK2, lw=1, zorder=2)
            ax.plot([x0, x0 + bw], [med, med], color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
        elif style == "B":
            ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc="none", ec=colr, lw=0.9, zorder=3))
            for a, b in ((q3, whi), (q1, wlo)):
                ax.plot([i, i], [a, b], color=colr, lw=0.9, zorder=2)
            ax.plot([x0, x0 + bw], [med, med], color=colr, lw=2.4, zorder=4, solid_capstyle="butt")
        elif style == "C":
            ax.add_patch(Rectangle((x0, q1), bw, q3 - q1, fc=colr, alpha=0.30, ec=colr, lw=1.1, zorder=2))
            for a, b in ((q3, whi), (q1, wlo)):
                ax.plot([i, i], [a, b], color=colr, lw=1.3, zorder=2)
                ax.plot([i - bw * .18, i + bw * .18], [b, b], color=colr, lw=1.3, zorder=2)
            ax.plot([x0, x0 + bw], [med, med], color=INK, lw=2.4, zorder=4, solid_capstyle="butt")
        # the runs
        for pid in pids:
            pr = sorted([r for r in rs if r["pid"] == pid], key=lambda r: r["order"])
            for j, r in enumerate(pr):
                x = lane(pid) + (j - (len(pr) - 1) / 2) * 0.035
                y = r[MEAS[m]] / 60
                if style == "D":
                    ax.scatter(x, y, s=dot * 1.15, marker=MARK[PILOTS.index(pid)], color=colr, edgecolors="white",
                               linewidths=0.7, zorder=5)
                elif style == "B":
                    ax.scatter(x, y, s=dot * 0.75, color=colr, alpha=0.9, edgecolors="none", zorder=5)
                else:
                    ax.scatter(x, y, s=dot, color=colr, edgecolors="white", linewidths=0.8, zorder=5)
        g = ST[m]["per"][c]["gm"] / 60
        if style == "D":
            gm, lo, hi = (x / 60 for x in gm_ci(np.array([r[MEAS[m]] for r in rs])))
            gx = i + bw / 2 + 0.1
            ax.plot([gx, gx], [lo, hi], color=INK, lw=1.6, zorder=4, solid_capstyle="round")
            ax.scatter(gx, gm, s=dot * 1.1, marker="D", color=INK, zorder=6)
            ax.plot([x0, x0 + bw], [gm, gm], color=colr, lw=1.1, ls=(0, (2, 1.5)), zorder=3)
            ytop = max(ytop, hi)
        else:
            gx = i + bw / 2 + 0.09
            ax.scatter(gx, g, s=dot * 0.9, marker="D", color=INK if style != "B" else colr, zorder=6)
            if style == "B":
                ax.annotate(f"{g:.1f}", (gx, g), xytext=(fs * 0.55, 0), textcoords="offset points", va="center",
                            fontsize=fs * 0.85, color=INK2)
        # condition labels under the axis
        ax.annotate(NAME[c], (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -fs * 1.0),
                    textcoords="offset points", ha="center", va="top", fontsize=fs, color=INK,
                    fontweight="semibold")
        if counts:
            ax.annotate(f"{len(rs)} runs · {len(pids)} pilots", (i, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -fs * 2.35), textcoords="offset points", ha="center", va="top",
                        fontsize=fs * 0.82, color=MUTED)
    if style == "C":   # the ratios on the plot: swarm against each other condition
        data_top = max(r[MEAS[m]] for r in RUNS) / 60
        two = ax.figure.get_figwidth() * ax.get_position().width < 3.3
        y = data_top + top * 0.06
        for b in ("single", "sphere"):
            cmpr = ST[m]["cmp"][b]
            xa, xb = sorted([COND.index("swarm"), COND.index(b)])
            h = top * 0.025
            sig = cmpr["p"] < 0.05
            ax.plot([xa + .03, xa + .03, xb - .03, xb - .03], [y - h, y, y, y - h], color=INK if sig else MUTED, lw=0.9)
            ax.text((xa + xb) / 2, y + top * 0.012, f"×{cmpr['ratio']:.2f}" + ("\n" if two else "   ") + f"p = {pfmt(cmpr['p'])}", ha="center",
                    va="bottom", fontsize=fs * 0.88, color=INK if sig else INK2,
                    fontweight="semibold" if sig else "normal")
        ytop = max(ytop, y + top * (0.2 if two else 0.1))
    ax.set_ylim(0, ytop * (1.02 if style != "C" else 1))


def svg(m, style, w_mm, h_mm, fs, margins=(11, 2.5, 3, 10.5), counts=True):
    """The chart as an inline SVG of exactly w x h mm; margins (left, right, top, bottom) in mm."""
    l, r, t, b = margins
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
    ax = fig.add_axes([l / w_mm, b / h_mm, 1 - (l + r) / w_mm, 1 - (t + b) / h_mm])
    draw(ax, m, style, fs, counts)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    import re
    s = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', f'width="{w_mm}mm" height="{h_mm}mm"', s, count=1)
    return s


# ============================================================================ text
def cmp_line(m, b):
    c = ST[m]["cmp"][b]
    return f"×{c['ratio']:.2f} (95% CI {c['lo']:.2f}–{c['hi']:.2f}, p = {pfmt(c['p'])})"


n = {c: len(vals(c, "total")) for c in COND}
CHIPS = [("6", "pilots"), ("31", "runs"), ("93 / 93", "hats found"), ("3", "drones lost")]
TITLE = "User trial internal_4: swarm, single drone and 360 drone"
SUBTITLE = ("Task: in a VR city, find three walkers with a hat, one at each goal. "
            "6 pilots, 31 runs, 6 November to 1 December 2026.")
CAP_MAIN = ("Each dot is one run. Box: middle half of the runs; line: median; ◆: geometric mean. "
            f"<b>Swarm ÷ single drone {cmp_line('total', 'single')}</b>. Swarm ÷ 360 drone {cmp_line('total', 'sphere')}.")
CAP_MAIN_D = ("Each mark is one run; its shape shows the pilot. ◆ and black bar: geometric mean and its 95% CI. "
              f"<b>Swarm ÷ single drone {cmp_line('total', 'single')}</b>. Swarm ÷ 360 drone {cmp_line('total', 'sphere')}.")
CAP_SEARCH = f"Swarm ÷ single drone <b>{cmp_line('search', 'single')}</b>. Swarm ÷ 360 drone {cmp_line('search', 'sphere')}."
CAP_TRANSIT = f"Swarm ÷ single drone {cmp_line('transit', 'single')}. Swarm ÷ 360 drone {cmp_line('transit', 'sphere')}."
PARTS_DEF = ("At the goals: from the first approach within 15 m of the goal area to the correct answer. "
             "Between the goals: the rest of the task time.")
FOOT = ("Ratios are of geometric means; p from a Welch t-test on log times. The runs are pooled per condition, "
        "not paired by pilot. Three of the four 360-drone pilots flew it after their other runs, in the realistic city.")
CHANGES = [
    ("City", "Block-shaped patch city: one building per block, streets in turned patches, so no long straight views. "
             "Landmarks on four sides. Realistic look from 18 Nov."),
    ("Swarm", "Ten drones in a ring with an empty centre. d<sub>ref</sub> 2.0, narrower in the streets. The drones "
              "slide around buildings (ellipse avoidance). Neighbour shield from 20 Nov."),
    ("Display", "No stitching. Each drone has its own screen around the pilot, with a 1920 × 1080 image. "
                "A dim grid room is behind the screens."),
    ("360 drone", "New condition. One drone with a 360° camera; its image is on a sphere around the pilot."),
    ("Task", "The clock starts at a start line, 30 m from take-off. The C2 button press is scored automatically."),
]

CSS = """
@page { size: A4 portrait; margin: 0 }
@page land { size: A4 landscape; margin: 0 }
* { box-sizing: border-box; }
html, body { margin: 0; background: #fff; }
body { font-family: "Segoe UI", system-ui, sans-serif; color: #1f2328; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.sheet { width: 210mm; height: 297mm; padding: 13mm 14mm; position: relative; overflow: hidden; break-after: page; }
.sheet.land { page: land; width: 297mm; height: 210mm; padding: 11mm 12mm; }
.badge { position: absolute; top: 4mm; right: 6mm; font-size: 7.5pt; color: #fff; background: #59636e; padding: 1mm 2.5mm; border-radius: 2mm; letter-spacing: .02em; }
h1 { font-size: 16.5pt; font-weight: 600; margin: 0 0 1.2mm; letter-spacing: -.01em; }
.sub { font-size: 9pt; color: #59636e; margin: 0; }
.chips { display: flex; gap: 2.5mm; margin-top: 2.6mm; }
.chip { font-size: 8pt; color: #59636e; border: .25mm solid #d0d7de; border-radius: 1.6mm; padding: .7mm 2.2mm; }
.chip b { color: #1f2328; font-size: 9pt; font-weight: 600; margin-right: .8mm; }
h3 { font-size: 10pt; font-weight: 600; margin: 0 0 .6mm; }
h4 { font-size: 8.6pt; font-weight: 600; margin: 0 0 .3mm; }
.cap { font-size: 7.3pt; color: #59636e; line-height: 1.38; margin: .6mm 0 0; }
.cap b { color: #1f2328; font-weight: 600; }
.rule { height: .25mm; background: #d0d7de; margin: 4mm 0; }
.row { display: flex; gap: 4mm; }
.legend { display: flex; gap: 4mm; font-size: 7.5pt; color: #59636e; }
.changes h3 { margin-bottom: 1.6mm; }
.changes .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.6mm 6mm; }
.chg { font-size: 7.8pt; line-height: 1.38; color: #1f2328; }
.chg b { font-weight: 600; }
.chg .k { display: inline-block; font-weight: 600; color: #fff; background: #2a78d6; border-radius: 1mm; padding: 0 1.4mm; margin-right: 1.2mm; font-size: 7pt; }
.foot { position: absolute; left: 14mm; right: 14mm; bottom: 9mm; font-size: 6.8pt; color: #8b949e; line-height: 1.35; }
.land .foot { left: 12mm; right: 12mm; bottom: 7mm; }
.side { background: #f6f8fa; border-radius: 2mm; padding: 4mm; }
.big { margin-bottom: 3mm; }
.big b { display: block; font-size: 17pt; font-weight: 600; line-height: 1.05; }
.big span { font-size: 7.8pt; color: #59636e; }
.tile { flex: 1; border-top: .7mm solid #2a78d6; padding-top: 1.6mm; font-size: 7.5pt; line-height: 1.36; }
.tile h4 { font-size: 8.4pt; }
.opt { font-size: 9pt; font-weight: 600; margin: 0 0 .5mm; }
.opt span { font-weight: 400; color: #59636e; font-size: 7.8pt; margin-left: 1.5mm; }
.cell { border: .25mm solid #d0d7de; border-radius: 2mm; padding: 3mm; }
"""


def chips():
    return '<div class="chips">' + "".join(f'<div class="chip"><b>{a}</b>{b}</div>' for a, b in CHIPS) + "</div>"


def header():
    return f"<h1>{TITLE}</h1><p class='sub'>{SUBTITLE}</p>{chips()}"


def changes_block(cols=2):
    items = "".join(f'<div class="chg"><b>{k}.</b> {v}</div>' for k, v in CHANGES)
    return (f'<div class="changes"><h3>Main changes since internal_3</h3>'
            f'<div class="grid" style="grid-template-columns:repeat({cols},1fr)">{items}</div></div>')


def pilot_legend(fs_pt=7.2):
    out = []
    for p in PILOTS:
        fig = plt.figure(figsize=(0.14, 0.14))
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.scatter(0, 0, s=26, marker=MARK[PILOTS.index(p)], color="#6e7781")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
        b = io.StringIO(); fig.savefig(b, format="svg", transparent=True); plt.close(fig)
        s = b.getvalue(); s = s[s.index("<svg"):]
        import re
        s = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', 'width="3.4mm" height="3.4mm"', s, count=1)
        out.append(f'<span style="display:inline-flex;align-items:center;gap:.8mm">{s}{PID[p]}</span>')
    return f'<div class="legend" style="font-size:{fs_pt}pt">' + "".join(out) + "</div>"


# ============================================================================ pages
def layout1(style):
    """Stacked, portrait: main chart full width, the two parts below, the changes at the bottom."""
    main = svg("total", style, 182, 84 if style != "D" else 80, 8.6)
    w = 89
    return f"""<div class="sheet"><div class="badge">Layout 1 · Stacked</div>{header()}<div class="rule" style="margin:3mm 0"></div>
<h3>Total task time</h3>{pilot_legend() if style == 'D' else ''}{main}
<p class="cap">{CAP_MAIN_D if style == 'D' else CAP_MAIN}</p>
<div class="row" style="margin-top:3mm">
 <div style="width:{w}mm"><h3>Time at the goals</h3>{svg('search', style, w, 66, 7.8, (11, 2.5, 3, 7.5), False)}<p class="cap">{CAP_SEARCH}</p></div>
 <div style="width:{w}mm"><h3>Time between the goals</h3>{svg('transit', style, w, 66, 7.8, (11, 2.5, 3, 7.5), False)}<p class="cap">{CAP_TRANSIT}</p></div>
</div><p class="cap" style="margin-top:1mm">{PARTS_DEF}</p>
<div class="rule" style="margin:3mm 0"></div>{changes_block(3)}<div class="foot">{FOOT}</div></div>"""


def layout2(style):
    """Side column, portrait: the charts on the left, the numbers and the changes in a column on the right."""
    lw, rw = 124, 54
    big = "".join(f'<div class="big"><b>{a}</b><span>{b}</span></div>' for a, b in CHIPS)
    items = "".join(f'<div class="chg" style="margin-bottom:2.2mm"><b>{k}.</b> {v}</div>' for k, v in CHANGES)
    return f"""<div class="sheet"><div class="badge">Layout 2 · Side column</div>
<h1>{TITLE}</h1><p class="sub">{SUBTITLE}</p><div class="rule"></div>
<div class="row" style="gap:4mm">
 <div style="width:{lw}mm">
  <h3>Total task time</h3>{pilot_legend() if style == 'D' else ''}{svg('total', style, lw, 112, 8.4)}
  <p class="cap">{CAP_MAIN_D if style == 'D' else CAP_MAIN}</p>
  <div class="row" style="margin-top:4mm;gap:4mm">
   <div style="width:{(lw - 4) / 2}mm"><h3>Time at the goals</h3>{svg('search', style, (lw - 4) / 2, 76, 7.4, (10, 1.5, 3, 7), False)}</div>
   <div style="width:{(lw - 4) / 2}mm"><h3>Time between the goals</h3>{svg('transit', style, (lw - 4) / 2, 76, 7.4, (10, 1.5, 3, 7), False)}</div>
  </div>
  <p class="cap">{PARTS_DEF}</p>
  <p class="cap">At the goals: {CAP_SEARCH}<br>Between the goals: {CAP_TRANSIT}</p>
 </div>
 <div style="width:{rw}mm" class="side">{big}<div class="rule" style="margin:3mm 0"></div>
  <h3 style="margin-bottom:2mm">Main changes since internal_3</h3>{items}</div>
</div><div class="foot">{FOOT}</div></div>"""


def layout3(style):
    """Landscape: main chart left, the two parts right, the changes as five tiles along the bottom."""
    tiles = "".join(f'<div class="tile"><h4>{k}</h4>{v}</div>' for k, v in CHANGES)
    return f"""<div class="sheet land"><div class="badge">Layout 3 · Landscape</div>
<div class="row" style="justify-content:space-between;align-items:flex-end"><div><h1>{TITLE}</h1><p class="sub">{SUBTITLE}</p></div>{chips()}</div>
<div class="rule" style="margin:3mm 0"></div>
<div class="row" style="gap:6mm">
 <div style="width:140mm"><h3>Total task time</h3>{pilot_legend() if style == 'D' else ''}{svg('total', style, 140, 100, 8.4)}
  <p class="cap">{CAP_MAIN_D if style == 'D' else CAP_MAIN}</p></div>
 <div style="width:127mm"><div class="row" style="gap:5mm">
   <div style="width:61mm"><h3>Time at the goals</h3>{svg('search', style, 61, 100 if style != 'D' else 96, 7.6, (10, 1.5, 3, 7), False)}</div>
   <div style="width:61mm"><h3>Time between the goals</h3>{svg('transit', style, 61, 100 if style != 'D' else 96, 7.6, (10, 1.5, 3, 7), False)}</div></div>
  <p class="cap">At the goals: {CAP_SEARCH}<br>Between the goals: {CAP_TRANSIT}<br>{PARTS_DEF}</p></div>
</div>
<div class="rule" style="margin:3.5mm 0 2.5mm"></div>
<h3 style="margin-bottom:1.8mm">Main changes since internal_3</h3><div class="row" style="gap:5mm">{tiles}</div>
<div class="foot">{FOOT}</div></div>"""


STYLES = {"A": ("Report", "Tinted boxes, a dot per run, ◆ geometric mean, light grid (as on the trial web page)."),
          "B": ("Minimal", "Grey, with the swarm in colour. Outline boxes, no grid, geometric mean as a number."),
          "C": ("Annotated", "Stronger boxes. The swarm ratio and its p value are on the chart."),
          "D": ("Pilots visible", "No boxes. One mark shape per pilot; ◆ geometric mean with its 95% CI.")}


def style_sheet():
    cells = []
    for k, (name, desc) in STYLES.items():
        mw, sw = 80, 47
        mh, sh = (64, 28) if k != "D" else (60, 26)
        cells.append(f"""<div class="cell"><p class="opt">Style {k} · {name}<span>{desc}</span></p>
{pilot_legend(6.6) if k == 'D' else ''}<div class="row" style="gap:3mm;align-items:flex-start">
 <div><h4>Total task time</h4>{svg('total', k, mw, mh, 7.2, (10, 1.5, 2.5, 9.5))}</div>
 <div><h4>At the goals</h4>{svg('search', k, sw, sh, 6.2, (8.5, 1, 2, 5.5), False)}
  <h4 style="margin-top:1mm">Between the goals</h4>{svg('transit', k, sw, sh, 6.2, (8.5, 1, 2, 5.5), False)}</div>
</div></div>""")
    return f"""<div class="sheet land"><div class="badge">Graph styles</div>
<h1 style="font-size:14pt">Graph style options</h1><p class="sub">The same data in four styles. Each style fits each layout.
In the layouts, the charts are larger.</p>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:4mm;margin-top:3.5mm">{''.join(cells)}</div></div>"""


def html(pages):
    return f"<!doctype html><html><head><meta charset='utf-8'><title>internal_4 summary</title><style>{CSS}</style></head><body>{''.join(pages)}</body></html>"


def edge(html_path, pdf=None, png=None, land=False):
    prof = SCRATCH / "edge_profile"
    base = [EDGE, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            f"--user-data-dir={prof}", "--run-all-compositor-stages-before-draw", "--virtual-time-budget=3000"]
    url = html_path.resolve().as_uri()
    if pdf:
        subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", url], check=True, timeout=120,
                       capture_output=True)
    if png:
        w, h = (1123, 794) if land else (794, 1123)
        subprocess.run(base + ["--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={w},{h}",
                               f"--screenshot={png}", url], check=True, timeout=120, capture_output=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style = sys.argv[1] if len(sys.argv) > 1 else "A"
    pages = {"0_graph_styles": (style_sheet(), True), "1_layout_stacked": (layout1(style), False),
             "2_layout_side_column": (layout2(style), False), "3_layout_landscape": (layout3(style), True)}
    for name, (pg, land) in pages.items():
        p = OUT / f"{name}.html"
        p.write_text(html([pg]), encoding="utf-8")
        edge(p, pdf=OUT / f"{name}.pdf", png=OUT / f"{name}.png", land=land)
    allp = OUT / "internal_4_summary_options.html"
    allp.write_text(html([pg for pg, _ in pages.values()]), encoding="utf-8")
    edge(allp, pdf=OUT / "internal_4_summary_options.pdf")
    print("written", OUT)


if __name__ == "__main__":
    main()
