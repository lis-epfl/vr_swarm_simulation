"""How much of the city's detail a display delivers to the eye buffer, in pixels per world degree.

Reads what DisplayResolutionProbe saved (poses.json and PNGs; one folder per run, screens and sphere) and, for every
eye render, maps each pixel of a supersampled reference view back to the eye pixel that shows the same world
direction: through the feed camera, the screen quad and the eye for a feed screen; through the sphere's yaw and the eye
for the sphere. That gives the eye's picture and the city's on one grid of world directions (the central +-10 deg of
the drone camera's view), and two measures of how sharp the first is:

- equivalent density: the reference box-filtered to D px per world degree (and interpolated back) that best matches
  the eye's picture, after a gain and offset;
- MTF50: the frequency, in cycles per world degree, where the eye picture keeps half the reference's contrast
  (cross-spectrum over reference power, in rings).

Both are calibrated against direct renders of the same view at known densities (8-30 px/deg, 2x MSAA as an eye
buffer), so a display's result reads as "as sharp as the city rendered straight at P px/deg". That calibration is what
makes the number comparable with the arithmetic (screen 0.76 x eye density, sphere min(stream, eye density)).

Usage (stitching env): python display_resolution.py <out_dir> [<out_dir> ...] [--json result.json]
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

D2R = math.pi / 180.0
HALF_DEG = 10.0  # analysed region: +-10 deg about the camera axis
HAT_DEG = 0.34   # a hat at 40 m (camera.py HAT_SIZE_M at 40 m), for the pixel count


def mat(v):
    return np.array(v, dtype=np.float64).reshape(4, 4)


def luma(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    b, g, r = [img[..., i].astype(np.float32) / 255.0 for i in range(3)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b  # on the sRGB-encoded values: closer to what the eye compares


class Grid:
    """The reference camera's pixel grid (after a 2x box filter), cropped to +-HALF_DEG."""

    def __init__(self, rec, refsize, fov):
        self.G = refsize // 2
        self.ppd = self.G / (2 * math.tan(fov / 2 * D2R)) * D2R  # at the centre
        h = int(round(math.tan(HALF_DEG * D2R) / math.tan(fov / 2 * D2R) * self.G / 2))
        c = self.G // 2
        self.sl = (slice(c - h, c + h), slice(c - h, c + h))
        rows, cols = np.mgrid[c - h:c + h, c - h:c + h].astype(np.float64)
        ndc_x = (cols + 0.5) / self.G * 2 - 1
        ndc_y = 1 - (rows + 0.5) / self.G * 2
        P, W2C = mat(rec["refP"]), mat(rec["refW2C"])
        self.ndc = (ndc_x, ndc_y)
        x = (ndc_x + P[0, 2]) / P[0, 0]
        y = (ndc_y + P[1, 2]) / P[1, 1]
        d_cam = np.stack([x, y, -np.ones_like(x)], -1)
        R = W2C[:3, :3]
        self.dirs = d_cam @ R  # R^T d for each: world directions
        self.dirs /= np.linalg.norm(self.dirs, axis=-1, keepdims=True)
        self.campos = -R.T @ W2C[:3, 3]


def project(P, W2C, pts_world, w_comp):
    """Clip -> NDC for points (w_comp 1) or directions (w_comp 0)."""
    hom = np.concatenate([pts_world, np.full(pts_world.shape[:-1] + (1,), w_comp)], -1)
    clip = hom @ (P @ W2C).T
    return clip[..., 0] / clip[..., 3], clip[..., 1] / clip[..., 3], clip[..., 3]


def sample(img, ndc_x, ndc_y):
    H, W = img.shape
    mx = ((ndc_x + 1) / 2 * W - 0.5).astype(np.float32)
    my = ((1 - (ndc_y + 1) / 2) * H - 0.5).astype(np.float32)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    inside = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    out[~inside] = np.nan
    return out


def eye_picture(rec, eye, grid, folder):
    img = luma(os.path.join(folder, eye["file"]))
    P, W2C = mat(eye["P"]), mat(eye["W2C"])
    if rec["display"] == "sphere":
        a = rec["sphereYaw"] * D2R
        d = grid.dirs
        disp = np.stack([d[..., 0] * math.cos(a) + d[..., 2] * math.sin(a), d[..., 1],
                         -d[..., 0] * math.sin(a) + d[..., 2] * math.cos(a)], -1)
        ex, ey, ew = project(P, W2C, disp, 0.0)
    else:
        pts = grid.campos + grid.dirs * 1000.0
        fx, fy, fw = project(mat(rec["fpvP"]), mat(rec["fpvW2C"]), pts, 1.0)
        sx, sy, ox, oy = rec["texST"]
        mu = ((fx + 1) / 2 - ox) / sx
        mv = ((fy + 1) / 2 - oy) / sy
        local = np.stack([mu - 0.5, mv - 0.5, np.zeros_like(mu), np.ones_like(mu)], -1)
        world = (local @ mat(rec["screenL2W"]).T)[..., :3]
        ex, ey, ew = project(P, W2C, world, 1.0)
    out = sample(img, ex, ey)
    out[ew <= 0] = np.nan
    return out


def direct_picture(rec, direct, grid, folder):
    img = luma(os.path.join(folder, direct["file"]))
    return sample(img, *grid.ndc)  # same camera as the reference, so the same NDC


def register(ref, pic):
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ref.astype(np.float32), pic.astype(np.float32), win)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(pic, M, pic.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), (dx, dy, resp)


class Measures:
    """D_eq and MTF50 of a picture on the grid against the reference."""

    CANDIDATES = np.exp(np.linspace(math.log(4), math.log(60), 90))

    def __init__(self, ref_full, grid):
        self.grid = grid
        self.ref = ref_full[grid.sl]
        self.models = {}
        for D in self.CANDIDATES:
            k = grid.ppd / D
            small = cv2.resize(ref_full, (max(8, int(round(grid.G / k))),) * 2, interpolation=cv2.INTER_AREA)
            self.models[D] = cv2.resize(small, (grid.G, grid.G), interpolation=cv2.INTER_LINEAR)[grid.sl]
        n = self.ref.shape[0]
        self.win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float64)
        fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
        self.fcyc = np.hypot(fx, fy) * grid.ppd  # cycles per world degree
        r = self.ref - self.ref.mean()
        self.Fr = np.fft.fft2(r * self.win)

    def equivalent(self, pic):
        ok = np.isfinite(pic)
        errs = []
        for D in self.CANDIDATES:
            m = self.models[D][ok]
            A = np.stack([m, np.ones_like(m)], 1)
            coef, *_ = np.linalg.lstsq(A, pic[ok], rcond=None)
            errs.append(np.mean((A @ coef - pic[ok]) ** 2))
        errs = np.array(errs)
        i = int(np.argmin(errs))
        if 0 < i < len(errs) - 1:  # vertex of the parabola through the three samples, in log D
            x0, x1, x2 = np.log(self.CANDIDATES[i - 1:i + 2])
            y0, y1, y2 = errs[i - 1:i + 2]
            den = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
            if den != 0:
                xv = x1 - 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / den
                return float(math.exp(min(max(xv, x0), x2))), float(errs[i])
        return float(self.CANDIDATES[i]), float(errs[i])

    def mtf(self, pic):
        p = np.where(np.isfinite(pic), pic, np.nanmean(pic))
        p = p - p.mean()
        Fp = np.fft.fft2(p * self.win)
        edges = np.arange(0.25, self.grid.ppd / 2, 0.25)
        curve = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (self.fcyc >= lo) & (self.fcyc < hi)
            num = np.abs(np.sum(Fp[m] * np.conj(self.Fr[m])))
            den = np.sum(np.abs(self.Fr[m]) ** 2)
            curve.append(num / den if den > 0 else np.nan)
        curve = np.array(curve)
        mids = 0.5 * (edges[:-1] + edges[1:])
        # normalise by the lowest band (removes the photometric gain), then the first crossing of 0.5
        curve = curve / np.nanmean(curve[:2])
        below = np.where(curve < 0.5)[0]
        if len(below) == 0:
            return float("nan"), mids, curve
        j = below[0]
        if j == 0:
            return float(mids[0]), mids, curve
        f0, f1, c0, c1 = mids[j - 1], mids[j], curve[j - 1], curve[j]
        return float(f0 + (c0 - 0.5) / (c0 - c1) * (f1 - f0)), mids, curve


def analyse(folders):
    rows = []
    for folder in folders:
        meta = json.load(open(os.path.join(folder, "poses.json")))
        for rec in meta["records"]:
            grid = Grid(rec, meta["refSize"], meta["refFovDeg"])
            ref_big = luma(os.path.join(folder, f"{rec['tag']}_ref.png"))
            ref_full = cv2.resize(ref_big, (grid.G, grid.G), interpolation=cv2.INTER_AREA)
            meas = Measures(ref_full, grid)
            label = f"screen x{rec['scale']:.2f}" if rec["display"] == "screen" else f"sphere {rec['preset']}"
            for d in rec.get("directs", []):
                pic, (dx, dy, resp) = register(meas.ref, direct_picture(rec, d, grid, folder))
                deq, _ = meas.equivalent(pic)
                m50, _, _ = meas.mtf(pic)
                rows.append(dict(kind="direct", run=meta["mode"], pose=rec["pose"], ppd=d["ppd"], deq=deq, mtf50=m50,
                                 shift=(dx, dy), resp=resp))
            for eye in rec["eyes"]:
                raw = eye_picture(rec, eye, grid, folder)
                cover = float(np.mean(np.isfinite(raw)))
                pic, (dx, dy, resp) = register(meas.ref, np.where(np.isfinite(raw), raw, np.nanmean(raw)))
                deq, err = meas.equivalent(pic)
                m50, _, _ = meas.mtf(pic)
                rows.append(dict(kind="eye", label=label, run=meta["mode"], pose=rec["pose"], eyeScale=eye["scale"],
                                 eyeW=eye["w"], deq=deq, mtf50=m50, cover=cover, shift=(dx, dy), resp=resp, err=err,
                                 tan=meta["eye"]["tan"], extra={k: rec.get(k) for k in
                                                               ("scale", "feed", "cube", "stream", "eyeDistance",
                                                                "feedIsTarget")}))
            print(f"  {folder}: {rec['tag']} done", flush=True)
    return rows


def calibrate(rows):
    """Median D_eq and MTF50 of the direct renders at each density: the curves a display's numbers are read off."""
    d = [r for r in rows if r["kind"] == "direct"]
    ppds = sorted({r["ppd"] for r in d})
    deq = [np.median([r["deq"] for r in d if r["ppd"] == p]) for p in ppds]
    m50 = [np.nanmedian([r["mtf50"] for r in d if r["ppd"] == p]) for p in ppds]
    return np.array(ppds), np.array(deq), np.array(m50)


def read_off(value, xs, ys):
    """The density whose direct render measures `value` (log-linear interpolation; extrapolated at the ends)."""
    o = np.argsort(ys)
    ys, xs = np.log(np.array(ys)[o]), np.log(np.array(xs)[o])
    v = math.log(value)
    if v <= ys[0]:
        i = 0
    elif v >= ys[-1]:
        i = len(ys) - 2
    else:
        i = int(np.searchsorted(ys, v)) - 1
    t = (v - ys[i]) / (ys[i + 1] - ys[i])
    return float(math.exp(xs[i] + t * (xs[i + 1] - xs[i])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = analyse(a.folders)
    ppds, deq, m50 = calibrate(rows)
    print("\ncalibration (direct renders, 2x MSAA): density -> D_eq, MTF50 (cyc/deg)")
    for p, x, y in zip(ppds, deq, m50):
        print(f"  {p:5.1f} px/deg -> D_eq {x:5.2f}, MTF50 {y:5.2f}")
    eyes = [r for r in rows if r["kind"] == "eye"]
    groups = {}
    for r in eyes:
        groups.setdefault((r["label"], r["eyeScale"]), []).append(r)
    summary = []
    tan = eyes[0]["tan"] if eyes else [0, 0, 0, 0]
    print(f"\neye tangents {tan}; eye density straight ahead = eyeW / (tanR - tanL) * pi/180")
    print("display, eye scale: eye px/deg | equivalent direct density from MTF50, median [min-max] over poses"
          " | the same from the best-matching blur (noisier) | hat at 40 m (from MTF50)")
    for (label, k), rs in sorted(groups.items()):
        eye_ppd = rs[0]["eyeW"] / (tan[1] - tan[0]) * D2R
        e1 = [read_off(r["deq"], ppds, deq) for r in rs]
        e2 = [read_off(r["mtf50"], ppds, m50) for r in rs if np.isfinite(r["mtf50"])]
        s = dict(display=label, eyeScale=k, eyePxPerDeg=eye_ppd, equivDeq=float(np.median(e1)),
                 equivDeqRange=[float(min(e1)), float(max(e1))],
                 equivMtf=float(np.median(e2)) if e2 else None,
                 equivMtfRange=[float(min(e2)), float(max(e2))] if e2 else None,
                 hatPx=HAT_DEG * float(np.median(e2 if e2 else e1)), cover=float(np.median([r["cover"] for r in rs])),
                 poses=len(rs), extra=rs[0]["extra"])
        summary.append(s)
        m = f"{s['equivMtf']:5.1f} [{min(e2):.1f}-{max(e2):.1f}]" if e2 else "  n/a"
        print(f"  {label:26s} eye x{k:<4} {eye_ppd:5.1f} | {m} | {s['equivDeq']:5.1f} [{min(e1):.1f}-{max(e1):.1f}] | "
              f"hat {s['hatPx']:.1f} px")
    if a.json:
        json.dump(dict(calibration=dict(ppd=ppds.tolist(), deq=deq.tolist(), mtf50=m50.tolist()), summary=summary,
                       rows=rows), open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    sys.exit(main())
