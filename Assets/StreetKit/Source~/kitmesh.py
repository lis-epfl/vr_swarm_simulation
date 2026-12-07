"""kitmesh.py: the small mesh toolkit the street kit's props are built with (numpy only).

Coordinates are right-handed, y up, in metres, counter-clockwise faces outward: what an OBJ file holds. Unity's
importer mirrors x, so a prop's +x here is its -x there; nothing else changes (text on a sign reads the right way).
"""
import math
import numpy as np


def _n(v):
    v = np.asarray(v, float)
    l = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(l, 1e-12)


class Part:
    """Vertices, normals, uvs (one each per vertex) and triangles."""

    def __init__(self, V, N, T, F):
        self.V = np.asarray(V, float).reshape(-1, 3)
        self.N = _n(np.asarray(N, float).reshape(-1, 3))
        self.T = np.asarray(T, float).reshape(-1, 2)
        self.F = np.asarray(F, int).reshape(-1, 3)
        self._orient()

    def _orient(self):
        """Each triangle wound to face the way its vertices' normals point; slivers dropped."""
        if len(self.F) == 0:
            return
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        fn = np.cross(b - a, c - a)
        area = np.linalg.norm(fn, axis=1)
        vn = self.N[self.F].sum(1)
        flip = (fn * vn).sum(1) < 0
        self.F[flip] = self.F[flip][:, ::-1]
        self.F = self.F[area > 1e-10]

    @staticmethod
    def cat(parts):
        parts = [p for p in parts if p is not None and len(p.F)]
        V, N, T, F, o = [], [], [], [], 0
        for p in parts:
            V.append(p.V); N.append(p.N); T.append(p.T); F.append(p.F + o); o += len(p.V)
        q = Part.__new__(Part)
        q.V, q.N, q.T, q.F = np.concatenate(V), np.concatenate(N), np.concatenate(T), np.concatenate(F)
        return q

    def _apply(self, M, t=(0, 0, 0)):
        M = np.asarray(M, float)
        q = Part.__new__(Part)
        q.V = self.V @ M.T + np.asarray(t, float)
        q.N = _n(self.N @ np.linalg.inv(M))            # inverse transpose, row vectors
        q.T = self.T.copy()
        q.F = self.F.copy() if np.linalg.det(M) > 0 else self.F[:, ::-1].copy()
        return q

    def move(self, x=0.0, y=0.0, z=0.0):
        return self._apply(np.eye(3), (x, y, z))

    def scale(self, sx=1.0, sy=None, sz=None):
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        return self._apply(np.diag([sx, sy, sz]))

    def rot_x(self, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return self._apply([[1, 0, 0], [0, c, -s], [0, s, c]])

    def rot_y(self, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return self._apply([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rot_z(self, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return self._apply([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def along(self, p0, p1):
        """This part, built along +y from the origin, laid along p0 -> p1 instead (its length is not changed)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        y = _n(p1 - p0)
        h = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 0, 1.0])
        z = _n(np.cross(h, y))
        x = np.cross(y, z)
        return self._apply(np.stack([x, y, z], axis=1), p0)

    @property
    def tris(self):
        return len(self.F)

    def bounds(self):
        return self.V.min(0), self.V.max(0)


# ------------------------------------------------------------------ uv helpers

class Region:
    """A rectangle of the atlas in uv (v up). `flat` regions are one colour: every vertex takes the centre."""

    def __init__(self, name, u0, v0, u1, v1, flat):
        self.name, self.u0, self.v0, self.u1, self.v1, self.flat = name, u0, v0, u1, v1, flat

    def centre(self):
        return (0.5 * (self.u0 + self.u1), 0.5 * (self.v0 + self.v1))

    def at(self, s, t):
        """uv at fraction (s, t) of the rectangle; a flat region answers its centre."""
        if self.flat:
            return self.centre()
        return (self.u0 + (self.u1 - self.u0) * s, self.v0 + (self.v1 - self.v0) * t)

    def sub(self, s0, t0, s1, t1):
        r = Region(self.name, *self.at(s0, t0), *self.at(s1, t1), self.flat)
        if self.flat:
            r.u0, r.v0, r.u1, r.v1 = self.u0, self.v0, self.u1, self.v1
        return r


def quad(a, b, c, d, reg, double=False, normal=None):
    """a, b, c, d counter-clockwise from the front: bottom-left, bottom-right, top-right, top-left of the region."""
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
    n = _n(np.cross(b - a, d - a)) if normal is None else _n(normal)
    uv = [reg.at(0, 0), reg.at(1, 0), reg.at(1, 1), reg.at(0, 1)]
    p = Part([a, b, c, d], [n] * 4, uv, [[0, 1, 2], [0, 2, 3]])
    if double:
        uvb = [reg.at(1, 0), reg.at(0, 0), reg.at(0, 1), reg.at(1, 1)]
        p = Part.cat([p, Part([a, b, c, d], [-n] * 4, uvb, [[0, 2, 1], [0, 3, 2]])])
    return p


FACES = ('+z', '-z', '+x', '-x', '+y', '-y')


def box(x0, x1, y0, y1, z0, z1, reg, tex=None, skip=()):
    """An axis-aligned box. `tex` maps a face name to a region laid over that whole face (u to the right and v up as
    the face is seen from outside; the top is seen from above with -z up)."""
    tex = tex or {}
    c = {
        '+z': ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        '-z': ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)),
        '+x': ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)),
        '-x': ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
        '+y': ((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)),
        '-y': ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
    }
    return Part.cat([quad(*c[f], tex.get(f, reg)) for f in FACES if f not in skip])


def beam(p0, p1, w, d, reg, tex=None):
    """A box of cross-section w x d from p0 to p1."""
    L = float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)))
    return box(-w / 2, w / 2, 0, L, -d / 2, d / 2, reg, tex).along(p0, p1)


def _ring(r, y, n, phase=0.0):
    a = phase + np.arange(n + 1) * (2 * math.pi / n)
    return np.stack([r * np.cos(a), np.full(n + 1, y), r * np.sin(a)], axis=1), a


def frustum(r0, r1, y0, y1, n, reg, wrap=None, phase=0.0, smooth=True, turns=1.0):
    """The side of a cone frustum round +y. `wrap`: a region wrapped round it `turns` times (else `reg`, flat)."""
    p0, a = _ring(r0, y0, n, phase)
    p1, _ = _ring(r1, y1, n, phase)
    L = math.hypot(y1 - y0, r1 - r0)
    nr, ny = ((y1 - y0) / L, -(r1 - r0) / L) if L > 1e-9 else (0.0, 1.0)
    if y1 < y0:
        nr, ny = -nr, -ny
    V, N, T, F = [], [], [], []
    if smooth:
        nrm = np.stack([nr * np.cos(a), np.full(n + 1, ny), nr * np.sin(a)], axis=1)
        V = np.concatenate([p0, p1]); N = np.concatenate([nrm, nrm])
        s = np.arange(n + 1) / n * turns
        r = wrap or reg
        T = [r.at(x % 1.0 if x < turns else 1.0, 0) for x in s] + [r.at(x % 1.0 if x < turns else 1.0, 1) for x in s]
        if turns != 1.0 and wrap is not None:
            # a wrap of several turns needs split columns; fall back to one quad per segment
            return _frustum_faceted(p0, p1, a, nr, ny, n, wrap, turns, smooth=True)
        for i in range(n):
            F += [[i, n + 1 + i, n + 2 + i], [i, n + 2 + i, i + 1]]
        return Part(V, N, T, F)
    return _frustum_faceted(p0, p1, a, nr, ny, n, wrap or reg, turns, smooth=False)


def _frustum_faceted(p0, p1, a, nr, ny, n, reg, turns, smooth):
    parts = []
    for i in range(n):
        s0, s1 = (i / n * turns) % 1.0, ((i + 1) / n * turns - 1e-9) % 1.0 + 1e-9
        if s1 < s0:
            s1 = 1.0
        uv = [reg.at(s0, 0), reg.at(s1, 0), reg.at(s1, 1), reg.at(s0, 1)]
        if smooth:
            ns = [np.array([nr * math.cos(t), ny, nr * math.sin(t)]) for t in (a[i], a[i + 1], a[i + 1], a[i])]
        else:
            am = 0.5 * (a[i] + a[i + 1])
            ns = [np.array([nr * math.cos(am), ny, nr * math.sin(am)])] * 4
        parts.append(Part([p0[i], p0[i + 1], p1[i + 1], p1[i]], ns, uv, [[0, 1, 2], [0, 2, 3]]))
    return Part.cat(parts)


def disc(r, y, n, reg, up=True, phase=0.0):
    p, _ = _ring(r, y, n, phase)
    V = np.concatenate([[[0, y, 0]], p[:-1]])
    nrm = [[0, 1.0 if up else -1.0, 0]] * len(V)
    F = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    return Part(V, nrm, [reg.centre()] * len(V), F)


def cyl(r0, r1, y0, y1, n, reg, top=True, bottom=False, wrap=None, phase=0.0, smooth=True, cap=None):
    parts = [frustum(r0, r1, y0, y1, n, reg, wrap, phase, smooth)]
    if top:
        parts.append(disc(r1, y1, n, cap or reg, True, phase))
    if bottom:
        parts.append(disc(r0, y0, n, cap or reg, False, phase))
    return Part.cat(parts)


def rod(p0, p1, r, n, reg, r1=None, caps=True):
    """A cylinder from p0 to p1."""
    L = float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)))
    return cyl(r, r if r1 is None else r1, 0, L, n, reg, top=caps, bottom=caps).along(p0, p1)


def lathe(profile, n, reg, smooth=False, wrap=None, phase=0.0):
    """A profile of (radius, y) points turned round +y. smooth: one surface along the profile too (a ball), else each
    segment keeps its own slope (turned metal). `wrap`: a region wrapped once round, v along the profile."""
    profile = [(float(r), float(y)) for r, y in profile]
    if not smooth:
        return Part.cat([frustum(r0, r1, y0, y1, n, reg, wrap, phase)
                         for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:])
                         if math.hypot(r1 - r0, y1 - y0) > 1e-9])
    m = len(profile)
    seg = []
    for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:]):
        L = math.hypot(y1 - y0, r1 - r0)
        seg.append(((y1 - y0) / L, -(r1 - r0) / L))
    pn = []
    for k in range(m):
        s = seg[max(k - 1, 0):k + 1] if 0 < k < m - 1 else [seg[min(k, m - 2)]]
        v = np.mean(s, axis=0)
        pn.append(v / np.linalg.norm(v))
    lens = [0.0]
    for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:]):
        lens.append(lens[-1] + math.hypot(y1 - y0, r1 - r0))
    V, N, T, F = [], [], [], []
    r_ = wrap or reg
    for k, (r, y) in enumerate(profile):
        p, a = _ring(r, y, n, phase)
        V.append(p)
        N.append(np.stack([pn[k][0] * np.cos(a), np.full(n + 1, pn[k][1]), pn[k][0] * np.sin(a)], axis=1))
        T += [r_.at(i / n, lens[k] / lens[-1]) for i in range(n + 1)]
    for k in range(m - 1):
        for i in range(n):
            a0, a1 = k * (n + 1) + i, (k + 1) * (n + 1) + i
            F += [[a0, a1, a1 + 1], [a0, a1 + 1, a0 + 1]]
    return Part(np.concatenate(V), np.concatenate(N), T, F)


def ball(r, n, m, reg, wrap=None, squash=1.0):
    prof = [(r * math.sin(math.pi * k / m), -r * squash * math.cos(math.pi * k / m)) for k in range(m + 1)]
    return lathe(prof, n, reg, smooth=True, wrap=wrap)


def tube(points, r, n, reg, caps=True):
    """A round tube through `points` (radius r, or one radius per point)."""
    P = np.asarray(points, float)
    rs = np.full(len(P), r) if np.isscalar(r) else np.asarray(r, float)
    tang = []
    for k in range(len(P)):
        t = P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]
        tang.append(_n(t))
    h = np.array([0, 0, 1.0]) if abs(tang[0][2]) < 0.9 else np.array([1.0, 0, 0])
    u = _n(np.cross(tang[0], h))
    V, N, F = [], [], []
    for k in range(len(P)):
        u = _n(u - tang[k] * np.dot(u, tang[k]))
        w = np.cross(tang[k], u)
        a = np.arange(n + 1) * (2 * math.pi / n)
        ring_n = np.outer(np.cos(a), u) + np.outer(np.sin(a), w)
        V.append(P[k] + rs[k] * ring_n)
        N.append(ring_n)
    for k in range(len(P) - 1):
        for i in range(n):
            a0, a1 = k * (n + 1) + i, (k + 1) * (n + 1) + i
            F += [[a0, a1, a1 + 1], [a0, a1 + 1, a0 + 1]]
    V, N = np.concatenate(V), np.concatenate(N)
    parts = [Part(V, N, [reg.centre()] * len(V), F)]
    if caps:
        for k, sgn in ((0, -1.0), (len(P) - 1, 1.0)):
            ring = V[k * (n + 1):k * (n + 1) + n]
            vv = np.concatenate([[P[k]], ring])
            parts.append(Part(vv, [tang[k] * sgn] * len(vv), [reg.centre()] * len(vv),
                              [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]))
    return Part.cat(parts)


def extrude(poly, z0, z1, reg, smooth_deg=0.0, tex=None, caps=True, cap_reg=None):
    """A polygon in (x, y), counter-clockwise seen from +z, pushed from z0 to z1 (convex, or star-shaped about its
    centroid). Edges that meet at less than smooth_deg share a normal. `tex`: edge index -> region over that side
    (u along the push, v along the edge); 'front' / 'back' -> a region over the +z / -z cap (the polygon's bounds)."""
    tex = tex or {}
    P = np.asarray(poly, float)
    m = len(P)
    en = []
    for i in range(m):
        e = P[(i + 1) % m] - P[i]
        en.append(_n([e[1], -e[0]]))
    parts = []
    for i in range(m):
        a, b = P[i], P[(i + 1) % m]
        n_a = n_b = en[i]
        if smooth_deg > 0:
            for which, j in (('a', (i - 1) % m), ('b', (i + 1) % m)):
                cosang = float(np.dot(en[i], en[j]))
                if cosang > math.cos(math.radians(smooth_deg)):
                    v = _n(en[i] + en[j])
                    if which == 'a':
                        n_a = v
                    else:
                        n_b = v
        r = tex.get(i, reg)
        V = [(a[0], a[1], z1), (a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1)]
        N = [(n_a[0], n_a[1], 0)] * 2 + [(n_b[0], n_b[1], 0)] * 2
        T = [r.at(0, 0), r.at(1, 0), r.at(1, 1), r.at(0, 1)]
        parts.append(Part(V, N, T, [[0, 1, 2], [0, 2, 3]]))
    if caps:
        c = P.mean(0)
        lo, hi = P.min(0), P.max(0)
        for z, nz, key in ((z1, 1.0, 'front'), (z0, -1.0, 'back')):
            r = tex.get(key, cap_reg or reg)
            pts = np.concatenate([[c], P])
            V = [(p[0], p[1], z) for p in pts]

            def uv(p):
                s = (p[0] - lo[0]) / max(hi[0] - lo[0], 1e-9)
                return r.at(s if nz > 0 else 1.0 - s, (p[1] - lo[1]) / max(hi[1] - lo[1], 1e-9))
            parts.append(Part(V, [(0, 0, nz)] * len(V), [uv(p) for p in pts],
                              [[0, 1 + i, 1 + (i + 1) % m] for i in range(m)]))
    return Part.cat(parts)


def arc(cx, cy, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n)))
            for k in range(n + 1)]


def write_obj(path, part, name, comment=''):
    with open(path, 'w', newline='\n') as f:
        f.write('# %s\n' % comment)
        f.write('o %s\n' % name)
        for v in part.V:
            f.write('v %.4f %.4f %.4f\n' % tuple(v))
        for n in part.N:
            f.write('vn %.3f %.3f %.3f\n' % tuple(n))
        for t in part.T:
            f.write('vt %.5f %.5f\n' % tuple(t))
        for a, b, c in part.F + 1:
            f.write('f %d/%d/%d %d/%d/%d %d/%d/%d\n' % (a, a, a, b, b, b, c, c, c))


# ------------------------------------------------------------------ a preview, to look at a prop without Unity

def render(part, atlas, size=(360, 360), az=35.0, el=22.0, bg=(196, 204, 212), sun=(0.5, 0.8, 0.35)):
    """An orthographic picture of a part, lit by one sun, coloured from the atlas (a numpy RGB array, row 0 on top)."""
    return render_layers([(part, atlas)], size, az, el, bg, sun)


def render_layers(layers, size=(360, 360), az=35.0, el=22.0, bg=(196, 204, 212), sun=(0.5, 0.8, 0.35), frame=None):
    """The same for several parts, each with its own texture, in one picture. A texture with a fourth channel is cut
    out where that is under half (leaves). `frame`: (lo, hi) corners to fit the picture to, in place of the parts'."""
    W, H = size
    ca, sa, ce, se = (math.cos(math.radians(az)), math.sin(math.radians(az)),
                      math.cos(math.radians(el)), math.sin(math.radians(el)))
    right = np.array([ca, 0, -sa])
    fwd = -np.array([sa * ce, se, ca * ce])        # the way the camera looks
    up = np.cross(-fwd, right)
    if frame is None:
        allv = np.concatenate([p.V for p, _ in layers])
    else:
        lo3, hi3 = np.asarray(frame[0], float), np.asarray(frame[1], float)
        allv = np.array([[x, y, z] for x in (lo3[0], hi3[0]) for y in (lo3[1], hi3[1]) for z in (lo3[2], hi3[2])])
    X, Y = allv @ right, allv @ up
    lo = np.array([X.min(), Y.min()]); hi = np.array([X.max(), Y.max()])
    s = 0.9 * min(W / max(hi[0] - lo[0], 1e-6), H / max(hi[1] - lo[1], 1e-6))
    img = np.empty((H, W, 3), np.uint8); img[:] = bg
    zb = np.full((H, W), 1e9)
    sun = _n(sun)
    for part, atlas in layers:
        ah, aw = atlas.shape[:2]
        cut = atlas.shape[2] == 4
        px = (part.V @ right - 0.5 * (lo[0] + hi[0])) * s + W / 2
        py = H / 2 - (part.V @ up - 0.5 * (lo[1] + hi[1])) * s
        Z = part.V @ fwd
        for tri in part.F:
            x, y, z = px[tri], py[tri], Z[tri]
            x0, x1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())), W - 1)
            y0, y1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())), H - 1)
            if x1 < x0 or y1 < y0:
                continue
            d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(d) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
            w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            m = inside & (zz < sub)
            if not m.any():
                continue
            uv = part.T[tri]
            u = w0 * uv[0, 0] + w1 * uv[1, 0] + w2 * uv[2, 0]
            v = w0 * uv[0, 1] + w1 * uv[1, 1] + w2 * uv[2, 1]
            tex = atlas[np.clip(((1 - v % 1.0) * ah).astype(int), 0, ah - 1),
                        np.clip(((u % 1.0) * aw).astype(int), 0, aw - 1)].astype(float)
            if cut:
                m &= tex[..., 3] >= 128
                if not m.any():
                    continue
            col = tex[..., :3]
            nn = part.N[tri]
            nrm = w0[..., None] * nn[0] + w1[..., None] * nn[1] + w2[..., None] * nn[2]
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
            if cut:
                light = 0.6 + 0.45 * np.clip(nrm @ sun, -0.4, 1) + 0.12 * nrm[..., 1]
            else:
                facing = np.sign(-(nrm @ fwd)); facing[facing == 0] = 1
                light = 0.55 + 0.6 * np.clip((nrm @ sun) * facing, 0, 1) + 0.12 * nrm[..., 1] * facing
            col = np.clip(col * light[..., None], 0, 255)
            sub[m] = zz[m]
            img[y0:y1 + 1, x0:x1 + 1][m] = col[m].astype(np.uint8)
    return img


def read_obj(path):
    """The groups of an OBJ file written by this kit (v/vn/vt in step, triangles), as {group: Part}."""
    V, N, T, groups, cur = [], [], [], {}, None
    with open(path) as f:
        for line in f:
            a = line.split()
            if not a:
                continue
            if a[0] == 'v':
                V.append([float(x) for x in a[1:4]])
            elif a[0] == 'vn':
                N.append([float(x) for x in a[1:4]])
            elif a[0] == 'vt':
                T.append([float(x) for x in a[1:3]])
            elif a[0] in ('g', 'o'):
                cur = groups.setdefault(a[1], [])
            elif a[0] == 'f':
                if cur is None:
                    cur = groups.setdefault('default', [])
                cur.append([int(x.split('/')[0]) - 1 for x in a[1:4]])
    V, N, T = np.asarray(V), np.asarray(N), np.asarray(T)
    out = {}
    for name, F in groups.items():
        F = np.asarray(F, int)
        used = np.unique(F)
        remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
        q = Part.__new__(Part)
        q.V, q.N, q.T, q.F = V[used], N[used], T[used], remap[F]
        out[name] = q
    return out
