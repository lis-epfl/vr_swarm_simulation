#!/usr/bin/env python
"""make_props.py: the street kit's furniture and its texture atlas.

    python make_props.py [--out <Assets/StreetKit>] [--preview sheet.png]

Writes Models/SK_*.obj, Textures/StreetKit_Atlas.png (+ _Spec.png) and props.json (what the Unity builder needs to
know about each prop). Everything here is drawn by this script: no model or texture of another pack is read.
Python 3.7+, numpy, Pillow. The props' sizes follow the street furniture CityDressing was written round (a bench
1.6 m long, a 6 m road light, ...), so its placement rules hold.
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from kitmesh import (Part, Region, arc, ball, beam, box, cyl, disc, extrude, frustum, lathe, quad, render, rod, tube,
                     write_obj)

SIZE = 2048
CELL = 64
FLAT_ROWS = 2
GUTTER = 8


def font(px, condensed=False):
    for name in (('DejaVuSansCondensed-Bold.ttf',) if condensed else ()) + ('DejaVuSans-Bold.ttf', 'arialbd.ttf'):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default()


class Atlas:
    def __init__(self):
        self.img = Image.new('RGB', (SIZE, SIZE), (110, 110, 110))
        self.spec = Image.new('RGBA', (SIZE, SIZE), (30, 30, 30, 50))
        self.regions = {}
        self.flats = 0
        self.x, self.y, self.h = 0, FLAT_ROWS * CELL + GUTTER, 0

    def flat(self, name, rgb, spec=0.10, smooth=0.30):
        col, row = self.flats % (SIZE // CELL), self.flats // (SIZE // CELL)
        assert row < FLAT_ROWS, 'no room for another flat colour'
        self.flats += 1
        x, y = col * CELL, row * CELL
        self.img.paste(tuple(rgb), (x, y, x + CELL, y + CELL))
        self.spec.paste((int(spec * 255),) * 3 + (int(smooth * 255),), (x, y, x + CELL, y + CELL))
        q = CELL // 4
        self.regions[name] = Region(name, (x + q) / SIZE, 1 - (y + CELL - q) / SIZE, (x + CELL - q) / SIZE, 1 - (y + q) / SIZE, True)

    def put(self, name, im, spec=0.10, smooth=0.30):
        """A drawn picture, packed on the next shelf, its border colours carried into the gutter."""
        w, h = im.size
        if self.x + w + 2 * GUTTER > SIZE:
            self.x, self.y, self.h = 0, self.y + self.h + 2 * GUTTER, 0
        assert self.y + h + GUTTER <= SIZE, 'the atlas is full'
        x, y = self.x + GUTTER, self.y
        self.img.paste(im.resize((w + 2 * GUTTER, h + 2 * GUTTER), Image.BILINEAR), (x - GUTTER, y - GUTTER))
        self.img.paste(im, (x, y))
        self.spec.paste((int(spec * 255),) * 3 + (int(smooth * 255),), (x - GUTTER, y - GUTTER, x + w + GUTTER, y + h + GUTTER))
        self.regions[name] = Region(name, (x + 0.5) / SIZE, 1 - (y + h - 0.5) / SIZE, (x + w - 0.5) / SIZE, 1 - (y + 0.5) / SIZE, False)
        self.x += w + 2 * GUTTER
        self.h = max(self.h, h)

    def __getitem__(self, name):
        return self.regions[name]


# ------------------------------------------------------------------ the pictures

def _arr(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tex_wood(rng, w=512, h=256, base=(126, 86, 54)):
    y = np.arange(h)[:, None].astype(float)
    x = np.arange(w)[None, :].astype(float)
    g = np.zeros((h, w))
    for _ in range(70):
        y0, amp, wd = rng.uniform(0, h), rng.uniform(-16, 7), rng.uniform(0.7, 3.2)
        wav = rng.uniform(1, 4) * np.sin(x / rng.uniform(50, 180) + rng.uniform(0, 6))
        g += amp * np.exp(-((y - y0 - wav) / wd) ** 2)
    g += rng.randn(h, w) * 2.5 + 6 * np.sin(x / 700 + y / 90)
    return _arr(np.asarray(base)[None, None, :] * (1 + g[..., None] / 120.0))


def tex_speckle(rng, w, h, base, amp=7, blotch=10):
    low = Image.fromarray((rng.rand(h // 16 + 2, w // 16 + 2) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    low = (np.asarray(low, float) / 255 - 0.5) * 2 * blotch
    a = np.asarray(base, float)[None, None, :] + (rng.randn(h, w) * amp + low)[..., None]
    return _arr(a)


def tex_hedge(rng, w=384, h=384, greens=((44, 78, 36), (58, 96, 44), (36, 64, 30), (72, 108, 50), (52, 88, 42)), dark=(22, 40, 20)):
    s = 2
    im = Image.new('RGB', (w * s, h * s), dark)
    d = ImageDraw.Draw(im)
    for _ in range(5200):
        cx, cy = rng.uniform(0, w * s), rng.uniform(0, h * s)
        a, L, B = rng.uniform(0, math.pi), rng.uniform(7, 15) * s / 2, rng.uniform(3, 6) * s / 2
        g = np.asarray(greens[rng.randint(len(greens))], float) * rng.uniform(0.75, 1.2)
        ca, sa = math.cos(a), math.sin(a)
        pts = [(cx + ca * L * math.cos(t) - sa * B * math.sin(t), cy + sa * L * math.cos(t) + ca * B * math.sin(t))
               for t in np.linspace(0, 2 * math.pi, 7)[:-1]]
        for ox in (-w * s, 0, w * s):          # wrapped, so the picture tiles round a ball
            d.polygon([(px + ox, py) for px, py in pts], fill=tuple(int(min(v, 255)) for v in g))
    return im.resize((w, h), Image.LANCZOS)


def tex_glass(w=256, h=384):
    yy = np.linspace(1, 0, h)[:, None]
    xx = np.linspace(0, 1, w)[None, :]
    a = np.zeros((h, w, 3))
    lo, hi = np.array([58, 76, 86.0]), np.array([124, 148, 160.0])
    a[:] = lo + (hi - lo) * (yy ** 1.3)[..., None]
    for c, wd, amp in ((0.25, 0.07, 26), (0.62, 0.03, 16)):
        a += (amp * np.exp(-(((xx - yy * 0.35) - c) / wd) ** 2))[..., None]
    return _arr(a)


def tex_slats(w=512, h=128, base=(40, 70, 54), gap=(14, 22, 18), n=24):
    a = np.zeros((h, w, 3))
    x = (np.arange(w) / w * n) % 1.0
    m = (np.abs(x - 0.5) < 0.36).astype(float)[None, :, None]
    shade = (0.82 + 0.3 * (1 - np.abs(x - 0.42) * 2))[None, :, None]
    a[:] = np.asarray(gap, float) * (1 - m) + np.asarray(base, float) * shade * m
    a[:6] = np.asarray(base, float) * 0.8
    a[-6:] = np.asarray(base, float) * 0.8
    return _arr(a)


def sign(w, h, draw, scale=3):
    im = Image.new('RGB', (w * scale, h * scale), (255, 255, 255))
    draw(ImageDraw.Draw(im), w * scale, h * scale, scale)
    return im.resize((w, h), Image.LANCZOS)


def _centre(d, xy, text, f, fill):
    box_ = d.textbbox((0, 0), text, font=f)
    d.text((xy[0] - (box_[0] + box_[2]) / 2, xy[1] - (box_[1] + box_[3]) / 2), text, font=f, fill=fill)


def draw_speed(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(236, 236, 232))
    d.rounded_rectangle((8 * s, 8 * s, w - 8 * s, h - 8 * s), radius=16 * s, outline=(20, 20, 22), width=5 * s)
    _centre(d, (w / 2, h * 0.17), 'SPEED', font(int(h * 0.125)), (20, 20, 22))
    _centre(d, (w / 2, h * 0.33), 'LIMIT', font(int(h * 0.125)), (20, 20, 22))
    _centre(d, (w / 2, h * 0.67), '25', font(int(h * 0.44)), (20, 20, 22))


def draw_bus(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(232, 232, 228))
    d.rounded_rectangle((6 * s, 6 * s, w - 6 * s, h - 6 * s), radius=18 * s, fill=(30, 78, 150))
    bx0, bx1, by0, by1 = w * 0.2, w * 0.8, h * 0.16, h * 0.62
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=10 * s, fill=(240, 240, 236))
    d.rectangle((bx0 + 8 * s, by0 + 10 * s, bx1 - 8 * s, by0 + (by1 - by0) * 0.52), fill=(30, 78, 150))
    d.line((w / 2, by0 + 10 * s, w / 2, by0 + (by1 - by0) * 0.52), fill=(240, 240, 236), width=3 * s)
    for cx in (bx0 + (bx1 - bx0) * 0.24, bx0 + (bx1 - bx0) * 0.76):
        d.ellipse((cx - 9 * s, by1 - 5 * s, cx + 9 * s, by1 + 13 * s), fill=(240, 240, 236))
    _centre(d, (w / 2, h * 0.80), 'BUS', font(int(h * 0.19)), (240, 240, 236))


def draw_taxi(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(226, 178, 34))
    d.rectangle((4 * s, 4 * s, w - 4 * s, h - 4 * s), outline=(20, 20, 22), width=3 * s)
    _centre(d, (w / 2, h * 0.5), 'TAXI', font(int(h * 0.56)), (20, 20, 22))


def draw_street(name):
    def f(d, w, h, s):
        d.rectangle((0, 0, w, h), fill=(22, 96, 62))
        d.rectangle((3 * s, 3 * s, w - 3 * s, h - 3 * s), outline=(236, 236, 232), width=2 * s)
        _centre(d, (w / 2, h * 0.5), name, font(int(h * 0.52), True), (236, 236, 232))
    return f


def draw_ped(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(14, 14, 16))
    c = (238, 120, 28)
    px, py = w * 0.5, h * 0.60
    d.rounded_rectangle((px - w * 0.17, py - h * 0.16, px + w * 0.17, py + h * 0.24), radius=8 * s, fill=c)
    for k in range(4):
        fx = px - w * 0.17 + k * w * 0.092
        d.rounded_rectangle((fx, py - h * (0.40 if k in (1, 2) else 0.34), fx + w * 0.068, py - h * 0.10), radius=5 * s, fill=c)
    d.polygon([(px + w * 0.15, py + h * 0.02), (px + w * 0.31, py - h * 0.12), (px + w * 0.35, py - h * 0.05), (px + w * 0.17, py + h * 0.16)], fill=c)


def draw_signal(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(14, 14, 16))
    for k, (rim, core) in enumerate((((120, 20, 16), (236, 52, 36)), ((70, 50, 14), (96, 70, 20)), ((12, 50, 34), (20, 76, 50)))):
        cx, cy, r = w / 2, h * (0.177 + 0.3226 * k), w * 0.32
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rim)
        d.ellipse((cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82), fill=core)
        if k == 0:
            d.ellipse((cx - r * 0.5, cy - r * 0.5, cx + r * 0.5, cy + r * 0.5), fill=(248, 84, 60))


def draw_poster_a(d, w, h, s):
    for y in range(h):
        t = y / h
        d.line((0, y, w, y), fill=(int(246 - 60 * t), int(170 + 40 * t), int(70 + 130 * t)))
    d.ellipse((w * 0.5, h * 0.1, w * 1.05, h * 0.44), fill=(252, 232, 150))
    d.polygon([(0, h * 0.66), (w * 0.3, h * 0.42), (w * 0.55, h * 0.6), (w * 0.8, h * 0.38), (w, h * 0.55), (w, h), (0, h)], fill=(38, 84, 96))
    d.polygon([(0, h * 0.78), (w * 0.4, h * 0.6), (w, h * 0.74), (w, h), (0, h)], fill=(24, 58, 70))
    _centre(d, (w / 2, h * 0.84), 'CITY PARK', font(int(h * 0.075)), (250, 244, 228))
    _centre(d, (w / 2, h * 0.92), 'OPEN EVERY DAY', font(int(h * 0.036)), (250, 244, 228))


def draw_poster_b(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(232, 224, 206))
    d.rectangle((0, 0, w, h * 0.58), fill=(130, 58, 40))
    cx, cy = w * 0.5, h * 0.34
    d.pieslice((cx - w * 0.26, cy - h * 0.20, cx + w * 0.26, cy + h * 0.16), 0, 180, fill=(244, 238, 226))
    d.rectangle((cx - w * 0.26, cy - h * 0.035, cx + w * 0.26, cy - h * 0.02), fill=(244, 238, 226))
    d.arc((cx + w * 0.16, cy - h * 0.05, cx + w * 0.40, cy + h * 0.09), -80, 90, fill=(244, 238, 226), width=6 * s)
    for k in (-1, 0, 1):
        d.arc((cx + k * w * 0.11 - w * 0.03, cy - h * 0.25, cx + k * w * 0.11 + w * 0.03, cy - h * 0.08), 100, 260, fill=(244, 238, 226), width=3 * s)
    _centre(d, (w / 2, h * 0.70), 'FRESH', font(int(h * 0.085)), (60, 36, 28))
    _centre(d, (w / 2, h * 0.80), 'COFFEE', font(int(h * 0.085)), (60, 36, 28))
    _centre(d, (w / 2, h * 0.91), 'on the corner', font(int(h * 0.036)), (130, 58, 40))


def draw_map(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(240, 240, 236))
    d.rectangle((0, 0, w, h * 0.13), fill=(30, 78, 150))
    _centre(d, (w / 2, h * 0.065), 'ROUTES', font(int(h * 0.07)), (240, 240, 236))
    rng = np.random.RandomState(3)
    for col in ((200, 50, 44), (40, 130, 80), (226, 178, 34), (30, 78, 150)):
        pts = [(rng.uniform(0.1, 0.9) * w, h * (0.2 + 0.74 * k / 4 + rng.uniform(-0.03, 0.03))) for k in range(5)]
        d.line(pts, fill=col, width=4 * s, joint='curve')
        for p in pts:
            d.ellipse((p[0] - 5 * s, p[1] - 5 * s, p[0] + 5 * s, p[1] + 5 * s), fill=(240, 240, 236), outline=col, width=2 * s)


def draw_news(colour):
    def f(d, w, h, s):
        d.rectangle((0, 0, w, h), fill=colour)
        d.rectangle((w * 0.10, h * 0.10, w * 0.90, h * 0.44), fill=(236, 234, 226))
        _centre(d, (w / 2, h * 0.20), 'DAILY', font(int(h * 0.13)), (24, 24, 26))
        _centre(d, (w / 2, h * 0.34), 'NEWS', font(int(h * 0.13)), (24, 24, 26))
        d.rectangle((w * 0.34, h * 0.56, w * 0.66, h * 0.86), fill=(26, 26, 28))
        d.rectangle((w * 0.42, h * 0.62, w * 0.58, h * 0.66), fill=(150, 150, 150))
    return f


def draw_paper(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(52, 66, 76))
    d.rectangle((w * 0.08, h * 0.10, w * 0.92, h * 0.96), fill=(226, 222, 210))
    _centre(d, (w / 2, h * 0.24), 'THE DAILY', font(int(h * 0.15), True), (24, 24, 26))
    d.rectangle((w * 0.14, h * 0.40, w * 0.52, h * 0.86), fill=(120, 126, 130))
    for k in range(6):
        d.rectangle((w * 0.57, h * (0.42 + k * 0.075), w * 0.86, h * (0.45 + k * 0.075)), fill=(110, 108, 104))


def draw_phone(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(128, 132, 136))
    d.rounded_rectangle((w * 0.06, h * 0.04, w * 0.94, h * 0.96), radius=8 * s, fill=(60, 64, 70))
    d.rounded_rectangle((w * 0.12, h * 0.12, w * 0.34, h * 0.80), radius=14 * s, fill=(18, 18, 20))     # the handset
    d.rectangle((w * 0.46, h * 0.12, w * 0.86, h * 0.24), fill=(120, 160, 130))                          # the display
    for r in range(4):
        for c in range(3):
            x, y = w * (0.47 + c * 0.14), h * (0.32 + r * 0.115)
            d.rounded_rectangle((x, y, x + w * 0.105, y + h * 0.085), radius=3 * s, fill=(196, 198, 200))
    d.rectangle((w * 0.47, h * 0.82, w * 0.86, h * 0.89), fill=(18, 18, 20))                             # the coin return


def draw_phone_band(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(30, 78, 150))
    _centre(d, (w / 2, h * 0.5), 'PHONE', font(int(h * 0.56)), (240, 240, 236))


def draw_mail(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(34, 62, 120))
    d.rectangle((w * 0.08, h * 0.12, w * 0.92, h * 0.88), fill=(236, 236, 232))
    _centre(d, (w / 2, h * 0.36), 'MAIL', font(int(h * 0.34)), (34, 62, 120))
    for k in range(3):
        d.rectangle((w * 0.2, h * (0.60 + k * 0.08), w * 0.8, h * (0.63 + k * 0.08)), fill=(120, 126, 140))


def draw_timetable(d, w, h, s):
    d.rectangle((0, 0, w, h), fill=(240, 240, 236))
    d.rectangle((0, 0, w, h * 0.16), fill=(30, 78, 150))
    for r in range(9):
        for c in range(4):
            d.rectangle((w * (0.08 + c * 0.22), h * (0.22 + r * 0.08), w * (0.25 + c * 0.22), h * (0.26 + r * 0.08)), fill=(120, 126, 130))


def build_atlas():
    rng = np.random.RandomState(11)
    A = Atlas()
    for name, rgb, spec, smooth in (
            ('iron', (40, 42, 44), 0.22, 0.42), ('steel', (130, 134, 138), 0.38, 0.55), ('steel_dark', (78, 82, 86), 0.3, 0.5),
            ('alu', (150, 154, 158), 0.34, 0.55), ('green', (36, 66, 52), 0.14, 0.45), ('red', (152, 34, 30), 0.14, 0.45),
            ('blue', (34, 62, 120), 0.14, 0.45), ('yellow', (214, 170, 40), 0.12, 0.4), ('white', (232, 232, 228), 0.1, 0.35),
            ('black', (16, 16, 18), 0.12, 0.4), ('anthracite', (66, 68, 72), 0.06, 0.2), ('terracotta', (158, 92, 62), 0.04, 0.15),
            ('wood_end', (104, 70, 44), 0.04, 0.2), ('trunk', (86, 66, 48), 0.02, 0.1), ('hedge_flat', (48, 80, 38), 0.02, 0.08),
            ('lens_red', (232, 44, 32), 0.3, 0.7), ('lens_amber_off', (84, 60, 16), 0.3, 0.7), ('lens_green_off', (16, 62, 40), 0.3, 0.7),
            ('lamp', (252, 244, 214), 0.2, 0.6), ('news_red', (168, 40, 36), 0.14, 0.45), ('news_blue', (40, 80, 150), 0.14, 0.45),
            ('news_yellow', (218, 178, 48), 0.14, 0.45), ('roof', (206, 210, 212), 0.2, 0.5), ('rubber', (26, 26, 28), 0.03, 0.12),
            ('flower_a', (206, 70, 90), 0.02, 0.1), ('flower_b', (232, 196, 70), 0.02, 0.1), ('flower_c', (226, 226, 236), 0.02, 0.1)):
        A.flat(name, rgb, spec, smooth)
    A.put('wood', tex_wood(rng), 0.05, 0.25)
    A.put('hedge', tex_hedge(rng), 0.02, 0.08)
    A.put('hedge_light', tex_hedge(rng, greens=((70, 104, 46), (88, 122, 54), (58, 90, 40), (100, 132, 60)), dark=(34, 54, 26)), 0.02, 0.08)
    A.put('concrete', tex_speckle(rng, 256, 256, (156, 154, 148)), 0.04, 0.12)
    A.put('soil', tex_speckle(rng, 128, 128, (62, 48, 38), amp=12, blotch=8), 0.02, 0.05)
    A.put('grass', tex_speckle(rng, 128, 128, (72, 102, 48), amp=12, blotch=10), 0.02, 0.05)
    A.put('glass', tex_glass(), 0.55, 0.9)
    A.put('slats', tex_slats(), 0.14, 0.42)
    A.put('speed', sign(240, 300, draw_speed), 0.12, 0.4)
    A.put('bus', sign(240, 240, draw_bus), 0.12, 0.4)
    A.put('taxi', sign(280, 124, draw_taxi), 0.12, 0.4)
    A.put('street_a', sign(360, 80, draw_street('MAIN ST')), 0.12, 0.4)
    A.put('street_b', sign(360, 80, draw_street('PARK AVE')), 0.12, 0.4)
    A.put('ped', sign(128, 128, draw_ped), 0.2, 0.6)
    A.put('signal_face', sign(96, 298, draw_signal), 0.25, 0.6)
    A.put('poster_a', sign(300, 440, draw_poster_a), 0.1, 0.45)
    A.put('poster_b', sign(300, 440, draw_poster_b), 0.1, 0.45)
    A.put('map', sign(220, 300, draw_map), 0.1, 0.45)
    for k, col in (('red', (168, 40, 36)), ('blue', (40, 80, 150)), ('yellow', (218, 178, 48))):
        A.put('newsfront_' + k, sign(160, 150, draw_news(col)), 0.14, 0.45)
    A.put('paper', sign(160, 110, draw_paper), 0.4, 0.8)
    A.put('phone', sign(180, 260, draw_phone), 0.3, 0.5)
    A.put('phone_band', sign(200, 70, draw_phone_band), 0.14, 0.45)
    A.put('mail', sign(200, 120, draw_mail), 0.14, 0.45)
    A.put('timetable', sign(120, 160, draw_timetable), 0.1, 0.45)
    return A


# ------------------------------------------------------------------ the props

def plank(rng, A, L, a, b, metres=2.2):
    """A wooden slat L long (x), a tall (y) and b deep (z), its grain along it."""
    span = min(1.0, L / metres)
    s0 = rng.uniform(0, 1 - span) if span < 1 else 0.0

    def band():
        t0 = rng.uniform(0, 0.78)
        return A['wood'].sub(s0, t0, s0 + span, t0 + 0.2)
    return box(-L / 2, L / 2, -a / 2, a / 2, -b / 2, b / 2, A['wood_end'],
               {'+y': band(), '-y': band(), '+z': band(), '-z': band()})


def bench(A, rng):
    iron = A['iron']
    ps = []
    for sx in (-1, 1):
        x = sx * 0.70
        ps += [box(x - 0.025, x + 0.025, 0, 0.63, 0.20, 0.25, iron),
               beam((x, 0.006, -0.20), (x, 0.90, -0.36), 0.05, 0.05, iron),
               beam((x, 0.40, 0.25), (x, 0.40, -0.26), 0.05, 0.04, iron),
               beam((x, 0.635, 0.28), (x, 0.655, -0.32), 0.055, 0.035, iron),
               box(x - 0.045, x + 0.045, 0, 0.015, 0.16, 0.29, iron),
               box(x - 0.045, x + 0.045, 0, 0.015, -0.26, -0.14, iron)]
    for z, y in zip((0.205, 0.105, 0.005, -0.095, -0.19), (0.432, 0.427, 0.425, 0.427, 0.435)):
        ps.append(plank(rng, A, 1.52, 0.028, 0.085).move(0, y, z))
    for yc in (0.565, 0.70, 0.835):
        ps.append(plank(rng, A, 1.52, 0.105, 0.026).rot_x(-10.1).move(0, yc, -0.20 - 0.178 * yc + 0.042))
    ps.append(rod((-0.70, 0.22, 0.0), (0.70, 0.22, 0.0), 0.014, 6, iron, caps=False))
    return Part.cat(ps)


def bench_backless(A, rng):
    ps = [box(x - 0.06, x + 0.06, 0, 0.40, -0.17, 0.17, A['concrete'], {f: A['concrete'].sub(0, 0, 0.5, 0.5) for f in ('+x', '-x', '+z', '-z')})
          for x in (-0.95, 0.0, 0.95)]
    for z in (-0.135, -0.045, 0.045, 0.135):
        ps.append(plank(rng, A, 2.30, 0.045, 0.082).move(0, 0.4225, z))
    return Part.cat(ps)


def bin_(A, rng):
    iron, green = A['iron'], A['green']
    n = 12
    ps = [cyl(0.20, 0.20, 0, 0.05, n, iron, top=False),
          lathe([(0.21, 0.05), (0.265, 0.13), (0.275, 0.80)], n, green, wrap=A['slats']),
          lathe([(0.275, 0.80), (0.30, 0.815), (0.30, 0.85), (0.255, 0.865), (0.25, 0.80)], n, iron),
          disc(0.25, 0.80, n, A['black']),
          lathe([(0.305, 1.02), (0.30, 1.045), (0.19, 1.095), (0.0, 1.11)], n, green),
          disc(0.305, 1.02, n, iron, up=False)]
    for k in range(4):
        a = math.radians(45 + 90 * k)
        ps.append(rod((0.265 * math.cos(a), 0.85, 0.265 * math.sin(a)), (0.265 * math.cos(a), 1.02, 0.265 * math.sin(a)), 0.014, 4, iron, caps=False))
    return Part.cat(ps)


def hydrant(A, rng):
    red, alu = A['red'], A['alu']
    ps = [lathe([(0.15, 0), (0.15, 0.03), (0.092, 0.06), (0.088, 0.44), (0.108, 0.46), (0.108, 0.49),
                 (0.088, 0.51), (0.07, 0.60), (0.0, 0.66)], 10, red),
          cyl(0.026, 0.026, 0.64, 0.71, 5, alu)]
    for sx in (-1, 1):
        ps += [rod((sx * 0.07, 0.37, 0), (sx * 0.145, 0.37, 0), 0.042, 6, red, caps=False),
               rod((sx * 0.145, 0.37, 0), (sx * 0.175, 0.37, 0), 0.052, 6, alu)]
    ps += [rod((0, 0.33, 0.07), (0, 0.33, 0.15), 0.056, 8, red, caps=False), rod((0, 0.33, 0.15), (0, 0.33, 0.18), 0.066, 8, alu)]
    return Part.cat(ps)


def street_light(A, rng):
    dark, steel = A['steel_dark'], A['steel']
    ps = [lathe([(0.13, 0), (0.13, 0.05), (0.10, 0.08), (0.10, 0.78), (0.082, 0.84)], 8, dark),
          cyl(0.078, 0.05, 0.84, 5.62, 8, steel, top=False),
          tube([(0, 5.50, 0), (0.05, 5.74, 0), (0.22, 5.90, 0), (0.50, 5.955, 0), (0.62, 5.96, 0)], [0.048, 0.044, 0.04, 0.037, 0.036], 6, steel),
          extrude([(0.52, 5.925), (0.92, 5.935), (0.92, 5.965), (0.86, 5.995), (0.52, 6.0)], -0.12, 0.12, dark),
          quad((0.56, 5.923, 0.09), (0.90, 5.933, 0.09), (0.90, 5.933, -0.09), (0.56, 5.923, -0.09), A['lamp'], normal=(0, -1, 0))]
    return Part.cat(ps)


def park_lamp(A, rng):
    iron = A['iron']
    ps = [lathe([(0.12, 0), (0.12, 0.04), (0.09, 0.07), (0.078, 0.30), (0.058, 0.34), (0.05, 0.42)], 10, iron),
          cyl(0.042, 0.036, 0.42, 2.34, 8, iron, top=False),
          lathe([(0.036, 2.30), (0.06, 2.32), (0.06, 2.35), (0.115, 2.42)], 10, iron),
          frustum(0.115, 0.16, 2.42, 2.70, 10, A['lamp']),
          lathe([(0.20, 2.70), (0.185, 2.74), (0.07, 2.83), (0.03, 2.84), (0.03, 2.88), (0.0, 2.90)], 10, iron),
          disc(0.20, 2.70, 10, iron, up=False)]
    for k in range(4):
        a = math.radians(45 + 90 * k)
        ps.append(rod((0.118 * math.cos(a), 2.42, 0.118 * math.sin(a)), (0.163 * math.cos(a), 2.70, 0.163 * math.sin(a)), 0.009, 4, iron, caps=False))
    return Part.cat(ps)


def bollard_light(A, rng):
    iron = A['iron']
    n = 8
    ps = [cyl(0.075, 0.075, 0, 0.02, n, iron), cyl(0.058, 0.058, 0.02, 0.62, n, iron, top=False),
          cyl(0.048, 0.048, 0.62, 0.86, n, A['lamp'], top=False),
          lathe([(0.068, 0.86), (0.068, 0.895), (0.04, 0.935), (0.0, 0.95)], n, iron),
          disc(0.068, 0.86, n, iron, up=False)]
    for y in (0.66, 0.76):
        ps.append(lathe([(0.048, y), (0.068, y + 0.02), (0.048, y + 0.04)], n, iron))
    return Part.cat(ps)


def bus_shelter(A, rng):
    dark, steel, glass = A['steel_dark'], A['steel'], A['glass']
    ps = []
    zb, zf = -0.62, 0.62
    for x in (-1.95, 0.0, 1.95):
        ps.append(box(x - 0.04, x + 0.04, 0, 2.36, zb - 0.04, zb + 0.04, dark))
    for x in (-1.95, 1.95):
        ps.append(box(x - 0.04, x + 0.04, 0, 2.36, zf - 0.04, zf + 0.04, dark))
    for x0, x1 in ((-1.91, -0.04), (0.04, 1.91)):                            # the back wall
        ps += [quad((x0, 0.28, zb), (x1, 0.28, zb), (x1, 2.06, zb), (x0, 2.06, zb), glass, double=True),
               box(x0, x1, 0.22, 0.28, zb - 0.025, zb + 0.025, dark), box(x0, x1, 2.06, 2.12, zb - 0.025, zb + 0.025, dark)]
    # one end carries a poster, in a frame; the other a pane of glass
    ps.append(box(-1.98, -1.92, 0.34, 2.06, zb + 0.10, zf - 0.10, dark, {'-x': A['poster_a'], '+x': A['poster_b']}))
    ps.append(quad((1.95, 0.28, zb + 0.04), (1.95, 0.28, 0.0), (1.95, 2.06, 0.0), (1.95, 2.06, zb + 0.04), glass, double=True))
    ps.append(box(1.925, 1.975, 2.06, 2.12, zb, 0.02, dark))
    # the roof: a shallow vault over the depth, with a gutter at each edge
    n = 8
    prof = [(-0.80 + 1.60 * k / n, 2.38 + 0.17 * math.sin(math.pi * k / n)) for k in range(n + 1)]
    top = [(z, y + 0.035) for z, y in prof]
    poly = [(z, y) for z, y in prof] + [(z, y) for z, y in reversed(top)]       # in (z, y); turned to run along x below
    roof = extrude([(-z, y) for z, y in reversed(poly)], -2.12, 2.12, A['roof'], smooth_deg=30, caps=False).rot_y(90)
    ps.append(roof)
    for x, nx in ((-2.12, -1.0), (2.12, 1.0)):
        for k in range(n):
            (za, ya), (zb_, yb) = prof[k], prof[k + 1]
            ps.append(quad((x, ya, za), (x, yb, zb_), (x, yb + 0.035, zb_), (x, ya + 0.035, za), A['roof'], normal=(nx, 0, 0)))
    for z in (-0.80, 0.80):
        ps.append(box(-2.14, 2.14, 2.34, 2.40, z - 0.035, z + 0.035, dark))
    for x in (-1.95, 0.0, 1.95):
        ps.append(beam((x, 2.36, zb), (x, 2.36, zf), 0.05, 0.05, dark))
    # a perch seat and a leaning rail along the back
    for x in (-1.1, 1.1):
        ps.append(box(x - 0.025, x + 0.025, 0, 0.52, zb + 0.10, zb + 0.16, dark))
        ps.append(beam((x, 0.50, zb + 0.06), (x, 0.50, zb + 0.44), 0.05, 0.04, dark))
    for z in (zb + 0.15, zb + 0.26, zb + 0.37):
        ps.append(plank(rng, A, 2.6, 0.03, 0.09).move(0, 0.535, z))
    ps.append(rod((-1.9, 0.95, zb + 0.07), (1.9, 0.95, zb + 0.07), 0.022, 6, steel, caps=False))
    ps.append(quad((0.55, 1.05, zb + 0.03), (1.30, 1.05, zb + 0.03), (1.30, 2.0, zb + 0.03), (0.55, 2.0, zb + 0.03), A['map']))
    # the stop's sign, on its own post at the road end of the shelter
    px, pz = 2.30, 0.45
    ps += [cyl(0.03, 0.03, 0, 2.78, 6, steel), cyl(0.07, 0.07, 0, 0.02, 8, dark)]
    ps[-2] = ps[-2].move(px, 0, pz)
    ps[-1] = ps[-1].move(px, 0, pz)
    ps.append(box(px - 0.012, px + 0.012, 2.26, 2.76, pz - 0.25, pz + 0.25, steel, {'+x': A['bus'], '-x': A['bus']}))
    ps.append(box(px - 0.03, px + 0.03, 1.20, 1.62, pz - 0.16, pz + 0.16, dark, {'+x': A['timetable'], '-x': A['timetable']}))
    return Part.cat(ps)


def mail_box(A, rng):
    blue = A['blue']
    poly = [(-0.26, 0.14), (0.26, 0.14)] + arc(0, 0.92, 0.26, 0, 180, 8)
    ps = [extrude(poly, -0.23, 0.23, blue, smooth_deg=30)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            ps.append(box(sx * 0.22 - 0.03, sx * 0.22 + 0.03, 0, 0.14, sz * 0.19 - 0.03, sz * 0.19 + 0.03, blue))
    ps += [quad((-0.20, 0.44, 0.232), (0.20, 0.44, 0.232), (0.20, 0.68, 0.232), (-0.20, 0.68, 0.232), A['mail']),
           box(-0.21, 0.21, 0.80, 0.94, 0.23, 0.26, blue), box(-0.19, 0.19, 0.83, 0.90, 0.26, 0.262, A['black']),
           box(-0.08, 0.08, 0.955, 0.975, 0.23, 0.275, A['steel'])]
    return Part.cat(ps)


def news_boxes(A, rng):
    ps = []
    for x, k in ((-0.48, 'red'), (0.0, 'blue'), (0.48, 'yellow')):
        col = A['news_' + k]
        body = extrude([(-0.20, 0.50), (0.20, 0.50), (0.20, 0.86), (0.08, 1.10), (-0.20, 1.10)], -0.21, 0.21, col,
                       tex={1: A['newsfront_' + k], 2: A['paper']}).rot_y(-90)
        ps += [body.move(x), box(x - 0.05, x + 0.05, 0.02, 0.50, -0.05, 0.05, A['iron']),
               box(x - 0.17, x + 0.17, 0, 0.02, -0.17, 0.17, A['iron'])]
    return Part.cat(ps)


def payphone(A, rng):
    dark, steel = A['steel_dark'], A['steel']
    ps = [box(-0.15, 0.15, 0, 0.02, -0.20, 0.10, dark), box(-0.045, 0.045, 0.02, 1.12, -0.10, -0.01, dark),
          box(-0.21, 0.21, 1.05, 1.72, -0.14, 0.12, steel, {'+z': A['phone']}),
          box(-0.24, 0.24, 1.72, 1.90, -0.16, 0.30, A['blue'], {'+z': A['phone_band'], '-z': A['phone_band']}),
          box(-0.21, 0.21, 1.03, 1.06, 0.12, 0.26, steel)]
    for sx in (-1, 1):
        ps.append(box(sx * 0.225 - 0.012, sx * 0.225 + 0.012, 1.05, 1.72, 0.12, 0.30, dark))
    return Part.cat(ps)


def traffic_signal(A, rng):
    dark, steel, black = A['steel_dark'], A['steel'], A['black']
    ps = [lathe([(0.16, 0), (0.16, 0.06), (0.115, 0.10), (0.115, 0.88), (0.095, 0.95)], 8, dark),
          cyl(0.09, 0.068, 0.95, 5.62, 8, steel), cyl(0.075, 0.0, 5.62, 5.72, 8, dark, top=False),
          tube([(0, 5.18, 0), (0.30, 5.42, 0), (0.95, 5.58, 0), (2.2, 5.66, 0), (3.42, 5.70, 0)], [0.058, 0.055, 0.05, 0.045, 0.04], 6, steel)]

    def head():
        h = [box(-0.15, 0.15, 0, 0.93, -0.11, 0.11, black, {'-z': A['signal_face']}),
             box(-0.25, 0.25, -0.10, 1.03, 0.11, 0.125, black)]
        for k in range(3):
            y = 0.165 + 0.30 * k
            h.append(extrude(arc(0, y, 0.122, 5, 175, 3) + arc(0, y, 0.108, 175, 5, 3), -0.27, -0.11, black, smooth_deg=70, caps=False))
        return Part.cat(h)
    for x in (1.85, 3.10):
        y_arm = 5.62 + 0.04 * (x - 1.85) / 1.25
        ps += [head().move(x, y_arm - 1.02, 0), box(x - 0.02, x + 0.02, y_arm - 0.10, y_arm, -0.02, 0.02, steel)]
    # the walk signal faces the walkers who come over the crossing, and the street's names stand above it
    ps += [box(0.10, 0.22, 2.02, 2.34, -0.16, 0.16, black, {'+x': A['ped']}), box(0.06, 0.10, 2.14, 2.22, -0.03, 0.03, steel)]
    ps += [box(-1.02, -0.09, 4.02, 4.22, -0.012, 0.012, steel, {'+z': A['street_a'], '-z': A['street_a']}),
           box(-0.012, 0.012, 4.02, 4.22, 0.09, 1.02, steel, {'+x': A['street_b'], '-x': A['street_b']}),
           box(-0.10, 0.10, 4.09, 4.15, -0.02, 0.02, steel), box(-0.02, 0.02, 4.09, 4.15, -0.10, 0.10, steel)]
    return Part.cat(ps)


def planter_cone(A, rng):
    pot = A['anthracite']
    ps = [frustum(0.24, 0.325, 0, 0.45, 4, pot, phase=math.radians(45), smooth=False),
          frustum(0.345, 0.345, 0.45, 0.50, 4, pot, phase=math.radians(45), smooth=False),
          disc(0.345, 0.50, 4, pot, phase=math.radians(45)), disc(0.345, 0.45, 4, pot, up=False, phase=math.radians(45)),
          disc(0.30, 0.502, 4, A['soil'], phase=math.radians(45)),
          lathe([(0.10, 0.50), (0.21, 0.58), (0.22, 0.72), (0.16, 1.02), (0.08, 1.30), (0.0, 1.44)], 10, A['hedge_flat'], smooth=True, wrap=A['hedge'])]
    return Part.cat(ps)


def planter_ball(A, rng):
    pot = A['terracotta']
    ps = [lathe([(0.15, 0), (0.235, 0.40), (0.25, 0.41), (0.25, 0.45), (0.22, 0.45)], 10, pot),
          disc(0.22, 0.43, 10, A['soil']),
          cyl(0.022, 0.018, 0.43, 0.86, 6, A['trunk'], top=False),
          ball(0.25, 8, 6, A['hedge_flat'], wrap=A['hedge_light'], squash=0.94).move(0, 1.04, 0)]
    return Part.cat(ps)


def planter_box(A, rng):
    con = A['concrete']
    side = {f: con.sub(0.5, 0.5, 1, 1) for f in ('+x', '-x', '+z', '-z')}
    ps = [box(-0.22, 0.22, 0, 0.56, -0.22, 0.22, con, side), box(-0.19, 0.19, 0.555, 0.562, -0.19, 0.19, A['soil'])]
    hd = A['hedge']
    ps.append(extrude([(-0.20, 0.56), (0.20, 0.56), (0.21, 0.98), (0.15, 1.06), (-0.15, 1.06), (-0.21, 0.98)], -0.20, 0.20, A['hedge_flat'],
                      tex={0: hd, 1: hd, 2: hd, 3: hd, 4: hd, 5: hd, 'front': hd, 'back': hd}))
    return Part.cat(ps)


def speed_sign(A, rng):
    steel = A['steel']
    return Part.cat([box(-0.025, 0.025, 0, 2.86, -0.025, 0.025, steel), box(-0.06, 0.06, 0, 0.015, -0.06, 0.06, A['steel_dark']),
                     box(-0.30, 0.30, 2.06, 2.82, 0.025, 0.035, A['alu'], {'+z': A['speed']})])


def taxi_sign(A, rng):
    steel = A['steel']
    return Part.cat([cyl(0.03, 0.03, 0, 2.26, 8, steel, top=False), ball(0.045, 8, 5, A['yellow']).move(0, 2.28, 0),
                     cyl(0.065, 0.065, 0, 0.02, 8, A['steel_dark']),
                     box(0.03, 0.55, 1.92, 2.16, -0.01, 0.01, A['yellow'], {'+z': A['taxi'], '-z': A['taxi']})])


def hedge(A, rng):
    hd = A['hedge']
    ps = []
    for k in range(4):
        x0 = -1.40 + 0.70 * k
        seg = extrude([(-0.30, 0.0), (0.30, 0.0), (0.31, 0.60), (0.22, 0.80), (-0.22, 0.80), (-0.31, 0.60)], 0.0, 0.70, A['hedge_flat'],
                      tex={1: hd.sub(0, 0, 1, 0.6), 2: hd.sub(0, 0.6, 1, 0.8), 3: hd.sub(0, 0.5, 1, 1), 4: hd.sub(0, 0.6, 1, 0.8), 5: hd.sub(0, 0, 1, 0.6),
                           'front': hd, 'back': hd},
                      caps=k in (0, 3)).rot_y(90).move(x0)
        ps.append(seg)
    return Part.cat(ps)


def flower_bed(A, rng):
    """A low round bed. The dressing scales it to 3.6 m across and stands a tree on its highest point, so the top is
    the middle of the mound and nothing rises above it."""
    con = A['concrete']
    ps = [lathe([(0.62, 0), (0.62, 0.06), (0.56, 0.06), (0.56, 0.04)], 20, con),
          lathe([(0.56, 0.045), (0.40, 0.075), (0.20, 0.093), (0.0, 0.10)], 20, A['hedge_flat'], smooth=True, wrap=A['grass'])]
    for k in range(12):
        a = math.radians(30 * k + 8)
        rr = 0.44 + 0.03 * (k % 2)
        ps.append(ball(0.038, 5, 3, A[('flower_a', 'flower_b', 'flower_c')[k % 3]], squash=0.6).move(rr * math.cos(a), 0.068, rr * math.sin(a)))
    return Part.cat(ps)


# name -> (builder, the way it faces the road in (x, z) or None, stands at the kerb)
PROPS = {
    'SK_Bench': (bench, (0, 1), False),
    'SK_BenchBackless': (bench_backless, None, False),
    'SK_Bin': (bin_, None, False),
    'SK_Hydrant': (hydrant, None, False),
    'SK_StreetLight': (street_light, (1, 0), False),
    'SK_ParkLamp': (park_lamp, None, False),
    'SK_BollardLight': (bollard_light, None, False),
    'SK_BusShelter': (bus_shelter, (0, 1), True),
    'SK_MailBox': (mail_box, None, False),
    'SK_NewsBoxes': (news_boxes, None, False),
    'SK_Payphone': (payphone, (0, -1), False),
    'SK_TrafficSignal': (traffic_signal, (1, 0), False),
    'SK_PlanterCone': (planter_cone, None, False),
    'SK_PlanterBall': (planter_ball, None, False),
    'SK_PlanterBox': (planter_box, None, False),
    'SK_SpeedSign': (speed_sign, None, False),
    'SK_TaxiSign': (taxi_sign, None, False),
    'SK_Hedge': (hedge, None, False),
    'SK_FlowerBed': (flower_bed, None, False),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--out', default=os.path.dirname(here), help='the StreetKit folder (default: this script\'s parent)')
    ap.add_argument('--preview', help='also write a contact sheet of every prop to this PNG')
    ap.add_argument('--only', nargs='*', help='preview these props only')
    a = ap.parse_args()
    for d in ('Models', 'Textures'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    A = build_atlas()
    A.img.save(os.path.join(a.out, 'Textures', 'StreetKit_Atlas.png'))
    A.spec.save(os.path.join(a.out, 'Textures', 'StreetKit_AtlasSpec.png'))
    atlas = np.asarray(A.img)
    info, shots = [], []
    for name, (build, front, kerb) in PROPS.items():
        part = build(A, np.random.RandomState(sum(map(ord, name))))
        lo, hi = part.bounds()
        write_obj(os.path.join(a.out, 'Models', name + '.obj'), part, name, 'street kit, written by make_props.py')
        # Unity mirrors x on import: the front is given as Unity will see it
        info.append({'name': name, 'hasFront': front is not None,
                     'frontX': 0 if front is None else -front[0], 'frontZ': 1 if front is None else front[1],
                     'atKerb': kerb, 'triangles': part.tris,
                     'sizeX': round(float(hi[0] - lo[0]), 3), 'sizeY': round(float(hi[1] - lo[1]), 3),
                     'sizeZ': round(float(hi[2] - lo[2]), 3)})
        print('%-18s %5d tris   %.2f x %.2f x %.2f m (x, y, z)   y from %.3f' % (name, part.tris, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], lo[1]))
        if a.preview and (not a.only or name in a.only):
            shots.append(np.concatenate([render(part, atlas, az=35, el=20), render(part, atlas, az=215, el=35)], axis=1))
    with open(os.path.join(a.out, 'Models', 'props.json'), 'w', newline='\n') as f:
        json.dump({'props': info}, f, indent=1)
    if a.preview and shots:
        cols = 3
        rows = [np.concatenate(shots[i:i + cols] + [np.full_like(shots[0], 255)] * (cols - len(shots[i:i + cols])), axis=1)
                for i in range(0, len(shots), cols)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(a.preview)


if __name__ == '__main__':
    main()
