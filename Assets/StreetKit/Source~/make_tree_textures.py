#!/usr/bin/env python
"""make_tree_textures.py: the leaf atlas and the bark texture of the street kit's trees.

    python make_tree_textures.py --eztree <node_modules/@dgreenheck/ez-tree> [--out <Assets/StreetKit>]

Reads EZ-Tree's leaf sprigs (MIT, Daniel Greenheck) and its oak bark (Poly Haven, CC0), and writes
Textures/StreetKit_Leaves.png (2 x 2 cells: ash, oak, birch, pine; each a fan of sprigs that fills its card, so a tree
needs few cards) and Textures/StreetKit_Bark.png. Python 3.7+, numpy, Pillow.
"""
import argparse
import colorsys
import math
import os

import numpy as np
from PIL import Image, ImageFilter

CELL = 512
WORK = 1024          # a cell is composed at this size and reduced


def base_point(im):
    """Where the sprig's stem leaves the picture: the middle of its lowest opaque rows."""
    a = np.asarray(im)[..., 3] > 127
    rows = np.where(a.any(1))[0]
    low = rows.max()
    xs = np.where(a[max(low - 12, 0):low + 1].any(0))[0]
    return float(xs.mean()), float(low)


def regreen(im, hue, sat, val):
    """The sprig with its leaves' hue set (an autumn sprig made a summer one); dark, unsaturated twigs are kept."""
    a = np.asarray(im).astype(float) / 255.0
    out = a.copy()
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a[..., :3].max(-1), a[..., :3].min(-1)
    leaf = (mx - mn) > 0.18
    for y, x in zip(*np.where(leaf & (a[..., 3] > 0.02))):
        h, s, v = colorsys.rgb_to_hsv(r[y, x], g[y, x], b[y, x])
        out[y, x, :3] = colorsys.hsv_to_rgb(hue + (h - 0.11) * 0.5, min(1.0, s * sat), v * val)
    return Image.fromarray((out * 255).astype(np.uint8), 'RGBA')


def fan(sprig, rng, angles, scales, spread=0.0):
    """Several copies of a sprig turned about its base, all leaving the bottom middle of the card."""
    bx, by = base_point(sprig)
    canvas = Image.new('RGBA', (WORK, WORK), (0, 0, 0, 0))
    order = sorted(range(len(angles)), key=lambda i: -abs(angles[i]))      # the middle sprig on top
    for i in order:
        s = scales[i] * WORK / sprig.size[0]
        im = sprig if rng.rand() < 0.5 else sprig.transpose(Image.FLIP_LEFT_RIGHT)
        px = bx if im is sprig else sprig.size[0] - 1 - bx
        # turn about the base: put the base at the middle of a larger square first
        big = Image.new('RGBA', (2 * sprig.size[0], 2 * sprig.size[1]), (0, 0, 0, 0))
        big.paste(im, (int(round(sprig.size[0] - px)), int(round(sprig.size[1] - by))))
        big = big.rotate(angles[i], resample=Image.BICUBIC)
        big = big.resize((int(big.size[0] * s), int(big.size[1] * s)), Image.LANCZOS)
        ox = WORK * 0.5 + rng.uniform(-spread, spread) * WORK - big.size[0] / 2
        oy = WORK * 0.985 - big.size[1] / 2
        shade = rng.uniform(0.86, 1.0)
        arr = np.asarray(big).astype(float)
        arr[..., :3] *= shade
        canvas.alpha_composite(Image.fromarray(arr.astype(np.uint8), 'RGBA'), (int(round(ox)), int(round(oy))))
    return canvas


def bleed(im):
    """Colour carried out under the transparent pixels, so a mip level never mixes in black."""
    a = np.asarray(im).astype(float) / 255.0
    rgb, al = a[..., :3], a[..., 3:4]
    out = rgb * al
    wsum = al.copy()
    for radius in (2, 6, 18, 54):
        pm = Image.fromarray((np.clip(rgb * al, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
        w = Image.fromarray((al[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
        pm, w = np.asarray(pm).astype(float) / 255.0, np.asarray(w).astype(float)[..., None] / 255.0
        fill = pm / np.maximum(w, 1e-4)
        take = (wsum < 0.02) & (w > 0.004)
        out = np.where(take, fill, out)
        wsum = np.where(take, 1.0, wsum)
    mean = (rgb * al).sum((0, 1)) / max(al.sum(), 1e-6)
    out = np.where(wsum < 0.02, mean[None, None, :], np.where(al > 0.02, rgb, out))
    return Image.fromarray((np.clip(np.concatenate([out, al], -1), 0, 1) * 255).astype(np.uint8), 'RGBA')


def grade(im, mul):
    a = np.asarray(im).astype(float)
    a[..., :3] = np.clip(a[..., :3] * np.asarray(mul)[None, None, :], 0, 255)
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--eztree', required=True, help='the installed @dgreenheck/ez-tree package folder')
    ap.add_argument('--out', default=os.path.dirname(here))
    a = ap.parse_args()
    assets = os.path.join(a.eztree, 'src', 'lib', 'assets')
    rng = np.random.RandomState(5)

    def sprig(name):
        return Image.open(os.path.join(assets, 'leaves', name + '_color.png')).convert('RGBA')

    cells = [
        fan(grade(sprig('ash'), (0.92, 0.96, 0.9)), rng, [-62, -34, -8, 20, 46, 70], [0.62, 0.72, 0.8, 0.76, 0.68, 0.6]),
        fan(grade(sprig('oak'), (0.86, 0.92, 0.86)), rng, [-58, -26, 4, 34, 64], [0.6, 0.72, 0.78, 0.7, 0.6]),
        fan(regreen(sprig('aspen'), 0.235, 0.78, 0.74), rng, [-66, -40, -14, 10, 36, 62], [0.62, 0.74, 0.82, 0.8, 0.7, 0.6]),
        fan(grade(sprig('pine'), (0.8, 0.9, 0.84)), rng, [-70, -38, -6, 26, 58], [0.6, 0.7, 0.78, 0.72, 0.62]),
    ]
    atlas = Image.new('RGBA', (2 * CELL, 2 * CELL), (0, 0, 0, 0))
    for k, c in enumerate(cells):
        c = bleed(c.resize((CELL, CELL), Image.LANCZOS))
        al = np.asarray(c)[..., 3]
        print('cell %d: %.0f%% of the card is leaf' % (k, 100 * (al > 127).mean()))
        # a clear border, so a card's edge never shows a neighbour's leaves
        arr = np.asarray(c).copy()
        arr[:3, :, 3] = 0; arr[-3:, :, 3] = 0; arr[:, :3, 3] = 0; arr[:, -3:, 3] = 0
        atlas.paste(Image.fromarray(arr, 'RGBA'), ((k % 2) * CELL, (k // 2) * CELL))
    os.makedirs(os.path.join(a.out, 'Textures'), exist_ok=True)
    atlas.save(os.path.join(a.out, 'Textures', 'StreetKit_Leaves.png'))

    bark = Image.open(os.path.join(assets, 'bark', 'oak_color_1k.jpg')).convert('RGB').resize((512, 512), Image.LANCZOS)
    arr = np.asarray(bark).astype(float)
    grey = arr.mean(-1, keepdims=True)
    arr = grey + (arr - grey) * 0.8                  # a little less colour: a street tree's bark is grey-brown
    Image.fromarray(np.clip(arr * 0.95, 0, 255).astype(np.uint8)).save(os.path.join(a.out, 'Textures', 'StreetKit_Bark.png'))


if __name__ == '__main__':
    main()
