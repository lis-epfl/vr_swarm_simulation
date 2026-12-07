#!/usr/bin/env python
"""make_ground_textures.py: the street kit's road and junction textures, and the lake's wave normal map.

    python make_ground_textures.py [--out <Assets/StreetKit>]

Everything is drawn here. The two road textures keep the layout StreetSurface maps its pieces onto:
  StreetKit_Road.png      one square tile across half a street: plain asphalt, the dashed centre line along v at u 0.5
  StreetKit_Junction.png  plain asphalt in u, v 0.02 to 0.88 (StreetSurface.PlainUV) and a zebra strip of 17 stripes
                          in u 0.0125 to 0.4375, v 0.906 to 0.998 (StreetSurface.ZebraUV: u across the street)
The asphalt is sRGB 81 and the paint sRGB 215, the levels Swarm/Scenic Ground reads the paint and the tyre tracks from.
  StreetKit_Waves_N.png   a tiling normal map of small waves (for Landmarks/LakeWater.mat)
Python 3.7+, numpy, Pillow.
"""
import argparse
import os

import numpy as np
from PIL import Image

N = 1024
ASPHALT, PAINT = 81.0, 215.0


def tiling_noise(rng, n, beta, lo=1, hi=None):
    """Noise that tiles, its spectrum falling as 1 / f^beta between lo and hi cycles a tile; mean 0, deviation 1."""
    f = np.fft.fftfreq(n) * n
    fx, fy = np.meshgrid(f, f)
    r = np.hypot(fx, fy)
    amp = np.where(r > 0, 1.0 / np.maximum(r, 1e-6) ** beta, 0.0)
    amp[r < lo] = 0
    if hi is not None:
        amp[r > hi] = 0
    spec = amp * np.exp(2j * np.pi * rng.rand(n, n))
    a = np.real(np.fft.ifft2(spec))
    return (a - a.mean()) / a.std()


def asphalt(rng, n=N, blotch=3.0, grain=5.0):
    a = np.full((n, n), ASPHALT)
    a += blotch * tiling_noise(rng, n, 1.6, 1, 12)             # patches, metres across
    a += grain * tiling_noise(rng, n, 0.2, 60, None)           # aggregate
    return a


def save_grey(a, path):
    g = np.clip(a, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([g, g, g], -1)).save(path)


def road(rng):
    a = asphalt(rng)
    u = (np.arange(N) + 0.5) / N
    v = (np.arange(N) + 0.5) / N
    # tyre tracks: two worn bands to a lane (the tile is the street's half, two lanes; the kerb at each side)
    track = np.zeros(N)
    for c in (0.14, 0.36, 0.64, 0.86):
        track += np.exp(-((u - c) / 0.045) ** 2)
    a -= 6.0 * track[None, :]
    a += 3.5 * np.exp(-((u - 0.25) / 0.03) ** 2)[None, :] + 3.5 * np.exp(-((u - 0.75) / 0.03) ** 2)[None, :]     # the oil-free crown of each lane
    # the centre line: two dashes to a tile, their ends rounded off by wear
    paint = np.zeros((N, N))
    half_w = 0.0085
    for c in (0.25, 0.75):
        along = np.clip((0.125 - np.abs(v - c)) / 0.004, 0, 1)[:, None]
        across = np.clip((half_w - np.abs(u - 0.5)) / 0.0015, 0, 1)[None, :]
        paint = np.maximum(paint, along * across)
    wear = np.clip(0.93 + 0.07 * tiling_noise(rng, N, 0.6, 30, None), 0.6, 1.0)
    paint *= wear
    return a * (1 - paint) + PAINT * paint


def junction(rng):
    a = asphalt(rng, blotch=4.0)
    # the zebra strip: 17 stripes across u, each 55% of its pitch; v runs along the street
    u = (np.arange(N) + 0.5) / N
    row = (np.arange(N) + 0.5) / N                # from the top: v = 1 - row
    v = 1.0 - row
    u0, u1, v0, v1 = 0.0125, 0.4375, 0.906, 0.998
    pitch = (u1 - u0) / 17
    s = ((u - u0) / pitch) % 1.0
    stripe = np.clip((0.275 - np.abs(s - 0.5)) / 0.04, 0, 1) * ((u > u0) & (u < u1))
    band = np.clip((v - (v0 + 0.006)) / 0.003, 0, 1) * np.clip(((v1 - 0.006) - v) / 0.003, 0, 1)
    paint = band[:, None] * stripe[None, :]
    paint *= np.clip(0.93 + 0.07 * tiling_noise(rng, N, 0.6, 30, None), 0.6, 1.0)
    return a * (1 - paint) + PAINT * paint


def waves(rng, n=512):
    h = tiling_noise(rng, n, 2.4, 3, 48) + 0.12 * tiling_noise(rng, n, 1.2, 30, 110)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    k = 0.16 / np.sqrt((gx * gx + gy * gy).mean())      # gentle: a root-mean-square slope of 0.16
    nx, ny, nz = -gx * k, gy * k, np.ones_like(h)
    l = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.clip(np.stack([nx / l, ny / l, nz / l], -1) * 127.5 + 127.5, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--out', default=os.path.dirname(here))
    a = ap.parse_args()
    tex = os.path.join(a.out, 'Textures')
    os.makedirs(tex, exist_ok=True)
    rng = np.random.RandomState(21)
    save_grey(road(rng), os.path.join(tex, 'StreetKit_Road.png'))
    save_grey(junction(rng), os.path.join(tex, 'StreetKit_Junction.png'))
    Image.fromarray(waves(rng)).save(os.path.join(tex, 'StreetKit_Waves_N.png'))


if __name__ == '__main__':
    main()
