#!/usr/bin/env python
"""preview_trees.py: a contact sheet of the kit's trees without Unity (three views of each, a 1.71 m figure for scale).

    python preview_trees.py <Assets/StreetKit> <sheet.png> [SK_Tree_Ash_A ...]
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

from kitmesh import Region, box, read_obj, render_layers


def main():
    kit, sheet = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(kit, 'Models', 'SK_Tree_*.obj')))
    leaves = np.asarray(Image.open(os.path.join(kit, 'Textures', 'StreetKit_Leaves.png')).convert('RGBA'))
    bark = np.asarray(Image.open(os.path.join(kit, 'Textures', 'StreetKit_Bark.png')).convert('RGB'))
    grey = np.full((4, 4, 3), 150, np.uint8)
    flat = Region('flat', 0.4, 0.4, 0.6, 0.6, True)
    person = box(-0.22, 0.22, 0, 1.71, -0.12, 0.12, flat).move(0.9, 0, 0.9)
    rows = []
    for name in names:
        g = read_obj(os.path.join(kit, 'Models', name + '.obj'))
        layers = [(g['Bark'], bark), (g['Leaves'], leaves), (person, grey)]
        frame = ((-1.6, 0, -1.6), (1.6, 5.0, 1.6))
        rows.append(np.concatenate([render_layers(layers, (420, 560), az, el, frame=frame)
                                    for az, el in ((30, 8), (120, 8), (30, 55))], axis=1))
    cols = 2
    blank = np.full_like(rows[0], 255)
    lines = [np.concatenate(rows[i:i + cols] + [blank] * (cols - len(rows[i:i + cols])), axis=1)
             for i in range(0, len(rows), cols)]
    Image.fromarray(np.concatenate(lines, axis=0)).save(sheet)


if __name__ == '__main__':
    main()
