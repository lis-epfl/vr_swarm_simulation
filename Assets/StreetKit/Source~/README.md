# Street kit: sources

The street kit is this repository's own street furniture, trees and road textures. The three live city scenes
(BlockShapedPatchCityWorld, ScenicPatchCityWorld and ScenicPracticeBlockWorld) use it in place of the Modular City Pack, which
is not free and is not in the repository. Everything in `Assets/StreetKit` is made by the scripts in this folder and
is committed, so nobody has to run them to use the scenes. Run them only to change the kit.

Unity ignores this folder (its name ends in `~`).

## What is generated

| script | writes |
|---|---|
| `make_props.py` | `Models/SK_*.obj` (19 props), `Models/props.json`, `Textures/StreetKit_Atlas.png`, `Textures/StreetKit_AtlasSpec.png` |
| `make_tree_textures.py` | `Textures/StreetKit_Leaves.png` (four leaf sprays in one atlas), `Textures/StreetKit_Bark.png` |
| `gen_trees.mjs` | `Models/SK_Tree_*.obj` (7 trees, groups `Bark` and `Leaves`), `Models/trees.json` |
| `make_ground_textures.py` | `Textures/StreetKit_Road.png`, `Textures/StreetKit_Junction.png`, `Textures/StreetKit_Waves_N.png` |

`kitmesh.py` is the small mesh library the prop generator uses (boxes, lathes, tubes, an OBJ writer and a software
renderer for previews). `preview_trees.py` draws the trees beside a 1.71 m figure.

Then, in Unity: **Tools > Swarm > Street kit > Rebuild the kit's assets** (`StreetKitBuilder.BuildAssets`) sets the
import settings and makes the materials (`Materials/`) and one prefab per model (`Prefabs/`). A prefab keeps its
identity when it is rebuilt, so the scenes keep their references. **Use the kit in the open scene** puts it in a
scene's dressing and redresses the streets.

That command also replaces the lighting assets that a scene took from the Modular City Pack (`StreetKitBuilder.Light`).
Every scene gets the kit's lighting settings (`Lighting/StreetKitLighting.lighting`; settings only, nothing is baked).
A scene with the pack's sky or the pack's baked lighting data also gets `Materials/SK_Sky.mat`, three ambient colours
and `Lighting/StreetKitSkyReflection.cubemap`, and its baked reflection probe goes off. Only BlockShapedPatchCityWorld
had these. No Python script makes the sky material or the cubemap: the builder makes them from the scenic sky
photograph.

## How to run

Python 3.7 or later with numpy and Pillow; Node 18 or later for the trees.

```
python make_props.py [--preview sheet.png]
python make_ground_textures.py

npm install @dgreenheck/ez-tree@1.1.0 three        # in any folder outside the repository
python make_tree_textures.py --eztree <that folder>/node_modules/@dgreenheck/ez-tree
node gen_trees.mjs <that folder>/node_modules
python preview_trees.py .. trees.png
```

Every script writes into `Assets/StreetKit` by default (`--out`, or the second argument of `gen_trees.mjs`, names
another folder). The outputs are deterministic: the same script gives the same files.

## Conventions the dressing depends on

- Metres, y up, right-handed. Unity mirrors x when it imports an OBJ, so `props.json` gives each prop's front already
  in Unity's axes.
- A prop stands on y = 0 and its lowest vertices are what stands on the ground: a pole's foot, a bench's legs, a
  tree's trunk. `CityDressing` puts the centroid of the lowest 15% of a prop's height on the spot it chose, so
  **nothing but the foot may be in that slice**. That is why each tree has a clear stem and why its leaves are cut
  off below a height (`lowLeaf` in `gen_trees.mjs`): a tree with a low branch gets a wrong anchor and its trunk is
  moved off its place.
- A prop's front (`front` in the `PROPS` table of `make_props.py`) is the side turned to the road: a light's arm,
  the way a bench faces, a shelter's open side. It goes into the prefab's `CityPropHints`.
- The flower bed is scaled to 3.6 m and a tree is stood on its highest point, so it is a low mound whose top is its
  middle.
- The road texture is one tile across half a street, plain asphalt with a dashed line down its middle; the junction
  texture holds plain asphalt and the zebra strip where `StreetSurface.PlainUV` and `ZebraUV` look for them. The
  asphalt is sRGB 81 and the paint sRGB 215, the levels `Swarm/Scenic Ground` reads the paint from.
- The leaves' normals point out of the crown as a whole, the same on both faces of a card, so a crown is lit as one
  round volume. A leaf shader must not flip them on back faces (`_Flip` 0 in `Swarm/Scenic Leaves`).

## Licences

- The props, the atlas, the road textures and the wave map are drawn by these scripts: no third-party content.
- The trees' shapes are generated with [EZ-Tree](https://github.com/dgreenheck/ez-tree) 1.1.0 (MIT licence, Daniel
  Greenheck). EZ-Tree is not in the repository; `gen_trees.mjs` uses it as a library.
- `StreetKit_Leaves.png` is composed from EZ-Tree's leaf textures (MIT licence). `StreetKit_Bark.png` is made from
  the oak bark texture EZ-Tree ships, which comes from Poly Haven (CC0).
- `SK_Footpath` uses `Assets/Scenic/Textures/Ground/concrete_pavement_*` (Poly Haven, CC0), as the scenic scenes do.
