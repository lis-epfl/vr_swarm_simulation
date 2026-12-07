// gen_trees.mjs: the street kit's trees, grown with EZ-Tree (MIT, Daniel Greenheck) and written as OBJ files.
//
//   npm install @dgreenheck/ez-tree@1.1.0 three      (in any folder; nothing of it is kept in the repository)
//   node gen_trees.mjs <that folder>/node_modules [<Assets/StreetKit>]
//
// Each tree is a young street tree as a city plants it: a clear stem that stands on the ground at the model's origin,
// and a compact crown above head height. EZ-Tree grows many candidates of each form from different seeds; the one
// whose crown fills its envelope best is kept, and the few leaf cards that leave the envelope are taken off. Then, here:
//   - the model is scaled to its height in metres, the trunk's foot at the origin and widened into a root flare;
//   - the bark gets uvs in metres (EZ-Tree's own alternate 0 and 1 from ring to ring);
//   - each leaf card takes its species' cell of the leaf atlas (StreetKit_Leaves.png, 2 x 2);
//   - the leaves' normals point out of the crown, so the crown is shaded as one round body and not card by card.
// Writes Models/SK_Tree_*.obj (groups Bark and Leaves) and Models/trees.json.
import path from 'path';
import fs from 'fs';
import { pathToFileURL, fileURLToPath } from 'url';

const nm = process.argv[2];
if (!nm) { console.error('usage: node gen_trees.mjs <node_modules> [<out folder>]'); process.exit(2); }
const out = process.argv[3] ?? path.dirname(path.dirname(fileURLToPath(import.meta.url)));
fs.mkdirSync(path.join(out, 'Models'), { recursive: true });

const THREE = await import(pathToFileURL(path.join(nm, 'three/build/three.module.js')).href);
THREE.TextureLoader.prototype.load = function () { return new THREE.Texture(); };     // no browser: geometry only
const ez = await import(pathToFileURL(path.join(nm, '@dgreenheck/ez-tree/build/ez-tree.es.js')).href);

// EZ-Tree records nothing about where a branch's vertices lie; this subclass notes each branch as it is grown.
class RecTree extends ez.Tree {
  generate() { this.blocks = []; super.generate(); }
  generateBranch(branch) {
    this.blocks.push({ offset: this.branches.verts.length / 3, sections: branch.sectionCount, segments: branch.segmentCount, level: branch.level });
    super.generateBranch(branch);
  }
}

// The forms, in EZ-Tree's own units (about a decimetre); every tree is scaled to `height` metres afterwards.
// cell: the leaf atlas cell (0 ash, 1 oak, 2 birch, 3 pine). radius / lowLeaf: the envelope, in metres.
const deciduous = (o) => ({
  type: 'deciduous',
  bark: { textured: false },
  branch: {
    levels: 2,
    angle: { 1: o.angle1, 2: o.angle2 },
    children: { 0: o.boughs, 1: o.twigs },
    force: { direction: { x: 0, y: 1, z: 0 }, strength: o.lift },
    gnarliness: { 0: 0.012, 1: o.gnarl1, 2: o.gnarl2 },
    length: { 0: o.trunk, 1: o.bough, 2: o.twig },
    radius: { 0: o.girth, 1: 0.5, 2: 0.6 },
    sections: { 0: 6, 1: 3, 2: 2 },
    segments: { 0: 6, 1: 4, 2: 3 },
    start: { 1: o.clear, 2: 0.25 },
    taper: { 0: 0.42, 1: 0.6, 2: 0.7 },
    twist: { 0: 0, 1: 0, 2: 0 },
  },
  leaves: { billboard: 'double', angle: o.leafAngle, count: o.leaves, start: 0.2, size: o.leafSize, sizeVariance: 0.2 },
});

const FORMS = {
  // a round crown on a clear stem
  ash: deciduous({ trunk: 27, bough: 7, twig: 4.4, girth: 0.95, boughs: 6, twigs: 3, angle1: 50, angle2: 44, lift: 0.012,
                   gnarl1: 0.07, gnarl2: 0.05, clear: 0.74, leaves: 4, leafSize: 6, leafAngle: 25 }),
  // broader and denser, the boughs nearer level
  oak: deciduous({ trunk: 25, bough: 6.6, twig: 4.2, girth: 1.1, boughs: 7, twigs: 3, angle1: 55, angle2: 46, lift: 0.008,
                   gnarl1: 0.09, gnarl2: 0.06, clear: 0.8, leaves: 4, leafSize: 6, leafAngle: 28 }),
  // slender and upright
  birch: deciduous({ trunk: 30, bough: 6.5, twig: 4, girth: 0.8, boughs: 7, twigs: 3, angle1: 38, angle2: 40, lift: 0.014,
                     gnarl1: 0.06, gnarl2: 0.05, clear: 0.62, leaves: 4, leafSize: 5.5, leafAngle: 22 }),
  // a cone to the ground
  pine: {
    type: 'evergreen',
    bark: { textured: false },
    branch: {
      levels: 1,
      angle: { 1: 72 },
      children: { 0: 44 },
      force: { direction: { x: 0, y: 1, z: 0 }, strength: 0.004 },
      gnarliness: { 0: 0.01, 1: 0.03 },
      length: { 0: 40, 1: 9.5 },
      radius: { 0: 1.0, 1: 0.3 },
      sections: { 0: 8, 1: 2 },
      segments: { 0: 6, 1: 3 },
      start: { 1: 0.2 },
      taper: { 0: 0.8, 1: 0.7 },
      twist: { 0: 0, 1: 0 },
    },
    leaves: { billboard: 'double', angle: 24, count: 3, start: 0.15, size: 6.5, sizeVariance: 0.2 },
  },
};

const TREES = [
  // the street trees: no wider than the footpath row they stand in, the crown above a walker's head
  { name: 'SK_Tree_Ash_A', form: 'ash', cell: 0, height: 4.4, radius: 1.25, lowLeaf: 1.75, seeds: 400 },
  { name: 'SK_Tree_Oak_A', form: 'oak', cell: 1, height: 4.2, radius: 1.3, lowLeaf: 1.7, seeds: 400 },
  { name: 'SK_Tree_Birch_A', form: 'birch', cell: 2, height: 4.6, radius: 1.05, lowLeaf: 1.7, seeds: 400 },
  // more of each for the lawns, where the dressing plants them 1.1 to 1.6 times this size
  { name: 'SK_Tree_Ash_B', form: 'ash', cell: 0, height: 4.1, radius: 1.3, lowLeaf: 1.5, seeds: 400, skip: 1 },
  { name: 'SK_Tree_Oak_B', form: 'oak', cell: 1, height: 3.9, radius: 1.35, lowLeaf: 1.4, seeds: 400, skip: 1 },
  { name: 'SK_Tree_Birch_B', form: 'birch', cell: 2, height: 4.3, radius: 1.1, lowLeaf: 1.5, seeds: 400, skip: 1 },
  { name: 'SK_Tree_Pine_A', form: 'pine', cell: 3, height: 4.2, radius: 1.15, lowLeaf: 0.5, seeds: 60 },
];

function grow(form, seed) {
  const tree = new RecTree();
  tree.options.copy(JSON.parse(JSON.stringify(FORMS[form])));
  tree.options.seed = seed;
  tree.generate();
  return tree;
}

// The tree in metres, and how its crown sits in the envelope. A leaf (its two crossed cards: eight vertices) any
// corner of which leaves the envelope is not kept.
function measure(tree, spec) {
  const bv = tree.branches.verts, lv = tree.leaves.verts;
  let top = 0;
  for (let i = 1; i < lv.length; i += 3) top = Math.max(top, lv[i]);
  for (let i = 1; i < bv.length; i += 3) top = Math.max(top, bv[i]);
  const s = spec.height / top;
  const per = 8, leaves = lv.length / 3 / per, keep = [];
  let low = Infinity, rmax = 0, cx = 0, cz = 0, n = 0, tooWide = 0, tooLow = 0;
  const radii = [], sectors = new Array(8).fill(0);
  for (let q = 0; q < leaves; q++) {
    let ok = true, wide = false, lowHung = false;
    for (let k = 0; k < per; k++) {
      const i = 3 * (q * per + k);
      if (Math.hypot(lv[i] * s, lv[i + 2] * s) > spec.radius) wide = true;
      if (lv[i + 1] * s < spec.lowLeaf) lowHung = true;
    }
    ok = !wide && !lowHung;
    if (wide) tooWide++;
    if (lowHung) tooLow++;
    keep.push(ok);
    if (!ok) continue;
    for (let k = 0; k < per; k++) {
      const i = 3 * (q * per + k), x = lv[i] * s, y = lv[i + 1] * s, z = lv[i + 2] * s, r = Math.hypot(x, z);
      low = Math.min(low, y); rmax = Math.max(rmax, r); radii.push(r); cx += x; cz += z; n++;
      // how evenly the leaves stand round the stem: counted in eight sectors
      sectors[Math.floor(((Math.atan2(z, x) + Math.PI) / (2 * Math.PI)) * 8) % 8]++;
    }
  }
  radii.sort((a, b) => a - b);
  // the trunk's top, off its foot: a leaning stem
  const t = tree.blocks[0], last = t.offset + t.sections * (t.segments + 1);
  let lx = 0, lz = 0;
  for (let j = 0; j < t.segments; j++) { lx += bv[3 * (last + j)] * s / t.segments; lz += bv[3 * (last + j) + 2] * s / t.segments; }
  const kept = keep.filter((k) => k).length / leaves;
  return { scale: s, keep, kept, wide: tooWide / leaves, hung: tooLow / leaves, low, rmax, r50: radii[Math.floor(radii.length / 2)] ?? 0, off: Math.hypot(cx, cz) / Math.max(n, 1),
           lean: Math.hypot(lx, lz), even: Math.min(...sectors) / Math.max(n / 8, 1), fits: kept >= 0.8 };
}

function best(spec) {
  const found = [], all = [];
  for (let seed = 1; seed <= spec.seeds; seed++) {
    const tree = grow(spec.form, seed * 7919 + spec.cell);
    const m = measure(tree, spec);
    all.push(m);
    if (!m.fits) continue;
    // a full, even, centred crown on an upright stem
    m.score = m.r50 / spec.radius + 0.6 * m.even - 1.5 * m.off - 1.0 * m.lean;
    found.push({ tree, m, seed: seed * 7919 + spec.cell });
  }
  found.sort((a, b) => b.m.score - a.m.score);
  if (process.env.SK_TREE_STATS) {
    const q = (key) => { const v = all.map((m) => m[key]).sort((a, b) => a - b); return [0.05, 0.5, 0.95].map((f) => v[Math.floor(f * (v.length - 1))].toFixed(2)).join(' / '); };
    console.log(`  ${spec.name}: over ${all.length} seeds (5% / median / 95%)  leaves kept ${q('kept')}  too wide ${q('wide')}  too low ${q('hung')}  median r ${q('r50')}  even ${q('even')}  scale ${q('scale')}`);
  }
  return { pick: found[spec.skip ?? 0], fitting: found.length };
}

function write(spec, tree, m) {
  const s = m.scale;
  const bv = tree.branches.verts.map((v) => v * s), bn = tree.branches.normals.slice(), bi = tree.branches.indices;
  const buv = new Array((bv.length / 3) * 2).fill(0);
  const t0 = tree.blocks[0];
  // the root flare: the trunk's first ring wider, the second a little
  for (const [ring, k] of [[0, 1.45], [1, 1.1]]) {
    for (let j = 0; j <= t0.segments; j++) {
      const i = 3 * (t0.offset + ring * (t0.segments + 1) + j);
      bv[i] *= k; bv[i + 2] *= k;
    }
  }
  // bark uvs: u once round (twice round a thick stem), v in metres along the branch
  for (const b of tree.blocks) {
    const N = b.segments + 1;
    let v = 0, prev = null;
    for (let r = 0; r <= b.sections; r++) {
      let cx = 0, cy = 0, cz = 0, rad = 0;
      for (let j = 0; j < b.segments; j++) { const i = 3 * (b.offset + r * N + j); cx += bv[i] / b.segments; cy += bv[i + 1] / b.segments; cz += bv[i + 2] / b.segments; }
      { const i = 3 * (b.offset + r * N); rad = Math.hypot(bv[i] - cx, bv[i + 1] - cy, bv[i + 2] - cz); }
      if (prev) v += Math.hypot(cx - prev[0], cy - prev[1], cz - prev[2]);
      prev = [cx, cy, cz];
      const turns = rad > 0.09 ? 2 : 1;
      for (let j = 0; j < N; j++) { const k = 2 * (b.offset + r * N + j); buv[k] = (j / b.segments) * turns; buv[k + 1] = v / 0.9; }
    }
  }
  // the leaves that stay in the envelope (measure), as cards of four vertices
  const lv = [], li = [];
  for (let q = 0; q < m.keep.length; q++) {
    if (!m.keep[q]) continue;
    for (let c = 0; c < 2; c++) {
      const at = lv.length / 3;
      for (let k = 0; k < 12; k++) lv.push(tree.leaves.verts[3 * (q * 8 + c * 4) + k] * s);
      li.push(at, at + 1, at + 2, at, at + 2, at + 3);
    }
  }
  // the crown's middle, for the leaves' normals
  let cx = 0, cy = 0, cz = 0; const n = lv.length / 3;
  for (let i = 0; i < lv.length; i += 3) { cx += lv[i] / n; cy += lv[i + 1] / n; cz += lv[i + 2] / n; }
  cy -= 0.25 * (spec.height - m.low);          // below the middle: more of the crown faces the sky
  const ln = [];
  for (let i = 0; i < lv.length; i += 3) {
    const x = lv[i] - cx, y = lv[i + 1] - cy, z = lv[i + 2] - cz, l = Math.hypot(x, y, z) || 1;
    ln.push(x / l, y / l, z / l);
  }
  // EZ-Tree's card: uvs (0,1) (0,0) (1,0) (1,1) per four vertices. Into the cell, mirrored on every other card.
  const cu = (spec.cell % 2) * 0.5, cv = 0.5 - Math.floor(spec.cell / 2) * 0.5, pad = 0.004;
  const luv = [];
  for (let q = 0; q < n / 4; q++) {
    const flip = (q * 2654435761 >>> 0) % 2 === 1;
    for (const [u, v] of [[0, 1], [0, 0], [1, 0], [1, 1]]) {
      const uu = flip ? 1 - u : u;
      luv.push(cu + pad + uu * (0.5 - 2 * pad), cv + pad + v * (0.5 - 2 * pad));
    }
  }
  const lines = [`# ${spec.name}: grown with EZ-Tree 1.1.0 (MIT, Daniel Greenheck), form ${spec.form}, seed ${tree.options.seed}; written by gen_trees.mjs`];
  let base = 1;
  const emit = (group, V, Nn, UV, I) => {
    lines.push(`g ${group}`, `usemtl ${group}`);
    for (let i = 0; i < V.length; i += 3) lines.push(`v ${V[i].toFixed(4)} ${V[i + 1].toFixed(4)} ${V[i + 2].toFixed(4)}`);
    for (let i = 0; i < Nn.length; i += 3) lines.push(`vn ${Nn[i].toFixed(3)} ${Nn[i + 1].toFixed(3)} ${Nn[i + 2].toFixed(3)}`);
    for (let i = 0; i < UV.length; i += 2) lines.push(`vt ${UV[i].toFixed(5)} ${UV[i + 1].toFixed(5)}`);
    for (let i = 0; i < I.length; i += 3) {
      const a = I[i] + base, b = I[i + 1] + base, c = I[i + 2] + base;
      lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
    }
    base += V.length / 3;
  };
  emit('Bark', bv, bn, buv, bi);
  emit('Leaves', lv, ln, luv, li);
  fs.writeFileSync(path.join(out, 'Models', spec.name + '.obj'), lines.join('\n') + '\n');
  return { barkTris: bi.length / 3, leafTris: li.length / 3 };
}

const report = [];
for (const spec of TREES) {
  const { pick, fitting } = best(spec);
  if (!pick) { console.error(`${spec.name}: no seed of ${spec.seeds} fits its envelope`); process.exitCode = 1; continue; }
  const t = write(spec, pick.tree, pick.m);
  const m = pick.m;
  report.push({ name: spec.name, form: spec.form, seed: pick.seed, height: spec.height, crownRadius: +m.rmax.toFixed(2), lowestLeaf: +m.low.toFixed(2),
                        triangles: t.barkTris + t.leafTris, bark: t.barkTris, leaves: t.leafTris });
  console.log(`${spec.name.padEnd(18)} seed ${String(pick.seed).padStart(8)}  ${fitting}/${spec.seeds} fit  leaves kept ${(100 * m.kept).toFixed(0)}%  crown r ${m.rmax.toFixed(2)} (median ${m.r50.toFixed(2)})  ` +
              `lowest leaf ${m.low.toFixed(2)}  even ${m.even.toFixed(2)}  off ${m.off.toFixed(2)}  lean ${m.lean.toFixed(2)}  tris ${t.barkTris}+${t.leafTris}`);
}
fs.writeFileSync(path.join(out, 'Models', 'trees.json'), JSON.stringify({ trees: report }, null, 1) + '\n');
