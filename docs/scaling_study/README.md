# The scaling study (S13 Density Scaling)

**S13 Density Scaling** in the study registry ([docs/studies/](../studies/README.md)). "The scaling study" is its code
name.

**Question.** How does the time to do the trials' whole task scale with how built-up the city is, for one drone, one
drone with a 360 camera as sharp as the feeds, the swarm kept to the streets and the swarm flown straight through the
blocks (splitting round buildings and wrapping each goal building)? The user's request (2026-11-20): a plot of task
performance against environment density for those four systems, with time to complete the task as the main result
and speed and visibility beside it, done at higher fidelity, with density above today's city too and a few other city
layouts.

Everything runs from `Assets/Scripts/Experiment` with the `stitching` env's Python. The code is:
- `citysim/scaling.py`: the density levels, the coverage-search pilot, the conditions, one session (`fly`) and the
  runs;
- `citysim/scaling_stats.py`: every number (restricted means, paired ratios, slopes, bootstrap intervals);
- `citysim/scaling_replays.py`: the page's cities and replayed flights;
- `citysim/scaling_results.py` + `scaling_results.html` + `scaling_reading.py`: the results page.

Outputs go to `experiment_results/scaling_study/`; the rule written before the main run is `rule.json` there.

## 1. Where it stands

**Done.** Designed and calibrated 2026-11-20; the four runs (main, held, walk, start: 22,800 sessions, none failed)
flew 2026-11-20 19:33 to 2026-11-21 11:41 (16 h of the 36 h budget). Results: section 7; the page
https://claude.ai/artifact/CfjqgmbfF1z5vPRXkCjTAo.

## 2. The model: S12's, with three changes

The task, what a pilot sees and how the swarm flies are S12's ([docs/views_study/](../views_study/README.md)):
- **The task** is internal_4's whole task: three goals drawn from the city's own buildings by BlockGoals' rule, each
  ring building walked round by 16 pedestrians, the hat on one; the clock runs from the start line to the press on
  the third hat; a goal's time splits at its zone into *between* and *at*.
- **Seeing** is S12's two hazards fitted to internal_4 on the head basis: a goal's crowd is noticed at ~0.08 per
  second while within ~280 m; a hat is recognised at 0.57 per second up close, half that at 26 m (press-credited).
  The 360 display's distances are scaled by the feeds' pixels per degree over its own.
- **The swarm** flies the 2D replica (ContactSim) with ScenicPatchCityWorld's SwarmManager: S11's law with the
  neighbour shield on (the trial scene since 2026-11-20). The head is a recorded internal_4 trace of each condition.

What S13 changes:
1. **The city's density** (section 3).
2. **The search between goals** is a coverage search, not S12's walk (section 4).
3. **The conditions** (section 5), and the cap: 1800 s instead of 900 s (a third of S12's one-drone sessions reached
   900 s, which flattens a curve).

## 3. The density levels

Every building of the trial city's design (blockcity B, p 40, s 18, patch seeding, the sight-line pass) stays where
it is and changes size:

| level | how | coverage (trial city) | narrowest footpath |
|---|---|---|---|
| s0.45 | each footprint scaled to 0.45× about its centroid | 3.5% | 5.5 m |
| s0.60 | 0.60× | 6.2% | 5.0 m |
| s0.75 | 0.75× | 9.7% | 4.4 m |
| s0.90 | 0.90× | 13.9% | 3.9 m |
| base | today's trial city (kerb inset 3.5 m) | 17.2% | 3.5 m |
| w2.80 | the kerb inset 2.8 m (the footpath narrowed) | 19.9% | 2.8 m |
| w2.15 | 2.15 m | 22.7% | 2.15 m |
| w1.50 | 1.5 m | 25.6% | 1.5 m |

Points worth keeping:
- **Only the buildings change.** The streets (18 m kerb to kerb), the blocks, the building count, the goal sites, the
  pedestrians' numbers and the start are the same at every level. Each building keeps its base centre as its `c`,
  which is what BlockGoals' draw sorts by, so **a session faces the same goals, hats and random thresholds at every
  level** (`scaling.draw_goals` draws on the base city and on the level and checks they agree). The goal zone is the
  base city's at every level, so *between* and *at* split at the same place.
- **Below today the buildings shrink; above it they grow over the footpath.** Scaling up about the centroid hits the
  kerb at the ends of long buildings first (at 1.1× the narrowest footpath is already 1.5 m), so the dense side insets
  the kerb uniformly instead. 1.5 m is the floor: the pedestrians walk 1.1-1.5 m off the facade. Facades across a street
  go from 25 m (today) to 21 m. Denser than 25.6% needs narrower streets or bigger blocks, which change what the swarm
  can fly (S5).
- **The levels are layout files** (`layouts/sweep~/scaling/<base id>_<level>.json`, `scaling levels`), so Unity could
  fly any of them (ProceduralCityBuilder builds prisms from a layout).
- The held-out cities are S6's seeds 2 and 3 of the same design, at the same eight levels (coverage within 0.003 of
  the trial city's).

## 4. The search between goals: coverage, not a walk

S12's pilot walked the streets (persistent, drawn to streets not yet flown near) until a crowd was noticed. Its
model was ~1.5× slower than internal_4's people between goals, and S12's "walk without exploring" sensitivity moved
its ratios (swarm ÷ 360 0.61 → 0.75), so the walk's inefficiency is in the answer. A grid search was considered and
rejected: the patch city has no straight lanes (its sight lines were broken up on purpose), and the right lane
spacing depends on each system's sight range, which changes with the condition and several-fold across the levels.

**The coverage search** (`CoverMap`, `CoverPilot`):
- the pilot keeps a map of the buildings it has looked at: points every 4 m on the loop the pedestrians walk round
  every interior building (1.3 m off the facade), each marked once it has been within **120 m** on a screen the head
  faced (the HMD's ±50°, the camera's frame and the gimbal's band), with a clear line. internal_4's pilots turned
  for a crowd a median 1 s after it first came within 120 m;
- a building is searched once **35%** of its loop has been marked;
- the pilot flies to the nearest corner of a building not yet searched (by street distance; straight-line distance
  for the swarm through the blocks), a target behind costing 40 m extra, and replans when its target is searched on
  the way;
- a building set off for **three times** without being searched is left (`MAX_TRIES`): a side no street view
  reaches, or a swarm round a building, whose cameras face away from it. Without this the first test swarm circled
  one building for eight minutes at 33%;
- once every building is searched and goals remain, the map is cleared;
- crowds are still noticed at the fitted rate out to ~280 m, so a crowd can be noticed long before its buildings are
  reached, or missed on a glance; a crowd noticed while another goal is searched is flown to next (S12's rule).

S12's walk is the `walk` sensitivity.

## 5. The conditions

| code | camera | between goals | at a goal | altitude / head |
|---|---|---|---|---|
| `single` | one forward feed | street routes | circles the centre building on the streets round it (stick 0.85) | one drone's |
| `sphere` | 360, preset MatchedToFeeds (6016 px stream: ×1.06 against a feed) | as `single` | as `single` | one drone's altitude, the sphere's head |
| `street` | the hull drones' ten feeds | street routes | circles the centre building on the streets (full stick) | the swarm's |
| `split` | as `street` | straight at each target: the formation splits round the buildings in the way | wraps the centre building (to its centre, a hold, the rig panned) | the swarm's |
| `wrap` | as `street` | street routes | wraps (internal_4's swarm pilots' way) | the swarm's |
| `single_i4` | one forward feed | street routes | internal_4's way (S12's: round the ring buildings, stops) | one drone's |
| `sphere2k` | 360 on today's 2K stream (×3.12) | as `single` | as `single` | as `sphere` |

The first four are the user's; the other three answer the proposal's open questions by flying both answers: whether
the swarms should differ between goals as well as at them (`wrap` differs from `street` only at the goal, from `split`
only between goals), how one drone should search a goal (`single_i4`), and what the 360 drone does on today's stream.
They form a ladder: `sphere` ÷ `single` is all-round coverage, `street` ÷ `single` ten distributed cameras, `split` ÷
`street` flying through the blocks and wrapping.

## 6. Measures, statistics and the runs

- **Primary:** task time as the restricted mean to 1800 s (an unfinished session counts 1800 s; a swarm under four
  drones is unfinished), per condition and level. **The figure** is that against coverage, one line per condition.
- **Ratios** to one drone per level, paired over sessions, 95% bootstrap over sessions (2000 resamples); verdicts as
  S12's (below 0.9 faster, above 1/0.9 slower, inside equivalent, otherwise undecided).
- **Scaling:** per condition the slope of log task time against coverage, and of its ratio to one drone, as a
  factor per 0.1 of coverage, the bootstrap resampling sessions jointly across levels (a session is the same goal
  draw at every level).
- **Where the time goes** (added after the main run was read, `scaling_stats.phases`): each answered goal's time split
  into **searching** (the previous press, or the start line, to the moment its crowd is noticed), **the approach**
  (noticed to the goal's zone) and **at the goal** (zone to press), the noticing time clamped between the two so the
  three add up to the goal's time; arithmetic means per goal with a session bootstrap. The first split counted the
  approach from a crowd noticed before the previous press and so double-counted (lesson 61).
- **Secondary:** time between goals and at a goal (geometric means per goal), the speed between goals, the share of
  the city looked at per minute, the distances crowds are noticed and hats recognised at, loss events per session
  with exact Poisson intervals, building contacts.
- **Units:** a session; held-out cities per city, never pooled.

| run | what | sessions |
|---|---|---|
| `calib` | today's density, k 100-129: `wrap`, `single_i4`, `street`, `single` under the coverage search; `wrap`, `single_i4` under S12's walk | 180 |
| `main` | the trial city, all eight levels, k 2000-2249: six conditions; `sphere2k` on k 2000-2049 | 12,400 |
| `held` | cities 2 and 3, all levels, the four main conditions, k 3000-3099 | 6,400 |
| `walk` | the trial city, S12's walk, the four main conditions, k 2000-2074 | 2,400 |
| `start` | the trial city, first-sight recognition, the four main conditions, k 2000-2049 | 1,600 |

Every stage runs in rounds (each k flies every level and condition before the next), so a stage stopped for time
covers every cell equally. About 17 sessions a minute on 28 workers.

**Calibration** (read before the main run, recorded in `rule.json`): flown internal_4's way at today's density, the
coverage search passes 3 of S12's 4 checks (the swarm between goals 72 s against the people's 51-71, at a goal 38
against 31-51; one drone 64 against 36-65 and 80 against 55-115); S12's walk passes 2 (78 and 74 s between goals,
both outside). Task times: the swarm 480 s, one drone 739 s, ratio 0.65 (internal_4 0.73). Circling the centre
building, one drone takes 54 s at a goal (its own way 80 s), the swarm 56 s (wrapping 38 s).

## 7. Results

Read 2026-11-21. Every number is in `experiment_results/scaling_study/results.json` (`scaling_stats`), and the page's
prose is generated from it (`scaling_reading.py`), so the page and these tables cannot disagree.

### 7.1 Task time against density (the trial city, 250 sessions a cell)

Restricted mean task time to 1800 s, seconds (every main condition finished 95–100% of its sessions in every cell):

| level | coverage | one drone | 360 drone | swarm in the streets | swarm through the blocks | streets then wrap | one drone, internal_4's way | 360 drone, 2K stream (50) |
|---|---|---|---|---|---|---|---|---|
| s0.45 | 3.5% | 618 | 456 | 329 | 312 | 338 | 554 | 1800 |
| s0.60 | 6.2% | 688 | 540 | 389 | 338 | 357 | 617 | 1800 |
| s0.75 | 9.7% | 692 | 565 | 458 | 359 | 401 | 644 | 1793 |
| s0.90 | 13.9% | 637 | 547 | 490 | 395 | 428 | 711 | 1782 |
| base | 17.2% | 638 | 558 | 569 | 449 | 479 | 719 | 1788 |
| w2.80 | 19.9% | 671 | 592 | 588 | 479 | 520 | 730 | 1761 |
| w2.15 | 22.7% | 679 | 620 | 655 | 537 | 548 | 760 | 1770 |
| w1.50 | 25.6% | 697 | 635 | 709 | 563 | 603 | 814 | 1749 |

Ratio to one drone, paired over sessions (95% interval):

| level | 360 drone | swarm in the streets | swarm through the blocks | streets then wrap |
|---|---|---|---|---|
| s0.45 | 0.74 (0.70–0.78) | 0.53 (0.50–0.57) | 0.50 (0.47–0.54) | 0.55 (0.51–0.58) |
| s0.60 | 0.78 (0.73–0.84) | 0.56 (0.53–0.60) | 0.49 (0.46–0.52) | 0.52 (0.48–0.56) |
| s0.75 | 0.82 (0.77–0.86) | 0.66 (0.62–0.71) | 0.52 (0.48–0.56) | 0.58 (0.54–0.62) |
| s0.90 | 0.86 (0.82–0.90) | 0.77 (0.73–0.81) | 0.62 (0.59–0.65) | 0.67 (0.64–0.71) |
| base | 0.87 (0.83–0.92) | 0.89 (0.85–0.94) | 0.70 (0.67–0.74) | 0.75 (0.71–0.80) |
| w2.80 | 0.88 (0.84–0.93) | 0.88 (0.83–0.93) | 0.71 (0.67–0.76) | 0.78 (0.73–0.82) |
| w2.15 | 0.91 (0.87–0.96) | 0.96 (0.92–1.02) | 0.79 (0.75–0.84) | 0.81 (0.76–0.86) |
| w1.50 | 0.91 (0.87–0.95) | 1.02 (0.96–1.08) | 0.81 (0.76–0.86) | 0.87 (0.82–0.92) |

- **As the city fills in, the swarm's lead over one drone shrinks.** Per 0.1 of coverage, task time grows ×1.02
  (1.00–1.05) for one drone, ×1.12 for the 360 drone and ×1.30–1.39 for the three swarms; the ratios to one drone grow
  ×1.29 (1.25–1.32) through the blocks, ×1.36 (1.32–1.40) in the streets, ×1.27 streets-then-wrap and ×1.10
  (1.07–1.13) for the 360 drone, all with intervals clear of 1, which the rule calls the advantage shrinking.
- **Flown through the blocks the swarm stays at least 10% faster than one drone at every density**; kept to the
  streets it is equivalent to one drone from 22.7% built (0.96, 0.92–1.02) and has no lead at 25.6%.
- **Today's trial city (17.2%)**: through the blocks 0.70×, in the streets 0.89×, the 360 drone 0.87×.

### 7.2 Where the time goes

Per answered goal, seconds (means; searching + approach + at the goal add up to the goal's time):

| condition | sparsest (s0.45) | today (base) | densest (w1.50) |
|---|---|---|---|
| one drone | 39 + 28 + 132 | 95 + 15 + 104 | 122 + 10 + 98 |
| 360 drone | 35 + 26 + 92 | 83 + 15 + 88 | 114 + 11 + 87 |
| swarm in the streets | 26 + 31 + 54 | 87 + 21 + 83 | 124 + 17 + 94 |
| swarm through the blocks | 25 + 25 + 56 | 80 + 17 + 54 | 124 + 13 + 52 |
| streets then wrap | 28 + 31 + 56 | 87 + 21 + 52 | 129 + 16 + 54 |
| one drone, internal_4's way | 39 + 29 + 117 | 90 + 15 + 138 | 111 + 11 + 148 |

- **The swarm's lead is lost between goals.** In the sparsest city its ten cameras notice the next goal's crowd 25 s
  into the search against one drone's 39 s; in the densest 124 s against 122 s. A crowd is noticed at a median
  ~220 m in the sparsest city and ~85 m in the densest, by every system alike. What the swarm loses is breadth (it
  looks at 1.8 times as much of the pedestrian loops per minute as one drone in the sparsest city, 1.3 times in the
  densest) and speed (between goals 6.6 → 5.3 m/s through the blocks, against one drone's 7.0 → 6.6).
- **At a goal, wrapping holds the swarm at ~54 s at every density**; circling on the streets instead its time grows
  54 → 94 s. Wrapping and flying through the blocks are what keep the swarm ahead in a dense city: through the blocks ÷
  in the streets is 0.95 in the sparsest city and 0.79–0.82 from today's density up; wrapping ÷ circling at the same
  street routes 1.03 → 0.85.
- **One drone's flat curve is partly how it was flown.** Its at-goal time falls 132 → 98 s because the growing ring
  buildings bring the walkers nearer the street circle it flies (the nearest tenth of the loops ~15 m from it in the
  sparsest city, ~8 m in the densest), offsetting a between-goal time that doubles (67 → 133 s). Flown internal_4's
  way (round the ring buildings, stopping) it grows ×1.16 per 0.1 (1.14–1.19), and against that pilot the swarm's lead
  still shrinks (wrapping 0.61 → 0.74, through the blocks 0.56 → 0.69).
- Hats are recognised a few metres nearer in a denser city by every system (one drone 32 → 27 m median, the swarm
  through the blocks 27 → 21 m).

### 7.3 Two held-out cities (100 sessions a cell each, never pooled)

Cities 2 and 3 are the same design (p 40, s 18, patches, sight tries) on seeds 2 and 3, resized the same way
(coverage 3.4–3.5% to 25.4–25.5%, today's level 17.0%).

| | city 2 | city 3 | trial city |
|---|---|---|---|
| through the blocks ÷ one drone, sparsest → densest | 0.55 → 0.81 | 0.56 → 0.74 | 0.50 → 0.81 |
| in the streets ÷ one drone | 0.58 → 1.06 | 0.58 → 1.00 | 0.53 → 1.02 |
| 360 drone ÷ one drone | 0.87 → 0.92 | 0.81 → 0.86 | 0.74 → 0.91 |
| today's level: blocks / streets / 360 | 0.69 / 0.91 / 0.88 | 0.69 / 0.86 / 0.90 | 0.70 / 0.89 / 0.87 |
| one drone's time per 0.1 | ×1.06 (1.03–1.10) | ×1.07 (1.03–1.11) | ×1.02 (1.00–1.05) |
| ratio slope, through the blocks | ×1.25 (1.19–1.31) | ×1.18 (1.14–1.23) | ×1.29 (1.25–1.32) |
| ratio slope, in the streets | ×1.33 (1.27–1.39) | ×1.31 (1.26–1.37) | ×1.36 (1.32–1.40) |
| ratio slope, 360 drone | ×1.05 (1.00–1.09) | ×1.04 (1.00–1.08) | ×1.10 (1.07–1.13) |

Both swarms' leads shrink in both cities, by about as much. **The 360 drone's does not reproduce well**: it starts
much nearer one drone (0.81–0.87 against 0.74) and its slope is ×1.04–1.05 with intervals touching 1, so its
shrinking lead belongs more to the trial city than the swarms' does.

### 7.4 Sensitivities (the trial city)

| | S12's walk (75 sessions) | first-sight credit (50) | main |
|---|---|---|---|
| through the blocks ÷ one drone, sparsest → densest | 0.52 → 0.82 | 0.62 → 0.87 | 0.50 → 0.81 |
| in the streets ÷ one drone | 0.57 → 0.99 | 0.65 → 1.16 | 0.53 → 1.02 |
| 360 drone ÷ one drone | 0.79 → 0.87 | 0.83 → 0.93 | 0.74 → 0.91 |
| one drone's time per 0.1 | ×1.09 (1.05–1.14) | ×1.15 (1.09–1.21) | ×1.02 |
| ratio slope, blocks / streets | ×1.26 / ×1.30 | ×1.21 / ×1.27 | ×1.29 / ×1.36 |
| ratio slope, 360 drone | ×1.02 (0.97–1.08) | ×1.02 (0.96–1.10) | ×1.10 |

The swarms' shrinking lead survives both: replacing the coverage search with S12's walk between goals, and crediting
a hat at its first sight rather than at the press. With first-sight credit one drone's time grows ×1.15 per 0.1, as
expected if its flat main curve is the at-goal speed-up offsetting the search (first-sight credit takes the press's
share out of the at-goal time). The 360 drone's ratio is flat in both.

### 7.5 Losses and contacts (replica, neighbour shield on)

Drone-drone loss events per session: in the streets 0.004 (sparsest) → 0.068 (today) → 0.128 (densest); through the
blocks 0.004 → 0.024 → 0.072. Building contacts per session: 0.03 → 5.4 in the streets, 0.16 → 3.7 through the
blocks. No session fell under four drones. S9 found Unity losing about 1.75× its replica twins, so read these as a
lower bound. Flying through the blocks lost fewer than the streets at every density above the sparsest, but the
counts are small (1–32 events in a cell of 250 sessions).

### 7.6 The 360 drone on today's 2K stream

At most 12% of its sessions found all three hats in 30 minutes at any density (restricted means 1749–1800 s, 2.3–2.9×
one drone), because a hat a third as sharp is recognised only close up (median 14 m against 24 m at the feeds'
sharpness). As in S12, which stream is modelled decides where the 360 drone stands; at the feeds' sharpness it is
0.74–0.91× one drone.

### 7.7 What it means for the trials, and what it cannot say

- **The swarm's advantage belongs to the city as much as to the swarm.** In today's trial city it saves about 30% of
  the task flown through the blocks and about 11% kept to the streets; a sparser city would roughly double those
  savings, a denser one (25.6%) take the street swarm's to nothing. A trial series in another city is a different
  comparison, not a replicate.
- **How the single drone searches a goal matters as much as density** for the ratio: circling on the streets it is
  nearly flat with density; flown round the ring buildings it is not.
- The noticing and recognition rates were fitted to internal_4's pilots in today's city and used unchanged at every
  density; only what is in view changes. The coverage search is one strategy (S12's walk is the check). The replica
  has no altitude, so views over a dense city's roofs are not modelled. Densities above 25.6% need narrower streets or
  larger blocks, which change what the swarm can fly (S5).

## 8. How to run

```
python -B -m citysim.scaling levels                 # the 24 layouts (trial city and cities 2, 3)
python -B -m citysim.scaling study smoke            # one session per condition and level
python -B -m citysim.scaling study calib; python -B -m citysim.scaling calib --name calib
python -B -m citysim.scaling study main --procs 28  # then held, walk, start
python -B -m citysim.scaling_stats --runs main held walk start
python -B -m citysim.scaling_replays --run main
python -B -m citysim.scaling_results                # -> scaling_results.html, _bare.html + _files.json
python -B -m citysim.scaling one split --level w1.50 --k 1   # one session in this process
```

Do not edit `scaling.py` (or anything it imports) while a run is going: a retry round's pool re-imports it.
