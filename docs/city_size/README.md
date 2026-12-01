# S16 City Size: the manual

The registry entry is [docs/studies/S16_city_size.md](../studies/S16_city_size.md); the results page is
https://claude.ai/artifact/Cs2f6cbVThTQew6KWuZg4f. This file is the method, every result and how to run it.

## 1. The question

For the next trial series (2026-11-30, the user's question): internal_4's swarm pilots sometimes lost the way between
goals or flew back over a goal already found, while the swarm was fastest at the goals. Does a smaller city cut those
flights, what does it do to each system's task time and to the swarm's lead over one drone, and which size can a paper
defend without reference to the earlier city?

## 2. The cities

`citysize.cut_square` cuts the trial city's design (`bbB_p40_s18_patch150_j0.15_sight487_seed1`, the layout
BlockShapedPatchCityWorld and ScenicPatchCityWorld fly) to the blocks whose centre lies in a square of half-width h round
the city's centre, by `practicecity.cut`'s rule: every street that names a kept block stays, a side outside the cut
becomes -1 (edge), and a block on such a street is no longer interior. Nothing moves or changes shape. The arena is the
kept streets' extent; outside it is open ground. The spawn keeps its distance west of the city's edge (91 m) on z = 0,
and the start line, the first leg's run-in and BlockGoals' rule (100 m from the spawn, 150 m apart, one per third of
the spawn distances, rings not touching) are S13's, drawn on the cut itself (`cut_goals`), not on the whole city.

| cut | side (trial city) | extent | area | buildings | goal sites | built | farthest goal (median) | nearest other goal | street view (median) |
|---|---|---|---|---|---|---|---|---|---|
| full | 730 m | 730 x 730 m | 0.53 km² | 289 | 175 | 17.2% | 663 m | 262 m | 253 m |
| h300 | 640 m | 638 x 645 m | 0.41 km² | 203 | 99 | 15.8% | 571 m | 216 m | 250 m |
| h250 | 550 m | 558 x 543 m | 0.30 km² | 142 | 61 | 14.9% | 508 m | 186 m | 246 m |
| h200 | 460 m | 455 x 461 m | 0.21 km² | 93 | 27 | 13.7% | 416 m | 161 m | 248 m |
| h165 | 370 m | 364 x 368 m | | 61 | 12 | | the goal rule fails | | |

The side is the square root of the area, to 10 m. Goal sites are the buildings BlockGoals can draw
(`practicecity.candidates`). Goal distances are medians over 400 draws. The street view is `citysim.sightline` (the
longest clear straight view from each interior street midpoint, rays every 2°), capped at the district's edge. The
held-out cities (seeds 2 and 3) cut the same way come out within 20 m of the same sides (650/540/440 and 650/550/450 m).
The built share falls a little with the cut because the open ground round a block's edge counts in the extent.

## 3. The model and the conditions

S13's model unchanged (`citysim.scaling.fly`; [docs/scaling_study/README.md](../scaling_study/README.md)): the trials'
whole task (three goals, their crowds, the hat on one walker), the coverage search between goals, S12's noticing and
recognition hazards fitted to internal_4, the 2D replica with ScenicPatchCityWorld's law (ContactSim, neighbour shield
on). `citysize._patch` points `scaling.city` and `scaling.draw_goals` at the cuts; nothing else in S13's code changes.

| key | system |
|---|---|
| `single` | one drone; keeps to the streets and circles each goal building |
| `sphere115m` | the 360 drone at the scenic scenes' preset (MatchedToScreens115, a 3456 px stream), at its **measured** sharpness: `f_hat` = 8.6 / 8.8 (the 1.15 screens' px per world degree over the preset's, `docs/single_drone_360_camera.md`, "Measured again, 2026-11-27") |
| `street` | ten drones on the street routes; circles each goal building |
| `wrap` | ten drones on the street routes, wrapping each goal building (internal_4's swarm pilots) |
| `split` | ten drones flown straight at each target, splitting round the buildings; wraps each goal building (trial city only) |
| `sphere115` | the check: the same 360 drone with the stream's arithmetic (`views.sphere_factor`, x1.85 less sharp than a screen) |

`f_hat` is a one-line override in `scaling.fly` (a condition's own value replaces the stream arithmetic); no S13
condition has one, so S13 reproduces unchanged.

Runs: `main` (the trial city, 100 sessions a cell, goal draws k 5000-5099: 2,400 sessions in ~1.7 h) and `held`
(seeds 2 and 3, 40 a cell, no `split`: 1,600 in ~1.2 h), 20 processes. Every system meets the same goals and hats in a
session.

## 4. Measures and statistics

- **Task time** from the first drone over the start line to the third press. The page shows the geometric mean of the
  finished sessions with a bootstrap 95% interval; nearly every session finished (all but `sphere115`, 77-80%).
- **Between goals / at a goal**: a goal's time splits at its zone (the patch grown by 15 m). Per goal (`scaling_stats.
  phase_means`) on the charts; per session (the sum of three goals) for the ratios and the internal_4 comparison,
  because a trial's transit and search times are sums.
- **Next goal noticed early**: the share of second and third legs whose goal's crowd was noticed before the previous
  press (`citysize.frames`).
- **Ratios**: the geometric mean of each session's ratio over the sessions both systems finished (the same goal draw),
  with a bootstrap 95% interval (`citysize._paired`). Each city is read alone.

## 5. Results

Trial city, task time (geometric mean, s), then between / at per goal (mean, s) and the share finished:

| system | 730 m | 640 m | 550 m | 460 m |
|---|---|---|---|---|
| single | 550 (99 / 101; 100%) | 493 (68 / 121; 99%) | 396 (45 / 108; 100%) | 326 (23 / 102; 99%) |
| sphere115m | 501 (100 / 80; 100%) | 411 (62 / 89; 100%) | 329 (39 / 83; 100%) | 281 (22 / 83; 100%) |
| street | 499 (99 / 82; 100%) | 390 (66 / 76; 100%) | 330 (42 / 80; 100%) | 284 (24 / 79; 100%) |
| wrap | 419 (98 / 53; 100%) | 327 (68 / 52; 100%) | 272 (42 / 58; 100%) | 220 (27 / 53; 100%) |
| split | 375 (83 / 50; 100%) | 313 (58 / 54; 100%) | 255 (38 / 56; 100%) | 216 (22 / 57; 100%) |
| sphere115 (check) | 946 (106 / 265; 79%) | 849 (70 / 275; 79%) | 776 (40 / 273; 77%) | 706 (22 / 267; 80%) |

Task time over one drone's (paired geometric mean, 95% interval):

| city | system | 730 m | 640 m | 550 m | 460 m |
|---|---|---|---|---|---|
| trial | sphere115m | 0.91 (0.84-0.99) | 0.83 (0.77-0.90) | 0.83 (0.77-0.90) | 0.87 (0.81-0.92) |
| trial | street | 0.91 (0.84-0.98) | 0.79 (0.72-0.87) | 0.83 (0.76-0.92) | 0.87 (0.81-0.94) |
| trial | wrap | 0.76 (0.70-0.83) | 0.66 (0.60-0.72) | 0.69 (0.62-0.76) | 0.68 (0.62-0.74) |
| trial | split | 0.68 (0.63-0.74) | 0.63 (0.58-0.70) | 0.64 (0.59-0.70) | 0.66 (0.60-0.72) |
| 2 | sphere115m | 0.84 (0.73-0.96) | 0.76 (0.69-0.84) | 0.79 (0.68-0.90) | 0.84 (0.76-0.95) |
| 2 | street | 0.92 (0.79-1.07) | 0.85 (0.74-0.98) | 0.84 (0.73-0.97) | 0.88 (0.78-1.01) |
| 2 | wrap | 0.80 (0.69-0.94) | 0.70 (0.62-0.79) | 0.62 (0.55-0.72) | 0.67 (0.58-0.77) |
| 3 | sphere115m | 0.88 (0.78-0.99) | 0.86 (0.76-0.98) | 0.81 (0.72-0.90) | 0.83 (0.75-0.90) |
| 3 | street | 0.90 (0.81-1.00) | 0.91 (0.80-1.03) | 0.88 (0.79-0.98) | 0.88 (0.76-1.02) |
| 3 | wrap | 0.71 (0.62-0.81) | 0.76 (0.67-0.85) | 0.73 (0.65-0.81) | 0.73 (0.62-0.85) |

The task's structure in the trial city (by system: single, sphere115m, street, wrap, split):

| | 730 m | 640 m | 550 m | 460 m |
|---|---|---|---|---|
| next goal noticed early | 22 / 20 / 24 / 28 / 20% | 30 / 35 / 40 / 37 / 35% | 41 / 46 / 52 / 48 / 44% | 74 / 75 / 80 / 67 / 77% |
| median trial (min) | 9.2 / 8.6 / 8.4 / 7.4 / 6.4 | 8.1 / 6.7 / 6.5 / 5.5 / 5.5 | 6.0 / 5.3 / 5.5 / 4.6 / 4.3 | 5.1 / 4.6 / 4.8 / 3.6 / 3.6 |
| sessions over 10 min | 40 / 34 / 28 / 21 / 9% | 29 / 20 / 13 / 4 / 3% | 19 / 8 / 6 / 2 / 2% | 12 / 3 / 2 / 2 / 1% |

Readings:
- Only the time between goals shrinks; the time at a goal is the same at every size. The swarm's lead is made at the
  goals, so it is a larger part of a shorter task.
- The swarm's lead stays at every size and in every city. In the trial city and city 2 it grows from 730 to 640 m and
  is flat below; in city 3 it does not grow. A smaller district keeps the lead; it is not shown to enlarge it.
- Below 640 m the next goal is often noticed before the previous hat is found, and the goal sites fall to 61 and 27:
  the task turns into a series of visible targets that a pilot can learn.
- The 360 drone at its measured sharpness sits between one drone and the swarm. The stream's arithmetic makes it
  finish only ~80% of sessions in 30 min, which the measurement contradicts.

## 6. Against internal_4

From `experiment_results/trials/internal_4/tables` (runs not practice, timed from the start line), geometric means:

| | internal_4 | the model at 730 m |
|---|---|---|
| one drone, task | 587 s (11 runs) | 550 s |
| swarm, task | 484 s (11 runs) | 419 s (wrap) to 499 s (street) |
| 360 drone, task | 348 s (6 runs: ALEX, ERKS, YUYU) | 501 s |
| swarm ÷ one drone, at the goals | x0.53 | x0.55 (wrap), x0.79 (street) |
| swarm ÷ one drone, between goals | x1.30 | x0.96 (wrap), x0.99 (street) |
| one drone, runs over 10 min | 45% | 40% |

The model agrees at the goals and for one drone. The swarm's extra time between goals is three legs over 300 s (ALXD
308 s and 366 s, ERKS 347 s; flown paths 5.0, 7.9 and 13.8 times the straight line); no other leg in any system took
that long. The model has no pilot who loses the way, so its swarm ratio is the value for a pilot who does not.

internal_4's runs moved to each district (each run's time between goals times the model's per-session factor for its
system and size, its time at the goals kept): one drone 587 / 513 / 451 / 396 s and swarm 484 / 396 / 318 / 272 s at
730 / 640 / 550 / 460 m, the swarm's ratio x0.82 / 0.77 / 0.70 / 0.69. This assumes the lost legs shrink in proportion.

The 360 drone disagrees: internal_4's 360 runs were the fastest, the model puts the swarm ahead (x0.80-0.90 of the 360
drone). All six 360 runs were the pilots' last (run 5-8), with the most practice, and ERKS's flew the sharper
MatchedToFeeds preset. A balanced condition order in the next series is the way to settle it.

## 7. The size criteria and the paper's argument

The size is chosen by criteria that use no ratio between the systems (stated after the runs were read):

| district | sites met in 6 trials (≤ 20%) | next goal noticed early, highest system (< 50%) | median trial, slowest system (≤ 10 min) |
|---|---|---|---|
| 730 m | 10% | 28% | 9.2 min |
| **640 m** | **18%** | **40%** | **8.1 min** |
| 550 m | 30% (no) | 52% (no) | 6.0 min |
| 460 m | 67% (no) | 80% (no) | 5.1 min |

The page's For the paper tab carries a standalone draft (remote vision, no single view, goals not learnable, one
battery and a short VR exposure, the result across sizes and layouts) with its sources and four checks before use: the
street view measured on the final scene, the size chosen by the criteria and not the ratio, the meta-analysis's total
score not significant (p = 0.066), and an optional urban reference (a Barcelona superblock, 400 x 400 m).

## 8. Running it

All from `Assets/Scripts/Experiment` in the `stitching` env:

```
python -B -m citysim.citysize cuts --seeds 1 2 3                       # the cut layouts (git-ignored) and cuts.csv
python -B -m citysim.citysize study --name main --seeds 1 --n 100 --procs 20 \
    --conds single sphere115 street wrap split
python -B -m citysim.citysize study --name main --seeds 1 --n 100 --conds sphere115m
python -B -m citysim.citysize study --name held --seeds 2 3 --n 40 --conds single sphere115 street wrap
python -B -m citysim.citysize study --name held --seeds 2 3 --n 40 --conds sphere115m
python -B -m citysim.citysize tables --name main                       # cells.csv, ratios.csv
python -B -m citysim.citysize_replays                                  # the Cities tab's flights, re-flown and checked
python -B -m citysim.citysize_results                                  # the page
```

A run resumes where it stopped (finished sessions are skipped). Publish
`experiment_results/city_size/citysize_results_bare.html` with the files `citysize_results_files.json` lists (root
`experiment_results/city_size`) to the page's URL; `citysize_results.html` is the same page with everything inlined.
The replays' pick (at each size, the goal draw whose five task times lie nearest their medians) was chosen after the
run, by S13's rule; all 20 flights re-fly identically.
