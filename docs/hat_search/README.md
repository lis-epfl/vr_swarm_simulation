# The hat-search study (S14 Hat Search Strategies)

**S14 Hat Search Strategies** in the study registry ([docs/studies/](../studies/README.md)). "The hat-search study" is
its code name.

**Question.** Once a goal has been found, which way of searching it finds the hat soonest, for one drone with the
trials' camera, one drone with a 360 camera as sharp as the feeds (Sphere360Display preset MatchedToFeeds) and the
swarm? The user's request (2026-11-24): test different strategies at the goal for each interface on the current city,
across a range of goals, simulating only the goal surround task (the goal and the rings of buildings round it, which
set the sight lines and what can be flown), with no transit through the city; circling the centre building, circling
the outer buildings, viewpoints that watch several buildings at once (limited by how far a hat can be recognised),
and for the swarm surrounding the centre building and anything else worth trying. Run unattended for 11 hours.

Everything runs from `Assets/Scripts/Experiment` with the `stitching` env's Python. The code:
- `citysim/hatsearch.py`: the goal sites, the draws, the vantage atlas, the strategies, one trial (`fly`), the stages;
- `citysim/hatsearch_stats.py`: every number (means, site-cluster intervals, paired ratios, the ranking under each
  hazard variant, subgroups, per-site winners and regret, the final pick);
- `citysim/hatsearch_replays.py`: the page's city and replayed trials;
- `citysim/hatsearch_results.py` + `hatsearch_results.html`: the results page.

Outputs go to `experiment_results/hat_search/`: `sites.json`, `atlas/`, each stage's `runs.jsonl`, `rule.json` (written
before the screen), `shortlist.json`, `refine.json`, `final.json`, `results.json`, `replay/` and the page.

## 1. Where it stands

Designed, built and run 2026-11-24/25 in one unattended session (~30,000 trials over ~8 h). Done: the results are
section 7, the page is https://claude.ai/artifact/WBqRhvfnzRxRWYKwCRDqwt. One drone and the 360 drone: circle the goal
building on its streets at full stick, the camera (or the head) on the ring buildings across the street; the swarm:
wrap the goal building and turn the screens round the pilot at 20 deg/s.

## 2. The model: S12/S13's, at the goal only

- **The city** is the trial city (`BlockShaped__bbB_p40_s18_patch150_j0.15_sight487_seed1`, the layout
  BlockShapedPatchCityWorld and ScenicPatchCityWorld fly), whole, so every sight line and every building the drones
  avoid is the real one; each trial's sight lines are tested against the footprints within 150 m of its goal (exact for
  every line a camera at the goal can draw).
- **A goal site** is any block BlockGoals could draw a goal at (`practicecity.candidates`: interior, built, a ring of
  interior built blocks, at least 100 m from the spawn): 175 sites, with 5 (30 sites), 6 (118), 7 (25) or 8 (2) ring
  buildings; patch radius 50-86 m (median 67), the goal building 8-22 m from its centre to its farthest corner.
- **The pedestrians**: 16 per ring building, 1.1-1.5 m off the facade, 2 m/s, round the whole building (a lap takes
  30-50 s: loops 60-97 m); one of them, on a random ring building, wears the hat.
- **A draw** (`hatsearch.draw`) fixes the hat's building, its place on the loop, its direction and its gap, and the
  arrival: a random bearing, the junction nearest a point 400 m out, S12's approach (the street route to the goal
  block's nearest corner, then the centre), and the trial starts where that route enters the goal's zone (the patch
  grown by 15 m), heading along it. Every strategy and every condition of a draw meets the same hat and arrives from
  the same street. The swarm settles 15 s at the arrival point before the clock starts (S12/S13's settle).
- **Seeing**: S12's press-credited hazard on the head basis, `lambda(d) = 0.57 / (1 + (d / 26 m)^5.3)` per second,
  while the hat is in a shown image (the whole frame at the gimbal pitch; the sphere has no frame) with a clear 2-D line
  and inside the HMD's +-50 deg; the press 1 s later. The 360 display's distances x1.06 (MatchedToFeeds' 6016 px
  stream against a feed). The head: a recorded internal_4 head trace of the condition at a goal, unless the strategy
  says where to look (below).
- **Flying**: the 2-D replica (ContactSim) with ScenicPatchCityWorld's SwarmManager (S11's law, the neighbour shield on)
  for all three: one drone flies the same law as one drone of the swarm (as in Unity). Altitude and gimbal per
  condition are internal_4's medians at a goal (one drone 6.6 m, -4.3 deg; the swarm 7.2 m, -7.2 deg; the 360 drone at
  the single drone's 6.6 m, as in S13), unless a strategy sets them.

### 2.1 The expectation, not a draw

A pilot does not react to the hat until it is recognised, so the flight does not depend on the recognition threshold.
Each trial is therefore flown on past the likely press, until the integrated hazard Lambda(t) reaches 4 under both the
press-credited and the first-sight hazard (a 1.8% chance of still being unrecognised) or 360 s, and the result is the
exact expectation over the threshold, `E[T] = 1 s + integral_0^360 exp(-Lambda(t)) dt`, with the last sliver
extrapolated at the last minute's rate. `P(found by t) = 1 - exp(-Lambda(t))`. This removes the threshold's noise
from every comparison (a Rao-Blackwellised estimate), so 175 sites x a few draws resolve differences of a few percent.
Every hazard variant is integrated on the same flight: first-sight credit (`start`: 1.93/s, half at 22 m), perfect
attention (`attend`: the press-credited rate on every shown screen or the whole sphere, wherever the head is) and the
half-rate distance x0.75 and x1.33.

## 3. The strategies

`hatsearch.STRATS`; each name's plain words are on the page (`hatsearch_results.strat_name`).

| family | one drone (`single`) | 360 drone (`sphere`) | swarm |
|---|---|---|---|
| circle the goal building on the inner streets (S13's baseline for one drone and the 360 drone) | `inner` camera ahead, `inner_side` camera on the ring buildings (gimbal -10 deg), at 0.85 / 0.5 / 0.3 stick | `inner` head as people moved it, `inner_side` looking at the ring buildings, 0.85 / 0.5 / 0.3 | `inner` full / half stick (S13's swarm in the streets) |
| circle the ring on its outer streets | `outer`, `outer_side` (0.85, 0.5) | `outer`, `outer_side` (0.85, 0.5) | `outer` |
| orbit each ring building in turn | `orbit9` / `orbit6` / `orbit13`: 9 / 6 / 13 m off the facade, camera on it, 0.85 / 0.5; `orbit9_course` camera ahead | `orbit9` (0.85, 0.5) looking at it, `orbit9_traces`, `orbit6_s05` | `ringwrap20`: wrap each ring building in turn, 20 s each |
| hover at viewpoints | `vantage15` / `vantage30`: each corner of the goal block, turning on the spot at 30 deg/s; `face20` / `face40`: mid-way along each inner street facing the ring building across it; `atlas20`: the atlas' vantage points (below), 20 s each | `vantage15` (looking outward / `_traces`), `face20` / `face40`, `atlas20` | `junctions15` / `junctions30`: hold at each corner of the goal block |
| surround the goal building | | | `wrap` (S13's baseline: to its centre and hold, the rig panned now and then), `wrap_still`, `wrap_spin10` / `wrap_spin20` (the rig turning), `wrap_scan` (60 deg every 6 s), `wrap_d16` / `wrap_d26` (spread 1.6 / 2.6), `wrap_inner` (wrap 30 s, then circle at half stick) |
| internal_4's own way (S12's model) | `i4`: round the ring buildings, half orbited, half passed, with stops | `i4` (the single drone's way with the 360 camera), `sphere_i4` (SIMI's walk over the goal's junctions) | `circuit`: a hold, then the block's corners with pauses (ERKS's) |

**The vantage atlas** (`hatsearch atlas`, `atlas/site_<k>.json`): for every candidate point on the street centrelines
inside the zone (every 4 m), the integrated hazard over one lap of each ring building's walker loop (points every 2 m,
each 1 s of a walker's lap), with the best yaw for the camera (one drone: the 74 deg frame at the best of three gimbal
pitches; the 360 drone: the HMD's 100 deg), and a greedy choice of up to six points that covers every ring building
(each added point maximises the expected recognitions per lap on the buildings still uncovered). `atlas20` hovers at
them: a ceiling for hovering that a pilot could only approximate by eye, and the page's map of where the views are.

## 4. Measures and statistics

- **Primary**: E[T] per trial; a strategy's score is its mean over trials (a restricted mean to 360 s).
- **Secondary**: P(pressed within 60 s), the median of the pooled survival curve, each hazard variant's mean, the
  process (speed, time stopped, distance, the hat's first time on a screen the pilot faced, the share of trials it never
  was, the swarm's time wrapped, drone losses and building contacts).
- **Units**: goal sites. Every interval is a 95% site-cluster bootstrap (2000 resamples of the 175 sites with their
  trials). A ratio between two strategies is the ratio of their sums on the trials they share (same site and draw).
- **Verdicts**: below 1 with the interval wholly below 1, faster; inside [0.9, 1/0.9], equivalent within 10%.

## 5. The stages and the rule

`rule.json`, written before the screen was flown (only a 6-site smoke run had been looked at, to see that every
strategy flies):

| stage | what | trials |
|---|---|---|
| `smoke` | every strategy at 6 sites | 306 |
| `screen` | every strategy (single 19, sphere 19, swarm 15) at all 175 sites, draw 0 | 9,275 |
| `main` | per condition the 3 best of the screen (`shortlist.json`) plus the baseline and internal_4's way, on draws 2-5 at every site (700 trials each); and the screen winner flown lower and higher (the altitude sensitivity, not eligible to win) | 14,700 |
| `refine` | per condition the main winner and its one-factor variants (`refine_variants`: stick x0.6 / x1.4, dwell x0.5 / x2, standoff -3 / +3 m, one drone's gimbal -8 / +8 deg, the swarm rig's policy, the 360 head's policy), draws 6-7 (350 trials each) | ~4,200 |
| `extra` | exploratory, added from the atlas before any screen result was read: the 360 drone hovering 30 s at each all-round cover point with the head sweeping round (`atlas360_sweep`), the 360 drone hovering 15 s at each corner of the goal block with the head sweeping (`vantage15_sweep`), the swarm holding 30 s at each all-round cover point (`atlas360_hold30`); draws 2-3, on the 4 threads the other stages leave free | 1,050 |
| `post` | exploratory, added **after** the screen was read (`citysim/hatsearch_post.py`): the swarm got faster the faster its screens turned (still, panned, 10, 20 deg/s), so the wrap with the screens turning at 30 and 45 deg/s; draws 2-3 | 700 |

The final pick per condition (`final.json`) is the main winner unless a refinement beats it with its interval wholly
below 1. The draws were cut (the screen from two to one, the refinement from four to two) when the smoke run and the
screen's first minutes measured the throughput (~70-90 trials a minute on 28 workers), before any result was read.
`extra` and `post` choose nothing and enter no verdict: each is reported beside the main stage, as its ratio to the main
winner and the baseline on the same trials (draws 2-3).

## 6. Lessons applied

| lesson | how |
|---|---|
| 2 a horizon saturates | a restricted mean time, not "found within"; P(60 s) beside it |
| 6, 61 split the goal from the transit | only the goal is flown; the clock is the zone's edge to the press |
| 13, 14 units, pairing | goal sites are the units; every strategy and condition of a draw meets the same hat and arrival |
| 15 the rule first | `rule.json` before the screen; the shortlist, the refinement and the final pick by code |
| 16-19 this machine | `parallel.run_jobs`, resumable `runs.jsonl`, stages in rounds of draws, no edits under a running pool beyond an inert replay hook |
| 54 calibrate on the outcome | the baseline and internal_4's way are in every stage, so each strategy is read against how the pilots flew |
| 55, 57 hazards from people, both credits | S12's fitted hazards; first-sight credit as a variant on the same flights |
| 56 a window the real view does not end | every trial is flown on past its likely press: no stopping rule biases the comparison |
| 58 the display's resolution | the 360 display through its pixel factor (MatchedToFeeds x1.06) |
| 63 a way out of a "done" test | no strategy waits on a condition: every plan is a cycle flown until the cap |

## 7. Results

The numbers are `results.json` (`python -B -m citysim.hatsearch_stats`); the page writes its prose from them
(`hatsearch_results.reading`). Times are the mean E[T] from entering the goal's zone to the press, with the 95%
site-cluster interval; a ratio is A's time over B's on the same trials.

### 7.1 The answer (main stage, 700 trials a strategy)

| system | the pick | time (s) | pressed in 60 s | ÷ S13's way | ÷ internal_4's way |
|---|---|---|---|---|---|
| one drone | `inner_side`: circle the goal building on its streets at 0.85 stick (~7 m/s), camera turned onto the ring buildings across the street (gimbal -10 deg) | 77.0 (73.4-81.4) | 53% | 0.79 (0.75-0.83) of `inner` (camera ahead, 97.6 s) | 0.60 (0.56-0.65) of `i4` (127.9 s) |
| 360 drone | `inner_side`: the same circuit, looking at the ring buildings across the street | 65.9 (62.3-71.3) | 60% | 0.74 (0.71-0.77) of `inner` (the head as people moved it, 89.5 s) | 0.61 (0.57-0.66) of `sphere_i4` (107.3 s) |
| swarm | `wrap_spin20`: wrap the goal building and hold, the screens turning round the pilot at 20 deg/s | 39.8 (38.1-41.3) | 83% | 0.74 (0.70-0.77) of `wrap` (panned now and then, 54.1 s) | 0.62 (0.60-0.66) of `circuit` (63.7 s) |

Every pick is faster than every other shortlisted strategy of its system (interval wholly below 1): one drone
`outer_side` 86.7 s (x0.89 of it), `vantage15` 88.4 s (x0.87); 360 drone `outer_side` 81.6 s (x0.81),
`vantage15_traces` 83.1 s (x0.79); swarm `wrap_spin10` 52.9 s and `wrap_scan` 53.1 s (x0.75 each).

Each flown its own best way on the same goals, hats and arrivals: one drone ÷ 360 drone **1.17** (1.11-1.23), one drone
÷ swarm **1.93** (1.83-2.05), 360 drone ÷ swarm **1.66** (1.55-1.78). Each flown S13's way: 1.09, 1.80 and 1.65. So the
best strategies widen the 360 drone's lead over one drone and leave the swarm's lead over both about where it was.

### 7.2 Why these win

- **A close pass beats an early sighting.** The hat is recognised at half its close-up rate by 26 m and the rate falls
  as the 5.3rd power beyond, while the facades across a street stand ~25 m apart. One drone's camera turned onto the
  ring buildings first shows the hat later than a camera pointed ahead (33.5 s into the trial against 19.2 s) but
  from across the street, and needs it on screen 9 s in all against 31 s. Looking down a street finds the hat early
  and too far away to recognise it.
- **Fast laps of the inner streets.** The walkers go round their whole building, so any face of every ring building
  is worth passing, and the inner circuit passes one face of each in the shortest loop. At 0.85 stick the screen's
  one drone took 81 s, at 0.5 114 s, at 0.3 113 s: a slower lap gains less in closeness than it loses in revisits.
  The outer circuit (round the ring's outside) is the runner-up for both one-drone systems and the fastest at the
  most goals for one drone (63 of 175, against 53 for the pick), but it costs more where it loses: against each
  goal's own best strategy the pick loses 14.5 s a goal, the outer circuit 24.2 s (one drone; 360 drone 12.7 and
  28.4 s).
- **No viewpoint watches enough of the ring.** By the atlas, the best single point watches 1.4 of a goal's ~6 ring
  buildings through one drone's camera, 1.9 through the headset's 100 deg of the 360 view and 3.3 with every bearing
  watched at once (two such points cover the ring at 163 of 175 goals). But a hover sees each walker only on its own
  side of the building, half a lap in two, and from across a street at best: hovering at the goal block's corners
  (88.4 s one drone, 83.1 s 360), at the atlas's points (102 / 85 s in the screen), mid-street facing a ring building
  (108 / 108 s) and, exploratory, at the all-round cover points with the head sweeping (95 s, x1.45 the pick) are all
  slower than circling. Orbiting each ring building close (105-162 s) spends minutes on buildings the hat is not at.
- **Exception: five-building rings** (30 goals), where hovering at the block's corners is fastest for both one-drone
  systems (one drone 82.5 s against the pick's 101 s; 360 drone 73.6 against 78.9). A small ring puts every building
  within sight of a corner.
- **The swarm is limited by where the pilot looks, not by what it shows.** Wrapping the goal building already puts
  feeds on every inner street facing the ring: the hat is on a shown screen within 12-16 s in every wrap variant, and
  with perfect attention every wrap variant finds it in 21 s. Through the recorded head traces (the headset's +-50 deg
  of a ring of screens) it takes 40-54 s. Turning the screens round the pilot brings each past the head: steadily at
  20 deg/s 39.8 s, at 10 deg/s 52.9 s, stepped 60 deg every 6 s 53.1 s, panned now and then (S13's) 54.1 s, never
  109.5 s (screen). Faster still is exploratory (post): 30 deg/s 37.6 s (x0.97, 0.94-1.00), 45 deg/s 36.8 s (x0.95,
  0.92-0.98): the gain flattens, and the model charges nothing for watching a moving picture, so that is an upper
  bound.
- **The swarm's other ways lose.** Holding at the block's corners 90-95 s, circling on the streets 75-80 s (and 7 loss
  events in the screen's 175 at full stick), wrapping each ring building 107 s, holding at the all-round cover points
  86 s (exploratory, x2.22 the pick). Spread 1.6 and 2.0 wrap alike (52.3 / 52.8 s); 2.6 is slower (63.2 s). The wrap
  lost one pair in 700 trials; `circuit` four pairs and 65 building contacts.

### 7.3 How sure

- **Under the other assumptions about seeing** (the same flights): the 360 drone's pick is first under all five; the
  swarm's under four (under perfect attention every wrap variant takes 21 s: the turning only helps the head); one
  drone's under three (second under first-sight credit, 51 s against the corner hover's 50 s; third when the hat is
  recognised a third further away, where every strategy's time falls and the corner hover and the camera-ahead
  circuit overtake it, 61 and 63 s against 69 s). The across-system ratios hold under all five (one drone ÷ 360 drone
  1.10-2.07, one drone ÷ swarm 1.43-3.70, 360 ÷ swarm 1.30-1.87).
- **Flying lower or higher** (the screen winner at another height; an upper bound, since nothing below the roofs hides
  a hat in the 2-D replica): 3 m gains nothing (one drone x1.01 with a level gimbal, 360 x0.99, the swarm at 4 m
  x0.98); 12 m costs one drone x1.38 (its frame at -20 deg sees less of the street), the 360 drone x1.06, the swarm
  x1.09.
- **By the shape of the goal**: the pick is fastest in every ring-size, patch-size and goal-building tercile but the
  five-building rings (above).
- **Per goal**: the one-drone pick is fastest at 53 of 175 goals and the outer circuit at 63, but no rule a pilot could
  apply picks the right one in advance; the pick costs the least against each goal's best (one drone 14.5 s on 62.4 s,
  360 12.7 s on 53.2 s, swarm 3.6 s on 36.2 s).

### 7.4 The refinement and the final picks (`final.json`)

The main winners against their one-factor variants on draws 6-7 (350 trials each), ratio to the main winner on the
same trials:

| system | variant | time (s) | ÷ the main winner |
|---|---|---|---|
| one drone | **full stick** | 70.9 | **0.95 (0.90-1.00): replaces it** |
| | gimbal -18 deg | 73.9 | 0.99 (0.98-0.99) |
| | the main winner (0.85 stick, gimbal -10 deg) | 74.8 | 1 |
| | gimbal -2 deg | 92.3 | 1.23 (1.19-1.28) |
| | 0.51 stick | 102.6 | 1.37 (1.22-1.54) |
| 360 drone | **full stick** | 59.0 | **0.90 (0.86-0.95): replaces it** |
| | the main winner (0.85 stick, looking at the ring) | 65.2 | 1 |
| | the head as people moved it | 87.7 | 1.34 (1.27-1.43) |
| | 0.51 stick | 96.6 | 1.48 (1.31-1.66) |
| swarm | the main winner (screens turning at 20 deg/s) | 40.0 | 1: stays |
| | panned now and then | 54.3 | 1.36 (1.27-1.45) |
| | never turned | 88.3 | 2.21 (1.97-2.45) |

So the final picks are: **one drone**, circle the goal building on its streets at full stick with the camera on the ring
buildings across the street; **360 drone**, the same at full stick, looking at the ring buildings; **swarm**, wrap the
goal building and turn the screens round the pilot at 20 deg/s. Faster laps win again (the trend of section 7.2), and
for the 360 drone the head's direction is worth a third: looking where people looked on the same circuit takes x1.34.
The one-drone gain is the smallest the rule accepts (its interval's top 0.996). The across-system ratios were measured
on the main winners; the refinement did not fly the systems against each other, so with full stick the one-drone
systems would stand ~5-10% nearer the swarm than 1.93 and 1.66.

The replays on the page are the refinement's trials (`hatsearch_replays --stage auto`): the finals were re-flown and
matched their stored rows, and S13's and internal_4's ways, which the refinement did not fly, were flown on the same
draws for the page.

## 8. How to run

```
python -B -m citysim.hatsearch sites                     # sites.json
python -B -m citysim.hatsearch atlas --procs 28          # atlas/ (~15 s)
python -B -m citysim.hatsearch smoke --n 6 --procs 28
python -B -m citysim.hatsearch stage screen --procs 28   # then main (writes shortlist.json), then refine (refine.json)
python -B -m citysim.hatsearch stage extra --procs 4     # the exploratory stage (atlas cover points)
python -B -m citysim.hatsearch_post --procs 4            # the post-hoc stage (faster turns)
python -B -m citysim.hatsearch_stats                     # all five stages: results.json, final.json, a console report
python -B -m citysim.hatsearch_replays                    # replay/ (each trial re-flown and checked identical)
python -B -m citysim.hatsearch_results                    # hatsearch_results.html, _bare.html + _files.json
python -B -m citysim.hatsearch one swarm wrap --site 28 --draw 0     # one trial in this process
```

Do not edit `hatsearch.py` (or anything it imports) while a stage runs: a retry round's pool re-imports it.
