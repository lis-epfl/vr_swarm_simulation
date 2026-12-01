# Study registry

Every simulation study run for the swarm-vs-single-drone trials, under a permanent ID, with what it asked, what it
found, what it got wrong, and where everything is. **Start here** before analysing, citing or designing a study, and
**add an entry here** for every new one. In another chat, refer to a study by its ID and name ("see S3 City
Roaming"); this folder is where an agent finds it.

| ID | Name | Formerly | Dates | Question | Status |
|---|---|---|---|---|---|
| [S1](S1_goal_visibility.md) | **Goal Visibility** | density study (+ its capability study) | 2026-10-12 → 10-19 | What each interface sees at a goal, by goal geometry and clutter; picks the trial levels | Done; trial level L3 on hold |
| [S2](S2_hidden_goal_search.md) | **Hidden Goal Search** | search study | 2026-10-15 → 10-16 | How soon each finds a goal patch it does not know the position of | Done |
| [S3](S3_city_roaming.md) | **City Roaming** | clutter study | 2026-10-20 → 10-21 | What each sees on task-free walks across 63 Voronoi city designs, at three spreads | Done; refined re-run proposed |
| [S4](S4_split_and_surround.md) | **Split and Surround** | split study | 2026-10-27 | Can the swarm surround each block of a city of large buildings and reform quickly enough to explore it block by block, and does that pay? | Done: surrounding shows more but finds nothing sooner; Phase 3 pilot (looking down, d_ref): it looks down far more, still finds a goal more slowly |
| [S5](S5_block_shaped_surround.md) | **Block-Shaped Surround** | block-shaped study | 2026-10-28 → 10-29 | S4's question in BlockShapedCityWorld's city (buildings filling their blocks): the spread that gets round a block, footpaths, block size, street width and block layouts | Done |
| [S6](S6_patch_city_tuning.md) | **Patch City Tuning** | patch-city tuning | 2026-10-30 | The spread and the swarm and obstacle gains that let the formation surround the buildings of BlockShapedPatchCityWorld and re-form quickly as it moves through, without fragmenting; and the metrics for it | Done; applied to the scene (d_ref 2.0, `d_shield` 1.6, `d_obs` 0.16) |
| [S7](S7_building_flow.md) | **Building Flow** | the flow study | 2026-10-30 → 10-31 | Three SwarmManager switches on how the law treats buildings (slide round a building instead of stalling, route stragglers round instead of through facades, a spread that narrows in the streets): do they move the swarm through BlockShapedPatchCityWorld faster, together and still surrounding? | Done; switches off in the scenes, the slide recommended for both trial conditions |
| [S8](S8_footprint_avoidance.md) | **Footprint Avoidance** | the shape study | 2026-11-01 → 11-02 | What the law avoids each building as (the bounds circle, the smallest circle round the footprint, the footprint itself), with S7's slide: which shape gives the streets back without losing the split round a building? | Done; applied to BlockShapedPatchCityWorld (EnclosingCircle, d_obs 0.35, slide and adaptive spread on, the user's choice), Cylinder elsewhere |
| [S9](S9_street_spread.md) | **Street Spread** | the spread study | 2026-11-02 | How far should the adaptive spread narrow the swarm in the streets (0.85, 0.90, 0.95 or not at all), what do the same spreads do held fixed, and what happens at the pilot's dial ends? A short study (~70 min), a same-day follow-up on significance and timing and a settling run in Unity, no law change | Done; scene unchanged (C35a), confirmed in Unity. Narrower in the streets is faster (replica and Unity) and in Unity costs no drones (×1.07, 95% 0.62–1.86; the replica's own doubling is not its law); the adaptive spread's changes cost nothing |
| [S10](S10_ellipse_avoidance.md) | **Ellipse Avoidance** | the ellipse study | 2026-11-02 | The enclosing circle stands close to some of a building's walls and far from others: does an ellipse fitted to each footprint (`obstacleShape` Ellipse, its aspect capped) keep the swarm at a more even distance from every wall, how much street does it give back, and what does it cost? | Done; the ellipse (E15_35a: cap 1.5, the scene's law otherwise) is in BlockShapedPatchCityWorld since 2026-11-03. One drone's standoff spread across walls ×0.55 (Unity ×0.56), corridors under 6 m 376 → 57, streets +7.5% faster, no cost the rule found; Unity's contacts the one dissent |
| [S11](S11_wrap_hold.md) | **Wrap Hold** | the wrap study | 2026-11-06 → 11-08 | From ERKS's first trial (internal_4): the adaptive spread narrowed the swarm while it was still wrapped round a building. Does holding the full spread while a building lies inside the formation (`spreadWrapRule` Hold, or HoldUntilLeaving) keep it wide there, and what does that cost in the streets? | Done; Hold adopted into BlockShapedPatchCityWorld and PracticeBlockWorld 2026-11-09. The spread while wrapped 0.941 → 0.982 (Unity 0.938 → 0.979), no measured cost, but the ring round a building only ~2% wider: the building sets its size |
| [S12](S12_distributed_views.md) | **Distributed Views** | the views study | 2026-11-17 → 11-18 | The trials' whole task flown by the swarm, one drone and one drone with a 360 camera on a sphere: what do the swarm's distributed viewpoints add beyond all-round coverage, where (between goals or at them), and what should the human retest of the swarm against the sphere expect? Recognition and noticing distances fitted to internal_4 | Done. The swarm takes 0.61× the 360 drone's time (on the A1's 2K stream) and 0.75× one drone's, all of it at the goal, through the spread of its viewpoints; at the cube's resolution the 360 drone ties it (1.00), so the retest should fly the stream, which is modelled, not measured |
| [S13](S13_density_scaling.md) | **Density Scaling** | the scaling study | 2026-11-20 → 11-21, extended 11-23/24 | How does the trials' task time scale with how built-up the city is (0.4% to 49.8% of the area, every building kept in place) for one drone, a 360 drone as sharp as the feeds, the swarm kept to the streets and the swarm flown through the blocks? S12's model with a coverage search | Done. As the city fills in the swarm's lead shrinks: through the blocks 0.50× one drone's time sparse, 0.81× dense (today 0.70×); in the streets 0.53× to 1.02×, none left (today 0.89×). Lost between goals, where its cameras look at walls; wrapping and flying through the blocks keep it ahead. Two held-out cities agree for both swarms. The extension: below 3.5% the lead stops growing (0.50× flat to 0.4%); above 25.6% it shrinks more slowly until it is gone, through the blocks level with one drone at 41-50% and in the streets 1.12-1.23× slower, spotting a crowd seen only from its own street being nearly all of the time between goals |
| [S14](S14_hat_search.md) | **Hat Search Strategies** | the hat-search study | 2026-11-24 → 11-25 | Once a goal is found, which way of searching it finds the hat soonest, for one drone, a 360 drone as sharp as the feeds and the swarm? 53 strategies at all 175 goals the trial city can draw (circling the goal building or the ring, orbiting each ring building, hovering at vantage points, wrapping with the screens still, panned or turning), S12's recognition model, only the goal flown | Done. One drone and the 360 drone: circle the goal building on its streets at full stick with the camera (or head) on the ring buildings across the street (one drone 0.79x S13's way, 0.60x internal_4's; 360 drone 0.74x and 0.61x; full stick a further 5-10%). Swarm: wrap the goal building and turn the screens round the pilot at 20 deg/s (0.74x S13's wrap, 0.62x internal_4's), because attention, not coverage, limits it. A close pass beats an early sighting, and no hover watches enough of the ring |
| [S15](S15_screen_width.md) | **Screen Width** | the screen-width study | 2026-11-27 | From internal_4's recorded swarm runs (not a simulation): the angular width of the `OUTER_CIRCLE` screens that overlaps neighbour screens at the goal without much excess, with a margin for an imperfect surround and for transit | Done. 52-56 deg wide (scale 1.1-1.2), 54 deg (1.15) as one value: the closed-side median gap is 42 deg surrounded, 51 deg partly; wider screens hide the walkers in the parallax strip between cameras 11 m apart, 24 m from the walkers. Scale 1.15 in the scenes since 2026-11-27 for a headset test |
| [S16](S16_city_size.md) | **City Size** | the city-size study | 2026-11-30 → 12-01 | For the next trial series: what does a smaller city (square cuts of the trial city's design, 730 m down to 460 m) do to each system's task time and to the swarm's lead, and which size can a paper defend on its own terms? S13's model, the 360 drone at its measured sharpness, internal_4 compared and projected | Done; the size is the user's call. 640 m (0.41 km², 99 goal sites) is the smallest flown size that keeps the task a search (next goal seen early in under half of legs, a pilot meets under a fifth of the sites). Only the time between goals shrinks; the swarm's lead stays (wrap ×0.66-0.76 of one drone at 640 m over three cities). The model matches internal_4 at the goals but has no pilot who loses the way (between goals ×0.96 against ×1.30). A standalone size argument for a paper is on the page |

**[lessons.md](lessons.md)** lists every refinement these studies identified (measures that saturate, assumptions
that set effect sizes, validation gaps, engineering traps), each with the study it came from. A new study should
work through it before its design is fixed.

Pages for people (private claude.ai artifacts; open them with the Artifact tool, never by web fetch):

| | page |
|---|---|
| Hub: all studies ("Swarm Study Index") | https://claude.ai/artifact/R9BnwiqixJBNjbXkeqzJLg |
| The user trials' own index ("User Trial Index", one page per series; registry [docs/trials/](../trials/README.md)) | https://claude.ai/artifact/8Vv3kXf2Y8Hdrub1STh2he |
| S1 explorer | https://claude.ai/artifact/NLNeGtKvo5vYW11Rj563qc |
| S2 results dashboard (light rebuild, 2026-10-21) | https://claude.ai/artifact/9KcgYMcAH4RRWWSKdFbU59 |
| S3 results page | https://claude.ai/artifact/3e13hWAnvaHGyvJoADAN5J |
| S3 report (with S1's goal findings, for VoronoiCityWorld's design) | https://claude.ai/artifact/RTdZRe192eeGPoJaQ26A3s |
| S4 results page (Phases 1–3) | https://claude.ai/artifact/C1PtAjZybB7JdAkoJy2xXD (a copy published from another account on 2026-10-28, HG2M1DLjWKUdaMWzqutY5q, is not kept up to date) |
| S5 results page | https://claude.ai/artifact/PrHZmczN5CnhAvZLQTCkb9 |
| S6 results page | https://claude.ai/artifact/EXW3359CjhLNfHg6SpaBvF |
| S7 results page | https://claude.ai/artifact/UkwGfhkWqnBAqF4iuBiz9a |
| S8 results page | https://claude.ai/artifact/BSzcnGUAjtXe7w23jBBqVc |
| S9 results page | https://claude.ai/artifact/3tbJxGdDjKzmRVxqEyXmNx (version 2; the settling run's version 3 is https://claude.ai/artifact/M6fGKgM1WvMVw3mRSusMwK, on a second account until the original is republished) |
| S10 results page | https://claude.ai/artifact/QZHj23gYuV4xhfS7uwb6At (published from the second account, as S9's version 3; the hub carries its card since 2026-11-08) |
| S11 results page | https://claude.ai/artifact/658t8HQXHxpyqU6T7VX7CD |
| S12 results page | https://claude.ai/artifact/CpfcK1bowUzPQk8bEkwzEC |
| S12 proposal page (the initial tests, as reviewed) | https://claude.ai/artifact/CpzLU87XCffSTVdQDopp6j |
| S13 results page | https://claude.ai/artifact/CfjqgmbfF1z5vPRXkCjTAo |
| S14 results page | https://claude.ai/artifact/WBqRhvfnzRxRWYKwCRDqwt |
| S15 results page | https://claude.ai/artifact/24QJCtvhXG34QjzrGf7aeU |
| S16 results page | https://claude.ai/artifact/Cs2f6cbVThTQew6KWuZg4f |

Do not cite https://claude.ai/artifact/6QyLDyzucn1rN3RqauCkie ("Swarm Density Study"): it is a stale 2026-10-13 build of
S1's explorer, from the street-route results, left up because it was shared.

The S2 dashboard is **less in depth than the first one** (2026-10-16, MjEnrECiRZA1Wgx4W7EiuF), which was found gone
on 2026-10-21: it has the ratios, every condition's searches and the checks, not the city maps, search replays or
pilots' target chains ([search_study/README.md §5](../search_study/README.md#5-running-it)).

Pages are built from the repo, so a page can always be rebuilt: S1 `python -B -m citysim.explorer --bare --out <file>`,
S2 `python -B -m citysim.search_dashboard` (its data files) + `citysim/search_dashboard.html` (its page), written to
the dashboard's store as its type describes, S3 `python -B -m citysim.clutter_report --name clutter --no-figures`
(then publish `<run>/clutter_study_bare.html`), S4 `python -B -m citysim.split_replays` (the Cities tab's replays,
~10 min) and `python -B -m citysim.split_report phase1`, then publish
`experiment_results/split_study/phase1/split_phase1_bare.html` with the files `split_phase1_files.json` lists beside
it (the Cities tab fetches them), S5 `python -B -m citysim.shaped_replays` and `python -B -m citysim.shaped_report`, then publish `experiment_results/shaped_study/shaped_study_bare.html` with the files `shaped_study_files.json` lists, S6 `python -B -m citysim.swarmtune_replays` (the Cities tab's replays: five bench routes flown five ways, Unity's flights and the replica's twins, each twin checked identical to the gate) and `python -B -m citysim.swarmtune_report`, then publish `experiment_results/swarm_tune/swarm_tune_bare.html` with the files `swarm_tune_files.json` lists, S7 `python -B -m citysim.swarmflow_replays` (five bench routes flown seven ways, each twin checked identical to the gate) and `python -B -m citysim.swarmflow_report`, then publish `experiment_results/swarm_flow/swarm_flow_bare.html` with the files `swarm_flow_files.json` lists, S8 `python -B -m citysim.swarmshape_replays` (four bench routes flown seven ways, each twin checked identical to the gate) and `python -B -m citysim.swarmshape_report`, then publish `experiment_results/swarm_shape/swarm_shape_bare.html` with the files `swarm_shape_files.json` lists, S9 `python -B -m citysim.swarmspread_replays` (four bench routes flown six ways, each twin checked identical to the gate) and `python -B -m citysim.swarmspread_report`, then publish `experiment_results/swarm_spread/swarm_spread_bare.html` with the files `swarm_spread_files.json` lists (root `experiment_results/swarm_spread`), S10 `python -B -m citysim.swarmellipse_replays` (seven bench routes, every twin checked identical to the gate) and `python -B -m citysim.swarmellipse_report`, then publish `experiment_results/swarm_ellipse/swarm_ellipse_bare.html` with the files `swarm_ellipse_files.json` lists, S11 `python -B -m citysim.swarmwrap_replays` (five flights flown four ways, Unity's and the replica's twins, each twin checked identical to the gate) and `python -B -m citysim.swarmwrap_report`, then publish `experiment_results/swarm_wrap/swarm_wrap_bare.html` with the files `swarm_wrap_files.json` lists (root `experiment_results/swarm_wrap`), S12 `python -B -m citysim.views_results`, then publish `views_results_bare.html` with the files in `views_results_files.json`, S13 `python -B -m citysim.scaling_replays --run main` (the Cities tab's replays, each re-flown and checked identical to its session) and `python -B -m citysim.scaling_results`, then publish `experiment_results/scaling_study/scaling_results_bare.html` with the files `scaling_results_files.json` lists, S14 `python -B -m citysim.hatsearch_replays` (the Goals and flights tab's replays, the finals re-flown and checked identical) and `python -B -m citysim.hatsearch_results`, then publish `experiment_results/hat_search/hatsearch_results_bare.html` with the files `hatsearch_results_files.json` lists, S15 `python -B screen_width/build.py` (the data from `screen_width/screen_page_data.py`, which reads the tables the other `screen_width/` scripts write), then publish `experiment_results/screen_width/screen_width.html`, S16 `python -B -m citysim.citysize_replays` (the Cities and flights tab's replays, each re-flown and checked identical to its session) and `python -B -m citysim.citysize_results`, then publish `experiment_results/city_size/citysize_results_bare.html` with the files `citysize_results_files.json` lists (root `experiment_results/city_size`), the hub from `docs/studies/hub.html` as it stands.

## Names in code

The code, specs and output folders keep the names the studies had when they ran, so nothing that reads them broke:

| ID | Manual | Code | Spec | Outputs |
|---|---|---|---|---|
| S1 | [docs/density_study/](../density_study/README.md) (+ [protocol.md](../density_study/protocol.md)) | `citysim/vissim.py` tiers, `capability.py`, `transit.py`, `passby.py`, `explorer.py` | `specs/tierB*.json`, `capability.json` | `experiment_results/density_study/` |
| S2 | [docs/search_study/](../search_study/README.md) | `citysim/search.py`, `pilots.py`, `pilotfit.py`, `search_dashboard.py` (+ `.html`) | `specs/search.json` | `experiment_results/search_study/` |
| S3 | [docs/clutter_study/](../clutter_study/README.md) | `citysim/clutter.py`, `clutter_stats.py`, `clutter_report.py` | `specs/clutter.json` | `experiment_results/clutter_study/clutter/` |
| S4 | [docs/split_study/](../split_study/README.md) | `citysim/blockcity.py`, `polyfoot.py`, `streetnet.py`, `split_probe.py`, `split_tables.py`, `split_bench.py`, `split.py`, `split_stats.py`, `correspondence.py`, `split_replays.py`, `split_report.py` (+ `.html`); the replays' `playback.py` and `replay_view.js` are shared | `specs/split.json` (Phase 1's settings are command-line, recorded per run) | `experiment_results/split_study/` |
| S5 | [docs/shaped_study/](../shaped_study/README.md) | `citysim/shaped.py`, `shaped_replays.py`, `shaped_report.py` (+ `.html`); S4's `lookdown.py`, `lookdown_search.py` and `split_replays`' workers fly its designs | none: the designs and rules are in `shaped.py`, recorded per run | `experiment_results/shaped_study/` |
| S6 | [docs/swarm_tune/](../swarm_tune/README.md) | `citysim/swarmtune.py`, `swarmtune_replays.py`, `swarmtune_report.py` (+ `.html`) | `experiment_results/swarm_tune/rule.json` (the rule), a candidates file beside each run | `experiment_results/swarm_tune/` |
| S7 | [docs/swarm_flow/](../swarm_flow/README.md) | `citysim/swarmflow.py`, `swarmflow_replays.py`, `swarmflow_report.py` (+ `.html`); in Unity `OlfatiSaber.cs`, `SwarmPlaneController.cs`, `SwarmAlgorithm.cs`, `SwarmManager.cs`; the replica's `slide_round`, `route_round`, `spread_target` | `experiment_results/swarm_flow/rule.json` (the rule), a candidates file beside each run | `experiment_results/swarm_flow/` |
| S8 | [docs/swarm_shape/](../swarm_shape/README.md) | `citysim/swarmshape.py`, `swarmshape_replays.py`, `swarmshape_report.py` (+ `.html`); in Unity `ObstacleFootprint.cs`, `OlfatiSaber.cs`, `SwarmPlaneController.cs`, `SwarmManager.cs`; the replica's `enclosing_circle`, `aim_circle`, the obstacle branches | `experiment_results/swarm_shape/rule.json` (the rule), a candidates file beside each run | `experiment_results/swarm_shape/` |
| S9 | [docs/swarm_spread/](../swarm_spread/README.md) | `citysim/swarmspread.py` (S8's harness, `SpreadEventLog`, `ShadowLog`, exact loss statistics), `swarmspread_temporal.py` (the timing test), `swarmspread_settle.py` (the settling run's rule and verdict), `swarmspread_replays.py`, `swarmspread_report.py` (+ `.html`); no Unity code | `experiment_results/swarm_spread/rule.json` (the rule), `run_cands.json`, `run2_cands.json`, `bench_cands.json`, `bench2_cands.json`, `bench3_cands.json`, `settle_rule.json` (the settling run's rule) | `experiment_results/swarm_spread/` |
| S10 | [docs/swarm_ellipse/](../swarm_ellipse/README.md) | `citysim/swarmellipse.py` (S8's harness, the geometry `gaps`, the one-drone `along` probes, the angled run-ins), `tests/test_swarmellipse.py`; the replica's `mvee_axis`, `ellipse_fit`, `PolyCity.ellipses`, `ell_frame`, `ell_rules` and the ellipse branches of the S7 rules; in Unity `SwarmManager.cs` (`Ellipse`, `ellipseMaxAspect`), the rest after the screen | `experiment_results/swarm_ellipse/rule.json` (the rule, written before the confirmation), `screen_cands.json`, `screen12_cands.json`, `probe_cands.json` | `experiment_results/swarm_ellipse/` |
| S11 | [docs/swarm_wrap/](../swarm_wrap/README.md) | `citysim/swarmwrap.py` (S8's harness, the `search` flight, `WrapLog`, the wrap measures and the rule), `swarmwrap_calib.py`, `swarmwrap_bench.py` (plan, gate, `losses`), `swarmwrap_replays.py`, `swarmwrap_report.py` (+ `.html`), `tests/test_swarmwrap.py`; the replica's `inside_formation`, `wrap_holds`, `spread_target`; in Unity `SwarmManager.cs` (`SpreadWrapRule`), `SwarmPlaneController.cs` (`WrapHolds`, `InsideFormation`), the bench's `spread` column | `experiment_results/swarm_wrap/rule.json` (the rule, written before the confirmation), `screen_cands.json`, `confirm_cands.json` | `experiment_results/swarm_wrap/` |
| S12 | [docs/views_study/](../views_study/README.md) | `citysim/views_human.py`, `views.py`, `views_figs.py`, `views_report.py` (+ `.html`), `views_bench.py`, `views_replays.py`, `views_results.py` (+ `.html`), `views_reading.py` | `experiment_results/views_study/rule.json` (the rule, written before the main run) | `experiment_results/views_study/` |
| S13 | [docs/scaling_study/](../scaling_study/README.md) | `citysim/scaling.py` (levels, coverage search, conditions, sessions), `scaling_stats.py`, `scaling_replays.py`, `scaling_results.py` (+ `.html`), `scaling_reading.py`, `scaling_tilt.py` | `experiment_results/scaling_study/rule.json` (the rule, written before the main run) and `rule_ext.json` (the extension's) | `experiment_results/scaling_study/` |
| S14 | [docs/hat_search/](../hat_search/README.md) | `citysim/hatsearch.py` (sites, draws, the vantage atlas, the strategies, one trial, the stages), `hatsearch_post.py` (the post-hoc stage), `hatsearch_stats.py`, `hatsearch_replays.py`, `hatsearch_results.py` (+ `.html`) | `experiment_results/hat_search/rule.json` (the rule, written before the screen) | `experiment_results/hat_search/` |
| S15 | this entry ([S15_screen_width.md](S15_screen_width.md)) | `Assets/Scripts/Experiment/screen_width/`: `screen_gaps.py`, `screen_gaps_stats.py`, `screen_gaps_more.py`, `screen_walkers.py`, `screen_walkers_stats.py`, `screen_page_data.py`, `build.py` (+ `screen_width.tpl.html`) | none: the widths and the surround test are in the scripts | `experiment_results/screen_width/` |
| S16 | [docs/city_size/](../city_size/README.md) | `citysim/citysize.py` (the cuts, the sessions on them, the tables), `citysize_replays.py`, `citysize_results.py` (+ `.html`); a one-line `f_hat` override in `citysim/scaling.py` | none: no rule was fixed before the runs (lesson 71); the criteria are in `citysize_results.reading` | `experiment_results/city_size/` |

All Python runs in the `stitching` env from `Assets/Scripts/Experiment` (`python -B -m citysim.vissim <command>`).

## Starting a new study (S4 onwards)

1. Read [lessons.md](lessons.md) and the entries of the studies it builds on; say in the design which lessons apply
   and how each is handled.
2. Take the next ID. Copy the template below to `docs/studies/S<n>_<slug>.md` and add a row to the table above.
3. Keep its manual (how to run, every measure, every decision) in `docs/<code_name>/README.md` as S1–S3 do, and its
   outputs in `experiment_results/<code_name>/`. The registry entry is the summary; the manual is the detail.
4. **Give its page a Cities tab and a key to its codes** (lessons 30–31, a standing requirement). The cities: every
   design at one scale, any city whole, one block or goal annotated with what the codes mean. The flights: replays of
   representative flights of every condition, plus Unity's where the bench flew them, each re-flown from its job with
   `citysim.playback`'s tape and checked identical to the run. They are played by `citysim/replay_view.js`, which the
   page inlines. Choose the flights in the design. S4's `split_replays.py` and `split_report`'s Cities and Terms tabs
   are the worked example.
   **Open the page on the study's purpose and its answer** (lesson 36): the masthead says what it tests for the
   human trials and answers in three lines, the first tab argues the answer in a few charts against the comparison
   the trials care about (swarm against one drone), and the detail tabs sit behind one "All results" tab. S4's
   Answer tab (`split_report.answer_data`) is the worked example.
5. **Put a link back to the hub at the top of its page** (the user's requirement, 2026-10-28): every study page
   opens with `← Swarm Study Index` above its eyebrow (the `.back` link in `split_report.html`'s masthead; `.s2-back`
   in the S2 dashboard; a first-line link in the S3 report doc).
6. When it finishes, fill in Findings and Refinements, add any new lesson to lessons.md with the study's ID, and
   update the hub page (`docs/studies/hub.html`, republished to the hub URL above).

```markdown
# S<n> <Name>

**Formerly / code name:** … · **Dates:** … · **Status:** … · **Builds on:** S…

**Question.** One or two sentences.

**Design.** Cities, conditions, pilots, measures, statistics, run size.

**Findings.** The answers, with numbers and their uncertainty.

**Limits and refinements.** What it cannot tell; what the next study should do differently (also in lessons.md).

**Open decisions.** Anything waiting on the experimenter.

**Where.** Manual, code, spec, outputs, pages (with their Cities tab: the cities and the replayed flights).
```
