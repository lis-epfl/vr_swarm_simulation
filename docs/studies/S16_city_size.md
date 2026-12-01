# S16 City Size

**Code name:** the city-size study · **Dates:** 2026-11-30 (question, cuts, runs, reading), 2026-12-01 (registered,
page) · **Status:** done; the size for the next series is the user's call (640 m recommended) · **Results page:**
https://claude.ai/artifact/Cs2f6cbVThTQew6KWuZg4f · **Builds on:** S13 (the model: S12's whole task with the coverage
search, the replica with ScenicPatchCityWorld's law, every condition but the 360 drone's sharpness), S12 (the hazards
fitted to internal_4), internal_4 (the comparison), the display measurement of 2026-11-27 (the 360 drone's sharpness)

**Question.** The user's question for the next trial series (2026-11-30): in internal_4 some swarm pilots lost the way
between the goals, or revisited a goal they had found, and the swarm was fastest at the goals. Does a smaller city cut
those long swarm flights, what does it do to each system's task time and to the swarm's lead, and which size can a paper
(Science Robotics) defend on its own terms, without reference to the earlier city?

**Design.** The manual is [docs/city_size/README.md](../city_size/README.md).
- **Square cuts of the trial city's design**: every block whose centre lies within a square round the city's centre
  stays, with its streets; nothing moves or changes shape, so the blocks, the streets, the building shapes and the
  built share (14-17%) are the trial city's, and only the extent changes. Sides 730 m (the whole city), 640, 550 and
  460 m (the square root of the area, to 10 m; cuts `h300`, `h250`, `h200`); 370 m (`h165`) cannot hold BlockGoals'
  three goals and was not flown. The take-off point stays 91 m west of the district, the goals follow BlockGoals' rule
  on the cut itself.
- **S13's model and conditions**: one drone, the swarm in the streets, the swarm that wraps each goal building from the
  streets (how internal_4's swarm pilots flew), the swarm through the blocks, and the 360 drone at the preset the
  scenic scenes fly since 2026-11-27 (MatchedToScreens115, a 3456 px stream). The 360 drone's sharpness is the measured
  one (`sphere115m`: 8.6 / 8.8 px per world degree against the screens); the stream's arithmetic (`sphere115`, x1.85
  less sharp than a screen) is kept as a check.
- 100 sessions a cell in the trial city (2,400 with the check) and 40 a cell in two held-out cities of the same design
  (1,600, without the swarm through the blocks); every system meets the same goals and hats in a session. Paired
  geometric-mean ratios with a bootstrap interval; each city read alone.
- **internal_4 against the model** at 730 m, and internal_4's own runs moved to each district: each run's time between
  goals multiplied by the model's factor for its condition and size, its time at the goals kept.
- **No rule was fixed before the runs.** The size is chosen by four criteria that do not use a ratio between the
  systems: at most 20% of the goal sites met by a pilot in six trials, the next goal noticed before the previous hat in
  under half of the legs for every system, a median trial under 10 min for every system, and the farthest goal beyond
  visual line of sight. They were stated after the runs were read.

**Findings.** All from the page's data (`experiment_results/city_size/page_data.json`).
- **640 m (0.41 km², 203 buildings, 99 goal sites) is the smallest flown size that meets the criteria.** 550 m has 61
  sites (a pilot meets 30% of them) and the swarm in the streets notices the next goal early in 52% of legs; at 460 m
  27 sites and 67-80%.
- **Only the time between goals shrinks.** One drone: 99 s per goal between goals at 730 m, 68 s at 640 m, 23 s at
  460 m; at a goal 101-121 s at every size (the wrapping swarm 52-58 s). At 640 m the task is 10-22% shorter by system.
- **The swarm's lead stays.** The wrapping swarm takes x0.66-0.76 of one drone's time at 640 m over the three cities
  (x0.62-0.80 over every size and city), the swarm in the streets x0.79-0.91, the 360 drone x0.76-0.86; the wrapping
  swarm x0.80-0.90 of the 360 drone. In the trial city most of the change is from 730 to 640 m (wrap x0.76 -> x0.66)
  and the ratio is flat below it; city 2 shows the same gain (x0.80 -> x0.70), city 3 does not (x0.71 -> x0.76). So a
  smaller district keeps the lead; it is not shown to enlarge it.
- **Against internal_4 at 730 m:** one drone 587 s against the model's 550 s; the swarm 484 s against 419 s (wrap) to
  499 s (streets); at the goals swarm / one drone x0.53 against x0.55; between goals x1.30 against x0.96. The difference
  is three swarm legs over 300 s (ALXD twice, ERKS once, flown paths 5-14 times the straight line); the model has no pilot
  who loses the way, so its swarm ratio is for a pilot who does not. Moved to 640 m, internal_4's one drone goes 587 ->
  513 s and its swarm 484 -> 396 s (ratio x0.82 -> x0.77), if the lost legs shrink in proportion.
- **The 360 drone disagrees.** internal_4's 360 runs (6, from ALEX, ERKS and YUYU) took 348 s against the model's
  501 s, and the model puts the swarm faster. Every 360 run was flown last (run 5-8 of the pilot's), with the most
  practice; the next series should balance the order.
- **The stream's arithmetic is not usable for the 360 drone**: with it the drone finishes only 77-80% of sessions in
  30 min, which the headset measurement contradicts.
- **A size argument for a paper**, standalone, on the page's For the paper tab: remote vision (farthest goal a median
  571 m from take-off, buildings 50 m over a 45 m ceiling), no single view (a median street view of 250 m at 640 m),
  goals not learnable (18 of 99 sites), one battery and a short VR exposure (median trials 5.5-8.1 min; Saredakis et
  al. 2020 for nausea and disorientation after 10 min), and the result across 0.21-0.53 km² and three layouts.

**Limits and refinements.**
- The criteria were written after the runs were read (lesson 71). They use no ratio between the systems, so they do
  not favour the swarm, but a reviewer cannot check that from a pre-registration.
- The model has no pilot who loses the way (lesson 70), and the projection of internal_4 assumes the lost legs shrink
  in proportion to the district.
- The hazards come from internal_4's pilots; the 360 drone's sharpness from a stand-in eye, not the headset's.
- The street view is measured on the cut and capped at its edge; measure it again on the final scene.
- No scene at 640 m is built. The cut layouts are git-ignored (`layouts/sweep~/citysize/`) and rebuilt by `citysize
  cuts`.

**Open decisions.** The size of the next series (640 m recommended; 550 m was the other option) and building its scene;
a balanced condition order for the 360 drone.

**Where.** Manual [docs/city_size/README.md](../city_size/README.md); code `citysim/citysize.py` (the cuts, the
sessions, the tables), `citysize_replays.py`, `citysize_results.py` (+ `.html`); a one-line `f_hat` override in
`citysim/scaling.py` that no S13 condition uses; outputs `experiment_results/city_size/`; page
https://claude.ai/artifact/Cs2f6cbVThTQew6KWuZg4f (Cities and flights: the four districts at one scale, the goals of a
typical session, and that session flown by all five systems at every size, each re-flown and checked identical).
