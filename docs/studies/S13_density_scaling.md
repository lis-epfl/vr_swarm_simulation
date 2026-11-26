# S13 Density Scaling

**Code name:** the scaling study · **Dates:** 2026-11-20 (design, calibration, runs started), 2026-11-21 (runs
finished, results), 2026-11-23/24 (the extension: six more levels, further in both directions) · **Status:** done · **Results page:** https://claude.ai/artifact/CfjqgmbfF1z5vPRXkCjTAo ·
**Builds on:** S12 (the whole task, what a pilot sees fitted to internal_4, the replica in the trial city), S4/S5
(flying through the blocks and wrapping a building), S6–S11 and the neighbour shield (the trial scene's law), internal_4

**Question.** How does the time to do the trials' whole task scale with how built-up the city is, for one drone, one
drone with a 360 camera as sharp as the feeds, the swarm kept to the streets and the swarm flown straight through the
blocks (splitting round buildings and wrapping each goal building)? The user's request (2026-11-20): a plot of task
time against density for those four, with speed and visibility beside it, at higher fidelity, with density above
today's city and a few other city layouts.

**Design.** The manual is [docs/scaling_study/README.md](../scaling_study/README.md).
- **Density without moving anything**: every building of the trial city's design stays where it stands and is resized,
  so the streets, the goals, the hats and the pilots' routes are the same at every level. Four levels shrink each
  footprint about its centroid (s0.45–s0.90) and three grow it towards the kerb (w2.80–w1.50): coverage 3.5% to 25.6%,
  today's city 17.2%.
- **S12's model** (the hat recognised at 0.57/s with d50 26 m, press-credited; a crowd noticed at ~0.08/s to ~280 m;
  the replica with ScenicPatchCityWorld's law, neighbour shield on), with a **coverage search** between goals in place
  of S12's walk, so every system searches the city systematically and none is helped by a lucky walk.
- **Seven conditions**: the user's four (`single`, `sphere`, `street`, `split`), plus `wrap` (streets between goals,
  wrapping at them), `single_i4` (one drone searching a goal as internal_4's pilots did) and `sphere2k` (the 360 drone
  on today's 2K stream).
- 250 sessions a cell in the trial city (12,400), two held-out cities of the same design at 100 a cell (6,400), and two
  sensitivities (S12's walk; a hat credited at first sight). 22,800 sessions in 16 h.
- **The extension** (2026-11-23/24, the user's request): six more levels, s0.15 and s0.30 below (0.4%, 1.5%) and
  w0.75, w0.00, g1.50, g3.00 above (29% to 50%: the footpath narrowed to nothing, then each facade grown into the
  street until 12 m separate them), 150 sessions a cell in the trial city and 40 in the held-out cities (7,320), with
  each trend's slope fitted separately below, across and above the first run's range (`rule_ext.json`), and a
  tilted-gimbal check on why the swarm's time at a goal rises in the densest cities.

**Findings.**
- **The extension (0.4% to 50% built).** Below 3.5% the swarm's lead stops growing: through the blocks it takes 0.50×
  one drone's time at 0.4%, 1.5% and 3.5% alike, because a crowd is noticed at up to ~280 m and in an open city every
  system notices it that far off, so only the time at the goal separates them. Above 25.6% the lead keeps shrinking,
  more slowly: through the blocks at least 10% faster up to 33% (0.79×), level with one drone at 41% and 50% (0.97×,
  0.99×); in the streets slower than one drone from 33% and 1.23× at 50%, where it loses 1.6 drones a session and
  finishes 83%. What drives it is spotting: a crowd is noticed at a median 22 m at 50% (seen only from its own street),
  spotting is nearly all of the time between goals, and ten cameras between close facades spot it no sooner than one
  drone (219 s against 226 s a goal). The swarm's time at a goal also rises (52 → 97 s) with the goal building still wrapped; a tilted-gimbal check rules out the camera's pitch and the lost drones explain little, so its cause is open (likeliest: the ring buildings hiding their own walkers through ever narrower gaps). In the
  trial city's densest level the 360 drone catches the swarm (0.89× one drone at 50%; the swarm through the blocks 1.11×
  it), which the held-out cities do not reproduce. The held-out cities (40 sessions a cell) agree on the low end and on
  where the ratios end (through the blocks 0.90–0.93× one drone at 50%, in the streets 1.12×), but there the rise
  above 25.6% is not distinguishable from flat, so read the high end as the shrinking slowing to little or nothing.
- **As the city fills in, the swarm's lead over one drone shrinks.** Flown through the blocks it takes 0.50× one
  drone's time in the sparsest city and 0.81× in the densest; kept to the streets 0.53× and 1.02×, no lead at all. Per
  0.1 of coverage one drone's time grows ×1.02, every swarm's ×1.30–1.39.
- **Today's trial city**: through the blocks 0.70×, in the streets 0.89×, the 360 drone 0.87×.
- **The lead is lost between goals.** In a dense city the swarm notices the next goal no sooner than one drone (124 s
  against 122 s per goal at 25.6%, against 25 and 39 s at 3.5%), because its ten cameras look at walls (1.8× one
  drone's view of the pedestrian loops sparse, 1.3× dense), and it slows more among the bigger buildings (6.6 → 5.3
  m/s).
- **Wrapping and flying through the blocks keep the swarm ahead in a dense city**: wrapping holds it at ~54 s a goal
  at every density, where circling grows 54 → 94 s; through the blocks ÷ in the streets is 0.79–0.82 from today's
  density up.
- **One drone's flat curve is partly how it was flown**: the bigger buildings bring the walkers nearer its street
  circle, so its time at a goal falls 132 → 98 s. Flown internal_4's way it grows ×1.16 per 0.1, and the swarm's lead
  over that pilot still shrinks.
- **Two held-out cities agree for both swarms** (ratio slopes ×1.18–1.25 through the blocks, ×1.31–1.33 in the
  streets), and so do both sensitivities. **The 360 drone's shrinking lead does not reproduce well** (×1.04–1.05 with
  intervals touching 1 in the held-out cities, ×1.02 in both sensitivities).
- **Losses grow with density**: drone-drone loss events 0.004 → 0.128 a session in the streets, 0.004 → 0.072 through
  the blocks (replica, which S9 found undercounts Unity ~1.75×).
- **On today's 2K stream the 360 drone almost never finishes** (at most 12% of sessions in 30 minutes), as in S12.

**Limits and refinements.** The noticing and recognition rates are internal_4's, fitted in today's city and used
unchanged at every density, and so are the altitude and gimbal pitch, which internal_4's pilots set for today's streets
(the tilt check shows how much that matters in the densest cities). The coverage search is one strategy. The replica
has no altitude, so views over a dense city's roofs are not modelled. Above 25.6% the pedestrians walk in the road, and
the swarm law was tuned for today's streets. No Unity bench.

**Open decisions.** None asked of the user. A trial series in a city of another density is a different comparison,
not a replicate (manual §7.7).

**Where.** Manual [docs/scaling_study/README.md](../scaling_study/README.md); code `citysim/scaling.py`,
`citysim/scaling_stats.py`, `citysim/scaling_replays.py`, `citysim/scaling_results.py` (+ `.html`) and
`citysim/scaling_reading.py`; outputs `experiment_results/scaling_study/` (`calib/`, `main/`, `held/`, `walk/`,
`start/`, `tilt/`, `replay/`, `rule.json`, `rule_ext.json`, `results.json`, `scaling_results.html`); the tilt check is
`citysim/scaling_tilt.py`. The results page
https://claude.ai/artifact/CfjqgmbfF1z5vPRXkCjTAo (`python -B -m citysim.scaling_results`, then publish
`scaling_results_bare.html` with the files in `scaling_results_files.json`).
