# S15 Screen Width

**Code name:** the screen-width study · **Dates:** 2026-11-27 · **Status:** done; scale 1.15 in the scenes for a headset
test (2026-11-27) · **Results page:** https://claude.ai/artifact/24QJCtvhXG34QjzrGf7aeU ·
**Builds on:** internal_4's swarm runs (the recorded flights, not a simulation), S11 (the surround test), the
`OUTER_CIRCLE` screen geometry (`ScreenSpawn.UpdateOuterCircleScreen`)

**Question.** The user's request: use the internal_4 data to find the angular width of the swarm's `OUTER_CIRCLE`
screens that gives a reasonable overlap between neighbour screens at the goal, without too much overlap. The answer
also must suit an imperfect surround and transit.

**Design.** The manual is this entry; the code is `Assets/Scripts/Experiment/screen_width/`.
- **Data.** internal_4's 11 swarm runs, 5 pilots (ALEX, ALXD, ERKS, YEGO, YUYU), every 10 Hz sample with at least two
  shown screens. Each shown screen sits on the ring at its drone's yaw, so the gap between two neighbour screens is the
  gap between their drones' yaws.
- **Moments.** At the goal, the S11 surround test on the bearings of the alive drones round the goal building:
  *surrounded* when the largest bearing gap is under 180°, *partly surrounded* when it is 180°-240°; else transit.
  Surrounded is 38.6% of the swarm's time, partly surrounded 12.7%.
- **Geometry.** A screen of width W at the 2 m radius has scale s = 2.25 tan(W/2) (W = 2 atan(0.889 s / 2)). Where two
  flat screens overlap, each one is visible up to the bisector, so a visible half-angle v shows the camera angles to
  atan(tan v / tan(W/2) tan 37.2°).
- **Measures, for W from 40° to 74°.** Neighbour pairs that leave an empty part of the ring (a gap wider than W); the
  head view (±50°) with empty ring; walker-loop points (and the hat) that a shown camera sees within 80 m with a clear
  line of sight but that no visible screen part shows. The closed side only: the open side of a partly surrounded
  formation is not a pair.
- **Parallax.** Two neighbour cameras δ apart in yaw and B metres apart see the same point only beyond
  D* = (B/2) / tan(θ − δ/2), with tan θ = tan(δ/2) tan 37.2° / tan(W/2). Nearer than D*, the screens hide a strip
  B − 2y tan(θ − δ/2) wide at distance y.
- **Statistics.** Each pilot has equal weight in every curve (at least 300 samples for the gaps, 60 for the walker
  test). Pooled histograms are given beside them.

**Findings.** All from the page's data (`experiment_results/screen_width/screen_page_data.json`).
- **52°-56° wide (scale 1.1-1.2), 54° (scale 1.15) as one value.** The runs before 2026-11-26 flew 48° (scale 1.0, the
  spawn bug); the scenes held 1.3 (60°) from that date.
- **At the goal the neighbour gaps set the width.** The closed-side median gap is 42° when surrounded and 51° when
  partly surrounded, so at 54° the median pair overlaps by 12° and 3°. Neighbour drones are 11.4 m apart (median;
  10%-90% 8.8-18.4 m) and the walkers the cameras see are 24 m away (median; 15-38 m).
- **Too narrow leaves empty ring, too wide hides walkers.** Surrounded, 48° / 54° / 60°: pairs with empty ring 41% /
  29% / 19%; walker views lost 4.8% / 8.9% / 13.9%; hat views lost 3.6% / 6.3% / 11.3%. In transit, the head view
  holds empty ring 27% / 20% / 14% of the time.
- **Why the wide screens hide walkers:** with 11 m between the cameras and 24 m to the walkers, a pair that overlaps
  much puts the walkers nearer than D*, in the strip that neither visible screen part shows.

**Limits and refinements.**
- Horizontal geometry only; the screens' height and the cameras' pitch are not in the walker test.
- No gaze data in any run, so where the pilot looks is not part of it (the head view is ±50° of the head yaw).
- One series (11 runs). The width is an estimate for the headset test, not a measured preference.
- The 360 sphere preset that matches the chosen width is not built (the user's call: after the headset test).

**Open decisions.** Keep 1.15 after the headset test, or not (the user). Then the matching sphere preset.

**Where.** Code `Assets/Scripts/Experiment/screen_width/` (`screen_gaps.py`, `screen_gaps_stats.py`,
`screen_gaps_more.py`, `screen_walkers.py`, `screen_walkers_stats.py`, `screen_page_data.py`, `build.py`,
`screen_width.tpl.html`); outputs `experiment_results/screen_width/` (the `.pkl` tables are git-ignored and rebuilt by
the first five scripts); page https://claude.ai/artifact/24QJCtvhXG34QjzrGf7aeU (no Cities tab: it shows three real
moments with a top view and the screen ring instead).
