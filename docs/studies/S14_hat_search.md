# S14 Hat Search Strategies

**Code name:** the hat-search study · **Dates:** 2026-11-24/25 (designed, built and run in one unattended session) ·
**Status:** done · **Results page:** https://claude.ai/artifact/WBqRhvfnzRxRWYKwCRDqwt (a first copy,
WxW97jT8KCDkVdDqhZFMCU, is on the other claude.ai account) ·
**Builds on:** S12 (the recognition hazard fitted to internal_4, the head traces, internal_4's own ways at a goal), S13
(the at-goal patterns it flew: one drone and the 360 drone circling the goal building, the swarm wrapping it), S11 and
the neighbour shield (the trial scene's law)

**Question.** Once a goal has been found, which way of searching it finds the hat soonest, for one drone with the
trials' camera, one drone with a 360 camera as sharp as the feeds (MatchedToFeeds) and the swarm? The user's request
(2026-11-24): only the goal surround task, on the current city, across many goals; circling the centre building,
circling the outer buildings, viewpoints that watch several buildings at once (limited by how far a hat can be
recognised), and for the swarm surrounding the centre building and anything else worth trying.

**Design.** The manual is [docs/hat_search/README.md](../hat_search/README.md).
- **Every goal the trial city can draw** (175 sites: a building and the ring of 5-8 buildings across the streets from
  it), each trial a draw of the hat (a random walker of a random ring building) and an arrival (S12's approach from a
  random direction, starting where it enters the zone). Every strategy and system of a draw meets the same hat and
  arrival.
- **S12's model**: the hat recognised at 0.57/(1+(d/26 m)^5.3) per second on a screen the pilot faces, the 360 display
  x1.06, internal_4's head traces unless the strategy says where to look; the 2-D replica with ScenicPatchCityWorld's
  law for all three systems.
- **The exact expectation over the recognition threshold** from each flight (flown on past the likely press), so the
  comparison carries no threshold noise; every hazard variant (first-sight credit, perfect attention, d50 x0.75 /
  x1.33) is scored on the same flight.
- **53 strategies** (one drone 19, the 360 drone 19, the swarm 15): circling the goal building (camera ahead or on the
  ring, three speeds), circling the ring outside, orbiting each ring building, hovering at the goal block's corners,
  mid-way along each inner street or at the vantage points a geometric atlas picks, wrapping the goal building with the
  screens panned, still, turning or stepped, at three spreads, holding at the corners, wrapping each ring building, and
  internal_4's own ways. Three more exploratory ones from the atlas (all-round cover points).
- **Stages** (`rule.json` before the screen): a screen (all strategies, 175 trials each), a main stage (the 3 best per
  system + the two references, 700 trials each, plus the winner flown lower and higher), a refinement (the winner's
  one-factor variants, 350 each). Goal sites are the units (site-cluster bootstrap). Two exploratory stages beside
  them, neither choosing anything: the atlas's all-round cover points (added before any result was read) and the
  swarm's screens turning faster than the stages fly (added after the screen showed the turn was its lever).

**Findings.** ~30,000 trials over 175 goals (manual section 7).
- **One drone: circle the goal building on its streets, fast, with the camera turned onto the ring buildings across
  the street.** 77 s from reaching the goal to the press at 0.85 stick, 0.79x the time of S13's way (the same circuit,
  camera ahead: 98 s) and 0.60x internal_4's (128 s); full stick cut it by a further 5% (0.90-1.00) in the refinement.
  Runner-up: the same lap round the ring's outside (x1.13), then hovering at the goal block's corners (x1.15).
- **360 drone: the same lap, looking at the ring buildings.** 66 s, 0.74x S13's way (the head as people moved it,
  90 s) and 0.61x SIMI's walk (107 s); full stick a further 10% (0.86-0.95). Where the head looks is worth a third on
  the same lap (x1.34 with the recorded head traces).
- **Swarm: wrap the goal building and turn the screens round the pilot steadily** (20 deg/s). 40 s, 83% within a
  minute, 0.74x S13's wrap (panned now and then, 54 s) and 0.62x internal_4's circuit (64 s). Every wrap shows the hat
  on a screen within 12-16 s and would find it in 21 s with perfect attention: the swarm is limited by where the
  pilot looks, and the turning screens bring each feed past the head (never turned: 109 s; 30-45 deg/s, exploratory,
  only 3-5% more).
- **Why**: the hat is recognised at half rate by 26 m and facades across a street are ~25 m apart, so a close pass
  beats an early sighting (the camera ahead shows the hat at 19 s, the side camera at 34 s, yet finds it 21 s later);
  laps of the inner streets revisit every ring building fastest (slower laps lose); no hover watches enough of the ring
  (two all-round points cover it at 163 of 175 goals, yet hovering there takes x1.45 the lap), except at the 30 goals
  with a ring of five, where the corner hover wins.
- **Across systems**, each flown its best way: one drone ÷ swarm 1.93 (1.83-2.05), 360 drone ÷ swarm 1.66 (1.55-1.78),
  one drone ÷ 360 drone 1.17 (1.11-1.23); robust to every hazard variant. Flying lower gains nothing; 12 m costs one
  drone x1.38.

**Limits and refinements.** The recognition rates were fitted to people flying their own ways, so a strategy that
sends the pilot's eyes somewhere specific assumes they look there; the replica is 2-D (no furniture, trees or other
pedestrians hide the hat), so flying low is an upper bound; the swarm arrives settled, not moving.

**Open decisions.** Whether to brief the trials' pilots with each system's winning strategy (it changes how internal_4's
comparison would read), and whether the retest should log the at-goal pattern each pilot flew.

**Where.** Manual [docs/hat_search/README.md](../hat_search/README.md); code `citysim/hatsearch.py`, `hatsearch_post.py`,
`hatsearch_stats.py`, `hatsearch_replays.py`, `hatsearch_results.py` (+ `.html`); rule
`experiment_results/hat_search/rule.json`; outputs `experiment_results/hat_search/`.
