# User trial registry

Every series of user trials (pilots in the headset, the city search task, the swarm against one drone), with one
results page each and an index of them, the **User Trial Index**. The simulation studies that shaped each series are
in [docs/studies/](../studies/README.md); the Swarm Study Index links here.

| Series | Dates | Pilots | City | What it was |
|---|---|---|---|---|
| [internal_1](internal_1.md) | 2026-07-06 → 07-07 | ERIC, ERIP | CityWorld | The first trials: no answers recorded (times taken by hand, not on this machine), the buildings invisible to the swarm's avoidance |
| [internal_2](internal_2.md) | 2026-09-23 | AABB, AABC | ScaledCityWorld | Answers entered afterwards; swarm collisions at the tightest spread |
| [internal_3](internal_3.md) | 2026-10-01 | BBAA, BBCC | DiamondCityWorld | RC presses (outcomes not keyed); the core and damper fix |
| [internal_4](internal_4.md) | 2026-11-06, 11-10, 11-16, 11-18, 11-19, 11-23, 11-25 | ERKS, ALEX, SIMI, YEGO, ALXD, ALXE, YUYU | BlockShapedPatchCityWorld (SIMI, YEGO, ALXD, ALXE, YUYU, ERKS's sphere: ScenicPatchCityWorld) | Presses scored on the spot, the start line, no stitching, S6–S11's swarm law; SIMI and ERKS flew the swarm against the 360 sphere |

The page addresses are [pages.json](pages.json) (`index` and one per series): private claude.ai artifacts; open them
with the Artifact tool, never by web fetch, and update them by their address so the links keep working.

## How a page is made

`Assets/Scripts/Experiment/trials_report.py` (the `stitching` env), from `Assets/Scripts/Experiment`:

    python -B trials_report.py all                 # every series below, then the index (~5 min)
    python -B trials_report.py page internal_4     # one series: analysis, tables, replays, page
    python -B trials_report.py render internal_4   # the page again from its data.json (template or prose changed)
    python -B trials_report.py index               # the index, from the series' data.json

Each writes `experiment_results/trials/<series>/`: `<series>.html` (everything inlined, to open as a file),
`<series>_bare.html` (what the artifact is published from), `<series>_files.json` (the replay files to publish beside
it, under `replay/`), `data.json` (everything the page shows) and `tables/` (runs, legs, goals, crashes as the page
counts them). The index is `experiment_results/trials/trials_index_bare.html`, with no files beside it.

- **The numbers are analyse.py's,** run in memory on the series folder in the experiment folder (its test.json: the
  practice list, the city, the identify range, the overrides), with one change: **every run is timed from the start
  line** (`--start line`: the recorder's crossing where it exists, the same crossing derived from the drone logs
  before 26 October 2026), so every series is on one clock. internal_2's and internal_3's times are therefore ~25 s
  shorter than their own `results/` tables, which were made from Play.
- **The comparison** is per pilot: the ratio of the geometric means of the swarm's and the single drone's runs, pooled
  as the geometric mean over the pilots, with two tests (2026-11-20, as the pilots grew in number):
  - a permutation p, the conditions relabelled within each pilot: about *these* pilots, against their own run-to-run
    variation. With two pilots and two runs each there are 36 relabellings, so p cannot go below 0.056; the page says
    so. Exact up to two million relabellings (about eight pilots of 2 + 2 runs), then 200,000 drawn at random.
  - a t test on the pilots' log ratios, each pilot one observation, with the pooled ratio's 95% interval: about pilots
    *in general*. It is the one more pilots settle, and with three pilots it can disagree with the first (internal_4's
    total time: 0.033 against 0.17).

  Each of the three times also has a box plot over the pilots who flew both, before the pilot-by-pilot charts, with
  each pilot's typical run in the two conditions joined; a pilot who flew one condition only is drawn beside the boxes,
  hollow, in neither box nor test.
- **The phases** (at a goal, between goals) are compared over runs that reached every goal; practice runs are drawn
  hollow and counted in nothing.
- **The prose is the series' `.md` here**, read by fixed headings: `## Summary` (the lead), `## Changes since …` (or
  `## The starting setup`) with a `###` per area and bullets `- **Lead:** text (`commit`)`, `## Within the series`,
  `## Setup` (a table), `## Notable` (`### <card>: <title>` and its caption; `setups`, `legs`, `panorama`, `restarts`
  add a card, `identify`, `smoothness`, `losses` caption a card every page has), `## Reading` (its first paragraph is
  the masthead's "My reading") and `## Data notes`. Keep run results out of the prose: the page computes them, and a
  number typed here goes stale the first time a definition changes.
- **The replays** are the recorded runs (`_drones.csv` every 0.2 s, the feeds shown from `citysim.replay.shown_mask`,
  the goals, the presses and the start line as the flight's `marks`), played by `citysim/replay_view.js`. A tile
  city's map is its `city_obstacles_<scene>.json` with the run's goal patches swapped in; CityWorld has no export, so
  internal_1's maps draw only the tile grid.

## Publishing

Publish each series' `<series>_bare.html` with the files its `<series>_files.json` lists (published path → source),
then the index's bare page. On a first publish put the new address in `pages.json` and run `render` for every series
and `index` again, then republish them, so the masthead links and the index cards point at the pages.

## The published pages (since 2026-11-26)

Every series page and the index are now built by `trials_concise.py` (the user's request, 2026-11-26), and they replace
the older-style pages at the addresses in `pages.json`. A page pools every run of a condition, with no pairing by pilot,
and has a Pilots tab with each pilot's runs and the learning rate. All its text is in ASD-STE100 Simplified Technical
English. The steps:

1. `python -B trials_report.py page <series>` for any series whose runs changed. It writes the analysis
   (`experiment_results/trials/<series>/data.json`, the tables and the replay files), and a local page in the older
   style that is not published.
2. `python -B trials_concise.py all` (or `page <series>`, then `index`). It writes
   `experiment_results/trials/<series>_concise/` and `experiment_results/trials/index_concise/`.
3. Publish `<series>_concise_bare.html` with the files in `<series>_concise_files.json` (published path → source), and
   `index_concise/trials_index_bare.html`, to the addresses in `pages.json`. Publish with the repo as the working
   directory, because the sources are relative to it.

The prose is `docs/trials/concise/<series>.md` (its own folder, so trials_report's series glob does not read it), the
shared terms `_terms.md` (a term's [tags] decide which pages get it), and the index's `index.md`. The numbers are
`{{placeholders}}` the builder fills. Every claim the prose makes about the data is a test in
`trials_concise_claims.py`: a build whose data no longer supports a sentence stops and names it. The builder also flags
sentences over 25 words, words that STE does not approve, and "-ing" forms. A new series needs its prose and its claims
before its page builds.

The pages of internal_1 to internal_3 moved to this account on 2026-11-26; their older pages are on the other account.
The first concise internal_4 page, a separate page, was deleted on 2026-11-26: the internal_4 address is the only one.

## Adding a series

1. Group its runs (`python analyse.py group internal_N ...`, see CLAUDE.md "Analysing experiment runs") and check its
   test.json: practice, city, range, overrides.
2. Write `docs/trials/internal_N.md` from the commits since the series before (`git log` between their dates; only what
   a pilot would meet) and from what the runs' own files say (`_session.json`, `_swarm.json`).
3. `python -B trials_report.py page internal_N`, read the page, write `## Reading` from what it shows, `render`, then
   `index`, and publish both (the series before's page gets a link to the new one on its next `render`).
4. Add the row above, the address to `pages.json`, and a line to the series' memory note.
