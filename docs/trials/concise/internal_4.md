# internal_4 · The block-shaped patch city

- **Excluded pilots:** none
- **City:** BlockShapedPatchCityWorld (ERKS and ALEX) and ScenicPatchCityWorld, the same city with a realistic look

The prose of the internal_4 page (`Assets/Scripts/Experiment/trials_concise.py`), in ASD-STE100 Simplified Technical
English. Do not type run results here: write a name in double braces and the builder fills in the number. The builder
also tests each claim below against the data (`trials_concise_claims.py`) and stops if one is false.

## Summary

In this series, {{n_pilots}} pilots flew {{n_runs}} runs in the block-shaped patch city. The task in each run was to
find three walkers with a hat. Each hat was at a different goal. This page puts all the runs of a condition in one
group. It does not pair the runs of a pilot.

## Reading

At the goals, the swarm used less time than the single drone ({{search.ratio}}). The 95% interval is below ×1. The
pilot bootstrap interval is also below ×1. A possible cause is the number of camera images. The swarm shows more
images. With more images, the pilot can see more of the area around a goal at one time.

Between the goals, the swarm used more time than the single drone ({{transit.ratio}}). But the 95% interval includes
×1. The data does not show a clear difference between the goals. ALXD flew only the swarm. ALXD has the two swarm
runs with the most time between the goals. In these two runs, the path of ALXD was about four times the straight line.

For the total time, the swarm used less time than the single drone ({{total.ratio}}). The 95% interval includes ×1.
The pooled data does not show a clear difference in the total time. The two parts of the time go in opposite
directions: less time at the goals and more time between the goals.

The pilots are very different. ALXD flew only the swarm, and has two of the three longest swarm runs. ALXE has two of
the three longest single-drone runs. A pooled comparison adds these pilot differences to the difference between the
conditions.

The order of the conditions was not the same for all pilots. ERKS, ALEX and ALXE flew the single drone first. YEGO and
YUYU flew the swarm first. In the condition that a pilot flew second, the pilot had more practice. ALXE flew only one
swarm run, as the last of five runs.

Four pilots flew the 360 sphere, two runs each: ERKS, ALEX, YUYU and ALXE. They flew these runs in the scenic city.
ERKS, ALEX and YUYU flew them after their other runs: ERKS {{gap.ERKS.sphere}} days later, ALEX {{gap.ALEX.sphere}} days
later and YUYU {{gap.YUYU.sphere}} days later. ALXE flew them on 1 December, after the single-drone runs and before the
swarm run. The ratio of all the swarm runs to the eight 360 sphere runs is {{sphere.total.ratio}}. The 95%
interval is above ×1, and the pilot bootstrap interval is also above ×1. With the 360 sphere, the pilots used less time
than with the swarm. For ERKS, the ratio of the swarm runs to the sphere runs is {{p.ERKS.sphere.total}}. For ALEX, it is
{{p.ALEX.sphere.total}}. For YUYU, it is {{p.YUYU.sphere.total}}. For ALXE, it is {{p.ALXE.sphere.total}}. ERKS, ALEX and
YUYU flew the sphere last, with the most practice. ALXE flew the swarm last, and also used less time with the sphere. The
spheres did not all show the same detail (Setup tab).

## Changes since internal_3

- **City:** BlockShapedPatchCityWorld replaced DiamondCityWorld. Each building is a prism that fills its block to a
  3.5 m footpath. The streets are in turned patches, so no long straight view crosses the city.
- **Goals:** A goal is one building and the buildings across the streets from it. The simulation selects new goals,
  hats and walkers at the start of each run.
- **Landmarks:** A mountain range is to the south, a lake to the north, wind turbines to the east and a TV mast to
  the west.
- **Swarm:** The spread is d_ref 2.0, and the swarm narrows to 0.85 of it in the streets. The drones slide around
  buildings, and the swarm avoids an ellipse around each building. The formation starts as a ring of ten drones.
- **Controls:** The spread dial has no effect. The yaw stick turns the pilot at 40 °/s in both conditions.
- **Display:** There is no stitching. Each feed is 1920 × 1080, and the screens are 1.3 times larger. A dim room
  with a grid floor and ceiling is behind the screens.
- **Walkers:** The walkers are 1.83 m tall, and the hats are larger and 10% darker.
- **Task:** The task time starts at a start line, 30 m in front of the start position. The recorder scores each
  push of the C2 button at that time.

## Pilots

### ERKS

ERKS flew two single-drone runs, three swarm runs and one more single-drone run on 6 November. ERKS flew the two 360
sphere runs on 25 November, in the scenic city. With the swarm, ERKS used {{p.ERKS.single.total}} of the single-drone
time. The swarm used less time at the goals ({{p.ERKS.single.search}}) and more time between the goals
({{p.ERKS.single.transit}}). In the third swarm run, the way to the last goal took {{leg.ERKS.swarm.3}}. This one part was
most of the time between the goals in that run.

### ALEX

ALEX flew two single-drone runs, then two swarm runs, on 10 November. Both swarm runs used less time than both
single-drone runs. With the swarm, ALEX used {{p.ALEX.single.total}} of the single-drone time. Most of the difference
was at the goals ({{p.ALEX.single.search}}). In the second swarm run, two drones collided, and the swarm continued with
eight drones. ALEX flew two 360 sphere runs on 30 November, in the scenic city. Every answer was correct.

### YEGO

YEGO flew two swarm runs first, then two single-drone runs, on 18 November. Both swarm runs used less time than both
single-drone runs. With the swarm, YEGO used {{p.YEGO.single.total}} of the single-drone time. Most of the difference
was at the goals ({{p.YEGO.single.search}}). In the second single-drone run, the way to the last goal took
{{leg.YEGO.single.2}}. This was more than half of the time between the goals in that run.

### ALXD

ALXD flew only the swarm, two runs, on 19 November. Each of these runs used more time than all the swarm runs of the
other pilots, except the first run of YUYU. Most of the time was between the goals, where the flown path was about four
times the straight line. In the first run, one drone fell behind the formation and hit a building. ALXD flew no
single-drone run. For this reason, this tab has no ratio for ALXD.

### ALXE

ALXE flew two single-drone runs on 23 November. Each of these runs used more time than all the single-drone runs of the
other pilots, except the first run of YUYU. More of the time was at the goals than between the goals. At the goals, the
drone often stayed in one position for a long time, with the hat out of view or far away. On 1 December, ALXE flew two
360 sphere runs, then one swarm run. Every answer of these three runs was correct. With the swarm, ALXE used
{{p.ALXE.single.total}} of the single-drone time, less time at the goals ({{p.ALXE.single.search}}) and less time
between the goals ({{p.ALXE.single.transit}}). This ratio comes from one swarm run only, and ALXE flew it last, with
the most practice.

### YUYU

YUYU flew two swarm runs first, then two single-drone runs, on 25 November. YUYU is the only pilot who used more time
with the swarm ({{p.YUYU.single.total}}). The swarm used more time at the goals ({{p.YUYU.single.search}}) and less
time between the goals ({{p.YUYU.single.transit}}). With the swarm, the median time from the first view of a hat on a
screen to the answer was {{p.YUYU.s2p.swarm}}. This is the longest of all the swarm pilots. In each condition, the
second run used about half the time of the first run. YUYU flew two 360 sphere runs on 30 November, in the scenic
city. Every answer was correct.

## Pilot by pilot

ALEX and YEGO used about half the time with the swarm. ALXE used about one third of the time with the swarm, in one
swarm run. ERKS used about the same time in the two conditions. YUYU used more time with the swarm.

At the goals, the swarm used less time for ERKS, ALEX, YEGO and ALXE, and more time for YUYU. Between the goals, the
swarm used more time for ERKS, ALEX and YEGO, and less time for YUYU and ALXE. Each pilot has only one, two or three
runs in each condition. One long part of a run can change the ratio of a pilot much.

## Learning rate

The learning rate is the change of the task time from one run to the next run. Each run had new goals, and some goals
are more difficult than others. This difference in the goals changes the time much from run to run. Against this
variation, the data does not show a clear learning rate.

In the same condition, a run used {{learn.rep.total}} of the time of the previous run. This value is the geometric mean
of {{learn.rep.total.n}} pairs of runs. The 95% interval is {{learn.rep.total.lo}} to {{learn.rep.total.hi}} (p
{{learn.rep.total.p}}). {{learn.rep.total.less}} of the {{learn.rep.total.n}} repeat runs used less time than the run
before. The other {{learn.rep.total.more}} used more time than the run before. These are the second swarm run of
ALEX and of YEGO, and the third swarm and single-drone runs of ERKS.

A model gives the same result. The model has one value for each pilot, one value for each condition and one constant
change for each run. This change is {{learn.order.total}} for each run (95% interval {{learn.order.total.lo}} to
{{learn.order.total.hi}}). The data agrees with values from {{learn.order.total.less_pct}} less time to
{{learn.order.total.more_pct}} more time for each run.

A second model looks only at the first run of each pilot. The first run used {{learn.first.total}} of the time of the
later runs (95% interval {{learn.first.total.lo}} to {{learn.first.total.hi}}). This difference is also not clear. The
time at the goals and the time between the goals give the same result: no clear learning rate. The table above gives
the values.

The pilots did not fly the conditions in the same order. For this reason, a learning rate can change the comparison of the
conditions. The first model also gives the swarm ÷ single drone ratio, with the pilot and the run order included:
{{learn.swarm.total}} (95% interval {{learn.swarm.total.lo}} to {{learn.swarm.total.hi}}). This is less than the pooled
ratio on the Results tab ({{total.ratio}}), and the interval is below ×1. The model compares the runs of each pilot, so
the one swarm run of ALXE has a large effect on this value. That run used {{p.ALXE.single.total}} of the time of the
single-drone runs of ALXE, and ALXE flew it last. The model includes the run order only as one constant change for each
run. Do not use this value as the result of the series.

## Setup notes

- **City:** ERKS and ALEX flew in BlockShapedPatchCityWorld. YEGO, ALXD, ALXE and YUYU flew in ScenicPatchCityWorld.
  ERKS, ALEX, YUYU and ALXE flew the 360 sphere in ScenicPatchCityWorld. The two scenes have the same buildings, goals and swarm
  settings. ScenicPatchCityWorld has a realistic look, and its walkers are easier to see.
- **Goals:** Each run had three goals. A goal is one building and the buildings across the streets from it. At the
  start of each run, the simulation selected new goals, new hats and new walkers with a hat.
- **Screens:** The swarm and the single drone showed their camera images on screens, 2 m from the pilot. The screens
  of ERKS were 0.3 m below eye level. For the other pilots, the screens were at eye level.
- **Wrap rule:** ERKS flew the swarm with the wrap rule off. The other pilots flew the swarm with the wrap rule Hold.
  With Hold, the swarm keeps its full spread when a building is inside the formation.
- **Neighbour shield:** Only YUYU and ALXE flew the swarm with the neighbour shield on. The shield stops a drone that closes
  too fast on a neighbour.
- **Rules of the recorder:** The rules of the recorder became less strict during the series. Look at the table above for the range
  and the look-back of each pilot. The experimenter examined each answer that the recorder refused. Each of these
  answers was the correct hat, and this page counts them as correct (overrides).
- **ALXE:** In the single-drone runs, the recorder did not receive most C2 button pushes of ALXE. The experimenter saw
  all six hats found. The answer times of these runs come from the flight data (inferred answers). In the runs of 1
  December, the recorder received the pushes and scored each one.
- **Walkers far from the drones:** A walker stops, and its body disappears, when it is far from all the drone cameras.
  The hat stays visible. This distance was 350 m until YEGO's last single-drone run, and 500 m after it.
- **360 sphere:** The sphere of ERKS used the preset MatchedToFeeds. A 4096 px cube camera goes into a 6016 × 3008
  image. The spheres of ALEX, YUYU and ALXE used the preset MatchedToScreens115. A 4096 px cube camera goes into a 3456 × 1728 image.
  At the eye, this image has about the same detail as a feed screen at scale 1.15. The sphere of ERKS has more detail than the
  spheres of the other pilots. This page puts the eight runs in one group.
- **Practice:** The pilots did their practice runs in scenes with no recorder. All the recorded runs count.

## Data notes

- The time at a goal ends at the answer for that goal. The time after the answer is time between the goals.
- Five runs had the wrong trial number. This page shows the correct number. These runs are: swarm t3 of ERKS, swarm
  t2 of YEGO and of ALXD, single drone t2 of ALXE and of YUYU.
- The data does not include false starts. These are: one of ERKS, four of YEGO, one of ALXD and two of ALXE. No false
  start reached a goal. The data also does not include one 360 sphere run of ERKS. It stopped after two goals.
- YEGO pushed the C2 button two or three times for each hat. The recorder ignores a push less than 1 s after the
  last push.
- In the single-drone runs, the recorder received only two C2 pushes of ALXE. One push was 2.5 s after the start line, outside all goal zones.
  The other push was at the cap goal, with the cap not in view. The recorder scored it as a false alarm.
- The inferred answer times of ALXE can be wrong by some seconds. At the cap goal of ALXE's second run, an earlier
  answer time is also possible. That answer time moves about 2.5 minutes from the time at that goal to the time between the goals.
  The total time does not change.
- ALXD pushed the C2 button again at a goal with an answer. The recorder logged it as a repeat, with no effect.
- The four runs of SIMI are in the archive (26 November). One swarm run of SIMI lost six drones in collisions.
  The other two runs of SIMI used a 360 sphere display that the trials will not use.
