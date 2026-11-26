# internal_3 · DiamondCityWorld

- **Excluded pilots:** none
- **City:** DiamondCityWorld

The prose of the internal_3 page (`Assets/Scripts/Experiment/trials_concise.py`), in ASD-STE100 Simplified Technical
English. Do not type run results here: write a name in double braces and the builder fills in the number. The builder
also tests each claim below against the data (`trials_concise_claims.py`) and stops if one is false.

## Summary

In this series, 2 pilots flew {{n_runs}} runs in DiamondCityWorld on 1 October. Each pilot flew two runs in each
condition. BBAA flew the single drone first, and BBCC flew the swarm first. The pilots did their practice runs before,
with no recording, so all the runs count.

## Reading

For the total time, the swarm used less time than the single drone ({{total.ratio}}). The 95% interval includes ×1. At
the goals, the swarm used a little more time ({{search.ratio}}). Between the goals, it used less time
({{transit.ratio}}). Both of these intervals also include ×1.

The two pilots do not agree. BBAA used less time with the swarm ({{p.BBAA.single.total}}). BBCC used more time with the
swarm ({{p.BBCC.single.total}}). Each pilot used less time in the condition that the pilot flew second.

BBCC flew the swarm at the smallest spread (d_ref 0.4) and lost {{lost.BBCC}} drones in the two swarm runs. BBAA flew
at d_ref 1.0 and lost one pair of drones. That pair started with a drone that hit a street light pole.

With the swarm, the stitched panorama was on the screen for only {{pano.min}} to {{pano.max}} of each run.

## Changes since internal_2

- **City:** DiamondCityWorld replaced ScaledCityWorld. It has eight rows of eight tiles, with the rows staggered, and
  four parks in the shape of a diamond. The road from the start is two times longer.
- **Goals:** Each goal has trees along its edge.
- **Swarm:** Two changes were made against the collisions of internal_2. The hollow core matches the velocity of the
  swarm, and a damper pushes apart two drones that close on each other.
- **Display:** The swarm condition held 72 frames per second. The feeds are 1280 × 720, and the stitched panorama is
  2400 × 900. A feed out of the view of the pilot refreshes at 5 Hz.
- **Compass:** An arrow below the pilot shows the heading of the body.
- **Walkers:** The bucket hat and the cowboy hat are smaller. The cap did not change.
- **Task:** The pilot pushes the C2 button on the remote control for each answer. Nobody recorded if each answer was
  correct.

## Pilots

### BBAA

BBAA flew two single-drone runs, then two swarm runs. With the swarm, BBAA used {{p.BBAA.single.total}} of the
single-drone time. The swarm used less time at the goals ({{p.BBAA.single.search}}) and between the goals
({{p.BBAA.single.transit}}). Both swarm runs used less time than both single-drone runs.

### BBCC

BBCC flew two swarm runs, then two single-drone runs. With the swarm, BBCC used {{p.BBCC.single.total}} of the
single-drone time. The extra time was at the goals ({{p.BBCC.single.search}}). With the swarm, the median time from the
first view of a hat on a screen to the answer was {{p.BBCC.s2p.swarm}}. With the single drone, it was
{{p.BBCC.s2p.single}}.

## Pilot by pilot

BBAA used less time with the swarm, and BBCC used more. The two pilots agree only between the goals: the swarm used
less time there for both pilots. Each pilot has only two runs in each condition.

## Learning rate

Two pilots and eight runs give only an approximate learning rate. For the total time, no value is clear. In the same
condition, a run used {{learn.rep.total}} of the time of the previous run (95% interval {{learn.rep.total.lo}} to
{{learn.rep.total.hi}}).

One value is clear. In the model, the time at the goals changed by {{learn.order.search}} for each run (95% interval
{{learn.order.search.lo}} to {{learn.order.search.hi}}). The repeat runs do not show this clearly at the goals
({{learn.rep.search}}, 95% interval {{learn.rep.search.lo}} to {{learn.rep.search.hi}}). The model has only 4
degrees of freedom. For this reason, this result is not certain.

## Setup notes

- **Spread:** The pilot set the spread with the dial, from d_ref 0.4 to 1.6.
- **Practice:** The pilots did their practice runs before the series, with no recording.

## Data notes

- The total time ends at the last push of the C2 button.
- The editor log of that day is not in the series folder. For this reason, the losses have no recorded cause. The log
  that the experimenter read on 1 October showed that each loss was a collision between two drones.
- The start line comes from the drone logs.
- The time at a goal ends at the push that answered it.
