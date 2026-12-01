# internal_2 · ScaledCityWorld

- **Excluded pilots:** none
- **City:** ScaledCityWorld

The prose of the internal_2 page (`Assets/Scripts/Experiment/trials_concise.py`), in ASD-STE100 Simplified Technical
English. Do not type run results here: write a name in double braces and the builder fills in the number. The builder
also tests each claim below against the data (`trials_concise_claims.py`) and stops if one is false.

## Summary

In this series, 2 pilots flew {{n_recordings}} runs in ScaledCityWorld on 23 September. Each pilot flew three runs in
each condition. The first run in each condition was practice, so {{n_runs}} runs count. AABB flew the swarm first,
and AABC flew the single drone first. The pilots said the answers, and the experimenter entered them after the run.

## Reading

For the total time, the swarm used less time than the single drone ({{total.ratio}}). The 95% interval includes ×1.
At the goals ({{search.ratio}}) and between the goals ({{transit.ratio}}), the difference was small. Both of these
intervals also include ×1. Two pilots and eight runs are not enough for a clear result.

AABB used the same time in the two conditions ({{p.AABB.single.total}}). AABC used less time with the swarm
({{p.AABC.single.total}}). AABC flew the swarm second, with more practice.

The swarm lost drones in both counted swarm runs of AABB. Each loss was a collision between two drones at the smallest
spread (d_ref 0.4). The next series added a damper against these collisions.

## Changes since internal_1

- **City:** ScaledCityWorld replaced CityWorld. Each building has a quarter of its original width and is 50 m tall.
  The streets are wide, and all the roofs are at one height.
- **Buildings:** The buildings are obstacles for the swarm now.
- **Goals:** The goal buildings are larger. An altitude limit is 50 m above the ground.
- **Swarm:** The swarm avoids each building as a cylinder. A hollow core puts more drones on the edge of the
  formation, and the gains are tuned for this city.
- **Drones:** Each drone turns at up to 75 °/s, with a heading loop.
- **Display:** The feeds are 1152 × 648, and the stitched panorama is 2160 × 810. The feeds refresh at 30 Hz.
- **Walkers:** There are three hats: a cowboy hat, a cap and a bucket hat. Each goal has a different hat.
- **Task:** In the single-drone condition, the pilot sees one feed in front. The pilot says each answer, and the
  experimenter enters the answers after the run.

## Pilots

### AABB

AABB flew three swarm runs, then three single-drone runs. The first run in each condition was practice. With the
swarm, AABB used {{p.AABB.single.total}} of the single-drone time. The swarm lost drones in both counted swarm runs,
{{lost.AABB}} drones in all.

### AABC

AABC flew three single-drone runs, then three swarm runs. The first run in each condition was practice. With the
swarm, AABC used {{p.AABC.single.total}} of the single-drone time. Both counted swarm runs used less time than both
counted single-drone runs. The swarm lost no drones in the counted runs.

## Pilot by pilot

AABB used the same time in the two conditions. AABC used less time with the swarm. Each pilot has only two counted
runs in each condition.

## Learning rate

Two pilots and eight runs give only an approximate learning rate. In the same condition, a run used
{{learn.rep.total}} of the time of the previous run (95% interval {{learn.rep.total.lo}} to {{learn.rep.total.hi}}).
The model gives {{learn.order.total}} for each run (95% interval {{learn.order.total.lo}} to
{{learn.order.total.hi}}). Neither value is clear.

With the pilot and the run order in the model, the swarm used {{learn.swarm.total}} of the single-drone time (95%
interval {{learn.swarm.total.lo}} to {{learn.swarm.total.hi}}).

## Setup notes

- **Spread:** The pilot set the spread with the dial, from d_ref 0.4 to 1.6.
- **Panorama:** The stitched panorama replaced the three front feeds when its quality was high enough.

## Data notes

- The total time ends where the experimenter stopped the recording, at the last answer.
- The answers have no times. For this reason, the time at a goal ends at the last exit from its goal zone.
- The start line comes from the drone logs.
- The causes of the drone losses come from the editor log of that day.
- The record of the panorama has gaps. The editor log shows each change, but not always its time. For three of the
  four counted swarm runs, the part of the run with the panorama can be anything from 0% to 100%.
