# internal_1 · CityWorld, the first trials

- **Excluded pilots:** none
- **City:** CityWorld

The prose of the internal_1 page (`Assets/Scripts/Experiment/trials_concise.py`), in ASD-STE100 Simplified Technical
English. Do not type run results here: write a name in double braces and the builder fills in the number. The builder
also tests each claim below against the data (`trials_concise_claims.py`) and stops if one is false.

## Summary

In this series, 2 pilots flew {{n_recordings}} recordings in CityWorld on 6 and 7 July. The recorder did not record
the answers. For this reason, this page shows the length of each recording, not a task time. Only {{n_runs}}
recordings of ERIC reached all three goal zones, and the statistics use only these.

## Reading

This series was the first test of the task. It found problems that the next series corrected. The swarm did not see
the buildings, the drones turned at half their correct rate, and the recorder did not record the answers. For these
reasons, this series cannot compare the swarm and the single drone.

The two swarm recordings of ERIC were shorter than the two single-drone recordings ({{total.ratio}}). This is one pilot
and four recordings, and there is no statistical test.

## The starting setup

- **City:** CityWorld, the city of the Modular City Pack, with buildings of full width and different heights.
- **Buildings:** The buildings were not obstacles for the swarm. They were on the wrong layer, and the avoidance of the
  swarm did not see them.
- **Goals:** The goal zones were about half a tile from their correct positions.
- **Swarm:** Ten drones, with the spread on a dial and no hollow core. Because of a drag error, a drone turned at not
  more than about 35 °/s.
- **Display:** The ring of feeds, and a stitched panorama that the pilot set on or off from the controller.
- **Walkers:** One walker with a cowboy hat at each goal.
- **Recorder:** The first version. It recorded the drones, the head and the walkers, but not the answers. The
  experimenter timed the trials by hand. These times are not on this computer.

## Pilots

### ERIC

ERIC flew three single-drone trials, then three swarm trials. The first trial in each condition was practice. ERIC
started some swarm trials again, and each start is a separate recording. Two single-drone recordings and two swarm
recordings reached all three goal zones.

## Pilot by pilot

Only ERIC has counted recordings in both conditions. The swarm recordings used less time at the goals
({{p.ERIC.single.search}}) and between the goals ({{p.ERIC.single.transit}}).

## Learning rate

There are not enough recordings to measure a learning rate. In each condition, the second counted recording of ERIC
was longer than the first.

## Setup notes

- **ERIP:** ERIP flew one single-drone trial and one swarm trial. Both trials were practice, so ERIP has no counted
  recording. ERIP started the single-drone trial five times.
- **Answers:** The pilots said the answers. Nobody recorded them in the data.

## Data notes

- No run file has a task time. If the list of times from the trials is found, put it in the series folder as
  manual_times.csv (run;timeSec;source). It then replaces the recording lengths.
- One practice recording has the label SingleDrone, but it flew ten drones (ERIP_t1_SingleDrone_20260706_222450).
- CityWorld has no export of its buildings. For this reason, the replays show only the tiles of the city.
- The start line comes from the drone logs. Some recordings do not cross it. The recording lengths start at Play.
- The goal zones were not in their correct positions. For this reason, the times at the goals and between the goals
  are approximate.
