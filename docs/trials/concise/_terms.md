# The terms all User Trial pages share

A term with tags in [brackets] goes only on the pages of series that have all of its tags (trials_concise.shared_terms):
timed / untimed, answer / zone (how the phases end), single / swarm / sphere (the conditions flown), pushes, override,
inferred, panorama, practice, learning. Write each term in ASD-STE100.

### Run

One flight of one pilot in one condition.

### Practice run [practice]

A run that the series marks as practice. The pages show it, but it is not in the statistics.

### Swarm [swarm]

Ten drones that fly as one formation. Each drone on the edge of the formation shows its camera image on a screen
around the pilot.

### Single drone [single]

One drone with one camera. Its image is on one screen in front of the pilot.

### 360 sphere [sphere]

One drone with a 360° camera. Its image is on a sphere around the pilot. There are no other screens.

### Stitched panorama [panorama]

One wide image from the camera images of three front drones. When the panorama was on the screen, it replaced the
three front feeds.

### Goal zone

The area of a goal, plus 15 m on all sides.

### Answer [pushes]

The pilot pushes the C2 button on the remote control when a hat is on a screen. The recorder logs the time of the push.

### Override [override]

An answer that the recorder refused. The experimenter examined it and found the correct hat. The page counts it as
correct.

### Inferred answer [inferred]

An answer with no recorded button push. Its time comes from the flight data: the drone stopped at the hat and then
left the goal.

### Start line

A line 30 m in front of the start position. The task time starts when the first drone crosses this line.

### Total time [timed]

The time from the start line to the last answer, or to the end of the recording where the run has no answer times.

### Recording length [untimed]

The time from Play to the end of the recording. It is not a task time.

### Time at the goals [answer]

For each goal, the time from the entry into its goal zone to its answer. The page shows the sum for the three goals.

### Time between the goals [answer]

For each goal, the time from the previous answer to the entry into its goal zone. The first part starts at the start
line. The page shows the sum for the three goals.

### Time at the goals [zone]

For each goal, the time from the entry into its goal zone to the last exit before the next goal zone. The page shows
the sum for the three goals.

### Time between the goals [zone]

For each goal, the time from the exit from the previous goal zone to the entry into its goal zone. The first part
starts at the start line. The page shows the sum for the three goals.

### Pooled

All the runs of one condition, from all the pilots, in one group. The runs of a pilot are not paired.

### Geometric mean

The exponential of the mean of the logarithms. One very long run changes it less than it changes the mean.

### Ratio

The geometric mean of the swarm runs, divided by the geometric mean of the runs of the other condition. A ratio below
×1 shows less time with the swarm.

### 95% interval and p

The result of a Welch t test on the logarithms of the run times. Each run is one observation. If the interval does not
include ×1, the difference is clear at the 5% level. Runs of the same pilot are not independent. For this reason, the
interval can be too narrow and p can be too small.

### Pilot bootstrap interval

A second interval that uses the pilots as the units. The calculation takes 20,000 random samples of the pilots, with
replacement. Each sample includes all the runs of each pilot in it. The interval contains the middle 95% of the
ratios. The page shows this interval only when 4 or more pilots flew the two conditions.

### Box plot

The box contains the middle half of the runs. The line in the box is the median. The whiskers go to the most extreme
run that is not more than 1.5 box heights from the box. Each dot is one run.

### Learning rate [learning]

The change of the task time from one run of a pilot to the next run. A value below ×1 shows less time in the later run.

### Model [learning]

A least-squares fit to the logarithm of the run times. It has one value for each pilot and one value for each
condition. It then adds one more term: a constant change for each run, or a different time for the first run.
