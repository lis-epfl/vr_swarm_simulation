# Footage for the 360-camera instruction video

Unity recordings go here, under the names `script.yaml` uses (`<shot>_overhead.mp4`, `<shot>_interface.mp4`,
`<shot>_log.csv` and so on). The files are git-ignored; the takes stay in `D:\claude_scenic_bench\video_shots\sphere<N>`.

Recorded headlessly in **ScenicPracticeBlockWorld** with the SPHERE display at the **MatchedToFeeds** preset (one drone,
a 4096 cube sent as a 6016 x 3008 stream) by `VideoShotRunner` ([Video/README.md](../../README.md)):
`python Video/sphere_instructions/shots.py <take>` writes the shot list, and
`python Video/sphere_instructions/import_takes.py <take>` copies the take in, with the swarm video's drone-free clips
beside it. The overhead camera draws a green disc round the drone (the 360 camera sees all round); the interface
camera sits behind the drawn head and turns with it (`look`, `lookTo`, `lookDownTo` in the shot list).

| shot | cameras | what | used by |
|---|---|---|---|
| `goalview` | overhead (held over the goal) | the goal and its ring, the hat wearer ringed in yellow | goal_hat |
| `lookaround` | interface, overhead | hovering before the city, the head turning right, left, back, then down and up | interface |
| `loop` | overhead (held over the goal, east up), interface | one lap round the centre building, the head turned right towards the pedestrians | circle_tip |
| `search_w<N>` | overhead (east up), interface | from the start, round the centre building looking right, until the hat is in the pilot's view; then stop | search_fly, search_find |
| `avoid` | overhead, interface | full stick straight at a building, no steering | avoidance |
| `ctl_forward` | interface (high, sees the floor arrow), overhead | the right stick up and down | ctl_forward |
| `ctl_sideways` | overhead (east up), interface | the right stick left and right | ctl_sideways |
| `ctl_updown`, `ctl_yaw` | interface (+ overhead east up for yaw) | the left stick | ctl_updown, ctl_yaw |
| `landmarks_views`, `hats_closeup` | still cameras | **the swarm video's** (no drone in them), copied by `import_takes.py` | landmarks, hats |

`events.txt` says when each search saw the hat; `search_w<N>_interface_hat.csv` is where the hat is in the interface
camera's picture of the sphere, frame by frame. A new take moves the times marked "take" in `script.yaml`.
