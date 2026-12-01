"""The headless Unity shot list for the 360-camera video: writes <take>/shots.json for VideoShotRunner.

    python Video/sphere_instructions/shots.py D:/claude_scenic_bench/video_shots/sphere1 [--only lookaround,loop]

then record it on the bench copy (Video/README.md, "Recording headlessly"), and copy the take in with
`import_takes.py`. Every shot flies the SPHERE display (one drone's 360 camera on a sphere round the pilot) at the
MatchedToFeeds preset (a 4096 cube sent as a 6016 x 3008 stream).

The interface camera sits behind the drawn head and looks where the head does; `look` / `lookTo` turn the head (+ =
right) and `lookDownTo` tilts it, since no headset is there to look round the sphere in a recording. The landmark
views and the hat close-ups are the swarm video's (footage/README.md): neither has a drone in it.
"""
import json
import os
import sys

GOAL = [-265.2, -11.5]          # the practice goal's centre building (practice layout, building 28)
# The middle of the streets round the centre building, junction to junction (12.5 m out from its walls),
# starting at the junction west of it and going round by the south. Flown this way the centre building is on the
# left and the buildings with pedestrians on the right.
LOOP = [[-294.6, -12.1], [-284.7, -32.4], [-241.5, -28.8], [-234.5, -9.7], [-252.9, 9.3], [-283.3, 8.3]]
LOOK_OUT = 70                   # the head turned this far right, towards the buildings with pedestrians

# Interface camera positions (VideoCaptureRig): behind and above the drawn pilot's head, locked to it.
NEAR = dict(ifaceBack=0.8, ifaceUp=0.4, ifaceFov=60, ifaceLookAhead=2.0, ifaceLookDown=0.1, ifaceSmooth=0)
ARROW = dict(ifaceBack=1.7, ifaceUp=3.2, ifaceFov=55, ifaceLookAhead=1.6, ifaceLookDown=1.0, ifaceSmooth=0)  # floor arrow


def seg(kind, dur, **kw):
    d = dict(kind=kind, dur=dur, target=[], speed=1, arrive=8, face=False, stick=[], after=3, ramp=0.5,
             gimbalTo=999, path=[], untilHat=True, approach=0, turnToHat=True, lookTo=999, lookTime=1.5,
             lookDownTo=999)
    d.update(kw)
    return d


def shot(name, start, segs, alt=12, yaw=90, settle=6, ortho=25, iface=True, overhead=True, view=NEAR, gimbal=0, **kw):
    d = dict(name=name, start=start, alt=alt, yaw=yaw, settle=settle, orthoSize=ortho, headingUp=True, upYaw=0,
             follow=True, coneLength=12, overhead=overhead, iface=iface, goal=GOAL, gimbal=gimbal, front=False,
             centre=[], highlightHats=False, closeups=[], closeupDur=3, closeupDist=2.6, closeupHeight=1.75,
             closeupFov=32, hatRange=80, hideStartLine=True, look=0, ifaceHat=False, segs=segs)
    d.update(view)
    d.update(kw)
    return d


def sticks(axis, value, push=3.5, rest=1.5):
    v = [0, 0, 0, 0]
    v[axis] = value
    w = [0, 0, 0, 0]
    w[axis] = -value
    return [seg("hold", 1.0), seg("stick", push, stick=v), seg("stick", rest, stick=[0, 0, 0, 0]),
            seg("stick", push, stick=w), seg("stick", 2.0, stick=[0, 0, 0, 0])]


def flat(points):
    return [c for p in points for c in p]


EAST_UP = dict(headingUp=False, upYaw=90)


def search(name, wait, patrol=40):
    """In along the street from the start, then round the centre building looking out to the right, until the hat
    is in the pilot's view (within 30 m, in the middle 80% of the interface picture, a clear line); then stop."""
    return shot(name, [-425, 0], [seg("hold", wait),
                                  seg("goto", 30, target=[-330, -3], arrive=6, face=True),
                                  seg("goto", 15, target=LOOP[0], arrive=5, face=True),
                                  seg("patrol", patrol, path=flat(LOOP[1:] + LOOP[:1]), speed=0.7, arrive=5, face=True,
                                      after=5, turnToHat=False, lookTo=LOOK_OUT, lookTime=2.0)],
                alt=10, ortho=60, centre=GOAL, hatRange=30, ifaceHat=True, view=NEAR, **EAST_UP)


shots = [
    # the goal from above with the hat wearer ringed (the drone waits at the start): same take as the searches, so
    # the hat shown is the hat found
    shot("goalview", [-440, 0], [seg("hold", 9)], iface=False, ortho=58, centre=GOAL, highlightHats=True, settle=4),
    # hovering before the city, the pilot looking round: right, left, back, then down at the street and up again
    shot("lookaround", [-400, 0], [seg("hold", 1.5),
                                   seg("hold", 3.0, lookTo=110, lookTime=3.0),
                                   seg("hold", 4.5, lookTo=-110, lookTime=4.5),
                                   seg("hold", 3.0, lookTo=0, lookTime=3.0),
                                   seg("hold", 2.5, lookDownTo=30, lookTime=2.5),
                                   seg("hold", 1.0),
                                   seg("hold", 2.5, lookDownTo=0, lookTime=2.5),
                                   seg("hold", 1.0)],
         ortho=18, view=NEAR),
    # one lap round the centre building looking out to the right, for the tip (no stopping for the hat)
    shot("loop", LOOP[0], [seg("patrol", 45, path=flat(LOOP[1:] + LOOP[:1]), speed=0.7, arrive=5, face=True,
                               untilHat=False, lookTo=LOOK_OUT, lookTime=2.0)],
         alt=10, yaw=150, ortho=60, centre=GOAL, view=NEAR, **EAST_UP),
    # the searches, setting off every 6 s so the hat wearer is somewhere else on their walk each time
    *[search(f"search_w{w}", wait=w) for w in range(0, 48, 6)],
    # full stick straight at a building, no steering: the drone slows and slides round it
    shot("avoid", [-425, -15.6], [seg("stick", 2, stick=[0, 0, 0, 0]),
                                  seg("goto", 30, target=[-288, -15.6], arrive=6), seg("hold", 2)],
         ortho=34, centre=[-350, -8], view=NEAR),
    # the controls, one per shot, in the open before the city so nothing gets in the way (no dial: the 360 camera
    # has nothing to tilt)
    shot("ctl_forward", [-445, 0], sticks(1, 1.0), view=ARROW),
    shot("ctl_sideways", [-445, 0], sticks(0, 1.0), view=NEAR, **EAST_UP),
    shot("ctl_updown", [-445, 0], [seg("hold", 1.0), seg("stick", 5.0, stick=[0, 0, 1, 0]),
                                   seg("stick", 1.0, stick=[0, 0, 0, 0]), seg("stick", 4.0, stick=[0, 0, -1, 0]),
                                   seg("stick", 1.5, stick=[0, 0, 0, 0])], alt=8, view=NEAR),
    shot("ctl_yaw", [-445, 0], sticks(3, 1.0, push=3.0, rest=1.0), view=NEAR, **EAST_UP),
]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    chosen = [sh for sh in shots if only is None or sh["name"] in only]
    os.makedirs(out, exist_ok=True)
    cfg = dict(scene="Assets/Scenes/ScenicPracticeBlockWorld.unity", outDir=out.replace("\\", "/"),
               ffmpeg="C:/utils/ffmpeg.exe", width=1920, height=1080, fps=30, initialSettle=10, drones=1,
               displayMode="SPHERE", spherePreset="MatchedToFeeds", shots=chosen)
    with open(os.path.join(out, "shots.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(len(chosen), "shots ->", out)


if __name__ == "__main__":
    main()
