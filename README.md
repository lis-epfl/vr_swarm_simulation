# VR Swarm Simulation

This Unity project is a drone simulator for virtual reality (VR).
A pilot flies a swarm of drones, or one drone, through a city.
Each drone has a camera. The headset shows the camera images on screens around the pilot.

We use the project for research on swarm interfaces. The main task is a visual search:
the pilot finds goals in the city and identifies a person with a special hat.
The project compares three conditions:

- **Swarm**: 10 drones. Each drone shows its camera image on a screen around the pilot.
- **Single Drone** (`SingleDrone` in the file names): 1 drone with one camera screen.
- **360 Drone** (`SingleSphere` in the file names): 1 drone with a 360° camera. The image is on a sphere around
  the pilot.

The project also contains:

- The swarm flight control (Olfati-Saber flocking, obstacle avoidance).
- An experiment recorder that writes each run to files.
- Python tools to analyse runs and to simulate studies (`Assets/Scripts/Experiment`).
- An optional Python image-stitching pipeline (`Assets/Scripts/ImageStitching`).
- A scene for real DJI drones (`DJIScene`).

For more data, read [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md).

## Main scenes

All main scenes are in `Assets/Scenes`. Old scenes are in `Assets/Scenes/_Archive`.

| Scene | Use |
|---|---|
| `ScenicPatchCityWorld` | The trial scene. A realistic city with goals and pedestrians. |
| `ScenicPracticeBlockWorld` | The practice scene. A small city with one goal and examples of each hat. |
| `BlockShapedPatchCityWorld` | The source of the two scenic scenes, with a simple look. The tools and studies use it. Do not use it for trials. |
| `DJIScene` | Real drones. It shows the feeds from the DJI_Swarm repository. It has no simulated drones. |
| `NBackExperiment`, `RingChallenge` | Other research tasks. |

> **NOTE:** The scenic scenes are generated from `BlockShapedPatchCityWorld`.
> Do not edit them by hand. A rebuild removes hand edits.

## Getting started

### 1. Equipment

- A Windows 10 or 11 computer.
- Unity **2022.3.59f1**.
- Optional: a Meta Quest Pro headset, a Link cable and the
  [Meta Horizon Link app](https://www.meta.com/quest/setup/).
  You can test on the computer screen without a headset.
  For the full VR experience, you must use a headset.
- Optional: a DJI RC Pro controller. If you do not have it, use the keyboard.

### 2. Install

1. Clone this repository.
2. If you use the RC, clone the `DJI_Swarm` repository into the same parent folder.
   If you use the keyboard, skip this step.
   ```
   <parent>/vr_swarm_simulation
   <parent>/DJI_Swarm
   ```
3. Open Unity Hub. Add the `vr_swarm_simulation` folder. Open it with Unity 2022.3.59f1.
4. Wait until the first import is complete. This can take a long time.

### 3. Add the Unity packages

Unity installs the packages in `Packages/manifest.json` automatically (for example the Meta XR SDK 67).

The main scenes `ScenicPatchCityWorld`, `ScenicPracticeBlockWorld`, `BlockShapedPatchCityWorld` and `DJIScene`
need no Asset Store pack.
Their street furniture, trees and road textures are the street kit in `Assets/StreetKit`. The street kit is in git.

If Unity asks to import the **TMP Essential Resources**, push **Import**.
You can also do this in **Window > TextMeshPro > Import TMP Essential Resources**.
The signs in the practice scene use them.

> **NOTE:** During the first import, the Console shows "Missing Nested Prefab" messages for prefabs in `Assets/Prefabs/ScaledCity`.
> These prefabs belong to the archived scenes. The main scenes do not use them. Ignore the messages.

#### Optional Asset Store packs

Some other scenes use Asset Store packs. These packs are not in git, because of their licences.
Import a pack only if you use a scene that needs it.

   | Pack (name in the Asset Store) | Import folder | Price | Necessary for |
   |---|---|---|---|
   | [City Pack - Modular and Tileable](https://assetstore.unity.com/packages/3d/environments/city-pack-modular-and-tileable-83163) (Mindravel Interactive) | `Assets/Modular City Pack` | Not free | The city scenes in `Assets/Scenes/_Archive`. The tools that build a city scene from an archived scene. |
   | [AQUAS Lite - Built-In Render Pipeline](https://assetstore.unity.com/packages/vfx/shaders/aquas-lite-built-in-render-pipeline-53519) (Dogmatic) | `Assets/AQUAS-Lite` | Free | The water in `RingChallenge`. |

1. Open the link in the table. Sign in with the Unity account that you use in Unity Hub.
   Buy the pack if it is not free. Push **Add to My Assets**. Do this step only one time for each account.
2. In Unity, open **Window > Package Manager > My Assets**. If the pack does not show, push **Refresh**.
3. Select the pack. Push **Download**, then **Import**.
4. Keep the default import folder (`Assets/Modular City Pack`, `Assets/AQUAS-Lite`).
   If you move it, the references in the scenes can break.

> **CAUTION:** Import the Modular City Pack before you open a scene in `Assets/Scenes/_Archive`.
> If it is missing, the scene shows missing prefabs. Do not save the scene in this condition.

Other folders in `.gitignore` (`TobiiPro`, `GVOZDY`, `Asphalt_materials`, `TerrainTexturesPackFree`)
are used only by archived scenes or by optional eye-tracking prefabs. The main scenes do not need them.

#### The street kit

`Assets/StreetKit` contains the street furniture, the trees, the road textures and the sky reflection of the main city scenes.
Scripts make all of it, and the results are in git. You do not have to run the scripts.
To change the kit, read [Assets/StreetKit/Source~/README.md](Assets/StreetKit/Source~/README.md).

### 4. Connect the headset (optional)

Skip this section if you test on the computer screen.

1. Start the Meta Horizon Link app on the computer.
2. Connect the headset to the computer with the Link cable.
3. In the headset, start Quest Link.

### 5. Start the RC (optional)

Skip this section if you use the keyboard.

1. Connect the RC to the computer with an Ethernet cable.
2. Turn on the RC. Open the **LIS_CONTROLLER** app on the RC.
   For the first setup of the RC, read `DJI_Swarm/rc-joystick/README.md`.
3. Open PowerShell in the project folder.
4. Run this command:
   ```powershell
   .\launch_sim_scripts.ps1
   ```
   The script starts the RC bridge. It also sets Oculus ASW to off.
5. If the bridge shows "searching" for a long time, give the RC IP address:
   ```powershell
   .\launch_sim_scripts.ps1 -RcIP 192.168.100.50
   ```

### 6. Prepare the scene

1. In the Project window, go to `Assets/Scenes`.
2. Open `ScenicPracticeBlockWorld` (practice) or `ScenicPatchCityWorld` (trial).
3. Select the `experimentManager` object. It is at the top of the Hierarchy.
4. Set these fields:
   - **Participant Id**: four letters, for example `ABCD`.
   - **Trial Number**.
   - **Condition**: `Swarm`, `Single Drone` or `360 Drone`.
5. Make sure that the inspector shows the correct file name and drone count.

The condition sets the drone count and the display mode on the `gameManager` object.
Do not set them on `gameManager`.

> **NOTE:** If you forget to change the trial number, the recorder still records the run.
> The inspector shows a note. Correct the number afterwards.

> **NOTE:** The practice scene records nothing. Only the condition has an effect there.

#### A scene without the `experimentManager` object

To add the object, open the scene. Select **Tools > Swarm > Add experiment manager to open scene**. Save the scene.

If you do not add it, set the values on the `gameManager` object:

- In `ExperimentRecorder`: **Participant Id**, **Trial Number** and **Condition**.
- In `swarmSpawn`: **Circle Drone Count**. Use 10 for `Swarm` and 1 for the other conditions.
- In `InterfaceManager`: **Display Mode**. Use `SPHERE` for `360 Drone` and `SCREENS` for the other conditions.

> **CAUTION:** Make sure that the condition, the drone count and the display mode agree.
> If they do not agree, the recorder shows an error and marks the run.

### 7. Fly

1. In the Game view, set **Play Maximized**.
2. If you use the headset, put it on.
3. Push **Play**.
4. Fly the first drone across the start line. The task clock starts at the start line.
5. Find each goal. When you see the target hat, push **C2** on the RC.
6. The session stops when all goals are found. To stop it before, push **Backspace**.

The recorder writes the results to this folder:
`%USERPROFILE%\AppData\LocalLow\UAVS@BERKELEY\DroneSim\experiment`

### 8. Controls

The RC uses stick mode 2.

| Action | RC | Keyboard |
|---|---|---|
| Fly forward / back | Right stick up / down | I / K |
| Fly left / right | Right stick left / right | J / L |
| Climb / descend | Left stick up / down | Up arrow / Down arrow |
| Turn left / right (yaw) | Left stick left / right | Left arrow / Right arrow |
| Spread of the swarm | Right dial | A / D |
| Camera pitch | Left dial | - |
| Identify the hat | C2 button | - |
| Score the last press (experimenter) | - | 1 correct, 2 incorrect, 3 skip |
| Stop the session | - | Backspace |

> **NOTE:** In the scenic scenes, the swarm sets its own spread. The right dial has no effect there.
> The camera pitch does not change until you turn the left dial.

### 9. Image stitching (optional)

The scenic scenes do not use stitching. Do these steps only for a scene that stitches.

1. Install Miniconda. Make a conda environment with the name `stitching` (Python with PyTorch and CUDA).
2. Download StabStitch2 into `Assets/Scripts/ImageStitching/StabStitch2_main`, with its model files.
3. In `StabStitch2_main/Codes`, apply the project patch:
   ```powershell
   git apply <repo>/Assets/Scripts/ImageStitching/tools/stabstitch2_perf.patch
   ```
4. Start the scripts with the stitcher:
   ```powershell
   .\launch_sim_scripts.ps1 -Stitcher
   ```

### 10. Analyse the results

Use [Assets/Scripts/Experiment/analyse.py](Assets/Scripts/Experiment/analyse.py) in the `stitching` environment.
Start with `python analyse.py status`. The process is in [CLAUDE.md](CLAUDE.md), section "Analysing experiment runs".
