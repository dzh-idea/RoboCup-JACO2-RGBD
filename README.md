# Autonomous grasping with a 7-DoF Kinova JACO2

[Run the demo](#quick-start) · [System overview](docs/integration.md) · [Recorded RGB-D inference](docs/inference.md) · [ROS Noetic](docs/noetic.md)

**RoboCup@Home · National First Prize, 2025 RoboCup China Open · Manipulator Control Lead**

Can a three-finger hand reach a box and still clear the wall while carrying it? I integrated the seven-axis JACO2, its gripper and a wrist-mounted RealSense D435 in ROS Noetic. Eye-in-hand calibration and timestamped TF keep the target in a common frame as the camera moves. The controller checks the entire route before closing the hand.

![Simulated JACO2 picks up a box and raises it over a wall. The chart follows the bottom of the payload during transfer.](docs/transfer.gif)

**Simulation results.** The direct path would hit a 170 mm wall. The planner raised the payload an extra 45 mm and checked 215 distinct positions along 108 transfer waypoints. The chart follows the **bottom** of the box. The wrist-to-pad lines are visual guides. [How the simulation checks clearance](docs/simulation.md).

## Quick start

Start with CPython 3.12. This CPU demo detects a tag in a generated RGB image, checks its pose against depth and completes a ten-stage pick and place in MuJoCo. It needs no ROS installation, model downloads or robot.

```sh
git clone https://github.com/dzh-idea/RoboCup-JACO2-RGBD.git
cd RoboCup-JACO2-RGBD
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/arm_task.py --mode simulate --detector apriltag --angle 45 --obstacle .385 .11 .085 .2 .026 .17 --out runs/wall.json
```

In Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1` or call `.\.venv\Scripts\python.exe` directly. CPython 3.8 is also supported for compatibility with Noetic.

Look for `"status": "simulated"`, `"payload": "released"` and two observations. The second comes after the pregrasp. The `transfer` event records why the direct path was rejected and how far the hand rose. An SVG shows the closing axes and an NPZ stores the seven joint angles at each sample. Use a fresh output name or omit `--out` to repeat the run.

## Historical hardware experiments

**September 2024 – May 2025**

I led manipulator control in a three-person subteam within a team of ten. I integrated the seven-axis JACO2, three-finger gripper and wrist camera, calibrated the camera against the end effector and unified the TF frames. I extended the perception pipeline from AprilTag localization to YOLO detections with depth and then to 6-DoF GraspNet proposals. I also integrated D435 point clouds into the MoveIt planning scene through OctoMap.

| Original experiment | Result |
| --- | --- |
| Eye-in-hand consistency across 25 poses | Translation RMSE ≤ 2 mm and rotation error ≤ 0.5° |
| Open3D preprocessing followed by region-of-interest and score filters in one test scene | 355 proposals reduced to 52, an 85.4% reduction |
| AprilTag-assisted physical grasps across 10 object geometries | 24 of 25 successful (96%). Mean localization error ≤ 3 mm |
| Separate autonomous GraspNet trials with a single object | 18 of 20 successful (90%) |

These results describe the original physical system and its test scenes. The current package adds a reproducible simulation, optional Grounding DINO checks, CPU inference adapters and isolated planning tests. The two physical trial groups used different conditions and are reported separately.

## How the robot decides to grasp

```mermaid
flowchart TD
    D["Wrist D435 · RGB, aligned depth, CameraInfo"] --> S["Synchronize images and transforms"]
    F["Wrist TF and hand–eye calibration"] --> S
    S -->|RGB| R["AprilTag or YOLO with optional Grounding DINO"]
    S -->|Depth and intrinsics| C["Point cloud in the planning frame"]
    R -->|Image region| O["Fit support and target geometry"]
    C --> O
    O --> G["Geometric grasps or Open3D and GraspNet"]
    G --> K["Transform grasp to TCP and wrist goals"]
    K --> H["Check aperture and three-pad contact"]
    C --> M["Filter robot and target points"]
    O --> M
    M -->|UpdateMap| V["OctoMap in the MoveIt planning scene"]
    H --> T["Rank complete routes and recheck the grasp"]
    T -->|PlanStage| P["MoveIt · IK, collision checks and timing"]
    V --> P
    P -->|Trajectory or rejection| T
    T -->|Hardware interlocks| A["JACO2 and three-finger gripper"]
    A -->|Joint and finger feedback| T
```

This diagram shows the ROS integration. The offline demo uses the same task stages with a separate MuJoCo backend. It models the arm with joint limits and collision capsules and represents the fingers with three moving pads. It checks kinematic contact and clearance. A rigid attachment carries the object after closure, so the demo cannot predict slip, grip force or physical grasp success.

The main design decision is to evaluate the **whole route** before closing the hand. An otherwise feasible approach can leave the loaded hand unable to clear an obstacle. The task checks the exit and placement, observes the object again at the pregrasp and rejects a change in pose, support or contact geometry.

## Current software validation

**Offline replay.** Does a network prediction change the wrist motion? I held the fitted box and destination fixed and removed the selected GraspNet proposal. The alternative contact moved **108.7 mm** and rotated **5.86°**. Removing every proposal stopped the task before any motion. The [replay test](docs/inference.md#how-much-does-the-network-change-the-grasp) also checks that unchanged inputs reproduce all ten simulated joint paths.

| Input and test | Observed result | Endpoint |
| --- | --- | --- |
| GraspNet's recorded RGB-D example, YOLOv8s and Grounding DINO | 344 decoded candidates, 35 in the image region, 12 scoring at least 0.20 | Camera-frame predictions. The sample has no matching robot TF. |
| Recorded cracker box, Grounding DINO, Open3D and pretrained GraspNet | 344 poses, 127 in the region, 74 above cutoff and 25 on the fitted top. The three-pad search reached its cap of eight. | [One command](docs/inference.md) transferred the fitted box to an empty virtual table and completed all ten MuJoCo stages. The original clutter and arm pose are outside this test. |
| Generated 45° tagged box with Open3D and pretrained GraspNet on CPU | 21 decoded poses, 18 in the object mask, 15 passing the score cutoff and four three-pad candidates | Completed pick and place both with and without the simulated wall. |
| Rendered AprilTags at 25 synthetic wrist poses | 0.464 mm translation RMSE and 0.103° maximum angular residual | [Calibration software test](docs/geometry.md) against a known virtual reference. |
| Recorded box trajectory and Kinova URDF | MoveIt reproduced the end-effector frame and accepted all 589 MuJoCo waypoints in an empty scene. | [Cross-check of the two arm models](docs/noetic.md#compare-the-recorded-box-path-with-the-kinova-urdf), with the virtual fingers at their startup positions. |
| Virtual JACO2, MoveIt and a cloud from synthetic depth | 702 occupied leaves. The original path hit the map at index 411 of 891 samples. The first detour passed all 1,245 checks. | One planning experiment with execution disabled. OMPL paths vary. |
| Standalone OctoMap swept-box test | Moving a block 115 mm invalidated the detour on the first scan. The original corridor reopened on scan three. | [Map update and loaded clearance](docs/octomap.md) independent of arm kinematics. |

## Run a different part of the system

| Goal | Entry point and requirements |
| --- | --- |
| Preview without execution | `python scripts/arm_task.py` uses generated depth and a known image region. A successful preview returns `planned`. |
| Run detector or GraspNet inference | [Model sources, hashes and CPU commands](docs/inference.md). External code, examples and weights are obtained separately. |
| Calibrate or replay a capture | [Frames, units, calibration and NPZ format](docs/geometry.md). Replay stops at `geometry_only`. |
| Build the ROS package and test obstacle avoidance | [Runtime dependencies](DEPENDENCIES.md) and [virtual MoveIt experiment](docs/noetic.md). Requires a dedicated planning scene. |
| Inspect the task implementation | [Task state machine](src/robocup_grasp/task.py), [ROS backend](src/robocup_grasp/ros_backend.py), [MuJoCo model](src/robocup_grasp/simulator.py) and [service definitions](srv/). |

### Hardware validation pending

The [device template](config/arm.example.yaml) leaves calibration and gripper measurements unset. Hardware execution is disabled by default. A physical installation needs measured camera and tool transforms, support bounds, verified joint and finger feedback, a compatible [guarded driver](docs/driver.md) and an independent commissioning procedure.

## Testing

The [offline runner](tests/run_offline.py) launches the demo in a temporary directory and checks the saved report, stage order and joint continuity. The lightweight environment skips optional PyTorch tests. With the full [CPU inference dependencies](docs/inference.md), add `--require-all` to reject skips. The [CI workflow](.github/workflows/offline.yml) also checks the calibration fixture and standalone C++ planner. Neural weights and ROS are separate tests.

All 96 offline tests passed on CPython 3.8 and 3.12 with the full test dependencies. The suite covers [noisy and occluded views](tests/test_changed_views.py), [grip and release failures](tests/test_task.py), invalid model inputs, stale transforms and [collisions between waypoints](docs/simulation.md).

```sh
python tests/run_offline.py
```

To render the animation from the quick start, install Pillow in the same environment. Rendering needs an OpenGL context. The simulation itself runs headlessly.

```sh
python -m pip install "Pillow>=10.1"
python docs/render_transfer.py --report runs/wall.json --out runs/transfer.gif
```

![Simulated hand motion in the vertical plane and a separate OctoMap obstacle detour](docs/paths.svg)

*Left* — The hand carries a box across a clear table and returns home. *Right* — A separate OctoMap test adds a block to a previously clear route. The tool center moves 80 mm sideways to pass it.

To regenerate both plots, use CMake, a C++14 compiler and the OctoMap development library. Run a single-configuration build from the repository root.

```sh
python scripts/arm_task.py --mode simulate --detector apriltag --angle 45 --out runs/tagged.json
cmake -S . -B build -DOCTOMAP_ONLY=ON
cmake --build build
ctest --test-dir build -V
./build/octomap_probe runs/scan_
python docs/render_results.py
```

The final command writes `runs/paths.svg`. The CSV probe writes two files named `scan_baseline.csv` and `scan_detour.csv` under `runs/`. Use a fresh results directory to preserve earlier paths. For CMake versions before 3.20, run `ctest -V` inside the build directory.

## Acknowledgments and rights

The integration builds on Kinova ROS, MoveIt, OctoMap, Open3D, GraspNet, OpenCV, Ultralytics, Grounding DINO and MuJoCo. The application retains its existing rights. No project-wide open-source license has been granted. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [Kinova license](reference/kinova-ros/LICENSE).
