# RoboCup · RGB-D grasping with a Kinova JACO2

[中文说明](README.zh-CN.md) · [Run the demo](#run-the-demo) · [Results](#what-was-tested) · [ROS setup](#ros-noetic-and-moveit) · [Hardware boundary](#hardware-boundary)

A seven-axis JACO2 uses a wrist-mounted RealSense D435 to localize a target, choose a three-finger grasp and plan a collision-checked transfer. The system checks the approach with the hand open and the return path with the object attached. A narrow gap can be safe for an empty hand and too small for its payload.

![Grasp orientation changes as a box rotates. A separate OctoMap test reroutes a path by 80 mm around an obstacle.](docs/results/comparison.svg)

**Left** · GraspNet proposals on two synthetic depth images, checked in MuJoCo. **Right** · A separate OctoMap regression with a swept box. The dashed route crosses the new obstacle. [Plot source](docs/render_results.py) · [Recorded runs](docs/results/)

## Run the demo

The default run uses a synthetic RGB-D fixture and a known bounding box. It needs no ROS master, camera, model weights or robot. Use Python 3.12 in a fresh environment.

```bash
git clone https://github.com/dzh-idea/RoboCup-JACO2-RGBD.git
cd RoboCup-JACO2-RGBD
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
python scripts/arm_task.py
python scripts/arm_task.py --mode simulate --angle 45 --place 0.37 0.22 0 --out runs/box.json
```

On Windows, activate the environment with `.\.venv\Scripts\Activate.ps1`. The first command returns `planned`. The second returns `simulated` and writes a JSON event log, an SVG view of the candidates and an NPZ trajectory. Choose a new output name on each run. Try `--angle 0` or `--cylinder` to change the target. The simulation checks kinematics and attachment transitions. It does not measure friction, contact force or slip.

## What was tested

| Experiment | Result | Data and limits |
| --- | --- | --- |
| Eye-in-hand calibration | 25 poses, 0.459 mm translation RMSE and 0.104° maximum rotation error | [Synthetic AprilTag fixture](docs/results/handeye-synthetic.json) |
| YOLOv8s and Grounding DINO | Both models selected the same bottle, box IoU 0.9702 | [CPU inference](docs/results/joint.json) on one image. IoU measures detector agreement. |
| GraspNet with Open3D | 344 decoded → 35 in the ROI → 12 above the score threshold | [Upstream RGB-D example](docs/results/graspnet-banana.json), in the camera frame before IK |
| Grasp orientation | Both orientations completed simulated pick and place | [0°](docs/results/gn0.json) and [45°](docs/results/gn45.json), real network on synthetic depth |
| Virtual JACO2 with MoveIt | 702 occupied leaves. The old route hit the map at sample 63 of 139. All 259 samples on the new route passed collision checks. | [Planning result](docs/results/virtual-moveit.json) with a synthetic obstacle and execution disabled |
| Software regression | 71 tests passed on each of Python 3.8 and 3.12 in the full test environments | [Tests](tests/) cover stale transforms, ambiguous targets, gripper feedback, failed transfer and placement checks. |

### Competition results

The project received a **National First Prize at the RoboCup China Open** as a team. Work on the manipulation subsystem covered JACO2 and D435 integration, eye-in-hand calibration, TF alignment, visual localization, grasp proposals and obstacle-aware planning.

The team recorded 24 successful AprilTag-assisted grasps in 25 trials across ten shapes, with mean localization error at most 3 mm. A separate single-object GraspNet experiment succeeded in 18 of 20 trials. The 25-pose calibration check had translation RMSE ≤ 2 mm and rotation error ≤ 0.5°. A representative scene retained 52 of 355 grasp proposals after filtering, an 85.4% reduction.

These are historical hardware results. The original trial recordings, calibration pairs and team media are outside this repository. The software experiments above use separate inputs.

## How a pick is planned

1. [Localize](docs/detection.md) with AprilTag or image detectors. Require matching RGB-D timestamps, frame names and transforms. Reject stale or ambiguous observations.
2. [Generate grasps](docs/graspnet.md) from foreground geometry or a six-degree-of-freedom network proposal. Convert the parallel-jaw proposal into both finger-side assignments for the JACO2. Check the measured TCP and contact geometry.
3. [Build the scene](docs/octomap.md) from the filtered depth cloud. Check the resulting OctoMap in MoveIt and plan each stage with the appropriate payload geometry.
4. [Supervise the transfer](src/robocup_grasp/task.py). Reobserve before closing, require feedback and verify placement. Stop on an inconsistent state.

### Optional perception and tests

Install the full dependencies in a separate Python 3.12 environment. Follow the [detector setup](docs/detection.md) and [GraspNet setup](docs/graspnet.md) to obtain the external code, sample data and checkpoints under their own terms.

```bash
python -m pip install -r requirements-graspnet.txt -r requirements-sim.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/graspnet_probe.py --target banana --detector joint --rows runs/banana.npz
```

The public test for AprilTag corners uses a generated perspective-warped JPEG in place of a private photograph. It checks the tag ID, four corner positions and center within two pixels. The simulation-only installation can skip tests that need optional vision libraries. The model probe runs separately. It stops at camera-frame proposals because the upstream example lacks a matching wrist-to-base transform.

## ROS Noetic and MoveIt

In a dedicated Ubuntu 20.04 catkin workspace, place this repository at `src/robocup_grasp`. Install the full [Kinova ROS stack and dependencies](DEPENDENCIES.md), then follow the [build steps](README.zh-CN.md#ros-部署). To exercise the virtual robot, use two sourced terminals in an isolated ROS graph.

```bash
# Terminal 1
roslaunch robocup_grasp probe_moveit.launch
```

```bash
# Terminal 2
rosrun robocup_grasp probe_moveit.py --goal Home --synthetic --out runs/moveit-01
```

Check that the inserted obstacle intersects the baseline route and that the replanned path has valid endpoints and no sampled collisions. The exact sample count can vary. [OctoMap and planner details](docs/octomap.md)

## Hardware boundary

The default demo never commands hardware. [Example configuration](config/arm.example.yaml) leaves site-specific transforms, limits and calibration values unset. Never substitute the synthetic calibration or simulation trajectory for measured hardware parameters. The [driver patch](docs/driver.md) and complete physical transfer still require validation on the intended setup.

## Attribution

The [Kinova reference files and license](reference/kinova-ros/LICENSE) are retained for comparison. Model weights, upstream GraspNet code and private calibration files are excluded. This repository is published for inspection. No open-source license is granted for the original project code.

