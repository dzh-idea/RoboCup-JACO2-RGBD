# ROS Noetic integration

## Build a planning-only workspace

These instructions assume a prepared legacy Ubuntu 20.04 / ROS Noetic installation. Use an isolated ROS master with **no hardware drivers, action controllers or bridge to a robot**. The virtual probe writes an obstacle into the planning scene. Give it a new, empty scene each time.

The tested workspace used the following source and package layout.

- Place this repository at `$WS/src/robocup_grasp`. The package name is `robocup_grasp` even when the checkout has a different name.
- Obtain [Kinova ROS](https://github.com/Kinovarobotics/kinova-ros) at revision `924781d3dfe241b2b94b3c72a804b80d3658cf02`. Include the `kinova_msgs` package in the workspace. Make `kinova_description` and `kinova_moveit/robot_configs/j2s7s300_moveit_config` discoverable through an installed workspace or `ROS_PACKAGE_PATH`. The virtual probe needs these descriptions and messages. It does not start a Kinova driver.
- Install the [declared ROS dependencies](../package.xml) appropriate to the selected route. The virtual test uses catkin, the C++14 compiler, MoveIt, OMPL, TRAC-IK, the MoveIt manipulation plugins, OctoMap and its messages, geometric shapes, TF, joint and robot state publishers, xacro and ROS Python bindings. The message round-trip test also imports NumPy, OpenCV, cv_bridge and message filters. Controller and bringup dependencies in the manifest belong to the separate hardware path.

Set `WS` to your catkin workspace path. A plain shell with the ROS Python interpreter avoids an unrelated virtual environment masking generated service modules.

```bash
source /opt/ros/noetic/setup.bash
cd "$WS"
catkin_make -j2 -DCMAKE_BUILD_TYPE=None -DCMAKE_CXX_FLAGS="-O1 -g0" -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
rospack find robocup_grasp
rospack find j2s7s300_moveit_config
(cd build && ctest -V)
python3 src/robocup_grasp/tests/check_noetic.py
```

The package builds [scene_octomap](../src/scene_octomap.cpp), [plan_stage](../src/plan_stage.cpp), two generated service interfaces and the occupancy regression. If the external robot packages are in an overlay outside catkin, ensure their search path is still present after sourcing `devel/setup.bash`.

## Virtual obstacle experiment

Start the [dedicated test launch](../launch/probe_moveit.launch) in the first shell.

```bash
roslaunch robocup_grasp probe_moveit.launch max_age:=60.0
```

The 60-second input age allowance was used only in a CPU emulator. The virtual launch defaults to 5 seconds. Keep the age limit appropriate to a real capture when using other launch files. In a second shell, use the same isolated ROS environment and value of `WS`. If you have a [recorded box trajectory](#compare-the-recorded-box-path-with-the-kinova-urdf), run that optional check first while the scene is empty. Then run the obstacle experiment.

```bash
source "$WS/devel/setup.bash"
cd "$WS/src/robocup_grasp"
python3 scripts/probe_moveit.py --synthetic --goal Home --out runs/moveit
python3 tests/check_rgbd_transport.py
python3 tests/check_planning_services.py
```

1. The [probe](../scripts/probe_moveit.py) checks that trajectory execution is disabled and plans to the SRDF group state `Home`. It validates both endpoints, samples the interior of every segment and limits joint increments to 0.02 rad. The regression includes a collision halfway through a short 0.008 rad interval.
2. Forward kinematics locates a palm position away from the endpoints. A 33 × 33 virtual depth patch at 400 mm is deprojected through the same camera geometry used for RGB-D input. The probe sends this cloud through `/robocup_grasp/update_map` and verifies that the original path contacts the OctoMap while both endpoints remain valid.
3. OMPL checks edges at a [finer fraction of the state-space extent](https://moveit.github.io/moveit_tutorials/doc/ompl_interface/ompl_interface_tutorial.html) in the probe launch. A separate pass checks intermediate states through `/check_state_validity`. In an earlier run, that pass caught an interior collision on a path returned with a success code. The probe now records each check in `runs/moveit/result.json` and keeps rejected paths separate. It tries at most three new planning requests and exits with an error if none passes. A verified run has `verified: true`, a nonempty `detour.json` and a positive `detour_samples` count. All checks are discrete.
4. The [transport test](../tests/check_rgbd_transport.py) publishes a generated RGB target, registered depth, CameraInfo and a virtual optical transform. It compares the synchronized record with the original arrays, resolves the moving-frame TF chain at image time and reconstructs the box center. This is a software transport test on the static virtual arm.
5. The [service test](../tests/check_planning_services.py) checks a Cartesian goal near Home, the timed path and private hand and payload previews. It finds an in-bounds folded-arm self-collision through MoveIt and requires the planner to reject it. Two added cloud patches are 160 mm apart. Deliberately overlapping fields and a duplicate timestamp must leave the map unchanged. Both refusals appear in the mapper log.

Stop the virtual launch before another run. The test checks a single planning query with a synthetic obstacle. Sampling-based planning can produce a different path on each run.

## Compare the recorded box path with the Kinova URDF

Run the [recorded box experiment](inference.md#from-an-rgb-d-recording-to-a-virtual-pick-and-place) separately. Copy its private `box.npz` into `runs/` on the isolated ROS host. After starting the virtual launch, use a second shell with no active Python virtual environment.

```bash
source "$WS/devel/setup.bash"
cd "$WS/src/robocup_grasp"
python3 tests/check_recorded_fk.py --rows runs/box.npz
```

The [comparison](../tests/check_recorded_fk.py) submits joint states only to the read-only FK and state-validity services. It checks all ten stages, including continuity at the boundaries. Each MuJoCo wrist frame must agree with the Kinova description within 0.00001 m and 0.00001 rad. The reference run passed all 589 waypoints.

This test requires an empty scene, no controllers and execution disabled. The virtual fingers retain their starting angles. The comparison checks arm coordinates and self-collision at saved waypoints. It omits payload contact, clutter and installation error.

## Scene and execution boundaries

| Component | Role |
| --- | --- |
| [plan_only.launch](../launch/plan_only.launch) | Starts planning without execution. It expects external joint states. A live observation also needs synchronized images, camera information, TF and a validated configuration. |
| [UpdateMap](../srv/UpdateMap.srv) | Accepts a stamped XYZ cloud and camera origin in the planning frame. Checks joint history, filters robot links and isolated returns, integrates rays into a local tree and checks the map read back from MoveIt. |
| [PlanStage](../srv/PlanStage.srv) | Uses a private scene to check finger motion, Cartesian segments and free-space plans with the appropriate attached body. Rejects incompatible frames, excessive speed and invalid trajectories. |
| [ROS backend](../src/robocup_grasp/ros_backend.py) | Checks feedback, timestamps and scene consistency. Creates motion clients only in the separately enabled hardware route. |
| [hardware_moveit.launch](../launch/hardware_moveit.launch) | Controller startup defaults to false. This is a deployment integration file. It is never part of the virtual test. |

The [scene adapter](../src/robocup_grasp/ros_scene.py) removes target pixels from the mapped cloud and represents the target and table separately. Other visible surfaces stay in the cloud. The initial destination must be observed. A new observation can veto a blocked placement. The object changes from a world object to an attached body only after grip confirmation, then returns to the world after confirmed release. A changed or expired scene can stop the task. This design assumes a controlled, static workspace.

The attached collision box retains the measured center and full dimensions. At the initial lift sample the planner computes the lowest point of the oriented payload relative to the horizontal support. It permits exact contact within 0.0000001 m numerical tolerance for that pair alone in a temporary collision matrix. A 30 mm payload lifted from contact in the virtual test. Raising the support by 0.25 mm caused a refusal. The normal whole-scene check applies from the first motion increment onward. See the [map and attachment checks](octomap.md).

## Driver patch and physical commissioning

The [Kinova patch](../patches/kinova-trajectory-guard.patch) adds checks to the velocity controller and publishes a guard heartbeat. To test the patch in isolation, start in this repository and set `KINOVA_COPY` to a **disposable, clean copy** of the revision above. These commands compile only the standalone guard assertions.

```bash
PATCH="$PWD/patches/kinova-trajectory-guard.patch"
cd "$KINOVA_COPY"
git apply --check --ignore-space-change "$PATCH"
git apply --ignore-space-change "$PATCH"
g++ -std=c++14 -Wall -Wextra -Werror -Ikinova_driver/include kinova_driver/test/trajectory_guard_test.cpp -o guard
./guard
```

A physical installation requires the compatible Kinova SDK, the patched driver, an independently verified robot description including the wrist mount, a D435 stream, calibrated TF and TCP transforms, measured limits and a local commissioning procedure. The [RealSense ROS 1 branch](https://github.com/realsenseai/realsense-ros/tree/ros1-legacy) documents the camera interface. Provide aligned depth in the color optical frame and check topic names and units against the local stream. The supplied YAML leaves measurements unset. Its calibration and motion flags are false.

- Measure the support bounds, surface height, depth scale and gripper geometry. Record a stationary observation configuration in joint order 1 through 7. The application does not move the camera to search for a target.
- Characterize the non-v1 three-finger hand with the actual driver. Finger positions and resistance thresholds in the local configuration use encoder units. Joint states use radians. The [control adapter](../src/robocup_grasp/kinova.py) checks controller mapping, trajectory timing, velocity limits, tracking error and recent driver feedback.
- Inspect the gripper feedback curve under empty and loaded conditions. A completed action alone cannot confirm grip. Unexpected resistance, missing feedback and uncertain release require inspection.
- Commission the physical stop mechanisms and recovery procedure independently. Software cancellation cannot guarantee a physical stop. The task never automatically opens the hand or sends the arm home during a failed transfer.

The package intentionally provides no ready-to-run hardware configuration. The virtual launch, standalone guard tests and software feedback tests cannot validate a particular physical installation.
