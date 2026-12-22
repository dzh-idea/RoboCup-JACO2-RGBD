# From a wrist image to a pick-and-place decision

[Project overview](../README.md) · [Frames and units](geometry.md) · [Dependencies](../DEPENDENCIES.md)

The controller works with a fixed-base JACO2. A grasp includes an approach, a loaded exit and a feasible release. The planner can reject a high-scoring contact if the arm cannot carry the object out of the scene.

## One observation per decision

Earlier integrations used separate `/yolov8/BoundingBoxes` and `/yolov5/BoundingBoxes` topics. A single pose on an asynchronous stream left the image time and reference frame ambiguous. The current [capture interface](capture.md) keeps color, registered depth, calibration, timestamps and frame transforms together. Masks and proposals refer back to this observation.

| Stage | What the controller checks |
| --- | --- |
| [Select a mode](../src/robocup_grasp/cli.py) | File replay, offline preview, simulation and ROS planning use distinct entry points. Only the explicitly enabled hardware path constructs motion clients. |
| [Locate the target](../src/robocup_grasp/ros_scene.py) | [AprilTag pose](apriltag.md) or [detector agreement](detection.md) identifies the image region. The live system resolves the camera transform at exposure time. |
| [Fit a volume](../src/robocup_grasp/geometry.py) | Registered returns constrain the support, foreground and top surface. Principal axes and projected widths distinguish elongated, square and near-circular footprints. |
| [Choose contacts](graspnet.md) | The geometric generator checks both signs of the footprint axes. Cylinders allow eight yaw samples relative to the tool. The learned generator uses the measured depth and 6-DoF network proposals. |
| [Plan and recheck](../src/robocup_grasp/task.py) | Each feasible candidate receives a contact score, a clearance bonus and a penalty for joint travel. A second view checks the center, dimensions, signed finger arrangement and remaining route before closure. |
| [Carry and release](driver.md) | Confirmed grip establishes the object transform relative to the wrist. The controller checks its predicted position, height and orientation before release. A failed transfer stops the sequence and retains the reported grip state. |

## Where to run each part

- [MuJoCo](simulation.md) supplies a virtual arm, explicit obstacle boxes and synthetic depth. Only the initial scene and home configuration are fixed. Perception and inverse kinematics determine the contact and path.
- [Recorded inference](inference.md) uses external pretrained models. The box experiment transfers the fitted object into its own virtual workspace.
- [ROS Noetic](noetic.md) provides a planning-only instance with the Kinova model and [OctoMap updates](octomap.md). The package excludes the upstream Kinova `pick_place.cpp` example, which contains demonstration poses and can request motion.
