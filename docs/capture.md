# Synchronized RGB-D and wrist capture

[System overview](integration.md) · [Hand–eye calibration](apriltag.md) · [Commands and NPZ schema](geometry.md)

The [recorder](../scripts/capture_rgbd.py) and live task share [Capture.snapshot](../src/robocup_grasp/ros_scene.py). Recording subscribes to existing streams. It starts no drivers, creates no motion clients and leaves the planning scene unchanged. It requires the package’s generated Noetic service types and a measured local copy of the [configuration](../config/arm.example.yaml).

| Fields | Input contract |
| --- | --- |
| `color`, `info` | RGB8 and camera information at matching resolution, with intrinsics K and distortion D |
| `joint_states` | Seven joint angles in radians for stationary-window and duplicate-pose checks |
| `depth` | Depth already registered to the color optical frame. Use the measured metres per unit for 16UC1 and a scale of 1.0 for metric 32FC1. |
| `frame`, `optical_frame` | Fixed reference frame and color optical frame. TF queries use the color timestamp. |

## Acceptance window

Each operator trigger starts a fresh feedback window. Joint feedback must cover at least 0.25 s before exposure and 0.10 s after it. The recorder rejects missing joints, clock reversal, gaps above 0.11 s and excursions above 0.003 rad after unwrapping continuous joints. These checks describe the received feedback.

The synchronizer limits timestamp skew to `tf_tolerance` and checks the optical frame. Rectification uses linear interpolation for color and nearest neighbors for depth. Supply zero distortion for already rectified data. A moving wrist requires a transform at image time.

## Saved records

- `handeye` stores RGB, intrinsics, timestamps, wrist transforms, marker geometry and reprojection errors for a rigid camera mount and fixed target.
- `replay` saves one registered depth image, its scale and the optical transform. Check the extrinsics independently and include visible support near the pick and placement regions.
- Both retain joint feedback, timestamps and frame names. `tf_stamp` refers to the wrist in calibration and the camera in replay. Positions use metres and times use seconds. Recording creates a new NPZ only after a complete run.

The [virtual transport test](../tests/check_rgbd_transport.py) checks synthetic arrays, transforms, reconstructed center and grasp generation on an isolated ROS graph. Physical exposure, calibration and feedback remain installation-specific.
