# From pixels to a three-finger grasp

## Frames and units

A matrix named `T_parent_child` maps a point expressed in the child frame **into** the parent frame. Every transform must be a right-handed 4 × 4 rigid transform. Use meters, radians and seconds unless a field explicitly states another unit. Saved image coordinates are pixels.

| Frame | Convention |
| --- | --- |
| `frame` | Planning frame shared by TF, MoveIt, the support surface and the occupancy map. Its positive Z axis is up. |
| `optical_frame` | The rectified color camera. Positive X points right, Y down and Z forward. |
| `j2s7s300_end_effector` | The wrist reference for hand–eye calibration and forward kinematics. |
| TCP | The hand's contact frame. Positive X points toward the single pad, Y runs along the paired pads and Z points toward the target. |
| Object | Origin at the center of the fitted bounding volume. The long axis of an elongated footprint defines X, with sign ambiguity. |
| Tag | Origin at the center of the printed square. X points right, Y up and Z out of the print when viewed from the front. |

For a wrist-mounted camera, at the image timestamp,

```text
T_world_camera = T_world_ee @ T_ee_camera
p_camera       = depth_m * inv(K) @ [u, v, 1]
p_world        = R_world_camera @ p_camera + t_world_camera
T_world_ee_goal = T_world_tcp_goal @ inv(T_ee_tcp)
```

For a fixed camera, supply a measured `T_world_camera` instead. The depth conversion is `depth_m = raw_depth * depth_scale`. A meter-valued float depth image uses a scale of 1.0. Measure the conversion factor for integer depth data. The live path compares the camera transform from TF with the calibrated chain before using a frame.

The [capture code](../src/robocup_grasp/ros_scene.py) requests the wrist and optical transforms at the color timestamp. It checks dynamic wrist TF coverage and rejects a depth or CameraInfo stamp outside the synchronization window. It expects depth registered to the color stream. If a supported distortion model is active, both images use the same rectification map and depth uses nearest-neighbor interpolation.

The [runtime check](../src/robocup_grasp/geometry.py) rejects a discrepancy above 2 mm in Euclidean translation or 0.002 rad in relative rotation between the supplied extrinsic chain and TF. This is a test of transform agreement. The calibration experiment below measures residuals of a fixed target across a set of views. The two tests answer different questions.

ROS geometry messages and SciPy use quaternion order `x, y, z, w`. MuJoCo uses `w, x, y, z`. RPY values in the Kinova model are converted from degrees when building the model. Joint samples use radians. See [REP 103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst) for ROS optical axes.

## Hand–eye calibration

For a repeatable test with no devices, run the following in the standalone environment.

```sh
python tests/handeye_fixture.py --out runs/calibration.npz
python scripts/calibrate_handeye.py --samples runs/calibration.npz --out runs/fit.json
```

The [fixture](../tests/handeye_fixture.py) renders a fixed AprilTag from 25 synthetic wrist poses. OpenCV redetects the corners and solves each target pose. Against the known synthetic reference, one CPU run produced 0.464 mm translation RMSE and 0.103° maximum rotation residual. The report marks the source as `synthetic`. No simulated transform should be copied to a device configuration.

### Recording a separate calibration set

The [recorder](../scripts/capture_rgbd.py) uses an existing ROS camera stream, TF and a stationary joint feedback window. It waits for operator input and checks image timing, wrist motion and duplicate joint configurations. It sends no motion commands. The calibration target remains fixed while the wrist samples distinct rotations about multiple axes.

Copy [arm.example.yaml](../config/arm.example.yaml) to a private `config/arm.local.yaml`. For calibration, set the planning and optical frames, color and CameraInfo topics, joint state topic, the measured tag family, numeric ID and printed black-square edge length, excluding the white border. The OpenCV build must provide `cv2.aruco.ArucoDetector`. Run the following only with an independently prepared data source.

```sh
python3 scripts/capture_rgbd.py --mode handeye --config config/arm.local.yaml --count 25 --out captures/handeye.npz
python3 scripts/calibrate_handeye.py --samples captures/handeye.npz --out runs/handeye.json
```

The [solver](../src/robocup_grasp/apriltag.py) accepts at least 25 time-aligned `T_world_ee` matrices. Supply either rectified RGB observations with intrinsics and tag parameters, or `T_camera_tag` matrices. It rejects degenerate wrist rotations, duplicate poses, timestamp skew and ambiguous tag orientations. OpenCV's Park method estimates `T_ee_camera`. The check then computes `T_world_ee @ T_ee_camera @ T_camera_tag` for every pose without trimming outliers.

An optional `T_world_tag_reference` supplies an independently known target pose. Without it, the script measures scatter around the fitted sample mean. The acceptance thresholds are a translational RMSE of at most 2 mm and a maximum angular residual of at most 0.5°. Residuals about a mean measure consistency. They cannot establish absolute positioning accuracy. A successful fit never sets `calibration_verified` in a device configuration.

## Mapping a grasp to the arm

The [network adapter](../src/robocup_grasp/graspnet_adapter.py) reads the seed and rotation in camera coordinates. It advances the seed along the predicted approach by the decoded grasp depth. The network's X, Y and Z directions become the TCP's Z, X and Y axes respectively. For a box, the closing axis must be within 15° of a fitted face normal. Center refinement is bounded by both two voxel widths and one sixth of the fitted width. The test projects the observed footprint to finger height, then checks material on the single-pad side and at both offsets on the opposing side. This assumes upright walls. It cannot reveal an occluded undercut.

The resulting 6-DoF pose specifies a Cartesian target. The inverse tool transform gives an end-effector goal. Inverse kinematics solves for seven joint angles from a seed and rejects joint jumps, limit violations and collisions. The physical hand also needs a measured width-to-finger mapping and feedback thresholds. The three sliding collision pads in MuJoCo do not supply that calibration.

## RGB-D replay

After checking the mount, the camera, the gripper dimensions and the support plane, fill in the remaining fields in the local YAML. A standard replay sample is an NPZ with the following data.

| Group | Fields |
| --- | --- |
| Optical measurements | `rgb` as H × W × 3 RGB8, aligned `depth` as H × W, 3 × 3 `K` and `scale` |
| Frame chain | `frame`, `optical_frame`, `T_world_camera` and `T_world_ee` |
| Time | `stamp`, `depth_stamp`, `tf_stamp`, plus `info_stamp` and `ee_tf_stamp` from the recorder |

For a tagged box, also set the target name, measured dimensions and `tag_T_object`. The command below assumes a support at Z = 0 in a calibrated frame. Change the placement coordinates to a visible area inside the measured bounds. Capture and replay commands require your own inputs.

```sh
python3 scripts/capture_rgbd.py --mode replay --config config/arm.local.yaml --out captures/box.npz
python3 scripts/arm_task.py --sample captures/box.npz --detector apriltag --target box --place 0.37 0.22 0 --config config/arm.local.yaml --out runs/replay.json
```

Replay checks the original timestamps and frame names. It rejects an inconsistent transform, depth scale or image shape. A good result reports `geometry_only`. A recording cannot be passed to a hardware or simulation executor. The generated [tagged fixture](../src/robocup_grasp/tag_fixture.py) is a separate simulation route. It uses synchronized virtual pinhole views with four color pixels per depth pixel along each axis and converts the detected ROI to the depth grid.

## Geometry and contact checks

1. The detector returns an image region. For a tag, the code projects all eight vertices of the measured box. A printed square alone would crop most of the object.
2. [Geometry estimation](../src/robocup_grasp/geometry.py) deprojects valid depth, fits the local support and separates connected foreground components. A partial, merged or ambiguous object can stop the task.
3. The estimator fits an upright volume from the visible footprint and top surface. It assumes a rigid object on a horizontal table. A circular footprint permits free yaw. A long axis constrains the approach for an elongated target.
4. [Tag validation](../src/robocup_grasp/validation.py) independently checks the center, dimensions, upright axis and applicable yaw. The limits are 5 mm for center disagreement, 8 mm per dimension and 8° for orientation.
5. The geometry generator searches signed closing axes. The [GraspNet adapter](../src/robocup_grasp/graspnet_adapter.py) uses the predicted approach and closing axes and checks the support around each of the three pad locations. Both routes reject grasps outside the configured aperture and clearance limits.
6. [The task](../src/robocup_grasp/task.py) checks the full route before selecting a pose. It observes again at the pregrasp, confirms the same object, matches the signed contact frame and rechecks the remaining route before closing the fingers. The placement argument specifies the object's **bottom center**. The hand pose follows from the attachment transform.

Occluded back surfaces, deformable objects and irregular cavities can invalidate the footprint approximation. Three kinematic contacts cannot establish frictional stability under load.
