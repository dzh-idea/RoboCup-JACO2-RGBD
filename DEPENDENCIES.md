# Runtime dependencies and interfaces

[Quick start](README.md#quick-start) · [Model setup and hashes](docs/inference.md) · [Noetic setup](docs/noetic.md) · [Licenses and attribution](THIRD_PARTY_NOTICES.md)

| Path | Required components | What it exercises |
| --- | --- | --- |
| Standalone demo | [requirements.txt](requirements.txt) includes [requirements-sim.txt](requirements-sim.txt) and OpenCV | Python, NumPy, PyYAML, SciPy, MuJoCo and tag detection. No ROS graph or neural weights. |
| Full CPU inference | [requirements-graspnet.txt](requirements-graspnet.txt) includes [requirements-vision.txt](requirements-vision.txt). Install alongside the demo requirements. | PyTorch, torchvision, Ultralytics, Transformers and Open3D. Pillow reads images. External research files stay local. |
| Static chart and animation | [Plot script](docs/render_results.py) and [joint replay](docs/render_transfer.py) | Chart generation uses the demo environment. GIF rendering also needs Pillow 10.1 or newer and OpenGL. |
| Occupancy regression | CMake, C++14 compiler, OctoMap development library | The standalone executable tests the same occupancy implementation used by the ROS node. |
| Virtual arm | [package.xml](package.xml), catkin and the Kinova messages, description and MoveIt configuration | Noetic messages, RGB-D transport, TF, MoveIt, OMPL, TRAC-IK and mapping services. No SDK or hardware driver is started. |
| Physical integration | Model-specific controller, driver and camera setup | Requires a compatible SDK and its terms, measured geometry, feedback curves, validated TF and separate commissioning. |

## Version boundaries

For the standalone tests, use CPython 3.12 or 3.8. A ROS Noetic process also needs its generated Python service types, ROS packages and matching native bindings. The default OpenCV on a legacy Ubuntu image may lack `cv2.aruco.ArucoDetector`. Confirm that the chosen Python environment resolves both the tag detector and its required ROS bindings before acquiring images. Use an isolated environment for optional models.

Kinova ROS revision `924781d3dfe241b2b94b3c72a804b80d3658cf02` supplies the J2S7S300 model, SRDF Home, joint limits, planning configuration and the inputs for the [driver patch](patches/kinova-trajectory-guard.patch). Use the [upstream source tree](https://github.com/Kinovarobotics/kinova-ros/tree/924781d3dfe241b2b94b3c72a804b80d3658cf02) for the complete, matching ROS packages. The upstream pick-and-place example contains predefined targets. It is outside this application's build graph.

The RealSense ROS 1 camera publishes aligned depth and color intrinsics. This package uses its own synchronized capture and OpenCV calibration path. Earlier workspaces also contained `aruco_ros`, `easy_handeye`, YOLOv5 and YOLOv8 ROS wrappers, `gnb` and GPD. The public entry points do not require these older wrappers. Some of their manifests have incomplete license information. No original SDK, historical wrapper source tree, team-trained weights or raw sensor recordings are included.
