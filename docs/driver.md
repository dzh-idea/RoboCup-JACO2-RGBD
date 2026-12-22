# J2S7S300 trajectory guard and feedback

[ROS setup and guard test](noetic.md) · [Configuration template](../config/arm.example.yaml) · [System overview](integration.md)

The [optional driver patch](../patches/kinova-trajectory-guard.patch) targets the `j2s7s300` model and namespace at Kinova ROS revision `924781d3dfe241b2b94b3c72a804b80d3658cf02`. Evaluate it on a separate source copy under the [upstream license](../reference/kinova-ros/LICENSE). Simulation, replay and planning-only tests do not require it.

| Upstream file | SHA-256 with LF line endings |
| --- | --- |
| `kinova_driver/include/kinova_driver/kinova_joint_trajectory_controller.h` | `5625a1940198e0e8dcca087ff7eedcde099d20f123c2a7c44a171defc991596b` |
| `kinova_driver/src/kinova_joint_trajectory_controller.cpp` | `9b3736df67e40e1cba739d044af7b7f5cbfdbbed242b5b0ed3e18a9011404bd3` |

## Velocity interpolation

Cancellation or a watchdog timeout can leave an empty trajectory. The patch ends the previous velocity stream before handling an empty, invalid or replacement request. Completion publishes zero velocity on all seven axes. A 10 ms timer uses a monotonic clock. Cancellation, replacement and timer callbacks share a mutex.

The seven joints must follow driver order. Positions, velocities and supplied accelerations must have matching dimensions and finite values. Times start at zero and increase strictly. The last velocity must be near zero. The driver cap is 0.35 rad/s and the task applies its own `speed_scale`. Integrating adjacent velocity averages must reproduce planned positions within 0.005 rad. The firmware convention represents −0.1°/s as 359.9.

## Feedback and fault handling

- The [control adapter](../src/robocup_grasp/kinova.py) checks driver identity, the non-v1 fingers, guard configuration, controller mapping, execution permission and clock source. The `/j2s7s300_driver/trajectory_guard` heartbeat and joint states must be fresh in both message time and monotonic arrival time, within 0.5 s.
- The hardware route uses MoveIt `/execute_trajectory` with the sole `j2s7s300/follow_joint_trajectory` controller. The finger action is `/j2s7s300_driver/fingers_action/finger_positions`. The virtual tests send no goals.
- The [finger mapping](../src/robocup_grasp/validation.py) interpolates a measured `grip_curve`. Require `min_resistance < contact_overtravel` and `contact_overtravel + finger_tolerance` below the driver action tolerance, which defaults to 64 encoder units in this revision. Confirm contact over consecutive feedback samples.
- The [ROS backend](../src/robocup_grasp/ros_backend.py) monitors tracking error at feedback timestamps and checks arm drift during finger actions. On a fault it cancels the active goal and checks subsequent feedback for rest. Inspect both `error` and `stop_error`. A transfer fault never triggers automatic release or homing.

[Software tests](../tests/test_driver.py) exercise interlocks, invalid commands, cancellation and timeouts. A standalone C++ test compiles the guard after patching a clean upstream copy. Physical tracking, grip stability, communication loss and emergency stops require separate commissioning.
