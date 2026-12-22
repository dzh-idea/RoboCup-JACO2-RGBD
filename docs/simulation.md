# MuJoCo kinematics and clearance

[Replay the animation](../README.md#testing) · [Standalone map test](octomap.md) · [Recorded box](inference.md)

The [simulator](../src/robocup_grasp/simulator.py) builds a J2S7S300 arm in memory from the [Kinova joint geometry](../DEPENDENCIES.md) and SRDF home configuration. Capsules approximate the links. Three sliding pads represent the finger contacts. The model omits the vendor finger mechanism, camera bracket, friction and slip.

## What happens between waypoints?

![Signed distance between a fingertip and a simulated obstacle across a short joint move](clearance.svg)

In this [regression](../tests/test_simulator.py), joint 1 rotates just 0.014 rad toward home. Both original waypoints clear a 1 mm cube. The fingertip intersects it halfway through the move. Each point on the curve uses the smallest signed distance reported for that pair in MuJoCo. The planner rejects the whole move.

Run `python docs/render_clearance.py` from the project root to sample the interval at 101 positions and write `runs/clearance.svg`. The plot uses a denser sweep than the planner. The planner checks the midpoint of every joint interval and limits the sample spacing to 0.008 rad per joint. Discrete checks can still miss smaller contacts.

## Planning assumptions

- Joints 2, 4 and 6 span 47°–313°, 30°–330° and 65°–295° respectively. The other joints turn continuously. MuJoCo supplies forward kinematics and Jacobians for damped differential IK.
- Pregrasp and return paths use joint waypoints spaced at most 0.015 rad apart. Approach, lift, transfer, descent and retreat use Cartesian waypoints at most 3 mm apart. Joint jumps, limit violations, failed IK or contact invalidate a segment.
- Closure and release each check 45 finger openings. The three pads must each reach the surface within 0.5 mm. Reported clearance saturates at 40 mm.
- The carried pose is `T_world_ee @ T_ee_object`. The release gap is 2 mm. Settling is a geometric assumption. The simulator does not integrate dynamics.

## Payload and obstacles

The [loaded-path test](../tests/test_simulator.py) passes an empty hand through a narrow gap, then checks the same motion with the box attached. Each `--obstacle` takes an axis-aligned center and three full dimensions in metres.

During transfer the [planner](../src/robocup_grasp/offline.py) raises the bottom of the payload 15 mm above an obstacle it actually contacts. Another higher obstruction can require a second adjustment. The limit is 150 mm of extra lift. Every segment is checked against every object, including the return path.

| Test scene | Outcome |
| --- | --- |
| 170 mm wall across the route, 340 mm post off the route | 45 mm additional lift, unchanged when the obstacle list is reversed |
| Barriers 166 mm and 185 mm high across the route | The first detour encounters the second barrier. A 60 mm rise clears both. |
| 340 mm wall across the route | No candidate passes. The hand stays at home. |

[Changing-view tests](../tests/test_changed_views.py) move the virtual camera and perturb depth. A missing target, stale TF or newly obstructed destination stops the task at pregrasp. One occluded frame can be followed by a fresh usable observation. The [animation](transfer.gif) uses a subset of the recorded joint waypoints and reconstructs the payload bottom from the attachment transform. Playback speed is illustrative.
