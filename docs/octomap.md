# Updating the occupancy map from depth

[Noetic workspace](noetic.md) · [C++ regression](../README.md#testing) · [Simulation](simulation.md)

## How a new observation changes the scene

1. The [camera adapter](../src/robocup_grasp/ros_scene.py) expresses the optical center and deprojected points in the planning frame. [Preprocessing](../src/robocup_grasp/validation.py) removes the target foreground and preserves nearby objects. It suppresses measured table points only within 12 mm of the expanded pick and placement footprints. Very thin features can fall inside the calibrated table band.
2. The [mapper](../src/scene_octomap.cpp) requires little-endian FLOAT32 XYZ, a matching frame, increasing timestamps and a recent cloud. It matches all joints within 100 ms of capture. A change above 0.015 rad on any joint invalidates the update. Robot geometry filters self-returns. The installation must also account for brackets, camera and cables.
3. [Ray integration](../src/occupancy.hpp) removes nonfinite, distant and isolated returns. A voxel needs two hits or a hit in one of its 26 neighbors. A new hit blocks a previously free voxel immediately. Repeated free-space observations reduce old occupancy. Missing observations leave unseen regions intact.
4. The node updates a copy of the previous map and checks for conflicting writes before `/apply_planning_scene`. It reads back the frame, origin, resolution and serialized tree. A failed readback requires inspection of the actual scene. This setup assumes one occupancy writer.
5. The [stage planner](../src/plan_stage.cpp) checks the whole arm, the fingers and the measured object in a private scene. The target changes from a world object to an attached body after grip confirmation and returns after confirmed release. An expired or unexpectedly changed scene stops the task.

## Two experiments

**Standalone OctoMap.** The [C++ test](../tests/octomap_probe.cpp) uses 5 mm voxels, synthetic camera rays and a swept box. The clear table has 13,520 occupied leaves. A block raises this to 13,828 and forces an 80 mm lateral offset. Moving the block 115 mm sideways invalidates that detour on the first new scan. The direct route reopens on the third scan. A partial field of view retains the hidden block. A separate 100 mm opening admits a 40 mm tool and blocks a 130 mm load.

**Planning-only JACO2.** The [MoveIt probe](../scripts/probe_moveit.py) inserts a synthetic depth patch near an interior palm position on a valid path. Both endpoints must remain valid. The original path must touch `<octomap>` and the detour must pass an independent state check. OMPL paths vary across runs. The [service test](../tests/check_planning_services.py) adds two patches 160 mm apart, checks that the second view extends the map and rejects a duplicate timestamp without changing the tree.

For synchronized replay on the isolated master, replace `--synthetic` with `--cloud-topic "$CLOUD_TOPIC" --origin "$CX" "$CY" "$CZ"`. Supply XYZ32 points and a camera center from the same observation in the planning frame. Verify the replay clock and avoid competing joint publishers. The system updates stationary snapshots and checks for changes. It does not track moving obstacles during execution.
