# AprilTag pose and hand–eye calibration

[System overview](integration.md) · [Acquisition](capture.md) · [Calibration commands](geometry.md)

Calibration observes a fixed target while the wrist changes pose. Tagged grasping uses a marker attached to the object. Both routes use the [same corner detector and pose solver](../src/robocup_grasp/apriltag.py), with different measured mounting transforms.

## Resolving the square

Measure `tag_size` across the black square in metres, excluding its white margin. Facing the printed surface, the tag frame has its origin at the center, X to the right, Y up and Z out of the paper. The detector orders corners clockwise from the top left, refines them, evaluates the square IPPE solutions and applies Levenberg–Marquardt refinement.

The solver rejects repeated IDs, negative depth, back-facing solutions and excessive reprojection error. It also rejects two solutions within 0.25 pixels of one another in reprojection error when their orientations differ by more than 3°.

## Wrist calibration

A useful sequence contains at least 25 distinct stationary poses with rotations about two or more nonparallel axes. Supply one `T_world_ee` matrix per image and increasing `stamp` and `tf_stamp` vectors. Choose either the RGB and intrinsics route with measured marker parameters, or an independently checked set of `T_camera_tag` matrices.

[OpenCV's Park solver](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) estimates `T_ee_camera`. For each sample, the validation reconstructs `T_world_ee @ T_ee_camera @ T_camera_tag`. A known fixed target provides an external reference. Otherwise, the mean translation and the rotation mean projected onto SO(3) provide an internal consistency check. The report retains all residuals. Passing requires translation RMSE at most 2 mm and maximum angular residual at most 0.5°. The command returns 0 on success, 2 outside tolerance and 1 for input or solver errors.

## Tagged object

The detector composes `T_camera_tag @ tag_T_object` and projects all eight corners of the measured object bounds. Depth independently estimates the center, dimensions and orientation. Limits are 5 mm for center disagreement, 8 mm per dimension and 8° for the upward axis and observable long axis. [Regression cases](../tests/test_apriltag.py) cover perspective, JPEG compression, repeated markers and depth disagreement.
