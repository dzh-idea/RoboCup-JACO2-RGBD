# Mapping 6-DoF proposals to a three-finger hand

[Model setup and experiment](inference.md) · [Detection policy](detection.md) · [Full route](integration.md)

The [adapter](../src/robocup_grasp/graspnet_adapter.py) loads an external GraspNet baseline. The [CPU operators](../src/robocup_grasp/pointops.py) provide farthest-point sampling, ball and cylinder queries, indexing and interpolation for inference. Training, gradients and numerical equivalence to CUDA are outside these checks.

## Which seeds belong to the target?

The recorded example converts depth to metres with `depth / factor_depth`. Open3D uses 3 mm voxels and a statistical filter with 20 neighbors and two standard deviations. A generator seeded with 7 selects 20,000 points.

A [17-value prediction](https://graspnetapi.readthedocs.io/en/latest/grasp_format.html) contains score, width, height, insertion depth, a row-major rotation, camera-frame XYZ and object ID. The ROI test uses the foreground mask for a live observation and the detector region intersected with the workspace for the example. Nearby objects remain in the planning cloud.

After the score filter, the seed must project onto a finite positive depth return. The allowed optical Z discrepancy is 6 mm, twice the default voxel size. The check uses the seed **before insertion**. The NPZ records the scored indices, their observed depths and the final ranked indices. A missing return cannot be replaced by a nearby object. For a moving wrist, optical Z is the projection of the world displacement onto the camera’s forward axis.

## From seed to contact

1. Transform the seed using the camera pose at exposure. Move by the predicted insertion depth along network X. Use network axes `[Y, Z, X]` for the initial tool center point (TCP) frame. Reject approaches more than 25° from the inward top normal.
2. For a box, constrain the closing axis to within 15° of the nearest face normal. For a cylinder, project it onto the horizontal plane. Centering along that axis is limited to the smaller of two voxels or one sixth of the measured width.
3. Check measured width, pad spacing, fingertip clearance and observed material in three contact bands. Test both assignments of the single and paired fingers. One prediction can support two signed poses. Suppress near-duplicates and stop at the configured limit of eight.
4. Compute `T_world_ee = T_world_tcp @ inv(T_ee_tcp)`. The seven-axis solution must pass the approach, loaded exit, placement and return checks. An empty candidate set stops the task without a geometric fallback.

The [box experiment](../src/robocup_grasp/box_transfer.py) fits a support plane and box in a simulation frame. Its `proposal_index` addresses `top_face_rows` in the NPZ. The second virtual view still checks the original measured material. A physical setup requires synchronized extrinsics and joint feedback.
