# Running the optional perception models

The basic [simulation](../README.md) runs without external models. These instructions cover **inference**, using externally trained weights. The application never downloads a missing model. Read the [component terms](../THIRD_PARTY_NOTICES.md) before obtaining any files. Run commands at the repository root.

## CPU environment

Use a dedicated CPython 3.8 or 3.12 environment. The first command installs the simulator, AprilTag support, the detector stack and GraspNet's CPU dependencies. The second checks installed package requirements.

```sh
python -m pip install -r requirements.txt -r requirements-graspnet.txt
python -m pip check
```

The full CPU demonstration used Python 3.8.10, PyTorch 2.4.1, torchvision 0.19.1, Ultralytics 8.3.160, Transformers 4.46.3, Open3D 0.18.0, NumPy 1.24.4, SciPy 1.10.1, OpenCV 4.10.0 and MuJoCo 3.2.3. The [CPU point operators](../src/robocup_grasp/pointops.py) use NumPy, PyTorch and SciPy during inference. This path does not require building the upstream CUDA extensions. The upstream code can emit a PyTorch warning about the default dimension of `torch.cross`.

## Model files

The SHA-256 values below identify the exact files used. The detectors and the GraspNet adapter check weight hashes before loading. A hash match does not establish the trustworthiness of external source code. Obtain the source and the files from their publishers.

| Local path | Published source | SHA-256 |
| --- | --- | --- |
| `models/yolov8s.pt` | [Ultralytics YOLOv8s](https://huggingface.co/Ultralytics/YOLOv8/blob/8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a/yolov8s.pt) | `268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d` |
| `models/grounding-dino-tiny/model.safetensors` | [IDEA Research Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/a2bb814dd30d776dcf7e30523b00659f4f141c71/model.safetensors) | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |
| `models/checkpoint-rs.tar` | [GraspNet baseline, RealSense weights](https://github.com/graspnet/graspnet-baseline) | `60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868` |

To download the two detectors into their expected locations, run the following in Python from the repository root. This optional network step uses the Hugging Face client installed with Transformers.

```python
from huggingface_hub import hf_hub_download, snapshot_download

hf_hub_download("Ultralytics/YOLOv8", "yolov8s.pt",
                revision="8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a", local_dir="models")
snapshot_download("IDEA-Research/grounding-dino-tiny",
                  revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
                  allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
                  local_dir="models/grounding-dino-tiny")
```

For GraspNet, check the [research use agreement](https://github.com/graspnet/graspnet-baseline/blob/280c215129f759ed8649cb4e89fc5dfee55f4f80/LICENSE) and obtain the [upstream baseline](https://github.com/graspnet/graspnet-baseline) at revision `280c215129f759ed8649cb4e89fc5dfee55f4f80`. Place the full source tree at `external/graspnet-baseline/` with `models/graspnet.py`, `utils/`, `pointnet2/`, `knn/` and `doc/example_data/` intact. In the upstream README, follow the pretrained weights link for **checkpoint-rs.tar** and save the file under `models/` without unpacking it. The tested checkpoint reports epoch 18. Keep code, samples and weights out of version control.

## From an RGB-D recording to a virtual pick and place

The GraspNet example has **one view and no arm pose**. The following command uses the recorded color, depth, intrinsics and workspace mask, the text-conditioned detector and the RealSense checkpoint. Only the destination is specified by the operator.

```sh
python scripts/graspnet_probe.py --source external/graspnet-baseline --checkpoint models/checkpoint-rs.tar --models models --detector dino --target "cracker box" --simulate-box 0.34 -0.15 --out runs/box.json --rows runs/box.npz
```

The [box transfer](../src/robocup_grasp/box_transfer.py) fits a dominant support plane using RANSAC and refines its normal. It registers the plane centroid at the virtual work surface center, with the projected image-right axis along virtual X. A connected top face, rectangular occupancy and principal axes determine the box dimensions and pose. The measured footprint supplies the contact bands used to accept the three-pad grasps.

| Stage | One CPU run |
| --- | --- |
| Grounding DINO Tiny | One selected region, confidence 0.856 |
| Open3D | 513,688 valid returns, 74,787 occupied 3 mm voxels, 74,775 statistical inliers |
| GraspNet | 20,000 sampled points, 344 decoded proposals, 127 seeds in the region, 74 meeting both the 0.20 score threshold and 6 mm depth check |
| Box fit | 254,210 table inliers and 41,215 top pixels. Estimated dimensions were 211 × 62 × 159 mm |
| Three-finger adaptation | 25 scored seeds on the top face. The search reached its eight-candidate limit |
| MuJoCo | Two virtual observations, ten completed stages and a released payload |

The simulator isolates this box from the other objects in the source scene. It renders a second overhead view of the fitted geometry after the pregrasp and checks it against the fit. Both observations reuse the original network proposals. This tests the measured grasp geometry and a virtual arm path. It does **not** establish clearance in the recorded clutter or accuracy of a physical camera mount.

The JSON contains image hashes, intrinsics, detection, filtering counts, virtual transforms, candidate decisions, contact frames and feedback. The optional NPZ is for local inspection. Keep it with the separately obtained research sample. Its rows follow the [GraspNet format](https://graspnetapi.readthedocs.io/en/latest/grasp_format.html). Reproduce the network input and trace the selected contact with the following code.

```python
import json
from pathlib import Path
import numpy as np

report = json.loads(Path("runs/box.json").read_text(encoding="utf-8"))
trial = report["simulation"]
with np.load("runs/box.npz", allow_pickle=False) as data:
    points = data["clean_camera_m"][data["network_indices"]].astype("float32")
    assert points.shape == (20000, 3)
    np.testing.assert_array_equal(data["decoded"][data["score_indices"]], data["roi_score"])
    chosen = next(event for event in trial["events"] if event["stage"] == "relocked")
    print(data["top_face_rows"][chosen["proposal_index"]])
    print(data["virtual_T_camera"], data["joint_transfer"].shape)
```

Use the box option only for upright boxes with a visible flat top. In this example the same option rejected the banana because it had no coherent rectangular top. Joint detector mode also rejected the cracker box when the class labels conflicted. The software does not silently switch detectors after a refusal.

## How much does the network change the grasp?

Keep the fitted object, measured top points and destination fixed. The [replay test](../tests/check_recorded_choice.py) takes the two files above and reruns the simulation without loading neural weights.

```sh
python tests/check_recorded_choice.py --report runs/box.json --rows runs/box.npz
```

| Proposals supplied to the task | Result on the recorded box |
| --- | --- |
| Unchanged | All ten joint paths matched the saved samples within 0.000001 rad. The final contact came from decoded index 70, index 5 on the top face. Both indices start at zero. |
| Selected proposal removed | A different candidate completed the transfer. The wrist contact frame shifted 108.7 mm and turned 5.86°. |
| All proposals removed | Preview failed. No simulated motion started. |

The contact shift measures the change in the selected grasp, independent of object localization accuracy. Exact indices and path lengths can change with the model, numerical libraries and input order. For an independent comparison with the vendor kinematics, take the NPZ to the [planning-only Noetic test](noetic.md#compare-the-recorded-box-path-with-the-kinova-urdf).

The [contact adapter](graspnet.md) compares each projected seed with optical Z at the same pixel before adding insertion depth. In a [controlled test](../tests/test_box_transfer.py), moving a seed 12 mm along either direction of its viewing ray preserves the image region and confidence. Both displaced seeds now stop before route generation.

## Other experiments

**1. Recorded example in camera coordinates.** The baseline's example provides an RGB frame, aligned depth, camera intrinsics, a depth conversion factor and a workspace mask. The first probe runs YOLO and Grounding DINO. The second adds Open3D and GraspNet.

```sh
python scripts/detect_image.py --image external/graspnet-baseline/doc/example_data/color.png --detector joint --target banana
python scripts/graspnet_probe.py --source external/graspnet-baseline --checkpoint models/checkpoint-rs.tar --models models --rows runs/banana.npz --out runs/banana.json
```

For a class in the YOLO vocabulary, joint mode requires a unique one-to-one match with Grounding DINO on the same frame. The default minimum intersection over union is 0.50. For a phrase outside that vocabulary, the report identifies the DINO-only decision. If several objects remain, supply `--selector leftmost`, `--selector rightmost` or a pixel such as `--selector 320,240`.

The selected banana regions overlapped at IoU 0.985. Of 344 decoded rows, 35 seed points fell inside the masked detector region and 12 met the score threshold of 0.20. Each row has 17 values in this order — score, width, height, depth, nine row-major rotation entries, XYZ and object ID. Lengths are in meters. This experiment stops before inverse kinematics.

To isolate YOLO, add `--detector yolo` to the probe command and choose new output names. The highest-scoring banana seed in that run was at (−20.64, −27.35, 442.75) mm in the optical frame. Its projected pixel was (609, 328). The median of the valid depths in the surrounding 5 × 5 pixels was 443 mm. This is a consistency check on one seed and the source depth image. It does not measure ground-truth localization error.

**2. Tagged box in a calibrated virtual scene.** This experiment uses no YOLO or DINO weights. It renders a tag and depth, detects the tag, checks its pose against the depth estimate and runs the external GraspNet weights on the surrounding cloud.

```sh
python scripts/arm_task.py --mode simulate --detector apriltag --generator graspnet --config config/arm.example.yaml --graspnet-source external/graspnet-baseline --graspnet-checkpoint models/checkpoint-rs.tar --angle 45 --out runs/tag-graspnet.json
```

In simulation, the command reads only the `graspnet` section of the example YAML. The adapter converts a parallel-jaw prediction to two possible three-pad orientations and checks material at each pad. The 45° example yielded 21 decoded poses, 18 in the object mask, 15 above the score cutoff and four candidate hand poses. One prediction can yield more than one orientation. Counts depend on floating-point operations, sampling and point order.

The planner previews all stages and checks the selected contact again after the pregrasp. The JSON report records both observations, candidate rejection reasons and each stage. The SVG shows closing directions. The NPZ contains the seven joint angles at each path sample. Use a new output name for each run.

To exercise the loaded detour, append `--obstacle .385 .11 .085 .2 .026 .17` and use a fresh report name. The first three numbers are the center of a simulated axis-aligned wall. The last three are its full dimensions, all in meters. In this test a direct transfer intersected the wall. The verified higher route used 108 transfer waypoints plus intermediate collision checks. The separate [MoveIt probe](noetic.md) tests a ROS occupancy map.
