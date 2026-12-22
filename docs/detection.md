# Target selection with YOLO and Grounding DINO

[Overview](integration.md) · [Model sources and commands](inference.md) · [Grasp proposals](graspnet.md)

The [detector](../src/robocup_grasp/detection.py) takes an RGB8 image, a timestamp and a target phrase. It converts the array to BGR for YOLO and retains RGB for DINO. Both detections use the original image bounds `[xmin, ymin, xmax, ymax]` and the same clock. The [single-image probe](../scripts/detect_image.py) uses zero for an absent capture time and stops at detection.

| Decision | Rule |
| --- | --- |
| Confidence | The defaults are 0.35 for each detector and 0.25 for DINO text. Within each model and class, retain the stronger box for duplicates with intersection over union (IoU) at least 0.85. |
| Known class in `joint` mode | Use the loaded YOLO vocabulary. Require equal counts and unique one-to-one same-class matches with IoU at least 0.50. Average the box coordinates and preserve both scores. |
| Open vocabulary | Require DINO to match the full phrase. A conflicting class on the same region vetoes selection. |
| Multiple instances | Use `--selector leftmost`, `rightmost` or an image pixel such as `320,240`. The controller rejects centers separated by less than 2 pixels for horizontal ordering and pixels shared by multiple instances. |
| Recheck | Reproject the world center from the new wrist view and verify the dimensions, principal axis and signed contact frame before the final approach. |

The `vision.aliases` mapping can normalize labels while preserving qualifiers such as color. Single-model modes consult only their selected detector. Inspect `reason` and the individual detections in the JSON. The single-image command returns 2 for a rejected target and 1 for input or model errors.

Use matching DINO configuration, preprocessing settings, vocabulary, special tokens and tokenizer files from one revision. Load only trusted local weights. YOLO checkpoints may contain serialized Python objects. The repository omits team-trained weights.
