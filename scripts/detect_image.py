#!/usr/bin/env python3
"""Run real inference on one still image, independent of ROS and hardware."""
import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.detection import Detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--detector", choices=("yolo", "dino", "joint"), default="joint")
    parser.add_argument("--selector", help="leftmost, rightmost, or x,y pixel")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--yolo-weights", default="models/yolov8s.pt")
    parser.add_argument("--dino-model", default="models/grounding-dino-tiny")
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--dino-conf", type=float, default=0.35)
    parser.add_argument("--text-conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.5)
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image:
            rgb = np.asarray(image.convert("RGB"))
        with redirect_stdout(sys.stderr):
            detector = Detector(args.detector, vars(args))
            # No capture clock for a still: zero is reserved for this non-ROS probe.
            report = detector.detect(rgb, 0.0, args.target, args.selector)
        packages = ["torch"]
        if args.detector != "dino":
            packages.append("ultralytics")
        if args.detector != "yolo":
            packages.append("transformers")
        report.update(image=args.image.name, device=args.device,
                      sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                      versions={name: version(name) for name in packages})
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["selected"] else 2
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
