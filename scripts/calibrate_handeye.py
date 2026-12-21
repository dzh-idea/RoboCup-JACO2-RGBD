#!/usr/bin/env python3
"""Estimate T_ee_camera from paired wrist poses and a stationary AprilTag."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.apriltag import TagReader, calibrate


def run(samples, tf_tolerance, max_reprojection_px):
    errors = []
    with np.load(samples, allow_pickle=False) as data:
        provenance = "unspecified"
        if "synthetic" in data:
            flag = data["synthetic"].item()
            if type(flag) is not bool:
                raise ValueError("synthetic must be a scalar bool")
            if flag:
                provenance = "synthetic"
        wrist, stamps, tf_stamps = data["T_world_ee"], data["stamp"], data["tf_stamp"]
        reference = data["T_world_tag_reference"] if "T_world_tag_reference" in data else None
        if ("rgb" in data) == ("T_camera_tag" in data):
            raise ValueError("provide either rectified rgb or T_camera_tag, exclusively")
        if "rgb" in data:
            reader = TagReader(data["family"].item(), data["id"].item(),
                               data["tag_size"].item(), max_reprojection_px)
            images, k = data["rgb"], data["K"]
            if (images.ndim != 4 or len(images) != stamps.size or
                    k.shape not in ((3, 3), (len(images), 3, 3))):
                raise ValueError("unaligned image and intrinsic arrays")
            tags = []
            for i, image in enumerate(images):
                try:
                    tag, _, residual = reader.read(image, k if k.ndim == 2 else k[i])
                except ValueError as exc:
                    raise ValueError("image {}: {}".format(i, exc)) from exc
                tags.append(tag)
                errors.append(residual)
        else:
            tags = data["T_camera_tag"]
    result = calibrate(wrist, tags, stamps, tf_stamps, reference, tf_tolerance)
    result["provenance"] = provenance
    if provenance == "synthetic" and reference is not None:
        result["baseline"] = "synthetic_reference"
    result["input"] = "rectified RGB" if errors else "supplied tag poses"
    result["reprojection_px"] = errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tf-tolerance", type=float, default=.025)
    parser.add_argument("--max-reprojection-px", type=float, default=1.5)
    args = parser.parse_args()
    try:
        if args.out and (args.out.suffix.lower() != ".json" or
                         args.out.resolve() == args.samples.resolve()):
            raise ValueError("--out must be a JSON report separate from the input samples")
        result = run(args.samples, args.tf_tolerance, args.max_reprojection_px)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
        return 0 if result["passed"] else 2
    except Exception as exc:
        print(json.dumps(dict(passed=False, error=str(exc))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
