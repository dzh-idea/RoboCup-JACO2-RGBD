#!/usr/bin/env python3
"""Camera-frame test on the original GraspNet example. No planning or motor APIs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from contextlib import redirect_stdout

import numpy as np
from PIL import Image
from scipy.io import loadmat
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.detection import Detector
from robocup_grasp.graspnet_adapter import GraspNetwork, select_roi


def run(args):
    if args.rows and (args.rows.suffix.lower() != ".npz" or args.rows.exists()
                      or args.rows.is_symlink()):
        raise ValueError("--rows must name a new .npz file")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    g = cfg["graspnet"]
    for key in ("source", "checkpoint"):
        if getattr(args, key):
            g[key] = getattr(args, key)
    root = Path(g["source"])/"doc/example_data"
    data = loadmat(root/"meta.mat")
    k = data["intrinsic_matrix"]
    rgb = np.asarray(Image.open(root/"color.png").convert("RGB"))
    z = np.asarray(Image.open(root/"depth.png")) / float(data["factor_depth"].item())
    mask = np.asarray(Image.open(root/"workspace_mask.png")).astype(bool) & (z > 0)
    if z.shape != rgb.shape[:2] or mask.shape != z.shape:
        raise ValueError("sample dimensions disagree")
    if args.models:
        cfg["vision"].update(yolo_weights=str(args.models/"yolov8s.pt"),
                             dino_model=str(args.models/"grounding-dino-tiny"))
    report = Detector(args.detector, cfg["vision"]).detect(rgb, 0., args.target, args.selector)
    if not report["selected"]:
        return dict(detection=report, status="rejected")
    v, u = np.nonzero(mask)
    points = np.stack([u, v, np.ones_like(u)], 1) @ np.linalg.inv(k).T * z[mask, None]
    engine = GraspNetwork(cfg)
    rows, stats = engine.predict(points)
    x0, y0, x1, y1 = report["selected"]["box"]
    vv, uu = np.ogrid[:z.shape[0], :z.shape[1]]
    roi = mask & (uu >= x0) & (uu < x1) & (vv >= y0) & (vv < y1)
    filtered, counts = select_roi(rows, roi, k, g["score"])
    stats.update(counts)
    if args.rows:
        args.rows.parent.mkdir(exist_ok=True, parents=True)
        with args.rows.open("xb") as stream:
            np.savez_compressed(stream, decoded=rows, roi_score=filtered)
    return dict(status="candidates" if len(filtered) else "rejected",
                frame="example camera optical, metres; no world TF, IK or execution",
                color_sha256=hashlib.sha256((root/"color.png").read_bytes()).hexdigest(),
                detection=report, score_threshold=g["score"], count=stats,
                top=filtered[0].tolist() if len(filtered) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/arm.example.yaml"))
    parser.add_argument("--target", default="banana")
    parser.add_argument("--detector", choices=("joint","yolo","dino"), default="joint")
    parser.add_argument("--selector")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--rows", type=Path)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            report = run(args)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["status"] == "candidates" else 2
    except Exception as exc:
        print(json.dumps(dict(error=str(exc), status="failed")), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

