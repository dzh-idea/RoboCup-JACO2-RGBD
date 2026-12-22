#!/usr/bin/env python3
"""Run GraspNet on its RGB-D example, optionally transferring a fitted box to MuJoCo."""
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
from robocup_grasp.geometry import deproject
from robocup_grasp.graspnet_adapter import GraspNetwork, select_roi


def run(args):
    if args.rows and (args.rows.suffix.lower() != ".npz" or args.rows.exists()
                      or args.rows.is_symlink()):
        raise ValueError("--rows must name a new .npz file")
    if args.out and (args.out.suffix.lower() != ".json" or args.out.exists()
                     or args.out.is_symlink()):
        raise ValueError("--out must name a new .json file")
    if args.simulate_box is not None and not np.isfinite(args.simulate_box).all():
        raise ValueError("invalid virtual destination")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    g = cfg["graspnet"]
    for key in ("source", "checkpoint"):
        if getattr(args, key):
            g[key] = getattr(args, key)
    root = Path(g["source"])/"doc/example_data"
    data = loadmat(root/"meta.mat")
    k = data["intrinsic_matrix"]
    rgb = np.asarray(Image.open(root/"color.png").convert("RGB"))
    depth = np.asarray(Image.open(root/"depth.png"))
    factor = float(data["factor_depth"].item())
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("invalid depth conversion")
    z = depth / factor
    mask = np.asarray(Image.open(root/"workspace_mask.png")).astype(bool)
    if z.shape != rgb.shape[:2] or mask.shape != z.shape:
        raise ValueError("sample dimensions disagree")
    xyz = deproject(z, k, 1., np.eye(4), {})
    mask &= np.isfinite(xyz).all(axis=2)
    if args.models:
        cfg["vision"].update(yolo_weights=str(args.models/"yolov8s.pt"),
                             dino_model=str(args.models/"grounding-dino-tiny"))
    report = Detector(args.detector, cfg["vision"]).detect(rgb, 0., args.target, args.selector)
    if not report["selected"]:
        return dict(detection=report, status="rejected", error=report["reason"])
    engine = GraspNetwork(cfg)
    evidence = {} if args.rows else None
    rows, stats = engine.predict(xyz[mask], evidence)
    x0, y0, x1, y1 = report["selected"]["box"]
    vv, uu = np.ogrid[:z.shape[0], :z.shape[1]]
    roi = mask & (uu >= x0) & (uu < x1) & (vv >= y0) & (vv < y1)
    filtered, counts = select_roi(rows, roi, k, g["score"], z, evidence)
    stats.update(counts)
    result = dict(status="candidates" if len(filtered) else "rejected",
                  frame="example camera optical, metres; no measured arm transform",
                  color_sha256=hashlib.sha256((root/"color.png").read_bytes()).hexdigest(),
                  depth_sha256=hashlib.sha256((root/"depth.png").read_bytes()).hexdigest(),
                  intrinsics=k.tolist(), metres_per_unit=1. / factor,
                  detection=report, score_threshold=g["score"], count=stats,
                  top=filtered[0].tolist() if len(filtered) else None)
    if not len(filtered):
        result["error"] = "no scored GraspNet seed agrees with observed target depth"
    if evidence is not None:
        evidence.update(decoded=rows, roi_score=filtered, detector_mask=roi, K=k)
    if args.simulate_box is not None and len(filtered):
        from robocup_grasp.box_transfer import transfer
        try:
            trial = transfer(xyz, mask, report["selected"]["box"], k, filtered, g,
                             [*args.simulate_box, 0.], evidence)
        except ValueError as err:
            trial = dict(status="failed", error=str(err))
        result.update(simulation=trial, status=trial["status"])
    if args.rows:
        args.rows.parent.mkdir(exist_ok=True, parents=True)
        with args.rows.open("xb") as stream:
            np.savez_compressed(stream, **evidence)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/arm.example.yaml"))
    parser.add_argument("--target", default="banana")
    parser.add_argument("--detector", choices=("joint","yolo","dino"), default="joint")
    parser.add_argument("--selector")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--rows", type=Path, help="new private NPZ of cleaned geometry, filters and paths")
    parser.add_argument("--out", type=Path, help="new JSON report")
    parser.add_argument("--simulate-box", type=float, nargs=2, metavar=("X", "Y"),
                        help="simulate an isolated upright box with a virtual drop location in m")
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            report = run(args)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
        return 0 if report["status"] in ("candidates", "simulated") else 2
    except Exception as exc:
        print(json.dumps(dict(error=str(exc), status="failed")), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

