"""One entry point. No ROS imports or hardware clients on the default route."""
import argparse
import json
import signal
import sys
import threading
from pathlib import Path

import numpy as np

from .offline import Simulation, fixture_config, replay
from .task import Task
from .validation import validate


def parse(args):
    p = argparse.ArgumentParser(description="Fixed-base JACO2 RGB-D task")
    p.add_argument("--mode", choices=["offline", "simulate", "plan", "hardware"], default="offline")
    p.add_argument("--config", type=Path)
    p.add_argument("--target", help="single class or phrase on a real RGB observation")
    p.add_argument("--place", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--selector", help="leftmost, rightmost or x,y")
    p.add_argument("--detector", choices=["joint", "yolo", "dino", "apriltag"],
                   help="joint for RGB-D captures by default, apriltag to render a tagged box")
    p.add_argument("--generator", choices=["geometry", "graspnet"])
    p.add_argument("--graspnet-source", type=Path, help="trusted local baseline checkout")
    p.add_argument("--graspnet-checkpoint", type=Path, help="trusted RealSense checkpoint")
    p.add_argument("--sample", type=Path, help="recorded aligned RGB-D .npz")
    p.add_argument("--angle", type=float, default=0., help="fixture rotation in degrees")
    p.add_argument("--cylinder", action="store_true", help="use a synthetic cylindrical fixture")
    p.add_argument("--obstacle", type=float, nargs=6, action="append", default=[],
                   metavar=("X", "Y", "Z", "DX", "DY", "DZ"),
                   help="fixed virtual box centre and full dimensions in metres, repeatable")
    p.add_argument("--enable-real-motion", action="store_true")
    p.add_argument("--out", type=Path, help="JSON report; optional matching SVG and joint path NPZ")
    a = p.parse_args(args)
    if (a.mode == "hardware") != a.enable_real_motion:
        p.error("hardware mode requires --enable-real-motion exclusively")
    if a.sample and a.mode != "offline":
        p.error("recordings are offline only")
    if a.obstacle:
        if a.sample or a.mode not in ("offline", "simulate"):
            p.error("virtual obstacles require a generated fixture")
        if any(not np.isfinite(b).all() or min(b[3:]) <= 0 for b in a.obstacle):
            p.error("each obstacle needs a finite centre and positive dimensions")
    if (a.graspnet_source or a.graspnet_checkpoint) and a.generator != "graspnet":
        p.error("specify --generator graspnet when overriding its files")
    if a.mode in ("plan", "hardware") or a.sample:
        a.detector = a.detector or "joint"
        if not (a.target and a.place and a.config) or a.angle or a.cylinder:
            p.error("real observations require --target, --place and --config; no synthetic options")
    else:
        if (a.target or a.selector or a.detector not in (None, "apriltag")
                or (a.config and a.generator != "graspnet")):
            p.error("use --sample for recorded observations or --detector apriltag for a tagged fixture")
        if a.detector == "apriltag" and a.cylinder:
            p.error("the synthetic AprilTag is mounted on the box only")
        if a.generator == "graspnet" and not a.config:
            p.error("supply --config with the graspnet section")
        if a.place is None:
            a.place = [.37, .22, 0.]
    if not np.isfinite([*a.place, a.angle]).all():
        p.error("nonfinite coordinate")
    if a.out:
        if a.out.suffix.lower() != ".json":
            p.error("--out must name a new JSON report")
        outputs = [a.out, a.out.with_suffix(".svg")]
        if a.mode in ("hardware", "simulate"):
            outputs.append(a.out.with_suffix(".npz"))
        if any(f.exists() or f.is_symlink() for f in outputs):
            p.error("output already exists; use a new --out basename to preserve input and evidence")
        try:
            a.out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            p.error("cannot create output directory: " + str(err))
    return a


def render(report, path):
    """Portable candidate plots with signed closing direction and decision."""
    import html
    items = report.get("candidates", [])
    if not items:
        return
    rows = []
    for i, candidate in enumerate(items):
        chosen = report.get("selected") == i
        color = "#017366" if chosen else "#b23d34" if "rejected" in candidate else "#36547c"
        y = 90 + 80*i
        x1, y1 = candidate["closing_axis"][:2]
        theta = np.degrees(np.arctan2(-y1, x1))
        note = candidate.get("rejected", "geometric candidate")
        if "score" in candidate:
            note = "score %.3f   /   joint travel %.2f rad   /   clearance %.1f mm" % (
                candidate["score"], candidate["joint_travel_rad"], candidate["clearance_m"]*1000)
        label = "SELECTED" if chosen else "CANDIDATE"
        rows.append(f'<g fill="{color}"><path transform="translate(58 {y}) rotate({theta})" '
                    'd="M-31 -2 H18 V-8 L32 0 L18 8 V2 H-31 Z"/>'
                    f'<text x="115" y="{y-5}" font-weight="bold">{label} {i} · '
                    f'{candidate["width"]*1000:.1f} mm</text>'
                    f'<text x="115" y="{y+17}">{html.escape(note[:85])}</text></g>')
    with path.open("x", encoding="utf-8") as stream:
        stream.write('<svg xmlns="http://www.w3.org/2000/svg" width="910" height="{}" '
                    'font-family="sans-serif" font-size="15"><rect width="100%" height="100%" fill="white"/>'
                    '<text x="22" y="32" font-size="19">TCP +X in planning XY · right +X, up +Y</text>{}</svg>'
                     .format(60+80*len(items), "".join(rows)))


def add_network(cfg, args):
    from .graspnet_adapter import GraspNetwork
    if args.graspnet_source:
        cfg["graspnet"]["source"] = args.graspnet_source
    if args.graspnet_checkpoint:
        cfg["graspnet"]["checkpoint"] = args.graspnet_checkpoint
    cfg["network"] = GraspNetwork(cfg)


def main(args=None):
    a = parse(args)
    cancelled = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: cancelled.set())
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    backend = None
    try:
        if a.mode in ("plan", "hardware") or a.sample:
            import yaml
            from .detection import Detector
            cfg = validate(yaml.safe_load(a.config.read_text(encoding="utf-8")), a.mode == "hardware")
            cfg["generator"] = a.generator or ("geometry" if a.detector == "apriltag" else "graspnet")
            if a.detector == "apriltag":
                from .apriltag import AprilTagDetector
                detector = AprilTagDetector(cfg["apriltag"])
            else:
                detector = Detector(a.detector, cfg["vision"])
            if cfg["generator"] == "graspnet":
                add_network(cfg, a)
            if a.sample:
                report = replay(a.sample, detector, a.target, a.selector, a.place, cfg)
            else:
                from .ros_backend import RosBackend
                backend = RosBackend(cfg, detector, a.target, a.selector, a.mode == "hardware")
        else:
            cfg = fixture_config()
            if a.generator == "graspnet":
                import yaml
                cfg["generator"] = a.generator
                cfg["graspnet"] = yaml.safe_load(a.config.read_text(encoding="utf-8"))["graspnet"]
                add_network(cfg, a)
            obstacles = [(b[:3], b[3:]) for b in a.obstacle]
            backend = Simulation(cfg, a.angle, a.cylinder, obstacles, tagged=a.detector == "apriltag")
        if backend is not None:
            mode = "plan" if a.mode == "offline" else a.mode
            report = Task(backend, cfg, a.place, mode, cancelled.is_set).run()
            report["mode"] = a.mode
            if isinstance(backend, Simulation):
                report["source"] = ("synthetic RGB-D + AprilTag + MuJoCo kinematics; no ROS"
                                    if backend.tagged else
                                    "synthetic depth + MuJoCo kinematics; no detector or ROS")
                report["generator"] = cfg.get("generator", "geometry")
                if backend.obstacles:
                    report["virtual_obstacles"] = [dict(centre_m=p, size_m=s)
                                                   for p, s in backend.obstacles]
    except Exception as err:
        report = dict(status="failed", mode=a.mode, error=str(err) or type(err).__name__)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    print(text)
    if a.out:
        try:
            with a.out.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
            if getattr(backend, "paths", None):
                with a.out.with_suffix(".npz").open("xb") as stream:
                    np.savez_compressed(stream, **backend.paths)
            render(report, a.out.with_suffix(".svg"))
        except OSError as err:
            print("Could not save evidence; see the task result above:", err, file=sys.stderr)
            return 1
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())

