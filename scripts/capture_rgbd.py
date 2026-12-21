#!/usr/bin/env python3
"""Operator-triggered ROS1 recording only. No motion, publishers or scene writes."""
import argparse
from collections import deque
from pathlib import Path
import sys
import threading
import time

import numpy as np
import yaml

# Preserve catkin's generated robocup_grasp.srv package before a source fallback.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.geometry import check_stamp, rigid
from robocup_grasp.kinova import CONTINUOUS, position_error


def settings(path, handeye):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys = ["color", "info", "frame", "optical_frame", "joint_states"]
    if not handeye:
        keys.append("depth")
    for key in keys:
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError("missing " + key)
    if cfg["frame"] == cfg["optical_frame"]:
        raise ValueError("world and optical frame must differ")
    for key in ("max_age", "tf_tolerance", "stage_timeout"):
        if not np.isfinite(float(cfg[key])) or cfg[key] <= 0:
            raise ValueError("invalid " + key)
    if cfg["tf_tolerance"] > .05:
        raise ValueError("tf_tolerance must be <= 0.05 seconds")
    if handeye:
        if cfg.get("mount") != "eye_in_hand":
            raise ValueError("handeye samples require a wrist camera")
        from robocup_grasp.apriltag import TagReader
        spec = cfg["apriltag"]
        reader = TagReader(spec["family"], spec["id"], spec["tag_size"],
                           spec.get("max_reprojection_px", 1.5))
        return cfg, reader
    if cfg.get("mount") not in ("eye_in_hand", "fixed") or cfg.get("calibration_verified") is not True:
        raise ValueError("replay recording requires a verified camera mount")
    extrinsic = "T_ee_camera" if cfg["mount"] == "eye_in_hand" else "T_world_camera"
    cfg[extrinsic] = rigid(cfg.get(extrinsic), extrinsic)
    if cfg.get("depth_scale") is None or not np.isfinite(cfg["depth_scale"]) or cfg["depth_scale"] <= 0:
        raise ValueError("supply measured depth_scale")
    return cfg, None


class JointWindow:
    """Require measured arm feedback bracketing the exposure on both clocks."""

    def __init__(self, names):
        self.names = names
        self.lock = threading.Lock()
        self.rows = deque(maxlen=2048)

    def receive(self, msg):
        t = msg.header.stamp.to_sec()
        values = dict(zip(msg.name, msg.position))
        with self.lock:
            if (not np.isfinite(t) or t <= 0 or len(values) != len(msg.name)
                    or len(msg.name) != len(msg.position) or any(k not in values for k in self.names)
                    or (self.rows and self.rows[-1][0] >= t)):
                self.rows.clear()
                return
            q = np.array([values[k] for k in self.names], dtype=float)
            if not np.isfinite(q).all():
                self.rows.clear()
                return
            self.rows.append((t, time.monotonic(), q))

    def after(self, trigger):
        with self.lock:
            return [r for r in self.rows if r[1] >= trigger]

    @staticmethod
    def stationary(rows, stamp, now, wall_now):
        before = [i for i, r in enumerate(rows) if r[0] <= stamp - .25]
        after = [i for i, r in enumerate(rows) if r[0] >= stamp + .10]
        if not before or not after:
            raise ValueError("no fresh joint samples on both sides of exposure")
        window = rows[before[-1]:after[0]+1]
        clocks = np.array([r[:2] for r in window])
        latest = rows[-1]
        if (np.max(np.diff(clocks, axis=0)) > .11 or np.any(np.diff(clocks[:, 0]) <= 0)
                or not 0 <= now - latest[0] <= .5 or not 0 <= wall_now - latest[1] <= .5
                or not 0 <= wall_now - window[-1][1] <= .5):
            raise ValueError("stale or discontinuous joint stream")
        positions = np.stack([r[2] for r in window])
        positions[:, CONTINUOUS] = np.unwrap(positions[:, CONTINUOUS], axis=0)
        if np.max(np.ptp(positions, axis=0)) > .003:
            raise ValueError("arm moved during exposure window")
        index = int(np.argmin(abs(clocks[:, 0] - stamp)))
        return dict(joints=positions[index], joint_stamp=window[index][0])


def collect_one(ros, camera, joints, reader):
    trigger = time.monotonic()
    cfg = camera.cfg

    def guard():
        if ros.is_shutdown():
            raise InterruptedError("ROS shutdown")
        if time.monotonic() - trigger > cfg["stage_timeout"]:
            raise TimeoutError("image, TF or joint feedback unavailable")

    while True:
        guard()
        rows = joints.after(trigger)
        if rows and min(rows[-1][i] - rows[0][i] for i in (0, 1)) >= .25:
            break
        time.sleep(.01)
    _, frame = camera.snapshot(guard)
    while True:
        guard()
        rows = joints.after(trigger)
        if rows and rows[-1][0] >= frame["stamp"] + .10:
            break
        time.sleep(.01)
    now = ros.Time.now().to_sec()
    frame.update(joints.stationary(rows, frame["stamp"], now, time.monotonic()))
    check_stamp(frame["stamp"], frame["tf_stamp"], now, cfg)
    if reader is not None:
        _, _, error = reader.read(frame["rgb"], frame["K"])
        frame["reprojection_px"] = error
    else:
        z = frame["depth"].astype(float) * frame["scale"]
        if not np.any(np.isfinite(z) & (z >= cfg["min_depth"]) & (z <= cfg["max_depth"])):
            raise ValueError("no valid aligned depth in range")
    guard()
    return frame


def bundle(frames, cfg, handeye):
    if not handeye:
        return frames[0]
    spec = cfg["apriltag"]
    data = {key: np.stack([frame[key] for frame in frames])
            for key in frames[0] if key not in ("frame", "optical_frame")}
    data.update(frame=cfg["frame"], optical_frame=cfg["optical_frame"],
                family=spec["family"], id=spec["id"], tag_size=spec["tag_size"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("handeye", "replay"), required=True)
    parser.add_argument("--count", type=int, help="handeye only, default 25")
    args = parser.parse_args()
    handeye = args.mode == "handeye"
    if args.count is not None and (not handeye or args.count < 25):
        parser.error("--count requires handeye mode and a value >= 25")
    if args.out.suffix.lower() != ".npz" or args.out.exists():
        parser.error("choose a new .npz file")
    count = (args.count or 25) if handeye else 1
    cfg, reader = settings(args.config, handeye)
    import rospy
    from sensor_msgs.msg import JointState
    from robocup_grasp.ros_scene import Capture, JOINTS
    rospy.init_node("robocup_capture_rgbd", anonymous=True, disable_rosout=True)
    camera = Capture(cfg, handeye)
    joints = JointWindow(JOINTS)
    subscription = rospy.Subscriber(cfg["joint_states"], JointState, joints.receive, queue_size=50)
    frames = []
    try:
        while len(frames) < count and not rospy.is_shutdown():
            command = input("[{}/{}] Enter after settling, q to cancel: ".format(
                len(frames)+1, count)).strip()
            if command.lower() == "q":
                return 2
            if command:
                continue
            try:
                sample = collect_one(rospy, camera, joints, reader)
                if frames and (sample["stamp"] <= frames[-1]["stamp"] or
                               sample["rgb"].shape != frames[0]["rgb"].shape):
                    raise ValueError("clock reset or resolution change")
                if any(position_error(sample["joints"], old["joints"]) < .003 for old in frames):
                    raise ValueError("duplicate arm configuration")
            except (TimeoutError, ValueError) as error:
                print("Rejected:", error, file=sys.stderr)
                continue
            frames.append(sample)
            print("Accepted {} at {:.9f} s".format(len(frames), sample["stamp"]))
    finally:
        subscription.unregister()
    if len(frames) != count or rospy.is_shutdown():
        return 2
    data = bundle(frames, cfg, handeye)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print("Saved", args.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError, InterruptedError):
        sys.exit(2)
    except Exception as error:
        print("Capture failed:", error, file=sys.stderr)
        sys.exit(1)
