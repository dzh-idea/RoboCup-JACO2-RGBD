"""Fail closed on absent calibration, stale samples, unobserved free space or grip loss."""
import numpy as np

from .geometry import rigid


def vector(value, n, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("expected {} finite values for {}".format(n, label))
    return a


def validate(cfg, hardware=False):
    c = cfg.copy()
    if hardware and c.get("hardware_enabled") is not True:
        raise ValueError("device configuration has hardware_enabled disabled")
    if c.get("mount") not in ("eye_in_hand", "fixed"):
        raise ValueError("expected eye_in_hand or fixed")
    extrinsic = "T_ee_camera" if c["mount"] == "eye_in_hand" else "T_world_camera"
    required = "frame optical_frame color depth info joint_states T_ee_tcp bounds table_z table_thickness " \
               "min_width max_width pair_span finger_clearance grasp_depth finger_below_tcp " \
               "observation_joints depth_scale max_age tf_tolerance observations scene_ttl task_timeout " \
               "stage_timeout approach lift release_gap speed_scale finger_open finger_closed " \
               "finger_tolerance min_resistance grip_curve contact_overtravel table_band min_depth max_depth"
    missing = [k for k in required.split() + [extrinsic] if c.get(k) is None]
    if missing:
        raise ValueError("missing measured/configured fields: " + ", ".join(missing))
    if c.get("calibration_verified") is not True:
        raise ValueError("calibration_verified must follow an independent calibration check")
    for k in ("frame", "optical_frame", "color", "depth", "info", "joint_states"):
        if not isinstance(c[k], str) or not c[k].strip():
            raise ValueError("empty " + k)
    if c["frame"].strip("/") == c["optical_frame"].strip("/"):
        raise ValueError("planning and optical frames must be distinct")
    if isinstance(c["table_z"], bool) or not isinstance(c["table_z"], (float, int)):
        raise ValueError("expected numeric table_z")
    for k in ("T_ee_tcp", extrinsic):
        c[k] = rigid(c[k], k)
    for k, n in [("bounds", 4), ("observation_joints", 7), ("finger_open", 3), ("finger_closed", 3)]:
        c[k] = vector(c[k], n, k)
    for k in ("table_thickness min_width max_width pair_span finger_clearance grasp_depth "
              "finger_below_tcp depth_scale max_age tf_tolerance scene_ttl task_timeout stage_timeout "
              "approach lift release_gap speed_scale finger_tolerance min_resistance contact_overtravel "
              "table_band min_depth max_depth").split():
        if isinstance(c[k], bool) or not isinstance(c[k], (float, int)):
            raise ValueError("expected number for " + k)
        c[k] = float(c[k])
        if not (np.isfinite(c[k]) and c[k] > 0):
            raise ValueError("invalid " + k)
    if type(c["observations"]) is not int or not 1 <= c["observations"] <= 5:
        raise ValueError("expected 1 to 5 observations")
    x, X, y, Y = c["bounds"]
    if not (np.isfinite(c["table_z"]) and x < X and y < Y and c["table_band"] <= .005
            and c["speed_scale"] <= .35 and c["release_gap"] <= .003
            and c["approach"] <= c["lift"] < .5 and c["tf_tolerance"] <= .05
            and c["max_depth"] > c["min_depth"] and c["min_width"] < c["max_width"]):
        raise ValueError("inconsistent support, sensing or motion limits")
    curve = c["grip_curve"] = np.asarray(c["grip_curve"], dtype=float)
    if (curve.ndim != 2 or curve.shape[1] != 4 or len(curve) < 2 or not np.isfinite(curve).all()
            or curve[0, 0] <= 0 or not np.all(np.diff(curve[:, 0]) > 0)
            or np.any(np.diff(curve[:, 1:], axis=0) > 0)
            or np.any(c["finger_open"] < 0) or np.any(c["finger_closed"] > 6800)
            or np.any(curve[:, 1:] <= c["finger_open"] + 2*c["finger_tolerance"])
            or np.any(curve[:, 1:] + c["contact_overtravel"] >= c["finger_closed"])
            or c["contact_overtravel"] <= c["min_resistance"]):
        raise ValueError("invalid gripper calibration curve or thresholds")
    return c


def check_tag(report, cam, obj):
    hit = report["selected"]
    if "T_camera_object" in hit:
        expected = rigid(cam) @ rigid(hit["T_camera_object"])
        report["depth_disagreement_m"] = float(np.linalg.norm(expected[:3,3]-obj.pose[:3,3]))
        size = vector(hit["object_size"], 3, "AprilTag object size")
        if (report["depth_disagreement_m"] > .005
                or abs(size[2]-obj.size[2]) > .008
                or np.max(abs(np.sort(size[:2])-np.sort(obj.size[:2]))) > .008):
            raise ValueError("AprilTag and depth disagree on object centre or dimensions")
        if expected[:3, 2] @ obj.pose[:3, 2] < np.cos(np.deg2rad(8)):
            raise ValueError("AprilTag and depth disagree on upright axis")
        if not obj.symmetric:
            long_axis = expected[:3, int(np.argmax(hit["object_size"][:2]))]
            if abs(long_axis @ obj.pose[:3,0]) < np.cos(np.deg2rad(8)):
                raise ValueError("AprilTag and depth disagree on footprint yaw")


def finger_targets(cfg, width):
    curve = cfg["grip_curve"]
    if not curve[0, 0] <= width <= curve[-1, 0]:
        raise ValueError("width outside calibrated finger feedback range")
    loaded = np.array([np.interp(width, curve[:, 0], curve[:, j]) for j in range(1, 4)])
    return loaded, loaded + cfg["contact_overtravel"]


def confirm(cfg, samples, width=None):
    a = np.array([vector(sample, 3, "finger feedback") for sample in samples])
    tol = cfg["finger_tolerance"]
    if len(a) < 3 or np.max(np.ptp(a, axis=0)) > tol:
        raise ValueError("missing or unstable gripper feedback")
    if width is None:
        if np.max(abs(a - cfg["finger_open"])) > tol:
            raise ValueError("gripper opening not confirmed")
        return "open_confirmed"
    grip, command = finger_targets(cfg, width)
    if (np.max(abs(a-grip)) > tol or np.min(command-a) < cfg["min_resistance"]
            or np.any(a >= cfg["finger_closed"] - tol)):
        raise ValueError("empty, jammed or uncertain grip")
    return "grip_confirmed"


def support_and_map(xyz, obj, dest, cfg, check_place=True):
    """Replace only calibrated support pixels by a box. Retain neighbouring objects."""
    points = xyz[np.isfinite(xyz).all(axis=2) & ~obj.mask]
    x, X, y, Y = cfg["bounds"]
    on_table = ((points[:, 0] >= x) & (points[:, 0] <= X)
                & (points[:, 1] >= y) & (points[:, 1] <= Y))
    h = points[:, 2] - cfg["table_z"]
    floor = on_table & (abs(h) <= cfg["table_band"])
    # A wrist view need not see the entire destination twice. Any new positive
    # observation of an obstruction still vetoes the old free-space estimate.
    radius = max(np.linalg.norm(obj.size[:2]), cfg["max_width"]) / 2 + .02
    x0, y0 = dest[:2, 3]
    if min(x0-x, X-x0, y0-y, Y-y0) < radius:
        raise ValueError("inadequate opening margin at table edge")
    offsets = points[:, :2] - dest[:2, 3]
    near = np.max(abs(offsets), axis=1) <= radius
    if np.any(near & (h > cfg["table_band"])):
        raise ValueError("place area obstructed")
    if check_place:
        # Include open fingers and margin, require actual support observations.
        grid = np.histogram2d(*offsets[near & floor].T, bins=12,
                              range=[[-radius, radius]]*2)[0]
        if not np.all(grid >= 1):
            raise ValueError("place area unseen or unsupported")
    # Only suppress surface voxels under the initial and final footprints.
    # A solid measured support box spans both footprints at all times.
    footprints = np.zeros(len(points), dtype=bool)
    for pose in (obj.pose, dest):
        local = (points[:, :2]-pose[:2, 3]) @ pose[:2, :2]
        footprints |= np.all(abs(local) <= obj.size[:2]/2 + .012, axis=1)
    return points[~(floor & footprints)].astype(np.float32)

