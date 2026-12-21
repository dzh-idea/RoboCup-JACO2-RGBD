"""AprilTag ROI and eye-in-hand calibration for rectified RGB observations."""
from itertools import product

import cv2
import numpy as np

from .detection import ALIASES, _select, _words
from .geometry import rigid


FAMILIES = {"tag16h5": "DICT_APRILTAG_16h5", "tag25h9": "DICT_APRILTAG_25h9",
            "tag36h10": "DICT_APRILTAG_36h10", "tag36h11": "DICT_APRILTAG_36h11"}


def _transform(rotation, translation):
    value = np.eye(4)
    value[:3, :3] = rotation
    value[:3, 3] = np.asarray(translation).reshape(3)
    return rigid(value)


def _angle(matrix):
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1))))


def _intrinsics(k):
    k = np.asarray(k, dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]):
        raise ValueError("invalid rectified camera intrinsics")
    return k.copy()


def _dictionary(family):
    if family not in FAMILIES:
        raise ValueError("set measured AprilTag family: " + ", ".join(FAMILIES))
    if not hasattr(getattr(cv2, "aruco", None), "ArucoDetector"):
        raise RuntimeError("OpenCV with cv2.aruco.ArucoDetector required; see requirements-vision.txt")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILIES[family]))


def tag_corners(rgb, family):
    """Return only observed IDs and corners. No physical size or intrinsics implied."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("expected a nonempty RGB8 observation")
    dictionary = _dictionary(family)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    reader = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = reader.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return [] if ids is None else [(int(i), c.reshape(4, 2).astype(float))
                                   for i, c in zip(ids.ravel(), corners)]


class TagReader:
    """Match one physical tag. Coordinates use +X right, +Y up, +Z out of print."""

    def __init__(self, family, tag_id, tag_size, max_reprojection_px=1.5):
        dictionary = _dictionary(family)
        if type(tag_id) is not int or not 0 <= tag_id < len(dictionary.bytesList):
            raise ValueError("missing or invalid AprilTag id for family")
        if (tag_size is None or not np.isfinite(tag_size) or tag_size <= 0
                or not np.isfinite(max_reprojection_px) or max_reprojection_px <= 0):
            raise ValueError("invalid tag_size or max_reprojection_px")
        self.tag_id, self.family, self.limit = tag_id, family, max_reprojection_px
        self.corners = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]],
                                dtype=float) * (tag_size / 2)

    def read(self, rgb, k):
        k = _intrinsics(k)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or
                not 0 <= k[0, 2] < rgb.shape[1] or not 0 <= k[1, 2] < rgb.shape[0]):
            raise ValueError("expected rectified RGB8 and matching intrinsics")
        matches = [uv for i, uv in tag_corners(rgb, self.family) if i == self.tag_id]
        if not len(matches):
            raise ValueError("tag_not_found")
        if len(matches) != 1:
            raise ValueError("duplicate_tag_id")
        uv = matches[0]
        # IPPE returns two planar pose hypotheses. A small pixel residual alone
        # cannot resolve a near tie between materially different orientations.
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            self.corners, uv, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for r, t in zip(rotations, translations):
            if not np.isfinite(r).all() or not np.isfinite(t).all():
                continue
            r, t = cv2.solvePnPRefineLM(self.corners, uv, k, None, r, t)
            camera_tag = _transform(cv2.Rodrigues(r)[0], t)
            R, origin = camera_tag[:3, :3], camera_tag[:3, 3]
            if R[:, 2] @ origin >= 0 or np.any((self.corners @ R.T + origin)[:, 2] <= 0):
                continue
            pixels = cv2.projectPoints(self.corners, r, t, k, None)[0].reshape(4, 2)
            error = float(np.sqrt(np.mean(np.sum((uv - pixels)**2, axis=1))))
            if np.isfinite(error):
                candidates.append((error, camera_tag))
        candidates.sort(key=lambda pair: pair[0])
        if not candidates or candidates[0][0] > self.limit:
            raise ValueError("tag_pose_or_reprojection_failed")
        best, transform = candidates[0]
        for error, alternative in candidates[1:]:
            if (error - best < .25 and
                    _angle(transform[:3, :3].T @ alternative[:3, :3]) > 3.):
                raise ValueError("ambiguous_planar_tag_pose")
        return transform, uv, best


class AprilTagDetector:
    def __init__(self, config):
        required = ("family", "id", "tag_size", "target", "tag_T_object", "object_size")
        missing = [name for name in required if config.get(name) is None]
        if missing:
            raise ValueError("missing measured AprilTag settings: " + ", ".join(missing))
        self.reader = TagReader(config["family"], config["id"], config["tag_size"],
                                config.get("max_reprojection_px", 1.5))
        self.tag_object = rigid(config["tag_T_object"], "tag_T_object")
        self.size = np.asarray(config["object_size"], dtype=float)
        if self.size.shape != (3,) or not np.isfinite(self.size).all() or self.size.min() <= 0:
            raise ValueError("object_size must be three positive lengths in metres")
        self.vertices = np.array(list(product([-.5, .5], repeat=3))) * self.size
        name = _words(config["target"])
        self.name = ALIASES.get(name, name)
        self.k = None

    def set_intrinsics(self, k):
        self.k = _intrinsics(k)

    def detect(self, rgb, stamp, target, selector=None):
        if self.k is None:
            raise ValueError("AprilTag requires matching rectified intrinsics")
        stamp = float(stamp)
        if not np.isfinite(stamp) or stamp < 0:
            raise ValueError("invalid AprilTag image timestamp")
        h, w = rgb.shape[:2]
        name = _words(target)
        report = dict(mode="apriltag", requested=target, target=self.name, stamp=stamp,
                      size_wh=[w, h], yolo=[], dino=[], apriltag=[], selected=None,
                      selector=selector, reason="tag_target_mismatch")
        if ALIASES.get(name, name) != self.name:
            return report
        try:
            cam_tag, corners, error = self.reader.read(rgb, self.k)
        except ValueError as exc:
            return dict(report, reason=str(exc))
        cam_object = cam_tag @ self.tag_object
        hit = dict(source="apriltag", label=self.name, stamp=stamp, id=self.reader.tag_id,
                   family=self.reader.family, corners=corners.tolist(), reprojection_px=error,
                   T_camera_tag=cam_tag.tolist(), T_camera_object=cam_object.tolist(),
                   object_size=self.size.tolist())
        report["apriltag"].append(hit)
        # Project the physical 3D envelope. Using only the printed square would
        # crop the object and remove valid depth returns from the RGB-D stage.
        vertices = self.vertices @ cam_object[:3, :3].T + cam_object[:3, 3]
        if np.any(vertices[:, 2] <= 0):
            return dict(report, reason="object_behind_camera")
        uvw = vertices @ self.k.T
        uv = uvw[:, :2] / uvw[:, 2:]
        if not np.isfinite(uv).all() or uv.min() <= 0 or np.any(uv >= [w, h]):
            return dict(report, reason="object_outside_image")
        hit["box"] = np.r_[uv.min(axis=0), uv.max(axis=0)].tolist()
        selected, reason = _select([hit], selector)
        return dict(report, selected=selected, reason="apriltag/" + reason)


def calibrate(world_ee, camera_tag, stamp, tf_stamp, reference=None, tf_tolerance=.025):
    """Park hand-eye fit with all-sample fixed-target residuals. No outlier trimming."""
    world_ee, camera_tag = (np.asarray(x, dtype=float) for x in (world_ee, camera_tag))
    stamp, tf_stamp = (np.asarray(x, dtype=float) for x in (stamp, tf_stamp))
    n = stamp.size
    if (n < 25 or world_ee.shape != (n, 4, 4) or camera_tag.shape != (n, 4, 4)
            or stamp.shape != (n,) or tf_stamp.shape != (n,)):
        raise ValueError("need at least 25 paired images and wrist transforms")
    if (not 0 < tf_tolerance <= .05 or not np.isfinite([stamp, tf_stamp]).all()
            or np.min([stamp, tf_stamp]) <= 0 or np.any(np.diff(stamp) <= 0)
            or np.any(np.diff(tf_stamp) <= 0) or np.max(abs(stamp - tf_stamp)) > tf_tolerance):
        raise ValueError("invalid or unsynchronised calibration timestamps")
    for i in range(n):
        rigid(world_ee[i], "T_world_ee[{}]".format(i))
        rigid(camera_tag[i], "T_camera_tag[{}]".format(i))
    rotations = np.array([cv2.Rodrigues(world_ee[0, :3, :3].T @ a[:3, :3])[0].ravel()
                          for a in world_ee])
    if (np.linalg.svd(rotations, compute_uv=False)[1] < .05 or
            len(np.unique(np.round(world_ee, decimals=6), axis=0)) < 25):
        raise ValueError("insufficient independent wrist rotations or distinct poses")
    r, t = cv2.calibrateHandEye(list(world_ee[:, :3, :3]), list(world_ee[:, :3, 3]),
                               list(camera_tag[:, :3, :3]), list(camera_tag[:, :3, 3]),
                               method=cv2.CALIB_HAND_EYE_PARK)
    ee_camera = _transform(r, t)
    world_tag = world_ee @ ee_camera @ camera_tag
    if reference is None:
        u, _, v = np.linalg.svd(world_tag[:, :3, :3].mean(axis=0))
        mean_r = u @ np.diag([1., 1., np.sign(np.linalg.det(u @ v))]) @ v
        baseline = _transform(mean_r, world_tag[:, :3, 3].mean(axis=0))
    else:
        baseline = rigid(reference, "T_world_tag_reference")
    translation = np.linalg.norm(world_tag[:, :3, 3] - baseline[:3, 3], axis=1) * 1000
    rotation = np.array([_angle(baseline[:3, :3].T @ m[:3, :3]) for m in world_tag])
    rmse_mm = float(np.sqrt(np.mean(translation**2)))
    max_deg = float(rotation.max())
    return dict(method="OpenCV Park", count=n, T_ee_camera=ee_camera.tolist(),
                baseline="sample_mean" if reference is None else "surveyed_reference",
                T_world_tag_baseline=baseline.tolist(), translation_rmse_mm=rmse_mm,
                translation_max_mm=float(translation.max()), rotation_max_deg=max_deg,
                rotation_rmse_deg=float(np.sqrt(np.mean(rotation**2))),
                translation_mm=translation.tolist(), rotation_deg=rotation.tolist(),
                passed=rmse_mm <= 2.0 and max_deg <= .5)
