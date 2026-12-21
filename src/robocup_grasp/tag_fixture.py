"""Synchronized virtual color and depth streams for the AprilTag simulation."""
import cv2
import numpy as np

from .apriltag import AprilTagDetector
from .geometry import synthetic_scene


SIZE = (.090, .042, .080)
EDGE = .034
TAG_ID = 19
# The printed square is offset and turned slightly on the top face. This
# avoids the degenerate image of a centred, axis-aligned planar square.
MOUNT_YAW = np.deg2rad(8.)
MOUNT_X = .016
# Color samples four times as densely as depth with a common optical centre.
# Color pixel (4u, 4v) and depth pixel (u, v) lie on the same ray.
RATIO = 4


def _rotation(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def render(sample, angle):
    """Render a flush square on the top face using a rectified pinhole camera."""
    k = np.diag([RATIO, RATIO, 1.]) @ sample["K"]
    h, w = np.array(sample["depth"].shape) * RATIO
    corners = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float) * (EDGE / 2)
    a = np.deg2rad(angle)
    xy = corners @ _rotation(MOUNT_YAW).T + [MOUNT_X, 0.]
    x, y = (xy @ _rotation(a).T).T
    points = np.column_stack((x + .40, y, np.full(4, SIZE[2]), np.ones(4)))
    camera = points @ np.linalg.inv(sample["T_world_camera"]).T
    projected = camera[:, :3] @ k.T
    uv = projected[:, :2] / projected[:, 2:]
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, TAG_ID, 512)
    src = np.float32([[0, 0], [512, 0], [512, 512], [0, 512]]) - .5
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Supersample the print to avoid rounding physical corners to whole pixels.
    left, top = np.floor(uv.min(axis=0)).astype(int) - 3
    width, height = np.ceil(uv.max(axis=0)).astype(int) - [left, top] + 4
    warp = cv2.getPerspectiveTransform(src, np.float32((uv - [left, top])*5 + 2))
    patch = cv2.warpPerspective(marker, warp, (int(width*5), int(height*5)), borderValue=255)
    gray[top:top+height, left:left+width] = cv2.resize(
        patch, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), k


def tagged_scene(angle, stamp):
    sample = synthetic_scene(angle, size=SIZE, stamp=stamp)
    # The tag, not the renderer, must supply the region used for segmentation.
    del sample["box"]
    rgb, k = render(sample, angle)
    object_tag = np.eye(4)
    object_tag[:2, :2] = _rotation(MOUNT_YAW)
    object_tag[:3, 3] = [MOUNT_X, 0., SIZE[2] / 2]
    detector = AprilTagDetector(dict(family="tag36h11", id=TAG_ID, tag_size=EDGE,
                                     target="box", object_size=SIZE,
                                     tag_T_object=np.linalg.inv(object_tag)))
    detector.set_intrinsics(k)
    detection = detector.detect(rgb, stamp, "box")
    if detection["selected"] is None:
        raise ValueError("synthetic AprilTag detection failed: " + detection["reason"])
    sample["box"] = (np.array(detection["selected"]["box"]) / RATIO).tolist()
    return sample, detection
