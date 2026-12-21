"""Produce 25 rectified synthetic views of a stationary fiducial. No ROS or camera."""
import argparse
from pathlib import Path

import numpy as np


K = np.array([[840., 0, 320], [0, 835., 240], [0, 0, 1.]])
EDGE = .08


def transform(rv, xyz):
    import cv2
    value = np.eye(4)
    value[:3, :3] = cv2.Rodrigues(np.array(rv, float))[0]
    value[:3, 3] = xyz
    return value


def fixture():
    # Construct a consistent eye-in-hand experiment with a stationary target.
    ee_camera = transform([.19, -.04, -.09], [.055, .012, .041])
    world_tag = transform([.03, -.01, .28], [.36, .095, .12])
    rng = np.random.default_rng(273)
    tags = []
    for i in range(25):
        a = 2 * np.pi * i / 25
        tilt = rng.uniform(.32, .49)
        tag = transform([tilt*np.sin(a), tilt*np.cos(a), rng.uniform(-.22, .22)],
                        [rng.uniform(-.021, .021), rng.uniform(-.012, .012), rng.uniform(.25, .30)])
        tag[:3, 1:3] *= -1
        tags.append(tag)
    wrist = world_tag @ np.linalg.inv(tags) @ np.linalg.inv(ee_camera)
    stamps = 1. + np.arange(25, dtype=float)
    return dict(T_world_ee=wrist, T_camera_tag=np.stack(tags), stamp=stamps,
                tf_stamp=stamps + .001, T_world_tag_reference=world_tag), ee_camera


def render(tag):
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 19, 512)
    square = EDGE/2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    points = square @ tag[:3, :3].T + tag[:3, 3]
    pix = points @ K.T
    uv = pix[:, :2] / pix[:, 2:]
    src = np.float32([[0, 0], [512, 0], [512, 512], [0, 512]]) - .5
    warp = cv2.getPerspectiveTransform(src, np.float32(uv * 3 + 1))
    canvas = cv2.warpPerspective(marker, warp, (1920, 1440), borderValue=255)
    gray = cv2.resize(canvas, (640, 480), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def image_fixture():
    data, _ = fixture()
    data.update(rgb=np.stack([render(tag) for tag in data.pop("T_camera_tag")]),
                K=K, id=19, family="tag36h11", tag_size=EDGE, synthetic=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz" or args.out.exists() or args.out.is_symlink():
        parser.error("--out must name a new NPZ file")
    data = image_fixture()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as out:
        np.savez_compressed(out, **data)
    print("Generated {} synthetic wrist poses and RGB observations.".format(len(data["stamp"])))


if __name__ == "__main__":
    main()
