"""JPEG marker decoding and synthetic calibration, independent of lab poses."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

HAS_ARUCO = hasattr(getattr(cv2, "aruco", None), "ArucoDetector")
if HAS_ARUCO:
    from robocup_grasp.apriltag import AprilTagDetector, TagReader, calibrate, tag_corners
    from robocup_grasp import geometry
    from robocup_grasp.validation import check_tag


K = np.array([[840., 0, 320], [0, 835., 240], [0, 0, 1.]])
EDGE = .08


def transform(rv, xyz):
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
                K=K, id=19, family="tag36h11", tag_size=EDGE)
    return data


@unittest.skipUnless(HAS_ARUCO, "install requirements-vision.txt for AprilTag tests")
class AprilTagTests(unittest.TestCase):
    def test_perspective_jpeg_corners(self):
        # A perspective-skewed marker replaces the non-distributable team photo.
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        marker = cv2.aruco.generateImageMarker(dictionary, 0, 240)
        corners = np.float32([[866, 312], [989, 324], [973, 433], [855, 423]])
        src = np.float32([[0, 0], [239, 0], [239, 239], [0, 239]])
        warp = cv2.getPerspectiveTransform(src, corners)
        canvas = cv2.warpPerspective(marker, warp, (1280, 720), borderValue=230)
        ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
        self.assertTrue(ok)
        rgb = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        hits = tag_corners(rgb, "tag36h11")
        self.assertEqual([i for i, _ in hits], [0])
        np.testing.assert_allclose(hits[0][1], corners, atol=2.)
        np.testing.assert_allclose(hits[0][1].mean(axis=0), corners.mean(axis=0), atol=2.)

    def test_projected_object_and_selection(self):
        data, _ = fixture()
        tag = data["T_camera_tag"][7]
        rgb = render(tag)
        tag_object = transform([0, 0, 0], [0, 0, -.018])
        cfg = dict(family="tag36h11", id=19, tag_size=EDGE, target="box",
                   tag_T_object=tag_object, object_size=[.10, .09, .036])
        detector = AprilTagDetector(cfg)
        detector.set_intrinsics(K)
        result = detector.detect(rgb, 1., "box")
        hit = result["selected"]
        self.assertIsNotNone(hit, result)
        self.assertEqual(hit["id"], 19)
        estimate = np.array(hit["T_camera_object"])
        self.assertLess(np.linalg.norm(estimate[:3, 3]-(tag @ tag_object)[:3, 3]), .002)
        self.assertLess(hit["reprojection_px"], 1.5)
        self.assertGreater(hit["box"][2]-hit["box"][0], np.ptp(np.array(hit["corners"])[:, 0]))
        json.dumps(result, allow_nan=False)
        self.assertIsNone(detector.detect(rgb, 1., "bottle")["selected"])
        self.assertIsNone(detector.detect(rgb, 1., "box", "0,0")["selected"])
        self.assertIsNone(detector.detect(np.full_like(rgb, 255), 1., "box")["selected"])
        with self.assertRaisesRegex(ValueError, "tag_size"):
            AprilTagDetector(dict(cfg, tag_size=None))
        with self.assertRaisesRegex(ValueError, "duplicate_tag_id"):
            TagReader("tag36h11", 19, EDGE).read(np.hstack([rgb, rgb]), K)

    def test_25_pairs_recover_known_transform(self):
        data, expected = fixture()
        fit = calibrate(data["T_world_ee"], data["T_camera_tag"], data["stamp"], data["tf_stamp"])
        self.assertTrue(fit["passed"])
        self.assertLess(fit["translation_rmse_mm"], 1e-6)
        self.assertLess(fit["rotation_max_deg"], 1e-4)
        np.testing.assert_allclose(fit["T_ee_camera"], expected, atol=1e-8)

    def test_tag_and_depth_must_agree_before_candidates(self):
        # A synthetic tilted optical camera above the top face. Render the
        # support and target planes by independent ray-plane intersections.
        length, width, height = .121, .096, .065
        camera_tag = fixture()[0]["T_camera_tag"][2]
        camera = transform([0, 0, .35], [.43, .03, height]) @ np.linalg.inv(camera_tag)
        rgb = render(camera_tag)
        v, u = np.indices(rgb.shape[:2])
        rays = np.dstack((u, v, np.ones_like(v))) @ np.linalg.inv(K).T
        rays_world = rays @ camera[:3, :3].T
        top_depth = (height-camera[2, 3]) / rays_world[:, :, 2]
        on_tag = (rays * top_depth[:, :, None] - camera_tag[:3, 3]) @ camera_tag[:3, :3]
        mask = (abs(on_tag[:, :, 0]) < length/2) & (abs(on_tag[:, :, 1]) < width/2)
        depth = np.where(mask, top_depth, -camera[2, 3] / rays_world[:, :, 2])
        detector = AprilTagDetector(dict(family="tag36h11", id=19, tag_size=EDGE,
                                    target="box", object_size=[length, width, height],
                                    tag_T_object=transform([0, 0, 0], [0, 0, -height/2])))
        detector.set_intrinsics(K)
        report = detector.detect(rgb, 4., "box")
        self.assertIsNotNone(report["selected"], report)
        cfg = geometry.offline_config()
        obj = geometry.estimate(depth, K, 1., camera, 4., 4., 4.,
                                report["selected"]["box"], 0., cfg)
        check_tag(report, camera, obj)
        self.assertLess(report["depth_disagreement_m"], .002)
        self.assertTrue(geometry.candidates(obj, np.eye(4), camera, cfg))
        report["selected"]["T_camera_object"][0][3] += .01
        with self.assertRaisesRegex(ValueError, "disagree"):
            check_tag(report, camera, obj)

    def test_bad_data_rejected(self):
        data, _ = fixture()
        arms, tags, stamps = data["T_world_ee"], data["T_camera_tag"], data["stamp"]
        with self.assertRaisesRegex(ValueError, "25 paired"):
            calibrate(arms[:-1], tags[:-1], stamps[:-1], stamps[:-1])
        with self.assertRaisesRegex(ValueError, "unsynchronised"):
            calibrate(arms, tags, stamps, stamps + .1)
        with self.assertRaisesRegex(ValueError, "independent"):
            calibrate(np.repeat(arms[:1], 25, axis=0), tags, stamps, stamps)
        wrong = data["T_world_tag_reference"].copy()
        wrong[0, 3] += .003
        fit = calibrate(arms, tags, stamps, stamps, wrong)
        self.assertFalse(fit["passed"])
        self.assertAlmostEqual(fit["translation_rmse_mm"], 3.)
        wrong = data["T_world_tag_reference"] @ transform([0, 0, .011], [0, 0, 0])
        self.assertFalse(calibrate(arms, tags, stamps, stamps, wrong)["passed"])

    def test_rendered_tags_and_calibration_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            samples, out = Path(folder)/"samples.npz", Path(folder)/"report.json"
            np.savez_compressed(samples, **image_fixture())
            script = Path(__file__).resolve().parents[1]/"scripts"/"calibrate_handeye.py"
            p = subprocess.run([sys.executable, str(script), "--samples", str(samples),
                                "--out", str(out)], text=True, capture_output=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr or p.stdout)
            fit = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(fit["count"], 25)
            self.assertEqual(len(fit["reprojection_px"]), 25)
            self.assertTrue(fit["passed"])
