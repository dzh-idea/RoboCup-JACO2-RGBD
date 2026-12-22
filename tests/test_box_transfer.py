"""Isolated geometric fixtures for the recorded-box path, without network weights."""
import importlib.util
import unittest

import numpy as np

from robocup_grasp import geometry
from robocup_grasp.graspnet_adapter import select_roi
from robocup_grasp.task import STAGES

HAS_VISION = importlib.util.find_spec("cv2") is not None
HAS_SIM = all(importlib.util.find_spec(name) for name in ("mujoco", "scipy"))
if HAS_VISION:
    from robocup_grasp.box_transfer import fit_box, support_frame, transfer


def scene(angle):
    sample = geometry.synthetic_scene(angle)
    xyz = geometry.deproject(sample["depth"], sample["K"], sample["scale"], np.eye(4), {})
    mask = np.ones(xyz.shape[:2], dtype=bool)
    return sample, xyz, mask


def proposal(angle):
    # An analytic 17-value row tests the coordinate contract, independent of inference.
    a = np.deg2rad(angle)
    pose = np.eye(4)
    pose[:3, :3] = [[0, -np.sin(a), np.cos(a)], [0, np.cos(a), np.sin(a)], [-1, 0, 0]]
    pose[:3, 3] = [.40, .0, .08]
    sample, _, _ = scene(angle)
    optical = np.linalg.inv(sample["T_world_camera"]) @ pose
    return np.array([np.r_[.8, .058, .02, .033, optical[:3, :3].ravel(), optical[:3, 3], -1]])


@unittest.skipUnless(HAS_VISION, "requires OpenCV")
class TransferTests(unittest.TestCase):
    def test_orientation_is_measured_and_camera_is_virtual(self):
        for angle in (-28., 45., 85.):
            with self.subTest(angle=angle):
                frame, xyz, mask = scene(angle)
                result = fit_box(xyz, mask, frame["box"], [.45, .025])
                np.testing.assert_allclose(result.size, [.09, .042, .08], atol=.003)
                np.testing.assert_allclose(result.pose[:3, 3], [.45, .025, .04], atol=.002)
                axis = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                self.assertGreater(abs(result.pose[:2, 0] @ axis), .999)
                self.assertGreater(result.diagnostics["table_inliers"], 10000)
                self.assertTrue(np.all(result.top == (frame["depth"] < 600)))

    def test_support_tilt_and_outliers(self):
        frame, xyz, mask = scene(10.)
        a = .32
        rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        points = xyz[mask] @ rot.T
        points[::13] *= .7
        pose, n = support_frame(points, [.4, 0.])
        self.assertGreater(n, len(points)*.8)
        np.testing.assert_allclose(pose[2, :3], -rot[:, 2], atol=1e-6)
        self.assertAlmostEqual(pose[2, 3], .6)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)

    def test_degenerate_table_and_invalid_inputs(self):
        points = np.zeros((1000, 3))
        points[:, 2] = .6
        for data in (points[:5], points, points*np.nan, -points):
            with self.assertRaises(ValueError):
                support_frame(data, [.4, .0])
        frame, xyz, mask = scene(0.)
        with self.assertRaisesRegex(ValueError, "aligned"):
            fit_box(xyz, mask[:-1], frame["box"], [.4, 0.])
        with self.assertRaisesRegex(ValueError, "clipped"):
            fit_box(xyz, mask, [0, 0, 5, 5], [.4, 0.])

    def test_cropped_or_split_top_fails(self):
        frame, xyz, mask = scene(0.)
        box = frame["box"].copy()
        box[0] += 10
        with self.assertRaisesRegex(ValueError, "extends"):
            fit_box(xyz, mask, box, [.4, 0.])
        xyz[:, 238:242, 2] = .6
        with self.assertRaisesRegex(ValueError, "fragmented"):
            fit_box(xyz, mask, frame["box"], [.4, 0.])

    def test_no_fallback_for_missed_network_seed(self):
        frame, xyz, mask = scene(0.)
        rows = proposal(0.)
        rows[0, 13] += .06
        cfg = dict(score=.2, max_candidates=8, voxel=.003)
        with self.assertRaisesRegex(ValueError, "no scored proposal"):
            transfer(xyz, mask, frame["box"], frame["K"], rows, cfg, [.37, .22, 0], {})

    def test_occluded_or_floating_seed_never_reaches_the_arm(self):
        frame, xyz, mask = scene(45.)
        cfg = dict(score=.2, max_candidates=8, voxel=.003)
        for dz in (.012, -.012):
            rows = proposal(45.)
            # Same projected pixel, same score and orientation, different Z.
            rows[0, 13:16] *= (rows[0, 15]+dz)/rows[0, 15]
            evidence = {}
            with self.subTest(dz=dz), self.assertRaisesRegex(ValueError, "top-face depth"):
                transfer(xyz, mask, frame["box"], frame["K"], rows, cfg, [.32, .2, 0], evidence)
            self.assertFalse(any(key.startswith("joint_") for key in evidence))

    @unittest.skipUnless(HAS_SIM, "requires MuJoCo")
    def test_network_row_controls_grasp_depth_and_empty_set_vetoes_motion(self):
        from check_recorded_choice import check
        frame, xyz, mask = scene(31.)
        rows = np.repeat(proposal(31.), 2, axis=0)
        rows[:, 0] = [.92, .53]
        rows[:, 3] = [.022, .038]
        cfg = dict(score=.2, max_candidates=8, voxel=.003)
        data = dict(decoded=rows, score_indices=np.array([0, 1]), roi_score=rows)
        report = transfer(xyz, mask, frame["box"], frame["K"], rows, cfg, [.32, .2, 0], data)
        result = check(dict(simulation=report), data, cfg)
        self.assertEqual(result["decoded_index"], 0)
        self.assertAlmostEqual(result["contact_shift_mm"], 16., places=4)
        self.assertEqual(result["empty_motion_stages"], 0)

    @unittest.skipUnless(HAS_SIM, "requires MuJoCo")
    def test_closed_virtual_route_and_failed_destination(self):
        frame, xyz, mask = scene(45.)
        cfg = dict(score=.2, max_candidates=8, voxel=.003)
        args = (xyz, mask, frame["box"], frame["K"], proposal(45.), cfg)
        evidence = {}
        result = transfer(*args, [.32, .2, 0], evidence)
        self.assertEqual(result["status"], "simulated", result)
        self.assertEqual(result["payload"], "released")
        self.assertFalse(result["attached"])
        self.assertEqual(result["candidates"][result["selected"]]["proposal_index"], 0)
        np.testing.assert_array_equal(evidence["top_face_rows"], args[4])
        self.assertEqual(int(evidence["top_mask"].sum()), len(evidence["virtual_top_m"]))
        np.testing.assert_allclose(evidence["virtual_T_camera"], result["registration"]["virtual_T_camera"])
        self.assertEqual([e["stage"] for e in result["events"] if "feedback" in e], list(STAGES))
        for stage in STAGES:
            self.assertEqual(evidence["joint_" + stage].shape[1], 7)
            self.assertEqual(evidence["fk_" + stage].shape, (len(evidence["joint_" + stage]), 4, 4))
        grip = next(item for item in result["events"] if item["stage"] == "relocked")
        np.testing.assert_allclose(evidence["fk_close"][-1], grip["ee"], atol=.0001)
        views = result["observations"]
        self.assertEqual([x["recheck"] for x in views], [False, True])
        self.assertNotEqual(views[0]["virtual_T_camera"], views[1]["virtual_T_camera"])
        rejected = {}
        result = transfer(*args, [.9, .2, 0], rejected)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failed_at"], "check_place")
        self.assertFalse(any(k.startswith("joint_") for k in rejected))


class FrameTests(unittest.TestCase):
    def test_extrinsic_limit_applies_to_distance_and_rotation(self):
        t = np.eye(4)
        t[:3, 3] = [.0015, .0015, 0.]
        with self.assertRaisesRegex(ValueError, "extrinsic"):
            geometry.check_extrinsic(t, np.eye(4))
        t[:3, 3] *= .5
        geometry.check_extrinsic(t, np.eye(4))
        # Rotation about a diagonal axis. All changed entries are below .002.
        axis = np.ones(3) / np.sqrt(3)
        skew = np.cross(axis, np.eye(3))
        angle = .003
        t[:3, :3] = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)
        self.assertLess(abs(t-np.eye(4)).max(), .002)
        with self.assertRaisesRegex(ValueError, "extrinsic"):
            geometry.check_extrinsic(t, np.eye(4))

    def test_invalid_camera_matrices_and_mask(self):
        rows = proposal(0.)
        frame, _, mask = scene(0.)
        k = frame["K"]
        for roi, intrinsics in ((mask.astype(int), k), (mask, np.eye(4)), (mask, k*np.nan)):
            with self.assertRaises(ValueError):
                select_roi(rows, roi, intrinsics, .2, frame["depth"]*frame["scale"])

    def test_evidence_maps_sorted_scores_back_to_raw_rows(self):
        rows = np.repeat(proposal(0.), 4, axis=0)
        rows[:, 0] = [.25, .85, .1, .9]
        rows[-1, 13] = 1.
        frame, _, mask = scene(0.)
        evidence = {}
        selected, _ = select_roi(rows, mask, frame["K"], .2, frame["depth"]*frame["scale"], evidence)
        np.testing.assert_array_equal(evidence["roi_indices"], [0, 1, 2])
        np.testing.assert_array_equal(evidence["score_indices"], [1, 0])
        np.testing.assert_array_equal(selected, rows[evidence["score_indices"]])
