"""Analytic rows for frame, pad support, ROI and refusal checks. No network here."""
import unittest

import numpy as np

from robocup_grasp import geometry as geo
from robocup_grasp.graspnet_adapter import adapt, select_roi
from robocup_grasp.offline import fixture_config


def fixture(degrees):
    cfg = fixture_config()
    cfg["graspnet"] = dict(max_candidates=8, voxel=.003)
    cfg["T_ee_tcp"] = np.eye(4)
    cfg["T_ee_tcp"][:3,3] = [.01, .003, .08]
    sample = geo.synthetic_scene(degrees)
    obj = geo.estimate(**sample, config=cfg)
    cam = sample["T_world_camera"]
    # Create a seed on the visible cap. GraspNet X approaches, Y closes.
    world = np.eye(4)
    world[:3,:3] = np.column_stack((-obj.normal, obj.pose[:3,1], obj.pose[:3,0]))
    world[:3,3] = obj.pose[:3,3] + obj.normal*obj.size[2]/2
    seed = np.linalg.inv(cam) @ world
    row = np.r_[.73, .055, .02, .03, seed[:3,:3].ravel(), seed[:3,3], -1]
    return cfg, cam, obj, row


class GraspTests(unittest.TestCase):
    def test_signed_contacts_and_tcp_offset_track_footprint(self):
        for angle in (0, 45, 83):
            cfg, cam, obj, row = fixture(angle)
            row[13:16] += cam[:3,:3].T @ (obj.pose[:3,1]*.003)
            stats = {}
            result = adapt([row, row], obj, cam, cfg, stats)
            self.assertEqual(stats["three_pad"], 2)
            self.assertEqual(stats["rejected"]["near_duplicate"], 2)
            for c, sign in zip(result, (1, -1)):
                tcp = c.ee @ cfg["T_ee_tcp"]
                np.testing.assert_allclose(tcp[:3,0], sign*obj.pose[:3,1], atol=1e-7)
                np.testing.assert_allclose(tcp[:3,2], -obj.normal, atol=1e-7)
                np.testing.assert_allclose(tcp[:3,3], [.4, 0., .05], atol=1e-7)
                self.assertAlmostEqual(c.width, obj.size[1])

    def test_rejects_bad_seeds_without_geometric_fallback(self):
        cfg, cam, obj, row = fixture(0)
        for index, value in [(1,.012), (3,.2), (14,.02)]:
            bad = row.copy()
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                adapt([bad], obj, cam, cfg, {})
        with self.assertRaises(ValueError):
            adapt([], obj, cam, cfg, {})
        cfg["graspnet"]["max_candidates"] = 0
        with self.assertRaises(ValueError):
            adapt([row], obj, cam, cfg, {})

    def test_roi_is_projected_in_camera_frame(self):
        _, _, obj, row = fixture(0)
        data = np.tile(row, (5,1))
        data[1,0] = .9
        data[2,0] = .07
        data[3,15] *= -1
        data[4,13] = .28
        frame = geo.synthetic_scene()
        depth = frame["depth"] * frame["scale"]
        keep, stats = select_roi(data, obj.mask, frame["K"], .20, depth)
        self.assertEqual(stats, dict(decoded=5, roi=3, scored=2, rejected_depth=0, score=2))
        np.testing.assert_allclose(keep[:,0], [.9,.73])
        data[1,15] = np.nan
        with self.assertRaises(ValueError):
            select_roi(data, obj.mask, frame["K"], .20, depth)

    def test_surface_support_is_required_at_the_projected_pixel(self):
        _, _, obj, row = fixture(0)
        data = np.tile(row, (3, 1))
        data[:, 15] += [.012, -.012, 0.]
        frame = geo.synthetic_scene()
        k = frame["K"]
        depth = frame["depth"] * frame["scale"]
        evidence = {}
        kept, stats = select_roi(data, obj.mask, k, .20, depth, evidence)
        np.testing.assert_array_equal(kept, [row])
        np.testing.assert_array_equal(evidence["score_indices"], [2])
        self.assertEqual(stats["rejected_depth"], 2)
        for bad in (0., np.nan, np.inf, -.52):
            depth[int(k[1, 2]), int(k[0, 2])] = bad
            with self.subTest(bad=bad):
                self.assertEqual(len(select_roi(data, obj.mask, k, .2, depth)[0]), 0)
        for bad in (depth[:-1], frame["depth"]):
            with self.assertRaisesRegex(ValueError, "aligned optical depth"):
                select_roi(data, obj.mask, k, .2, bad)

    def test_project_world_lock_after_wrist_motion(self):
        _, cam, obj, _ = fixture(0)
        k = geo.synthetic_scene()["K"]
        p = obj.pose[:3,3]
        before = geo.project_lock(cam, k, p, obj.mask.shape)
        cam[0,3] += .056
        after = geo.project_lock(cam, k, p, obj.mask.shape)
        self.assertEqual(float(before.split(",")[0])-float(after.split(",")[0]), 36.)
        cam[2,3] = 0.
        with self.assertRaises(ValueError):
            geo.project_lock(cam, k, p, obj.mask.shape)

