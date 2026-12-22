import unittest
from pathlib import Path

import numpy as np
import yaml

from robocup_grasp import geometry as geo
from robocup_grasp.offline import fixture_config
from robocup_grasp.validation import confirm, support_and_map, validate, check_tag
from robocup_grasp.graspnet_adapter import adapt, select_roi


class Validation(unittest.TestCase):
    def setUp(self):
        self.cfg = fixture_config()
        self.frame = geo.synthetic_scene()
        self.obj = geo.estimate(**self.frame, config=self.cfg)

    def test_example_config_cannot_move(self):
        path = Path(__file__).resolve().parents[1]/"config/arm.example.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "hardware_enabled"):
            validate(cfg, True)
        with self.assertRaisesRegex(ValueError, "T_ee_tcp"):
            validate(cfg)

    def test_observed_support_only_and_adjacent_obstacle_preserved(self):
        f = self.frame
        world = geo.deproject(f["depth"], f["K"], f["scale"], f["T_world_camera"], self.cfg)
        dest = self.obj.pose.copy()
        dest[:2,3] = [.37,.22]
        world[10,10] = [.46,0,.05]
        points = support_and_map(world, self.obj, dest, self.cfg)
        self.assertTrue(np.any(np.linalg.norm(points-[.46,0,.05],axis=1) < 1e-5))
        self.assertFalse(np.any(points[:,2] > .07))
        world[10,11] = [.37,.22,.07]
        with self.assertRaisesRegex(ValueError, "obstructed"):
            support_and_map(world, self.obj, dest, self.cfg)
        with self.assertRaisesRegex(ValueError, "obstructed"):
            support_and_map(world, self.obj, dest, self.cfg, check_place=False)
        world[world[:,:,1] > .20] = np.nan
        with self.assertRaisesRegex(ValueError, "unseen"):
            support_and_map(world, self.obj, dest, self.cfg)

    def test_apriltag_depth_agreement(self):
        report = {"selected":dict(T_camera_object=np.linalg.inv(self.frame["T_world_camera"])@self.obj.pose,
                                  object_size=self.obj.size)}
        check_tag(report, self.frame["T_world_camera"], self.obj)
        report["selected"]["T_camera_object"][0,3] += .02
        with self.assertRaises(ValueError):
            check_tag(report, self.frame["T_world_camera"], self.obj)

    def test_tag_height_and_upright_axis_are_not_interchangeable(self):
        pose = self.obj.pose.copy()
        hit = dict(T_camera_object=pose, object_size=self.obj.size[[0, 2, 1]])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            check_tag({"selected":hit}, np.eye(4), self.obj)
        hit["object_size"] = self.obj.size
        pose[:3, 1:3] *= -1
        with self.assertRaisesRegex(ValueError, "upright"):
            check_tag({"selected":hit}, np.eye(4), self.obj)

    def test_calibrated_feedback_not_action_status(self):
        cfg = dict(finger_open=np.zeros(3), finger_closed=np.full(3,6500.),
                   finger_tolerance=8., min_resistance=16., contact_overtravel=35.,
                   grip_curve=np.array([[.03,4000,4000,4000],[.05,3000,3000,3000]]))
        self.assertEqual(confirm(cfg, np.zeros((3,3))), "open_confirmed")
        self.assertEqual(confirm(cfg, np.full((3,3),3500.), .04), "grip_confirmed")
        for sample in (np.full((3,3),3535.),np.zeros((2,3)),np.full((3,3),np.nan),
                       np.array([[3500,3500,3500]]*2+[[3500,3500,3480]])):
            with self.assertRaises(ValueError):
                confirm(cfg, sample, .04)

    def test_network_frame_mapping_roi_and_failure(self):
        cfg = dict(self.cfg, graspnet={"max_candidates":6, "voxel":.003})
        rows = np.zeros((3,17))
        # Synthetic contract rows, NOT inference. Camera axes are x right, y down, z forward.
        rows[:, :4] = [.6,.05,.02,.035]
        rows[:, 4:13] = np.array([[0,0,1],[0,-1,0],[1,0,0]]).ravel()
        rows[:, 13:16] = [0.,0.,.52]
        rows[1,0] = .1
        rows[2,13] = .2
        depth = self.frame["depth"] * self.frame["scale"]
        chosen, stats = select_roi(rows, self.obj.mask, self.frame["K"], .2, depth)
        self.assertEqual(stats, dict(decoded=3, roi=2, scored=1, rejected_depth=0, score=1))
        proposals = adapt(chosen, self.obj, self.frame["T_world_camera"], cfg, stats)
        self.assertEqual(len(proposals),2)
        np.testing.assert_allclose(proposals[0].ee[:3,3],[.4,0,.045])
        np.testing.assert_allclose(proposals[0].ee[:3,2],[0,0,-1])
        chosen[0,1] = .01
        with self.assertRaisesRegex(ValueError,"no GraspNet"):
            adapt(chosen, self.obj, self.frame["T_world_camera"], cfg, stats)

