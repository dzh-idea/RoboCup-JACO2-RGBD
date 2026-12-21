"""No ROS, detector or robot is required. Run from the package root with src on PYTHONPATH."""
import unittest

import numpy as np

from robocup_grasp import geometry as g


def down(yaw=0):
    a = np.deg2rad(yaw)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0., 0.], [s, -c, 0., 0.],
                     [0., 0., -1., 0.], [0., 0., 0., 1.]])


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = g.offline_config()

    def observe(self, scene):
        return g.estimate(**scene, config=self.cfg)

    def test_yaw_tracks_cloud_and_preserves_tcp(self):
        offset = down(19.)
        offset[:3, 3] = [0.01, -0.003, 0.037]
        for angle in (0, 45, 73, 93, 155):
            obj = self.observe(g.synthetic_scene(angle))
            ee = down(92) @ np.linalg.inv(offset)
            choices = g.candidates(obj, offset, ee, self.cfg)
            self.assertGreaterEqual(len(choices), 2)
            tcp = choices[0].ee @ offset
            np.testing.assert_allclose(obj.pose[:3, 3], [0.4, 0., 0.04], atol=1e-5)
            np.testing.assert_allclose(tcp[:3, 3], [0.4, 0., 0.045], atol=1e-5)
            self.assertGreater(abs(obj.pose[:3, 0] @ down(angle)[:3, 0]), 0.999)
            self.assertGreater(abs(tcp[:3, 0] @ down(angle + 90)[:3, 0]), 0.999)
            np.testing.assert_allclose(tcp[:3, 2], -obj.normal)
            self.assertLess(abs(choices[0].width - 0.042), 0.002)
            self.assertTrue(all(0 <= c.stability <= 1 for c in choices))
            for candidate in choices:
                g.rigid(candidate.ee)

    def test_world_transform_and_meter_depth(self):
        frame = g.synthetic_scene(10, center=(.33, -.25), table_z=.19)
        frame["depth"] = frame["depth"].astype(np.float32) * .001
        frame["scale"] = 1.
        frame["T_world_camera"][:3, :3] = down(35)[:3, :3]
        obj = self.observe(frame)
        np.testing.assert_allclose(obj.pose[:3, 3], [.33, -.25, .23], atol=1e-6)
        self.assertGreater(abs(obj.pose[:3, 0] @ down(45)[:3, 0]), .9999)

    def test_cylinder_is_seeded_by_current_orientation(self):
        obj = self.observe(g.synthetic_scene(cylindrical=True))
        self.assertTrue(obj.symmetric)
        for yaw in (-153, -45, 1, 82, 170):
            options = g.candidates(obj, np.eye(4), down(yaw), self.cfg)
            self.assertEqual(8, len(options))
            np.testing.assert_allclose(options[0].ee[:3, :3], down(yaw)[:3, :3], atol=1e-10)
        square = self.observe(g.synthetic_scene(30, size=(.06, .06, .08)))
        self.assertFalse(square.symmetric)

    def test_noise_holes_and_adjacent_obstacle_stay_outside_mask(self):
        s = g.synthetic_scene()
        z = s["depth"]
        noise = np.random.default_rng(25).normal(scale=.8, size=z.shape)
        s["depth"] = z = np.round(z + noise).astype(np.uint16)
        v, u = np.array(z.shape) // 2
        z[v-1:v+2, u-1:u+2] = 0
        z[v-10, u-14] = 510
        z[v-10:v-3, u+31:u+37] = 450
        obj = self.observe(s)
        self.assertFalse(obj.mask[v, u])
        self.assertFalse(obj.mask[v-10, u-14])
        self.assertFalse(obj.mask[v-10:v-3, u+31:u+37].any())
        self.assertFalse(obj.mask[:v-20].any())
        self.assertLess(abs(obj.size[2] - .08), .002)
        self.assertLess(abs(obj.size[0] - .09), .003)

    def test_ambiguous_and_missing_surfaces(self):
        s = g.synthetic_scene()
        mid = s["depth"].shape[1] // 2
        s["depth"][:, mid-1:mid+1] = 0
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.observe(s)
        s = g.synthetic_scene()
        s["depth"][s["depth"] == 600] = 0
        with self.assertRaisesRegex(ValueError, "support"):
            self.observe(s)
        s = g.synthetic_scene()
        v, u = np.array(s["depth"].shape) // 2
        s["depth"][v-10:v+10, u+20:u+60] = 520
        with self.assertRaisesRegex(ValueError, "merges"):
            self.observe(s)

    def test_missing_invalid_or_stale_observation_fails_closed(self):
        shape = g.synthetic_scene()["depth"].shape
        for key, value in [
                ("depth", np.zeros(shape)), ("depth", np.full(shape, np.nan)),
                ("depth", np.full(shape, 600)), ("K", np.zeros((3, 3))),
                ("scale", 1.), ("scale", np.nan), ("tf_stamp", None), ("tf_stamp", 9.8),
                ("now", 11.), ("stamp", 0.), ("now", 9.), ("table_z", None),
                ("T_world_camera", None), ("T_world_camera", np.diag([1, 1, -1, 1])),
                ("T_world_camera", np.diag([2, 1, 1, 1])), ("box", [0, 3, 260, 20])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.observe(dict(g.synthetic_scene(), **{key: value}))

    def test_closing_limits_and_table_clearance(self):
        obj = self.observe(g.synthetic_scene())
        for cfg in ({}, dict(self.cfg, min_width=.095), dict(self.cfg, max_width=.046),
                    dict(self.cfg, pair_span=.10), dict(self.cfg, grasp_depth=.075)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                g.candidates(obj, np.eye(4), down(), cfg)
        with self.assertRaises(ValueError):
            g.candidates(obj, None, down(), self.cfg)


if __name__ == "__main__":
    unittest.main()
