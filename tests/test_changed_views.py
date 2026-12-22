"""Independent depth views and scene changes at the pregrasp, in simulation only."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from robocup_grasp import geometry
from robocup_grasp.offline import Simulation, fixture_config
from robocup_grasp.task import STAGES, Task


def view(index, angle, size, cylinder=False, fault=None):
    """Shift the overhead camera along X, preserving the target's world pose."""
    centre = (.424, 0.) if fault == "moved" else (.4, 0.)
    frame = geometry.synthetic_scene(angle, size=size, cylindrical=cylinder,
                                     center=centre, stamp=10.+index)
    depth, k = frame["depth"], frame["K"]
    pixels = (0, 8, -6)[index]
    frame["T_world_camera"][0, 3] += pixels*(.6-size[2])/k[0, 0]
    frame["box"] = (np.asarray(frame["box"])-[pixels, 0, pixels, 0]).tolist()
    rng = np.random.default_rng(1021+index)
    raw = np.roll(depth, -pixels, axis=1).astype(float)
    raw += np.clip(rng.normal(0., .25, raw.shape), -1., 1.)
    raw[rng.random(raw.shape) < .01] = 0.
    if fault == "occluded":
        x = int(k[0, 2])-pixels
        raw[:, x-4:x+4] = 0.
    elif fault == "destination":
        # A 30 mm high surface appeared at the requested placement centre.
        u = int(k[0, 2] + (.37-frame["T_world_camera"][0, 3])*k[0, 0]/.57)
        v = int(k[1, 2] - .22*k[1, 1]/.57)
        raw[v-8:v+8, u-8:u+8] = 570.
    elif fault == "stale":
        frame["tf_stamp"] -= .2
    frame["depth"] = raw
    return frame


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),
                     "requires MuJoCo and SciPy")
class ChangedViews(unittest.TestCase):
    def trial(self, angle, size, cylinder=False, faults=(None, None)):
        frames = [view(i, angle, size, cylinder, fault) for i, fault in enumerate(faults)]
        cfg = fixture_config()
        cell = Simulation(cfg, angle, cylinder)
        # Supply sensor inputs only. Run reconstruction, ranking, IK, contact
        # checks and the entire task state machine on the resulting geometry.
        with patch.object(geometry, "synthetic_scene", side_effect=frames):
            report = Task(cell, cfg, [.37, .22, 0.], "simulate").run()
        return report, cell

    def test_noisy_views_keep_independent_shapes_and_yaw(self):
        for angle, size, cylinder in ((-32., (.096, .046, .074), False),
                                      (71., (.088, .042, .086), False),
                                      (0., (.058, .058, .082), True)):
            with self.subTest(angle=angle, size=size):
                report, cell = self.trial(angle, size, cylinder)
                self.assertEqual(report["status"], "simulated", report)
                self.assertEqual(list(cell.paths), list(STAGES))
                self.assertEqual(report["payload"], "released")
                for observation in report["observations"]:
                    np.testing.assert_allclose(observation["size"], size, atol=.003)
                    if not cylinder:
                        a = np.deg2rad(angle)
                        dot = np.dot(observation["axis"], [np.cos(a), np.sin(a), 0.])
                        self.assertGreater(abs(dot), np.cos(np.deg2rad(2.)))

    def test_changed_or_missing_geometry_stops_before_approach(self):
        for fault, reason in (("occluded", "ambiguous"), ("destination", "obstructed"),
                              ("moved", "target moved"), ("stale", "timestamp")):
            with self.subTest(fault=fault):
                report, cell = self.trial(20., (.09, .042, .08), faults=(None, fault, fault))
                self.assertEqual(report["status"], "failed", report)
                self.assertEqual(report["failed_at"], "recheck")
                self.assertIn(reason, report["error"])
                self.assertEqual(list(cell.paths), ["open", "pregrasp"])
                self.assertIsNone(cell.attachment)
                self.assertFalse(cell.running)

    def test_retry_requires_new_usable_depth(self):
        report, cell = self.trial(-24., (.09, .042, .08), faults=(None, "occluded", None))
        self.assertEqual(report["status"], "simulated", report)
        checks = [event for event in report["events"] if event["stage"] == "recheck"]
        self.assertIn("ambiguous", checks[0]["rejection"])
        self.assertEqual(checks[1]["attempt"], 2)
        self.assertEqual(list(cell.paths), list(STAGES))
