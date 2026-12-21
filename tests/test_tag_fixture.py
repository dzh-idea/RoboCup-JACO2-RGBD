"""End-to-end coverage of the optional AprilTag fixture. No device access."""
from contextlib import redirect_stderr
import importlib.util
import io
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from robocup_grasp.cli import parse
from robocup_grasp.offline import Simulation, fixture_config
from robocup_grasp.task import STAGES, Task

try:
    import cv2
except ImportError:
    cv2 = None


class FixtureModeTests(TestCase):
    def test_synthetic_cannot_silently_bypass_an_explicit_detector(self):
        for args in (["--detector", "joint"], ["--detector", "yolo"],
                     ["--detector", "dino"], ["--detector", "apriltag", "--cylinder"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse(["--mode", "simulate"] + args)
        self.assertEqual(parse(["--sample", "view.npz", "--config", "local.yaml",
                                "--target", "box", "--place", ".37", ".22", "0"]).detector,
                         "joint")


@skipUnless(hasattr(getattr(cv2, "aruco", None), "ArucoDetector"), "install requirements.txt")
class TaggedSceneTests(TestCase):
    def test_undetected_tag_cannot_fall_back_to_the_renderers_box(self):
        cfg = fixture_config()
        io = Simulation(cfg, tagged=True)
        blank = np.full((1600, 1920, 3), 255, np.uint8)
        k = np.array([[1440., 0., 960.], [0., 1440., 800.], [0., 0., 1.]])
        with patch("robocup_grasp.tag_fixture.render", return_value=(blank, k)):
            report = Task(io, cfg, [.37, .22, 0.], "simulate").run()
        self.assertEqual(report["status"], "failed")
        self.assertIn("tag_not_found", report["error"])
        self.assertFalse(io.paths)

    @skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),
                "install requirements.txt")
    def test_tagged_route_reobserves_before_grasp(self):
        cfg = fixture_config()
        io = Simulation(cfg, angle=45., tagged=True)
        report = Task(io, cfg, [.37, .22, 0.], "simulate").run()
        self.assertEqual(report["status"], "simulated", report)
        self.assertEqual(tuple(io.paths), STAGES)
        self.assertFalse(report["attached"])
        views = report["observations"]
        self.assertEqual([v["recheck"] for v in views], [False, True])
        for view in views:
            tag = view["apriltag"]
            self.assertEqual(tag["id"], 19)
            self.assertLess(tag["depth_disagreement_m"], .005)
            self.assertLess(tag["reprojection_px"], 1.5)
            self.assertEqual(len(tag["depth_roi"]), 4)
