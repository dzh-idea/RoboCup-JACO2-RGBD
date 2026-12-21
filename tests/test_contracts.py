"""Regression fixtures for calibration and virtual planner boundaries."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from robocup_grasp.kinova import JOINTS
from robocup_grasp.offline import Simulation, fixture_config
from robocup_grasp.validation import validate

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_calibration_types_and_direction(self):
        cfg = yaml.safe_load((ROOT/"config/arm.example.yaml").read_text(encoding="utf8"))
        cfg.update(fixture_config())
        cfg.update(frame="world", optical_frame="rgb", T_ee_camera=np.eye(4),
                   calibration_verified=True, observation_joints=[0.]*7, table_thickness=.03,
                   depth_scale=.001, finger_open=[0.]*3, finger_closed=[6500.]*3,
                   finger_tolerance=6., min_resistance=8., contact_overtravel=25.,
                   grip_curve=[[.02, 4000, 4100, 4200], [.08, 3000, 3000, 3000]])
        self.assertEqual(validate(cfg)["depth_scale"], .001)
        for bad in (dict(observations=True), dict(depth_scale=True), dict(table_z=False),
                    dict(optical_frame="/world"),
                    dict(grip_curve=[[.02, 4000, 4100, 4200], [.08, 4050, 3000, 3000]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate({**cfg, **bad})

    def test_halt_discards_simulated_command(self):
        sim = Simulation(fixture_config())
        sim.start_execution()
        sim.pending = ("open", object())
        sim.halt()
        self.assertIsNone(sim.pending)
        with self.assertRaisesRegex(ValueError, "stage"):
            sim.verify("open", np.zeros(7))

    def test_route_wraps_only_continuous_axes(self):
        spec = importlib.util.spec_from_file_location("virtual_probe", ROOT/"scripts/probe_moveit.py")
        probe = importlib.util.module_from_spec(spec)
        modules = ("rospy", "geometry_msgs.msg", "moveit_msgs.msg", "moveit_msgs.srv", "sensor_msgs",
                   "sensor_msgs.msg", "std_msgs.msg", "robocup_grasp.srv")
        with patch.dict(sys.modules, {m: MagicMock() for m in modules}):
            spec.loader.exec_module(probe)
        start = [math.pi-.015] + [0.]*6
        end = [-math.pi+.015] + [0.]*6
        state = NS(joint_state=NS(name=JOINTS, position=start))
        goal = [NS(joint_name=j, position=q) for j, q in zip(JOINTS, end)]
        req = NS(start_state=state, goal_constraints=[NS(joint_constraints=goal)])
        route = NS(joint_names=JOINTS, points=[NS(positions=start), NS(positions=end)])
        points = list(probe.samples(req, route))
        self.assertEqual(len(points), 3)
        self.assertAlmostEqual(points[1].joint_state.position[0], math.pi)
        goal[1].position = 2*math.pi
        with self.assertRaisesRegex(RuntimeError, "endpoint"):
            list(probe.samples(req, route))
