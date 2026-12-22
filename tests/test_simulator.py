"""Headless kinematic checks. These tests send no trajectories to ROS."""
import importlib.util
import unittest

import numpy as np

from robocup_grasp import geometry
from robocup_grasp.task import HELD, STAGES, above, destination, poses

HAS_SIM = all(importlib.util.find_spec(name) for name in ("mujoco", "scipy"))
if HAS_SIM:
    from robocup_grasp.simulator import Simulator


@unittest.skipUnless(HAS_SIM, "requires mujoco and scipy")
class SimulatorTests(unittest.TestCase):
    def test_transfer_detour_changes_with_obstacle_height(self):
        from robocup_grasp.offline import Simulation, fixture_config
        from robocup_grasp.task import Task
        for height in (.1, .165, .185):
            with self.subTest(height=height):
                wall = ((.385, .11, height/2), (.20, .026, height))
                cfg = fixture_config()
                sim = Simulation(cfg, 45., obstacles=[wall])
                result = Task(sim, cfg, [.37, .22, 0.], "simulate").run()
                self.assertEqual(result["status"], "simulated", result)
                self.assertEqual(result["payload"], "released")
                move = next(e for e in result["events"] if e["stage"] == "transfer")
                self.assertGreater(move["clearance_m"], 0.)
                path = sim.paths["transfer"]
                self.assertEqual(len(path), move["joint_samples"])
                self.assertLessEqual(np.max(abs(np.diff(path, axis=0))), .055)
                if height > cfg["lift"]:
                    route = move["detour"]
                    self.assertIn("obstacle_0", route["direct_rejection"])
                    self.assertAlmostEqual(route["rise_m"], height+.015-cfg["lift"], places=4)
                    rel = next(e["ee_T_object"] for e in result["events"] if e["stage"] == "attach")
                    carries = np.asarray([sim.fk(q) @ rel for q in path])
                    at_wall = np.abs(carries[:, 1, 3] - .11) <= .013
                    self.assertTrue(at_wall.any())
                    bottom = carries[:, 2, 3] - abs(carries[:, 2, :3]) @ sim.sim.half
                    self.assertGreater(bottom[at_wall].min(), height+.014)
                else:
                    self.assertNotIn("detour", move)

    def test_too_tall_obstacle_rejected_before_grasp(self):
        from robocup_grasp.offline import Simulation, fixture_config
        from robocup_grasp.task import Task
        cfg = fixture_config()
        wall = ((.385, .11, .17), (.2, .026, .34))
        sim = Simulation(cfg, 45., obstacles=[wall])
        result = Task(sim, cfg, [.37, .22, 0.], "simulate").run()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("bounded vertical detour" in c["rejected"] for c in result["candidates"]))
        self.assertFalse(sim.paths)

    def test_overpass_depends_on_colliding_obstacles_only(self):
        from robocup_grasp.offline import Simulation, fixture_config
        from robocup_grasp.task import Task

        def wall(y, height):
            return ((.385, y, height/2), (.20, .020, height))

        remote = ((.69, .30, .17), (.020, .020, .34))
        for obstacles, hits, rise in (([wall(.11, .17), remote], [0], .045),
                                      ([remote, wall(.11, .17)], [1], .045),
                                      ([wall(.075, .166), wall(.155, .185)], [0, 1], .060)):
            with self.subTest(obstacles=obstacles):
                cfg = fixture_config()
                cell = Simulation(cfg, 45., obstacles=obstacles)
                report = Task(cell, cfg, [.37, .22, 0.], "simulate").run()
                self.assertEqual(report["status"], "simulated", report)
                move = next(e for e in report["events"] if e["stage"] == "transfer")
                self.assertEqual(move["detour"]["obstacle_indices"], hits)
                self.assertAlmostEqual(move["detour"]["rise_m"], rise, places=4)

    def fixture(self, angle=0, cylindrical=False, place=(.37, .22, 0)):
        cfg = dict(geometry.offline_config(), T_ee_tcp=np.eye(4), approach=.1,
                   lift=.14, release_gap=.002)
        obj = geometry.estimate(**geometry.synthetic_scene(angle, cylindrical=cylindrical),
                                config=cfg)
        sim = Simulator(obj, 0.)
        candidate = geometry.candidates(obj, np.eye(4), sim.fk(sim.initial), cfg)[0]
        dest = destination(obj, place, (.1, .65, -.35, .35), 0.)
        relative = np.linalg.inv(candidate.ee) @ obj.pose
        goals = poses(candidate, dest, relative, cfg)
        return obj, sim, candidate, dest, relative, goals

    def test_complete_routes_and_changed_drop(self):
        for angle, cylinder, place in ((0, False, (.37, .22, 0)),
                                       (45, False, (.37, .22, 0)),
                                       (0, False, (.29, -.16, 0)),
                                       (0, True, (.37, .22, 0))):
            with self.subTest(angle=angle, cylinder=cylinder, place=place):
                obj, sim, c, dest, rel, goals = self.fixture(angle, cylinder, place)
                q = sim.initial.copy()
                for stage in STAGES:
                    world = dest if stage in ("retreat", "standby") else obj.pose
                    path, gap = sim.plan(q, stage, goals[stage], world,
                                         rel if stage in HELD else None, c.width)
                    self.assertGreater(gap, 0)
                    np.testing.assert_allclose(path[0], q)
                    q = path[-1]
                    if stage == "close":
                        rel = np.linalg.inv(sim.fk(q)) @ obj.pose
                    if stage == "release":
                        actual = sim.fk(q) @ rel
                        np.testing.assert_allclose(actual, above(dest, .002), atol=.0002)
                np.testing.assert_allclose(q, sim.initial)

    def test_same_path_empty_passes_loaded_fails(self):
        obj, clear, c, dest, rel, goals = self.fixture()
        q = clear.initial
        for stage in ("pregrasp", "approach", "close", "lift"):
            path, _ = clear.plan(q, stage, goals[stage], obj.pose,
                                 rel if stage in HELD else None, c.width)
            q = path[-1]
        args = q, "transfer", goals["transfer"], obj.pose, rel, c.width
        transfer, _ = clear.plan(*args)
        # Same start and endpoint, two posts with a 70 mm gap, object ~91 mm.
        posts = [((.385 + dx, .11, .175), (.01, .06, .07)) for dx in (-.04, .04)]
        narrow = Simulator(obj, 0., posts)
        np.testing.assert_allclose(transfer, narrow._path(q, "transfer", goals["transfer"]))
        self.assertGreater(narrow.check_empty(transfer, obj.pose), .005)
        with self.assertRaisesRegex(ValueError, "collision obstacle_.*target"):
            narrow.plan(*args)

    def test_short_return_segment_touches_only_between_knots(self):
        obj, sim, c, *_ = self.fixture()
        # A 1 mm feature grazes the single finger halfway through a 14 mrad
        # final yaw. Both original waypoints clear the obstacle.
        end = sim.initial
        start = end.copy()
        start[0] += .014
        obstacle = ((.26201064, -.15528251, .51936603), (.001, .001, .001))
        blocked = Simulator(obj, 0., [obstacle])
        for q in (start, end):
            self.assertGreater(blocked.check_empty([q], obj.pose), 0.)
        self.assertEqual(len(sim._path(start, "standby", None)), 2)
        for path in ([(start+end)/2], [start, end]):
            with self.assertRaisesRegex(ValueError, "collision obstacle_0 / tip1"):
                blocked.check_empty(path, obj.pose)
        with self.assertRaisesRegex(ValueError, "collision obstacle_0 / tip1"):
            blocked.plan(start, "standby", None, obj.pose, None, c.width)

    def test_joint_intervals_preserve_midpoints_and_spacing(self):
        from robocup_grasp.simulator import _collision_samples
        knots = np.zeros((4, 7))
        knots[:, 2] = [0., .011, .065, .03]
        samples = _collision_samples(knots)
        self.assertLessEqual(np.abs(np.diff(samples, axis=0)).max(), .008)
        for point in np.vstack([knots, (knots[1:]+knots[:-1])/2]):
            self.assertLess(np.linalg.norm(samples-point, axis=1).min(), 1e-9)
        for bad in ([], [np.zeros(6)], [np.full(7, np.nan)], [np.zeros(7), np.full(7, 9.)]):
            with self.assertRaises(ValueError):
                _collision_samples(bad)

    def test_limits_collision_and_infeasible_goal(self):
        obj, sim, c, dest, rel, goals = self.fixture()
        q = sim.initial.copy()
        with self.assertRaisesRegex(ValueError, "IK"):
            sim.plan(q, "pregrasp", above(c.ee, 4.), obj.pose, None, c.width)
        with self.assertRaisesRegex(ValueError, "joint limit"):
            sim.fk(np.zeros(7))
        with self.assertRaisesRegex(ValueError, "collision"):
            sim.plan(q, "open", None, above(obj.pose, -.01), None, c.width)
        with self.assertRaisesRegex(ValueError, "attachment"):
            sim.plan(q, "lift", goals["lift"], obj.pose, None, c.width)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            sim.plan(q, "close", c.ee, obj.pose, None, c.width)

    def test_swept_pads_and_detached_target_are_checked(self):
        obj, sim, c, dest, rel, goals = self.fixture()
        q = sim.initial
        for stage in ("pregrasp", "approach"):
            q = sim.plan(q, stage, goals[stage], obj.pose, None, c.width)[0][-1]
        # This post sits between the open and closed single pad positions.
        p = c.ee[:3, 3] + .042 * c.ee[:3, 0]
        blocked = Simulator(obj, 0., [(p, (.003, .003, .003))])
        self.assertGreater(blocked.check_empty([q], obj.pose), 0.)
        with self.assertRaisesRegex(ValueError, "collision obstacle_.*tip"):
            blocked.plan(q, "close", c.ee, obj.pose, None, c.width)
        with self.assertRaisesRegex(ValueError, "collision target / tip"):
            blocked_target = obj.pose.copy()
            blocked_target[:3, 3] += .045 * c.ee[:3, 0]
            sim.plan(q, "retreat", goals["pregrasp"], blocked_target, None, c.width)


if __name__ == "__main__":
    unittest.main()
