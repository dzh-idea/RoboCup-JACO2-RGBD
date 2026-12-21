"""Fault injection in the shared supervisor, no ROS clients or model results."""
import contextlib
import io
import unittest
from unittest.mock import Mock

import numpy as np

from robocup_grasp.cli import parse
from robocup_grasp.geometry import estimate, synthetic_scene
from robocup_grasp.offline import fixture_config
from robocup_grasp.task import Plan, STAGES, Task, poses


class Bench:
    """Test double for actions and path feasibility, never used by the CLI."""
    def __init__(self, fault=""):
        self.fault = fault
        self.started = False
        self.calls = []
        self.stopped = False
        self.attached = False
        self.at = np.eye(4)

    def self_check(self, guard):
        self.guard = guard

    def observe(self, log, recheck):
        sample = synthetic_scene()
        log.append("test")
        if self.fault == "depth":
            sample["depth"][:] = 0
        elif self.fault == "tf":
            sample["T_world_camera"] = None
        elif self.fault == "stale":
            sample["tf_stamp"] -= 1
        elif self.fault == "moved" and recheck:
            sample["T_world_camera"][0,3] += .02
        elif self.fault == "ambiguous":
            raise ValueError("ambiguous_target")
        if "retreat" in self.calls and self.fault != "misplaced":
            sample = synthetic_scene(center=(.37,.22))
        return estimate(**sample, config=fixture_config())

    def prepare(self, obj, dest):
        if self.fault == "occupied":
            raise ValueError("occupied")

    def refresh(self, obj, dest):
        if self.fault == "expired":
            raise TimeoutError("expired scene")

    def state(self):
        return np.zeros(7)

    def fk(self, q):
        return self.at.copy()

    def start_execution(self):
        self.started = True

    def plan(self, q, stage, goal, world, relative, width, *, preview=False):
        if self.started and preview and self.fault == "blocked_exit" and stage == "transfer":
            raise ValueError("new obstacle in exit")
        if self.fault == "no_path" and stage == "transfer":
            raise ValueError("blocked route")
        if self.fault == "partial" and stage == "approach":
            return Plan(np.empty((0, 7)), .01)
        if self.started and not preview:
            self.goal = goal
        return Plan(q[None], .02, duration=8. if self.fault == "slow" else 0.)

    def verify(self, stage, q):
        if self.fault == "new_obstacle" and stage == "lift":
            raise ValueError("scene changed")

    def perform(self, stage, plan):
        self.calls.append(stage)
        if self.goal is not None:
            self.at = self.goal.copy()
        if stage == "transfer" and self.fault == "carrying":
            raise TimeoutError("transfer")
        if stage == "close":
            return "empty" if self.fault == "miss" else "grip_confirmed"
        if stage == "release" and self.fault == "stuck":
            return "uncertain"
        if stage == "descend" and self.fault == "too_high":
            self.at[2,3] += .04
        if stage == "descend" and self.fault == "yaw_drift":
            self.at[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ self.at[:3, :3]
        return "open_confirmed" if stage in ("open","release") else "arrived"

    def attach(self, relative):
        if self.fault == "attach":
            raise RuntimeError("commit lost")
        self.attached = True

    def detach(self, placed):
        if self.fault == "detach":
            raise RuntimeError("detach lost")
        self.attached = False

    def halt(self):
        self.stopped = True


class TestTask(unittest.TestCase):
    def run_case(self, fault="", mode="hardware"):
        io = Bench(fault)
        def cancel():
            return fault == "cancel" and "lift" in io.calls

        task = Task(io, fixture_config(), [.37,.22,0], mode, cancel)
        result = task.run()
        if fault:
            self.assertEqual(result["status"], "failed", result)
            self.assertTrue(io.stopped)
            self.assertNotIn("standby", io.calls)
        return io, result

    def test_preconditions_fail_before_any_action(self):
        for fault in ("depth","tf","stale","ambiguous","occupied","no_path","partial"):
            with self.subTest(fault=fault):
                io, result = self.run_case(fault)
                self.assertEqual(io.calls, [])
                self.assertFalse(io.started)
                if fault in ("depth","tf","stale","ambiguous"):
                    self.assertEqual(len(result["observations"]), 2)
                if fault in ("no_path","partial"):
                    self.assertTrue(all("rejected" in item for item in result["candidates"]))

    def test_planning_never_arms_execution(self):
        io, result = self.run_case(mode="plan")
        self.assertEqual(result["status"], "planned")
        self.assertFalse(io.started)
        self.assertEqual(io.calls, [])

    def test_preview_detects_insufficient_time_before_open(self):
        io, result = self.run_case("slow")
        self.assertEqual(result["status"], "failed")
        self.assertTrue(all("remaining" in c["rejected"] for c in result["candidates"]))
        self.assertFalse(io.started)
        self.assertEqual(io.calls, [])

    def test_held_failure_never_opens_or_homes(self):
        for fault in ("new_obstacle","carrying","too_high","yaw_drift","cancel","attach"):
            with self.subTest(fault=fault):
                io, result = self.run_case(fault)
                self.assertEqual(result["payload"], "held", result)
                self.assertEqual(io.attached, fault!="attach")
                self.assertNotIn("release", io.calls)
                self.assertEqual(io.calls.count("open"), 1)
                if fault == "attach":
                    self.assertTrue(result["scene_requires_inspection"])

    def test_release_ambiguity_or_commit_failure(self):
        for fault in ("stuck","detach"):
            io, result = self.run_case(fault)
            self.assertTrue(io.attached)
            self.assertNotIn("retreat", io.calls)
            self.assertEqual(result["payload"], "released" if fault == "detach" else "release_uncertain")

    def test_empty_grasp_never_lifts(self):
        io, result = self.run_case("miss")
        self.assertEqual(io.calls[-1], "close")
        self.assertFalse(io.attached)
        self.assertEqual(result["payload"], "grip_uncertain")

    def test_target_or_scene_change(self):
        for fault in ("moved","expired"):
            io, result = self.run_case(fault)
            self.assertEqual(io.calls, ["open","pregrasp"])
            self.assertEqual(result["failed_at"], "recheck")

    def test_refresh_must_preview_loaded_exit_before_approach(self):
        io, result = self.run_case("blocked_exit")
        self.assertEqual(io.calls, ["open", "pregrasp"])
        self.assertEqual(result["failed_at"], "recheck_route")
        self.assertIn("transfer", result["error"])
        self.assertFalse(io.attached)

    def test_complete_order(self):
        io, result = self.run_case()
        self.assertEqual(io.calls, list(STAGES))
        self.assertEqual(result["payload"], "placement_verified")
        self.assertFalse(io.attached)
        self.assertEqual(result["status"], "completed")

    def test_open_fingers_alone_do_not_prove_placement(self):
        io, result = self.run_case("misplaced")
        self.assertEqual(result["failed_at"], "verify_placement")
        self.assertFalse(io.attached)
        self.assertTrue(result["scene_requires_inspection"])

    def test_placement_uses_measured_grip(self):
        relative = np.eye(4)
        relative[:3,3] = [.017, -.02, .09]
        dest = np.eye(4)
        dest[:3,3] = [.4,.3,.09]
        ee = poses(Mock(ee=np.eye(4)), dest, relative, fixture_config())["descend"]
        expected = dest.copy()
        expected[2,3] += .002
        np.testing.assert_allclose(ee@relative, expected)

    def test_cli_interlocks(self):
        self.assertEqual(parse([]).mode, "offline")
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["--mode","hardware"], ["--enable-real-motion"],
                         ["--mode","plan","--enable-real-motion"], ["--target","bottle"],
                         ["--mode","hardware","--sample","camera.npz","--enable-real-motion"]):
                with self.assertRaises(SystemExit):
                    parse(args)

