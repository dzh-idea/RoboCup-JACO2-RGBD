"""Offline hardware boundary tests using a local action recorder. No ROS clients."""
import unittest
from types import SimpleNamespace as NS

import numpy as np
from robocup_grasp.kinova import (
    DRIVER,
    Hardware,
    check_tracking,
    driver_settings,
    fresh,
    position_error,
    trajectory,
)

NAMES = [f"j2s7s300_joint_{i}" for i in range(1, 8)]


def waypoint(t, pos=0., speed=0.):
    return NS(time_from_start=NS(to_sec=lambda: t), positions=[pos]*7,
              velocities=[speed]*7, accelerations=[])


def nominal():
    return NS(joint_names=NAMES.copy(), points=[waypoint(0.), waypoint(1., .03, .06),
                                                waypoint(2., .06)])


class DriverTests(unittest.TestCase):
    def test_driver_guard_and_grip_thresholds(self):
        cfg = {"hardware_enabled": True, "calibration_verified": True, "min_resistance": 8.,
               "contact_overtravel": 25., "finger_tolerance": 6., "max_tracking_error": .015}
        params = {"/robot_type": "j2s7s300", DRIVER + "/robot_type": "j2s7s300",
                  DRIVER + "/robot_name": "j2s7s300", DRIVER + "/use_jaco_v1_fingers": False,
                  DRIVER + "/trajectory_guard_enabled": True,
                  "/move_group/allow_trajectory_execution": True,
                  "/move_group/moveit_controller_manager":
                      "moveit_simple_controller_manager/MoveItSimpleControllerManager",
                  "/move_group/controller_list": [
                      dict(name="j2s7s300", action_ns="follow_joint_trajectory",
                           type="FollowJointTrajectory", joints=NAMES, default=True)]}
        driver_settings(cfg, params.get)
        for key in params:
            changed = params.copy()
            del changed[key]
            with self.subTest(missing=key), self.assertRaises(RuntimeError):
                driver_settings(cfg, changed.get)
        for k, v in (("/use_sim_time", True), ("/robot_connected", False),
                     (DRIVER + "/fingers_action/tolerance", 30.),
                     ("/move_group/moveit_controller_manager",
                      "moveit_fake_controller_manager/MoveItFakeControllerManager"),
                     ("/move_group/controller_list",
                      [dict(params["/move_group/controller_list"][0], joints=NAMES[::-1])])):
            with self.subTest(key=k), self.assertRaises((RuntimeError, ValueError)):
                driver_settings(cfg, {**params, k: v}.get)
        with self.assertRaises(ValueError):
            driver_settings(dict(cfg, max_tracking_error=None), params.get)
        with self.assertRaises(RuntimeError):
            driver_settings(dict(cfg, hardware_enabled=False), params.get)

    def test_tracking_clock_and_continuous_joint_wrap(self):
        self.assertTrue(fresh(10., 2., 9.8, 2.2))
        for args in [(10., 2., 9., 2.2), (10., 2., 9.8, 3.), (10., 2., 10.1, 2.2)]:
            self.assertFalse(fresh(*args))
        q = np.zeros(7)
        q[0] = 2*np.pi
        path = trajectory(nominal(), q, NAMES, .2)
        self.assertLess(position_error(q, np.zeros(7)), 1e-9)
        self.assertAlmostEqual(path[-1, 0], 2*np.pi+.06)
        check_tracking(path, [0, 1, 2], 1.5, np.full(7, .045), .005)
        with self.assertRaises(RuntimeError):
            check_tracking(path, [0, 1, 2], 1.5, np.zeros(7), .005)
        q[1] = 2*np.pi
        self.assertGreater(position_error(q, np.zeros(7)), 6.)

    def test_trajectory_rejects_unsupported_commands(self):
        for field, bad_value in [("velocities", []), ("positions", [np.nan]*7),
                                 ("velocities", [.08]*7), ("accelerations", [1.]),
                                 ("positions", [.3]*7), ("time_from_start", NS(to_sec=lambda: 0.))]:
            jt = nominal()
            setattr(jt.points[1], field, bad_value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                trajectory(jt, np.zeros(7), NAMES, .2)
        jt = nominal()
        jt.points[-1].velocities = [.001]*7
        with self.assertRaises(ValueError):
            trajectory(jt, np.zeros(7), NAMES, .2)
        jt = nominal()
        jt.joint_names.reverse()
        with self.assertRaises(ValueError):
            trajectory(jt, np.zeros(7), NAMES, .2)

    def test_velocity_integral(self):
        jt = nominal()
        jt.points[1].velocities = [.02]*7
        with self.assertRaisesRegex(ValueError, "integrated"):
            trajectory(jt, np.zeros(7), NAMES, .2)
        jt.points = [waypoint(0), waypoint(1., .003)]
        with self.assertRaisesRegex(ValueError, "integrated"):
            trajectory(jt, np.zeros(7), NAMES, .2)


class Recorder:
    """Explicit in-memory substitute for a single action server in these tests."""
    def __init__(self, status=None, code=1):
        self.status = status
        self.result = NS(error_code=NS(val=code))
        self.events = []

    def send_goal(self, goal, done_cb):
        self.events.append("sent")
        self.done = done_cb
        if self.status is not None:
            self.done(self.status, self.result)

    def cancel_goal(self):
        self.events.append("cancel")
        self.status = "preempted"
        self.done(self.status, None)

    def get_result(self):
        return self.result

    def get_state(self):
        return self.status


def recorder(status=None, code=1):
    io = Hardware.__new__(Hardware)  # skip all ROS imports and connections
    io.status = NS(LOST="lost", SUCCEEDED="succeeded")
    io.arm, io.hand = Recorder(status, code), Recorder(status, code)
    io.arm_goal = NS
    io.hand_goal = lambda: NS(fingers=NS())
    io.active, io.sent = None, False
    return io


class ActionTests(unittest.TestCase):
    def test_transport_requires_terminal_result(self):
        io = recorder("succeeded")
        io.run(False, object(), 1., lambda: None)
        self.assertEqual(io.arm.events, ["sent"])
        with self.assertRaises(RuntimeError):
            recorder("succeeded", -1).run(False, object(), 1., lambda: None)
        for state in ("aborted", "preempted", "lost"):
            with self.subTest(state=state), self.assertRaises(RuntimeError):
                recorder(state).run(True, (1, 2, 3), 1., lambda: None)

    def test_cancel_or_timeout_does_not_open_hand(self):
        for error in (InterruptedError, TimeoutError):
            io = recorder()

            def guard(io=io, error=error):
                if io.sent and error is InterruptedError:
                    raise InterruptedError("operator cancel")

            with self.subTest(error=error), self.assertRaises(error):
                io.run(False, object(), .001, guard)
            self.assertEqual(io.arm.events, ["sent", "cancel"])
            self.assertEqual(io.hand.events, [])
            self.assertIsNone(io.active)

    def test_rejected_before_send_and_missing_cancel_confirmation(self):
        io = recorder()

        def deny():
            raise RuntimeError("expired scene")

        with self.assertRaises(RuntimeError):
            io.run(False, object(), 1., deny)
        self.assertEqual(io.arm.events, [])
        io.active = (NS(cancel_goal=lambda: None),
                     NS(is_set=lambda: False, wait=lambda timeout: False))
        with self.assertRaisesRegex(RuntimeError, "stop unconfirmed"):
            io.cancel()


if __name__ == "__main__":
    unittest.main()
