"""Kinova limits and transport. Only Hardware construction imports action clients."""
import threading
import time

import numpy as np

from .validation import vector

DRIVER = "/j2s7s300_driver"
JOINTS = ["j2s7s300_joint_" + str(i) for i in range(1, 8)]
CONTINUOUS = [0, 2, 4, 6]


def driver_settings(cfg, get):
    """Use private driver settings as well as the MoveIt demo's global model."""
    if (cfg.get("hardware_enabled") is not True or cfg.get("calibration_verified") is not True
            or get("/use_sim_time", False) is not False
            or get("/robot_type", "") != "j2s7s300"
            or get("/robot_connected", True) is not True
            or get(DRIVER + "/robot_type", "") != "j2s7s300"
            or get(DRIVER + "/robot_name", "") != "j2s7s300"
            or get(DRIVER + "/use_jaco_v1_fingers", None) is not False
            or get(DRIVER + "/trajectory_guard_enabled", False) is not True
            or get("/move_group/allow_trajectory_execution", False) is not True
            or get("/move_group/moveit_controller_manager", "") !=
            "moveit_simple_controller_manager/MoveItSimpleControllerManager"):
        raise RuntimeError("driver, guard, time or MoveIt execution interlock failed")
    controllers = get("/move_group/controller_list", [])
    arms = [c for c in controllers if isinstance(c, dict)
            and c.get("type") == "FollowJointTrajectory"]
    if (len(arms) != 1 or arms[0].get("name") != "j2s7s300"
            or arms[0].get("action_ns") != "follow_joint_trajectory"
            or arms[0].get("joints") != JOINTS or arms[0].get("default") is not True):
        raise RuntimeError("unexpected JACO2 arm controller mapping")
    limit = cfg.get("max_tracking_error")
    if isinstance(limit, bool) or not isinstance(limit, (float, int)) or not 0 < limit <= .05:
        raise ValueError("missing or invalid max_tracking_error in radians")
    # kinova_fingers_action.cpp defaults to 6400 * 0.01 encoder units.
    tolerance = float(get(DRIVER + "/fingers_action/tolerance", 64.))
    if (not np.isfinite(tolerance) or cfg["min_resistance"] >= tolerance
            or cfg["contact_overtravel"] + cfg["finger_tolerance"] >= tolerance):
        raise ValueError("grip settings incompatible with Kinova finger action tolerance")


def fresh(now, received, stamp, wall_now):
    """Monitor both ROS capture time and monotonic arrival time."""
    return (stamp > 0 and 0 <= now - stamp <= .5 and 0 <= wall_now - received <= .5)


def position_error(actual, expected):
    delta = vector(actual, 7, "actual joints") - vector(expected, 7, "expected joints")
    delta[CONTINUOUS] = (delta[CONTINUOUS] + np.pi) % (2*np.pi) - np.pi
    return float(np.max(abs(delta)))


def trajectory(jt, q, names, scale):
    if list(jt.joint_names) != names or len(jt.points) < 2:
        raise ValueError("missing arm trajectory or unexpected joints")
    stamps = np.array([p.time_from_start.to_sec() for p in jt.points])
    if not np.isfinite(stamps).all() or stamps[0] != 0 or np.any(np.diff(stamps) <= 0):
        raise ValueError("invalid trajectory timing")
    path = np.array([vector(p.positions, 7, "waypoint") for p in jt.points])
    for j in CONTINUOUS:
        path[:, j] = np.unwrap(path[:, j])
        path[:, j] += 2*np.pi*round((q[j]-path[0, j])/(2*np.pi))
    velocity = np.array([vector(p.velocities, 7, "velocity") for p in jt.points])
    # J2S7S300 joint_limits.yaml specifies 0.35 rad/s for each arm axis.
    slope = np.diff(path, axis=0) / np.diff(stamps)[:, None]
    if (not 0 < scale <= .35 or np.max(abs(velocity[-1])) > 1e-6
            or max(np.max(abs(velocity)), np.max(abs(slope))) > .35 * scale + 1e-6):
        raise ValueError("speed limit or nonzero terminal velocity")
    if np.max(abs(np.diff(path, axis=0))) > .5:
        raise ValueError("discontinuous path")
    # The guarded vendor controller interpolates velocity, not position.
    # Refuse a stream whose ideal integral already misses the checked path.
    steps = (velocity[1:] + velocity[:-1]) * (.5*np.diff(stamps)[:, None])
    if (np.any((np.ptp(path, axis=0) > 1e-6) & (np.max(abs(velocity), axis=0) < 1e-8))
            or np.max(abs(path[0] + np.cumsum(steps, axis=0) - path[1:])) > .005):
        raise ValueError("integrated velocities do not follow planned positions")
    for row, point in zip(path, jt.points):
        if len(point.accelerations):
            vector(point.accelerations, 7, "acceleration")
        point.positions = row.tolist()
    return path


def check_tracking(path, times, elapsed, measured, tolerance):
    """Interpolate the planned path at the measurement stamp, including latency."""
    expected = [np.interp(elapsed, times, axis) for axis in path.T]
    if position_error(measured, expected) > tolerance:
        raise RuntimeError("arm deviated from timed trajectory")


class Hardware:
    def __init__(self, guard):
        import actionlib
        import rospy
        from actionlib_msgs.msg import GoalStatus
        from kinova_msgs.msg import SetFingersPositionAction, SetFingersPositionGoal
        from moveit_msgs.msg import ExecuteTrajectoryAction, ExecuteTrajectoryGoal

        self.status = GoalStatus
        self.duration = rospy.Duration
        self.hand_goal = SetFingersPositionGoal
        self.arm_goal = ExecuteTrajectoryGoal
        self.guard = guard
        self.arm = actionlib.SimpleActionClient("/execute_trajectory", ExecuteTrajectoryAction)
        self.hand = actionlib.SimpleActionClient(
            "/j2s7s300_driver/fingers_action/finger_positions", SetFingersPositionAction)
        self.active = None
        self.sent = False

    def connect(self):
        for client in (self.arm, self.hand):
            self.guard()
            if not client.wait_for_server(self.duration(5.)):
                raise RuntimeError("Kinova or MoveIt action server unavailable")

    def cancel(self):
        if self.active is not None:
            client, finished = self.active
            if not finished.is_set():
                client.cancel_goal()
            if not finished.wait(1.) or client.get_state() == self.status.LOST:
                raise RuntimeError("cancellation not acknowledged, stop unconfirmed")

    def run(self, hand, command, timeout, monitor):
        if hand:
            goal = self.hand_goal()
            goal.fingers.finger1, goal.fingers.finger2, goal.fingers.finger3 = command
            client = self.hand
        else:
            goal = self.arm_goal(trajectory=command)
            client = self.arm
        monitor()
        finished = threading.Event()
        self.active = client, finished
        end = time.monotonic() + timeout
        try:
            self.sent = True
            client.send_goal(goal, done_cb=lambda state, result: finished.set())
            while not finished.wait(.02):
                monitor()
                if time.monotonic() >= end:
                    raise TimeoutError("action timeout")
            monitor()
            if time.monotonic() >= end:
                raise TimeoutError("late action completion")
            result = client.get_result()
            if client.get_state() != self.status.SUCCEEDED or result is None:
                raise RuntimeError("action did not succeed (including stall or preemption)")
            if not hand and result.error_code.val != 1:
                raise RuntimeError("MoveIt execution failed")
        except BaseException:
            self.cancel()
            raise
        finally:
            self.active = None

