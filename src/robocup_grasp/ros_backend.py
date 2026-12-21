"""Noetic transport. Motion clients are created only after hardware opt-in."""
import time
from collections import deque

import numpy as np
import rospy
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetPositionFK
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from robocup_grasp.srv import PlanStage, PlanStageRequest

from .kinova import (
    DRIVER,
    check_tracking,
    driver_settings,
    fresh,
    position_error,
    trajectory,
)
from .ros_scene import (
    FINGERS,
    JOINTS,
    TARGET,
    TIP,
    LiveScene,
    attachment,
    bounded,
    box,
    matrix,
    pose,
)
from .task import HELD, Plan
from .validation import confirm, finger_targets

RADIANS = np.deg2rad(80.) / 6800.  # non-v1 driver, kinova_arm.cpp
HAND = ("open", "close", "release")


class RosBackend(LiveScene):
    def __init__(self, cfg, detector, target, selector, hardware):
        rospy.init_node("robocup_grasp_task", anonymous=True, disable_signals=True)
        super().__init__(cfg, detector, target, selector)
        self.hardware = hardware
        self.stage_service = rospy.ServiceProxy("/robocup_grasp/plan_stage", PlanStage)
        self.fk_service = rospy.ServiceProxy("/compute_fk", GetPositionFK)
        self.history = deque(maxlen=25)
        self.joint_sub = rospy.Subscriber(cfg["joint_states"], JointState, self._on_state, queue_size=10)
        self.heartbeat = None
        if self.hardware:
            self.guard_sub = rospy.Subscriber(DRIVER + "/trajectory_guard", Header,
                                              self._on_guard, queue_size=1)
        self.preview = True

    def _on_guard(self, msg):
        if (msg.frame_id != "j2s7s300" or msg._connection_header.get("callerid") != DRIVER):
            self.heartbeat = None
            return
        self.heartbeat = time.monotonic(), msg.stamp.to_sec()

    def _live_driver(self):
        beat = self.heartbeat
        if not beat or not fresh(rospy.Time.now().to_sec(), *beat, time.monotonic()):
            raise RuntimeError("missing or stale Kinova trajectory guard heartbeat")

    def _interlock(self):
        if not self.hardware:
            raise RuntimeError("planning-only backend")
        bounded(lambda: driver_settings(self.cfg, rospy.get_param), 5., self.guard)
        self._live_driver()

    def _on_state(self, msg):
        if (msg.header.stamp.is_zero() or len(set(msg.name)) != len(msg.name)
                or len(msg.name) != len(msg.position)
                or (self.hardware and msg._connection_header.get("callerid") != DRIVER)):
            return
        parts = dict(zip(msg.name, msg.position))
        if not all(k in parts for k in JOINTS+FINGERS):
            return
        if self.history and msg.header.stamp <= self.history[-1][0]:
            return
        values = np.asarray([parts[k] for k in JOINTS+FINGERS])
        if np.isfinite(values).all():
            self.history.append((msg.header.stamp, values[:7], values[7:]/RADIANS, time.monotonic()))

    def guard(self):
        self.task_guard()
        if rospy.is_shutdown():
            raise InterruptedError("ROS shutdown")

    def _recent(self, count=1, after=None):
        rows = list(self.history)[-count:]
        now, wall = rospy.Time.now().to_sec(), time.monotonic()
        if (len(rows) < count or (after is not None and rows[0][3] <= after)
                or any(not fresh(now, r[3], r[0].to_sec(), wall) for r in rows)):
            raise RuntimeError("no fresh full Kinova joint feedback")
        return rows

    def state(self):
        return self._recent()[-1][1].copy()

    def _settled(self, after, stopping=False):
        end = time.monotonic()+min(self.cfg["stage_timeout"], 3.)
        while time.monotonic() < end:
            if not stopping:
                self.guard()
            try:
                rows = self._recent(3, after)
                if max(position_error(row[1], rows[-1][1]) for row in rows) <= .003:
                    return rows
            except RuntimeError:
                pass
            time.sleep(.02)
        raise TimeoutError("arm did not settle or feedback missing")

    def self_check(self, guard):
        self.task_guard = guard
        if not self.hardware and bounded(
                lambda: rospy.get_param("/move_group/allow_trajectory_execution", None),
                5., self.guard) is not False:
            raise RuntimeError("use an isolated MoveIt instance with trajectory execution disabled")
        for service in (self.read, self.apply, self.mapper, self.stage_service, self.fk_service):
            self.guard()
            service.wait_for_service(timeout=5.)
        rows = self._settled(time.monotonic())
        if position_error(rows[-1][1], self.cfg["observation_joints"]) > .03:
            raise RuntimeError("arm outside verified observation pose; no search motion")
        if self.hardware:
            self._interlock()
            confirm(self.cfg, [r[2] for r in rows])
            from .kinova import Hardware
            self.commands = Hardware(self.guard)
            self.commands.connect()
        self.fk(rows[-1][1])

    def fk(self, q):
        state = RobotState(is_diff=True)
        state.joint_state = JointState(name=JOINTS, position=list(q))
        result = self.rpc(self.fk_service, Header(frame_id=self.frame), [TIP], state)
        if (result.error_code.val != 1 or len(result.pose_stamped) != 1
                or list(result.fk_link_names) != [TIP]
                or result.pose_stamped[0].header.frame_id != self.frame):
            raise RuntimeError("MoveIt FK failed for " + TIP)
        return matrix(result.pose_stamped[0].pose)

    def start_execution(self):
        self._interlock()
        if not self.preview or not hasattr(self, "commands"):
            raise RuntimeError("invalid execution transition")
        self.preview = False

    def scene_remaining(self):
        age = max(rospy.Time.now().to_sec()-self.initial_stamp, time.monotonic()-self.wall_stamp)
        return self.cfg["scene_ttl"] - age

    def plan(self, q, stage, goal, world, relative, width, *, preview=False):
        self.fresh_scene()
        loaded, command = finger_targets(self.cfg, width)
        r = PlanStageRequest()
        r.stage, r.frame, r.preview, r.start = stage, self.frame, self.preview or preview, list(q)
        finger = self.cfg["finger_open"]
        if not r.preview or stage == "open":
            finger = self._recent()[-1][2]
        elif stage in HELD:
            finger = loaded
        r.fingers = list(finger * RADIANS)
        r.finger_goal = list((command if stage == "close" else self.cfg["finger_open"]) * RADIANS)
        if not r.preview:
            self.planned_finger = finger.copy()
            self.width = width
        if goal is not None:
            r.goal = pose(goal)
        r.target = box(TARGET, self.frame, world, self.size)
        if relative is not None:
            r.payload = attachment(relative, self.size)
        r.speed_scale = min(.08, self.cfg["speed_scale"]) if stage in (
            "approach", "descend", "retreat") else self.cfg["speed_scale"]
        result = self.rpc(self.stage_service, r)
        if not result.success:
            raise ValueError(result.message)
        if stage in HAND:
            return Plan(q[None, :], result.clearance, np.asarray(r.finger_goal)/RADIANS)
        path = trajectory(result.trajectory.joint_trajectory, q, JOINTS, r.speed_scale)
        duration = result.trajectory.joint_trajectory.points[-1].time_from_start.to_sec()
        if duration >= self.cfg["stage_timeout"]:
            raise ValueError("planned duration exceeds stage timeout")
        return Plan(path, result.clearance, result.trajectory, duration)

    def verify(self, stage, q):
        if self.preview or not self.hardware or (stage in HELD) != self.loaded:
            raise RuntimeError("execution interlock or scene state mismatch")
        self._interlock()
        self.fresh_scene()
        rows = self._recent(3)
        if (max(position_error(row[1], q) for row in rows) > .005
                or np.max(abs(rows[-1][2]-self.planned_finger)) > self.cfg["finger_tolerance"]):
            raise RuntimeError("start state changed")
        confirm(self.cfg, [r[2] for r in rows], self.width if self.loaded else None)

    def perform(self, stage, plan):
        if self.preview or not self.hardware or (stage in HELD) != self.loaded:
            raise RuntimeError("motion disabled")
        hand = stage in HAND
        if not hand:
            times = [p.time_from_start.to_sec() for p in plan.command.joint_trajectory.points]
        start = rospy.Time.now()

        def monitor():
            self.guard()
            self._live_driver()
            if (not 0 <= rospy.Time.now().to_sec()-self.initial_stamp <= self.cfg["scene_ttl"]
                    or time.monotonic()-self.wall_stamp > self.cfg["scene_ttl"]):
                raise TimeoutError("map expired in motion")
            rows = self._recent(3)
            if hand:
                if position_error(rows[-1][1], plan.path[-1]) > .005:
                    raise RuntimeError("arm moved during gripper action")
            else:
                elapsed = (rows[-1][0]-start).to_sec()
                check_tracking(plan.path, times, elapsed, rows[-1][1], self.cfg["max_tracking_error"])
                confirm(self.cfg, [r[2] for r in rows], self.width if self.loaded else None)

        monitor()
        self.commands.run(hand, plan.command, self.cfg["stage_timeout"], monitor)
        rows = self._settled(time.monotonic())
        self._live_driver()
        if position_error(rows[-1][1], plan.path[-1]) > .008:
            raise RuntimeError("measured arm endpoint mismatch")
        grip = stage == "close" or (self.loaded and stage != "release")
        result = confirm(self.cfg, [r[2] for r in rows], self.width if grip else None)
        self.paths[stage] = plan.path
        return result if stage in HAND else "arrived"

    def halt(self):
        if self.hardware and hasattr(self, "commands") and self.commands.sent:
            self.commands.cancel()
            # Check feedback even during a cancelled task. Never send a home
            # or gripper command in this recovery path.
            try:
                self._settled(time.monotonic(), stopping=True)
            except Exception as err:
                raise RuntimeError("arm stop unconfirmed; use on-site stop procedure") from err

