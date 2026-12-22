"""Offline J2S7S300 kinematics and sampled collision checks using MuJoCo."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import offline_config, rigid


# Origins (m), fixed-axis RPY (degrees), limits (degrees). Source:
# kinova_description/urdf/j2s7s300.xacro, Kinova Robotics, see reference/kinova-ros/LICENSE.
# The odd-numbered joints are continuous. Home is the SRDF named arm state.
_JOINTS = (
    ((0, 0, .15675), (0, 180, 0), None),
    ((0, .0016, -.11875), (-90, 0, 180), (47, 313)),
    ((0, -.205, 0), (-90, 0, 0), None),
    ((0, 0, -.205), (90, 0, 180), (30, 330)),
    ((0, .2073, -.0114), (-90, 0, 180), None),
    ((0, 0, -.10375), (90, 0, 180), (65, 295)),
    ((0, .10375, 0), (-90, 0, 180), None),
)
_HOME = np.array([4.71, 2.84, 0., .75, 4.62, 4.48, 4.88])
_PAD = .005
_RANGE = .04


class ObstacleCollision(ValueError):
    """A checked path intersects a virtual obstacle, rather than the arm or table."""

    def __init__(self, message, obstacle):
        super().__init__(message)
        self.obstacle = obstacle


def _collision_samples(path):
    """Keep the planned knots, plus each midpoint and at most 8 mrad steps."""
    q = np.asarray(path, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
        raise ValueError("expected a nonempty path of seven finite joint angles")
    if len(q) == 1:
        return q
    span = np.max(np.abs(np.diff(q, axis=0)), axis=1)
    if np.any(span > 2*np.pi):
        raise ValueError("ambiguous multi-turn segment")
    # Even subdivision always includes the midpoint, including short moves.
    steps = 2*np.maximum(1, np.ceil(span/.016).astype(int))
    knots = np.r_[0, np.cumsum(steps)]
    dense = np.empty((knots[-1]+1, 7))
    dense[-1] = q[-1]
    segment = np.repeat(np.arange(len(steps)), steps)
    f = (np.arange(knots[-1]) - knots[segment]) / steps[segment]
    dense[:-1] = q[segment] + f[:, None]*(q[segment+1]-q[segment])
    return dense


def _vec(values):
    return " ".join(str(float(x)) for x in values)


def _quat(rpy):
    q = Rotation.from_euler("xyz", rpy, degrees=True).as_quat()
    return _vec(np.roll(q, 1))  # MuJoCo XML and free joints use wxyz


def _model(obj, table_z, obstacles):
    root = ET.Element("mujoco", model="j2s7s300_tabletop")
    ET.SubElement(root, "compiler", angle="degree", autolimits="true")
    ET.SubElement(ET.SubElement(root, "default"), "geom", margin=str(_RANGE))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="table", type="plane",
                  pos=_vec((0, 0, table_z)), size="0 0 .05")
    for i, (xyz, size) in enumerate(obstacles):
        if not np.isfinite([xyz, size]).all() or min(size) <= 0:
            raise ValueError("invalid obstacle")
        ET.SubElement(world, "geom", name="obstacle_%d" % i, type="box",
                      pos=_vec(xyz), size=_vec(np.asarray(size) / 2))
    body = ET.SubElement(world, "body", name="mount")
    ET.SubElement(body, "geom", name="base", type="capsule", size=".04",
                  fromto="0 0 .04 0 0 .15675")
    for i, (xyz, rpy, bounds) in enumerate(_JOINTS):
        key = str(i + 1)
        body = ET.SubElement(body, "body", name="link" + key,
                             pos=_vec(xyz), quat=_quat(rpy))
        joint = ET.SubElement(body, "joint", name="j2s7s300_joint_" + key,
                              type="hinge", axis="0 0 1")
        if bounds:
            joint.set("range", _vec(bounds))
        end = _JOINTS[i+1][0] if i < 6 else (0, 0, -.073)
        radius = (.04, .038, .038, .033, .029, .029, .039)[i]
        ET.SubElement(body, "geom", name="arm" + key, type="capsule",
                      size=str(radius), fromto="0 0 0 " + _vec(end))
    # The virtual end-effector frame has +Z out of the hand and +X on the
    # single-finger side. The three pads are kinematic collision proxies.
    hand = ET.SubElement(body, "body", name="hand", pos="0 0 -.160",
                         quat=_quat((180, 0, 90)))
    span = offline_config()["pair_span"] / 2
    for i, y in enumerate([0, span, -span]):
        key = str(i + 1)
        pad = ET.SubElement(hand, "body", name="pad" + key, pos=_vec([0, y, 0]))
        ET.SubElement(pad, "joint", type="slide", axis=("1 0 0" if i == 0 else "-1 0 0"),
                      range="0 .06")
        ET.SubElement(pad, "geom", name="tip" + key, type="capsule",
                      size=str(_PAD), fromto="0 0 -.042 0 0 .007")
    item = ET.SubElement(world, "body", name="object")
    ET.SubElement(item, "freejoint")
    half = np.asarray(obj.size) / 2
    if getattr(obj, "symmetric", False):
        ET.SubElement(item, "geom", name="target", type="cylinder", size=_vec(half[[0, 2]]))
    else:
        ET.SubElement(item, "geom", name="target", type="box", size=_vec(half))
    # The permanent mount shares its joint with link 1.
    ET.SubElement(ET.SubElement(root, "contact"), "exclude", body1="mount", body2="link1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Simulator:
    """Discrete, kinematic scene. Paths are independent of any ROS endpoint."""

    def __init__(self, obj, table_z, obstacles=()):
        self.initial = _HOME.copy()
        self.half = obj.size / 2.
        self.model = _model(obj, table_z, obstacles)
        self.data = mj.MjData(self.model)
        self._hand = self.model.body("hand").id
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.cylinder = getattr(obj, "symmetric", False)
        self.lo, self.hi = np.where(self.model.jnt_limited[:7, None],
                                    self.model.jnt_range[:7], [-np.inf, np.inf]).T
        self._jp = np.empty((3, self.model.nv))
        self._jr = np.empty_like(self._jp)

    def _validate(self, q):
        if (np.shape(q) != (7,) or not np.isfinite(q).all()
                or np.any(q < self.lo) or np.any(q > self.hi)):
            raise ValueError("arm joint limit or invalid position")

    def fk(self, q):
        self._validate(q)
        self.data.qpos[:7] = q
        mj.mj_kinematics(self.model, self.data)
        t = np.eye(4)
        t[:3, 3] = self.data.xpos[self._hand]
        t[:3, :3] = self.data.xmat[self._hand].reshape(3, 3)
        return t

    def _ik(self, seed, goal):
        """Damped differential IK, spatial rotation error, projected limits."""
        q = seed.copy()
        for _ in range(110):
            current = self.fk(q)
            delta = goal[:3, 3] - current[:3, 3]
            omega = Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).as_rotvec()
            if np.linalg.norm(delta) < 1e-5 and np.linalg.norm(omega) < 1e-4:
                return q
            mj.mj_comPos(self.model, self.data)
            mj.mj_jacBody(self.model, self.data, self._jp, self._jr, self._hand)
            j = np.vstack([self._jp[:, :7], self._jr[:, :7] * .22])
            err = np.r_[delta, omega * .22]
            dq = j.T @ np.linalg.solve(j @ j.T + .0001 * np.eye(6), err)
            q = np.clip(q + dq / max(1., abs(dq).max() / .18), self.lo, self.hi)
        raise ValueError("IK did not converge within joint limits")

    def _check(self, q, pads, item, allow_contact, require_grip, allow_rest=True):
        self._validate(q)
        self.data.qpos[:7] = q
        self.data.qpos[7:10] = pads
        self.data.qpos[10:13] = item[:3, 3]
        quat = Rotation.from_matrix(item[:3, :3]).as_quat()
        self.data.qpos[13:] = np.roll(quat, 1)
        mj.mj_fwdPosition(self.model, self.data)
        clearance = _RANGE
        touched = set()
        for contact in self.data.contact:
            pair = {self.names[i] for i in contact.geom}
            distance = contact.dist
            if allow_rest and pair == {"table", "target"} and distance >= -0.0001:
                continue
            if allow_contact and "target" in pair:
                other = next(iter(pair - {"target"}))
                if other.startswith("tip") and distance >= -0.0005:
                    if distance <= .0005:
                        touched.add(other)
                    continue
            if distance <= 0:
                message = "collision %s at %.6f m" % (" / ".join(sorted(pair)), distance)
                for name in pair:
                    if name.startswith("obstacle_"):
                        raise ObstacleCollision(message, int(name.split("_")[1]))
                raise ValueError(message)
            clearance = min(clearance, distance)
        if require_grip and len(touched) != 3:
            raise ValueError("incomplete simulated three-pad contact")
        return float(clearance)

    def check_empty(self, path, object_pose):
        """Check the same intervals with an open hand and stationary object."""
        opened = np.full(3, offline_config()["max_width"] / 2 + _PAD)
        item = rigid(object_pose, "object")
        return min(self._check(q, opened, item, False, False) for q in _collision_samples(path))

    def _path(self, q, stage, goal):
        if stage in ("open", "close", "release"):
            return q[None, :]
        if stage in ("standby", "pregrasp"):
            end = self.initial if stage == "standby" else self._ik(q, goal)
            return np.linspace(q, end, 1 + max(1, int(np.ceil(abs(end - q).max() / .015))))
        start = self.fk(q)
        delta = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
        travel = np.linalg.norm(start[:3, 3] - goal[:3, 3])
        count = int(np.ceil(max(1., travel / .003, np.linalg.norm(delta) / .02)))
        result = [q]
        for f in np.linspace(0, 1, count + 1)[1:]:
            waypoint = np.eye(4)
            waypoint[:3, :3] = Rotation.from_rotvec(f * delta).as_matrix() @ start[:3, :3]
            waypoint[:3, 3] = (1-f) * start[:3, 3] + f * goal[:3, 3]
            qi = self._ik(result[-1], waypoint)
            if abs(qi - result[-1]).max() > .055:
                raise ValueError("Cartesian motion contains a joint jump")
            result.append(qi)
        return np.asarray(result)

    def plan(self, q, stage, goal, object_pose, relative, width):
        """Sample all links and object volume. Reject incomplete paths atomically."""
        carrying = stage in ("lift", "transfer", "descend", "release")
        if not carrying and stage not in ("open", "pregrasp", "approach", "close",
                                          "retreat", "standby"):
            raise ValueError("unknown stage")
        if carrying != (relative is not None):
            raise ValueError("inconsistent simulated attachment")
        current = np.asarray(q, dtype=float)
        self._validate(current)
        item = rigid(object_pose, "object")
        if carrying:
            relative = rigid(relative, "attachment")
        if stage not in ("open", "close", "release", "standby"):
            goal = rigid(goal, "goal")
        cfg = offline_config()
        if not cfg["min_width"] <= width <= cfg["max_width"] - 2 * cfg["finger_clearance"]:
            raise ValueError("invalid object width")
        opened = np.full(3, cfg["max_width"] / 2 + _PAD)
        closed = np.full(3, width / 2 + _PAD)
        if self.cylinder:
            radius2 = closed[0] ** 2 - (cfg["pair_span"] / 2) ** 2
            if radius2 <= 0:
                raise ValueError("cylinder too small for opposed pads")
            closed[1:] = np.sqrt(radius2)
        path = self._path(current, stage, goal)
        clearance = _RANGE
        if stage in ("open", "close", "release"):
            # Initial simulated gripper is open. Check every closing/releasing sweep.
            pads = np.linspace(closed, opened, 45)
            if stage == "open":
                pads = opened[None, :]
            elif stage == "close":
                pads = pads[::-1]
            if carrying:
                item = self.fk(current) @ relative
            for i, sample in enumerate(pads):
                grip = ((stage == "close" and i == len(pads)-1)
                        or (stage == "release" and i == 0))
                gap = self._check(current, sample, item, stage != "open", grip)
                clearance = min(clearance, gap)
        else:
            samples = _collision_samples(path)
            for i, sample in enumerate(samples):
                if carrying:
                    item = self.fk(sample) @ relative
                rest = (not carrying or (stage == "lift" and i == 0)
                        or (stage == "descend" and i == len(samples) - 1))
                gap = self._check(sample, closed if carrying else opened, item,
                                  carrying, carrying, allow_rest=rest)
                clearance = min(clearance, gap)
        return path, clearance
