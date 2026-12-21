"""ROS1 snapshots and measured-frame scene transactions. No command transport."""
import hashlib
import io
import queue
import threading
import time

import cv2
from cv_bridge import CvBridge
import message_filters
import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, PlanningScene,
                             PlanningSceneComponents as Parts)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from sensor_msgs import point_cloud2
from sensor_msgs.msg import CameraInfo, Image, JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header
from tf.transformations import quaternion_matrix, quaternion_from_matrix

from robocup_grasp.srv import UpdateMap
from .geometry import deproject, estimate, rigid, check_stamp, project_lock
from .kinova import JOINTS as JOINTS  # public to ROS feedback subscribers
from .validation import check_tag, support_and_map

TIP = "j2s7s300_end_effector"
PADS = ["j2s7s300_link_finger_tip_" + str(i) for i in range(1, 4)]
FINGERS = ["j2s7s300_joint_finger_" + str(i) for i in range(1, 4)]
TARGET, SUPPORT = "robocup_target", "robocup_support"


def bounded(fn, timeout, guard):
    """Wall-time bound for passive RPCs / inference. Never run motion in this worker."""
    done = queue.Queue(1)

    def work():
        try:
            done.put((True, fn()))
        except Exception as exc:
            done.put((False, exc))

    guard()
    threading.Thread(target=work, daemon=True).start()
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        guard()
        try:
            ok, data = done.get(timeout=.05)
        except queue.Empty:
            continue
        if ok:
            return data
        raise data
    raise TimeoutError("ROS service or observation exceeded wall deadline; inspect scene before retry")


def pose(t):
    t = rigid(t)
    p = Pose()
    p.position = Point(*t[:3, 3])
    q = p.orientation
    q.x, q.y, q.z, q.w = quaternion_from_matrix(t)
    return p


def matrix(p):
    v = p.translation if hasattr(p, "translation") else p.position
    q = p.rotation if hasattr(p, "rotation") else p.orientation
    a = np.array([q.x, q.y, q.z, q.w])
    if not abs(np.linalg.norm(a)-1) < 1e-4:
        raise ValueError("invalid orientation")
    t = quaternion_matrix(a)
    t[:3, 3] = [v.x, v.y, v.z]
    return rigid(t)


def box(name, frame, t, size):
    m = CollisionObject()
    m.header.frame_id, m.id = frame, name
    if hasattr(m, "pose"):
        m.pose.orientation.w = 1.
    m.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(size))]
    m.primitive_poses = [pose(t)]
    m.operation = m.ADD
    return m


def attachment(relative, size):
    m = AttachedCollisionObject()
    m.link_name, m.touch_links = TIP, PADS
    # At lift-off the support and target share their boundary. Use a 0.5 mm
    # inset only on the bottom of the *attached* proxy. The measured object
    # centre, placement calculation and full world box remain unchanged.
    offset = relative.copy()
    offset[:3, 3] += offset[:3, 2] * .00025
    m.object = box(TARGET, TIP, offset, np.asarray(size)-[0.,0.,.0005])
    return m


def diff():
    m = PlanningScene()
    m.is_diff = m.robot_state.is_diff = True
    return m


def digest(scene):
    scene.world.collision_objects.sort(key=lambda c: c.id)
    scene.robot_state.attached_collision_objects.sort(key=lambda a: a.object.id)
    headers = [scene.world.octomap.header, scene.world.octomap.octomap.header,
               scene.robot_state.multi_dof_joint_state.header]
    headers += [obj.header for obj in scene.world.collision_objects]
    headers += [a.object.header for a in scene.robot_state.attached_collision_objects]
    for header in headers:
        header.stamp, header.seq = rospy.Time(), 0
    buf = io.BytesIO()
    scene.serialize(buf)
    return hashlib.sha256(buf.getvalue()).digest()


def verify_box(actual, expected):
    def absolute(obj):
        shape = matrix(obj.primitive_poses[0])
        return matrix(obj.pose) @ shape if hasattr(obj, "pose") else shape
    if (len(actual.primitives) != 1 or actual.header.frame_id != expected.header.frame_id
            or actual.primitives[0].type != SolidPrimitive.BOX
            or not np.allclose(actual.primitives[0].dimensions, expected.primitives[0].dimensions)
            or not np.allclose(absolute(actual), absolute(expected), atol=1e-5)):
        raise RuntimeError("scene readback mismatch for " + expected.id)


class Capture:
    """Read-only acquisition shared by the task and the operator-triggered recorder."""

    def __init__(self, cfg, handeye=False):
        self.cfg, self.frame = cfg, cfg["frame"]
        self.handeye = handeye
        self.bridge = CvBridge()
        self.tf = tf2_ros.Buffer(cache_time=rospy.Duration(15), debug=False)
        self.listener = tf2_ros.TransformListener(self.tf)
        topics = [("color", Image), ("info", CameraInfo)]
        if not handeye:
            topics.insert(1, ("depth", Image))
        self.subs = [message_filters.Subscriber(cfg[k], kind, queue_size=2, buff_size=2**24)
                     for k, kind in topics]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 6, cfg["tf_tolerance"])
        self.latest = None
        self.sync.registerCallback(self.receive)

    def receive(self, *messages):
        self.latest = messages

    def snapshot(self, guard):
        """Return the exact ROS stamp and an NPZ-compatible record after the trigger."""
        cfg = self.cfg
        earliest = rospy.Time.now()
        if earliest.is_zero():
            raise ValueError("ROS clock unavailable")
        end = time.monotonic() + cfg["stage_timeout"]
        while time.monotonic() < end:
            guard()
            data = self.latest
            if data and min(msg.header.stamp for msg in data) > earliest:
                break
            time.sleep(.01)
        else:
            raise TimeoutError("no synchronized images after trigger")
        color, info = data[0], data[-1]
        depth = None if self.handeye else data[1]
        stamp = color.header.stamp
        stamps = [msg.header.stamp.to_sec() for msg in data]
        if max(stamps) - min(stamps) > cfg["tf_tolerance"]:
            raise ValueError("unsynchronised image timestamps")
        if any(msg.header.frame_id != cfg["optical_frame"] for msg in data):
            raise ValueError("expected color optical frame for images and intrinsics")
        if any((msg.height, msg.width) != (color.height, color.width) for msg in data):
            raise ValueError("inconsistent image or CameraInfo dimensions")
        if depth is not None and (depth.encoding not in ("16UC1", "32FC1")
                                  or (depth.encoding == "32FC1" and cfg["depth_scale"] != 1.)):
            raise ValueError("unsupported depth encoding or scale")

        def transforms():
            try:
                ee = self.tf.lookup_transform(self.frame, TIP, stamp, rospy.Duration(.5))
                # Static-only chains may be restamped at the requested image time.
                # Verify dynamic coverage without substituting a latest pose.
                if self.tf.get_latest_common_time(self.frame, TIP) < stamp:
                    raise ValueError("no dynamic world-to-wrist TF at image time")
                world = None if self.handeye else self.tf.lookup_transform(
                    self.frame, cfg["optical_frame"], stamp, rospy.Duration(.5))
                return ee, world
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException) as err:
                raise ValueError("capture-time TF unavailable: " + str(err)) from err

        ee, world = bounded(transforms, min(cfg["stage_timeout"], 2.), guard)
        now = rospy.Time.now().to_sec()
        ee_stamp = ee.header.stamp.to_sec()
        check_stamp(stamp.to_sec(), ee_stamp, now, cfg)
        rgb = self.bridge.imgmsg_to_cv2(color, "rgb8")
        raw = self.bridge.imgmsg_to_cv2(depth, "passthrough") if depth is not None else None
        if rgb.shape != (color.height, color.width, 3) or rgb.dtype != np.uint8:
            raise ValueError("invalid RGB8 frame")
        if depth is not None and (raw.shape != rgb.shape[:2] or
                                  raw.dtype != (np.uint16 if depth.encoding == "16UC1" else np.float32)):
            raise ValueError("invalid aligned depth data")
        k = np.array(info.K, dtype=float).reshape(3, 3)
        if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not 0 <= k[0, 2] < color.width or not 0 <= k[1, 2] < color.height
                or abs(k[0, 1]) + abs(k[1, 0]) > 1e-7
                or not np.allclose(k[2], [0., 0., 1.]) or not np.isfinite(info.D).all()):
            raise ValueError("invalid camera calibration")
        if np.any(info.D):
            if info.distortion_model not in ("plumb_bob", "rational_polynomial"):
                raise ValueError("unsupported color distortion model")
            uv = cv2.initUndistortRectifyMap(k, np.array(info.D), None, k,
                                             (color.width, color.height), cv2.CV_32FC1)
            rgb = cv2.remap(rgb, *uv, cv2.INTER_LINEAR)
            if raw is not None:
                raw = cv2.remap(raw, *uv, cv2.INTER_NEAREST)
        record = dict(rgb=rgb, K=k, stamp=stamp.to_sec(), info_stamp=info.header.stamp.to_sec(),
                      tf_stamp=ee_stamp, ee_tf_stamp=ee_stamp, T_world_ee=matrix(ee.transform),
                      frame=self.frame, optical_frame=cfg["optical_frame"])
        if world is not None:
            cam = matrix(world.transform)
            wrist = cfg["mount"] == "eye_in_hand"
            expected = record["T_world_ee"] @ cfg["T_ee_camera"] if wrist else cfg["T_world_camera"]
            if not np.allclose(cam, expected, atol=.002):
                raise ValueError("TF inconsistent with measured camera extrinsics")
            tf_time = world.header.stamp.to_sec()
            if not wrist and tf_time == 0.:  # verified static-camera extrinsic
                tf_time = stamp.to_sec()
            check_stamp(stamp.to_sec(), tf_time, now, cfg)
            record.update(depth=raw, depth_stamp=depth.header.stamp.to_sec(),
                          scale=cfg["depth_scale"], T_world_camera=cam, tf_stamp=tf_time)
        guard()
        return stamp, record


class LiveScene(Capture):
    def __init__(self, cfg, detector, target, selector):
        super().__init__(cfg)
        self.detector, self.target, self.selector = detector, target, selector
        self.read = rospy.ServiceProxy("/get_planning_scene", GetPlanningScene)
        self.apply = rospy.ServiceProxy("/apply_planning_scene", ApplyPlanningScene)
        self.mapper = rospy.ServiceProxy("/robocup_grasp/update_map", UpdateMap)
        self.initial_stamp = None
        self.fingerprint = None
        self.loaded = False
        self.paths = {}

    def rpc(self, service, *args):
        return bounded(lambda: service(*args), self.cfg["stage_timeout"], self.guard)

    def scene(self):
        mask = (Parts.WORLD_OBJECT_GEOMETRY | Parts.OCTOMAP | Parts.ROBOT_STATE_ATTACHED_OBJECTS
                | Parts.ALLOWED_COLLISION_MATRIX | Parts.LINK_PADDING_AND_SCALING)
        result = self.rpc(self.read, Parts(components=mask)).scene
        # A joint-state header is not a scene change.
        result.robot_state.joint_state = JointState()
        return result

    def fresh_scene(self):
        age = rospy.Time.now().to_sec()-self.initial_stamp
        if min(age, time.monotonic()-self.wall_stamp) < 0 or max(
                age, time.monotonic()-self.wall_stamp) > self.cfg["scene_ttl"]:
            raise TimeoutError("static scene expired")
        if digest(self.scene()) != self.fingerprint:
            raise RuntimeError("planning scene changed; stop and reobserve")

    def observe(self, log, recheck):
        cfg = self.cfg
        stamp, frame = self.snapshot(self.guard)
        rgb, raw, k = frame["rgb"], frame["depth"], frame["K"]
        cam, tf_time = frame["T_world_camera"], frame["tf_stamp"]
        if hasattr(self.detector, "set_intrinsics"):
            self.detector.set_intrinsics(k)
        selector = self.selector
        if hasattr(self, "target_box"):
            centre = matrix(self.target_box.primitive_poses[0])[:3, 3]
            selector = project_lock(cam, k, centre, rgb.shape)
        report = bounded(lambda: self.detector.detect(rgb, stamp.to_sec(), self.target, selector),
                         cfg["stage_timeout"], self.guard)
        log.append(report)
        if report["selected"] is None:
            raise ValueError(report["reason"])
        obj = estimate(raw, k, cfg["depth_scale"], cam, stamp.to_sec(), tf_time,
                       rospy.Time.now().to_sec(), report["selected"]["box"], cfg["table_z"], cfg)
        check_tag(report, cam, obj)
        self.k, self.cam = k, cam
        self.xyz = deproject(raw, k, cfg["depth_scale"], cam, cfg)
        self.origin = Point(*cam[:3, 3])
        self.capture = stamp
        self.observation = report
        report.update(recheck=recheck, size=obj.size.tolist(), axis=obj.pose[:3, 0].tolist(),
                      world_T_object=obj.pose.tolist())
        return obj

    def propose(self, obj):
        return bounded(lambda: self.cfg["network"].propose(
            self.xyz, self.cam, self.k, obj, self.observation), self.cfg["stage_timeout"], self.guard)

    def update(self, obj, first):
        if first:
            self.initial_stamp = self.capture.to_sec()
            self.wall_stamp = time.monotonic()
        else:
            self.fresh_scene()
        points = support_and_map(self.xyz, obj, self.dest, self.cfg, first)
        cloud = point_cloud2.create_cloud_xyz32(Header(stamp=self.capture, frame_id=self.frame), points)
        response = self.rpc(self.mapper, cloud, self.origin)
        if not response.success or not response.occupied or response.stamp != self.capture:
            raise RuntimeError("occupancy rejected: " + response.message)
        self.observation["octomap"] = dict(stamp=response.stamp.to_sec(),
                                           resolution=response.resolution, occupied=response.occupied)
        self.size = obj.size
        self.target_box = box(TARGET, self.frame, obj.pose, self.size)
        m = diff()
        m.world.collision_objects = [self.support, self.target_box]
        self.commit(m, False)

    def prepare(self, obj, dest):
        self.dest = dest
        existing = self.scene()
        if existing.robot_state.attached_collision_objects:
            raise RuntimeError("unresolved attachment in MoveIt scene")
        x, X, y, Y = self.cfg["bounds"]
        d = self.cfg["table_thickness"]
        centre = np.eye(4)
        centre[:3, 3] = [(x+X)/2, (y+Y)/2, self.cfg["table_z"]-d/2]
        self.support = box(SUPPORT, self.frame, centre, [X-x, Y-y, d])
        self.update(obj, True)

    def refresh(self, obj, dest):
        self.dest = dest
        self.update(obj, False)

    def commit(self, change, loaded):
        if not self.rpc(self.apply, change).success:
            raise RuntimeError("apply_planning_scene failed")
        read = self.scene()
        objects = {o.id:o for o in read.world.collision_objects}
        attached = {a.object.id:a for a in read.robot_state.attached_collision_objects}
        if (not read.world.octomap.octomap.data or (TARGET in attached) != loaded
                or (TARGET in objects) == loaded or SUPPORT not in objects):
            raise RuntimeError("MoveIt scene ownership/readback failed")
        verify_box(objects[SUPPORT], self.support)
        if loaded:
            body = attached[TARGET]
            if body.link_name != TIP or set(body.touch_links) != set(PADS):
                raise RuntimeError("unexpected attachment link or touch policy")
            verify_box(body.object, self.payload.object)
        else:
            verify_box(objects[TARGET], self.target_box)
        self.loaded = loaded
        self.fingerprint = digest(read)

    def attach(self, relative):
        self.payload = attachment(relative, self.size)
        m = diff()
        # In Noetic an attached ADD consumes the world object of the same ID.
        # A duplicate REMOVE later in the same diff can fail the transaction.
        m.robot_state.attached_collision_objects = [self.payload]
        self.commit(m, True)

    def detach(self, placed):
        self.target_box = box(TARGET, self.frame, placed, self.size)
        m = diff()
        remove = AttachedCollisionObject(link_name=TIP)
        remove.object.id = TARGET
        remove.object.operation = CollisionObject.REMOVE
        m.robot_state.attached_collision_objects = [remove]
        m.world.collision_objects = [self.target_box]
        self.commit(m, False)

