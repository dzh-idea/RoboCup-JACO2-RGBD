"""Explicit Noetic wire-format check. Needs generated messages, no ROS master or motion."""
import io

import numpy as np
import rospy
from geometry_msgs.msg import Point
from moveit_msgs.msg import PlanningScene
from sensor_msgs.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

from robocup_grasp.ros_backend import RosBackend
from robocup_grasp.ros_scene import TARGET, TIP, attachment, box, diff, digest, verify_box
from robocup_grasp.srv import PlanStageRequest, PlanStageResponse, UpdateMapRequest, UpdateMapResponse


def roundtrip(msg):
    buf = io.BytesIO()
    msg.serialize(buf)
    data = buf.getvalue()
    read = type(msg)().deserialize(data)
    buf = io.BytesIO()
    read.serialize(buf)
    if buf.getvalue() != data:
        raise AssertionError("wire mismatch " + msg._type)
    print(msg._type, len(data), "bytes")
    return read


def run():
    print("Loaded", RosBackend.__name__, "without constructing an action client")
    stamp = rospy.Time.from_sec(123.)
    cloud = create_cloud_xyz32(Header(frame_id="world", stamp=stamp), [(0., 0., .1)])
    roundtrip(UpdateMapRequest(cloud, Point(0., 0., .5)))
    roundtrip(UpdateMapResponse(True, "fixture", 1, .005, stamp))
    rel = np.eye(4)
    rel[:3, 3] = [.001, -.003, .04]
    rel[:3, :3] = np.diag([1., -1., -1.])
    size = [.08, .04, .06]
    item = box(TARGET, "world", np.eye(4), size)
    load = attachment(rel, size)
    req = PlanStageRequest(stage="lift", frame="world", start=[.1]*7, preview=True,
                           target=item, payload=load, speed_scale=.1, fingers=[.4]*3)
    sent = roundtrip(req)
    roundtrip(PlanStageResponse())
    verify_box(sent.target, item)
    verify_box(sent.payload.object, load.object)
    assert sent.payload.link_name == TIP
    assert abs(sent.payload.object.primitives[0].dimensions[2] - .0595) < 1e-9
    change = diff()
    change.robot_state.attached_collision_objects = [load]
    assert roundtrip(change).robot_state.is_diff
    scene = PlanningScene()
    scene.world.collision_objects = [item]
    scene.world.octomap.octomap.data = [0, 1, 2]
    original = digest(roundtrip(scene))
    scene.world.collision_objects[0].header.stamp = stamp
    assert digest(roundtrip(scene)) == original
    scene.world.octomap.octomap.data = [0, 1, 3]
    assert digest(roundtrip(scene)) != original
    print("Pose roundtrip, attachment and scene change checks passed")


if __name__ == "__main__":
    run()

