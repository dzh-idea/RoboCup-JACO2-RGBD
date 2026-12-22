"""Explicit Noetic wire-format check. Needs generated messages, no ROS master or motion."""
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import rospy
from geometry_msgs.msg import Point
from moveit_msgs.msg import PlanningScene
from sensor_msgs.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

from robocup_grasp.ros_backend import RosBackend
from robocup_grasp.ros_scene import TARGET, TIP, attachment, box, diff, digest, matrix, verify_box
from robocup_grasp.srv import PlanStageRequest, PlanStageResponse, UpdateMapRequest, UpdateMapResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_moveit as probe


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


def check_rejected_paths(angle):
    """A motion-plan success code cannot override an invalid interior sample."""
    names = probe.JOINTS
    controls = [probe.JointConstraint(joint_name=j, position=angle) for j in names]
    req = probe.MotionPlanRequest(goal_constraints=[probe.Constraints(joint_constraints=controls)])
    req.start_state.joint_state = probe.JointState(name=names, position=[0.]*7)
    path = SimpleNamespace(joint_names=names, points=[
        SimpleNamespace(positions=[position]*7, time_from_start=rospy.Duration(i))
        for i, position in enumerate([0., angle])])

    def planner(_):
        response = SimpleNamespace(error_code=SimpleNamespace(val=probe.Code.SUCCESS),
                                   trajectory=SimpleNamespace(joint_trajectory=path))
        return SimpleNamespace(motion_plan_response=response)

    def validate(robot_state):
        joint = robot_state.joint_state.position[0]
        return SimpleNamespace(valid=abs(joint-angle/2) > 1e-6, contacts=[])

    with TemporaryDirectory() as tmp:
        report = {}
        assert not probe.checked_detour(req, planner, validate, report, Path(tmp))
        assert len(report["replan_checks"]) == 3 and "detour_samples" not in report
        assert all(r["collision"]["index"] == 1 for r in report["replan_checks"])
        assert not (Path(tmp) / "detour.json").exists()
        assert len(list(Path(tmp).glob("rejected_*.json"))) == 3
    print("Interior collisions rejected on three planner successes, segment", angle, "rad")


def run():
    for angle in (.04, .008):
        check_rejected_paths(angle)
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
    np.testing.assert_allclose(sent.payload.object.primitives[0].dimensions, size, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix(sent.payload.object.primitive_poses[0]), rel, atol=1e-10)
    for malformed in ([.1, .05, np.nan], [.1, 0., .1], [.1, .05]):
        try:
            attachment(rel, malformed)
        except ValueError:
            continue
        raise AssertionError("malformed payload accepted")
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

