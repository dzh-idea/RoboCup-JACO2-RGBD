"""Check MuJoCo box-transfer waypoints against the Kinova URDF without execution."""
import argparse
import json
from pathlib import Path

import numpy as np
import rospy
from moveit_msgs.msg import PlanningSceneComponents as Parts
from moveit_msgs.srv import GetPlanningScene, GetPositionFK, GetStateValidity
from std_msgs.msg import Header

from robocup_grasp.geometry import rigid
from robocup_grasp.kinova import JOINTS
from robocup_grasp.ros_scene import TIP, matrix
from robocup_grasp.task import STAGES


def waypoints(arrays):
    previous = None
    for stage in STAGES:
        path = arrays["joint_"+stage]
        poses = arrays["fk_"+stage]
        if (path.ndim != 2 or not len(path) or path.shape[1] != 7 or not np.isfinite(path).all()
                or poses.shape != (len(path), 4, 4)):
            raise ValueError("malformed replay at " + stage)
        if previous is not None:
            np.testing.assert_allclose(path[0], previous, rtol=0., atol=1e-8)
        for i, (q, pose) in enumerate(zip(path, poses)):
            yield stage, i, q, rigid(pose)
        previous = path[-1]


def check(arrays):
    if (rospy.get_param("/move_group/allow_trajectory_execution", None) is not False
            or rospy.get_param("/move_group/controller_list", None) != []
            or rospy.get_param("/joint_state_publisher/zeros/j2s7s300_joint_2", None) != 3.1415):
        raise RuntimeError("requires the isolated virtual robot in probe_moveit.launch")
    for name in ("/get_planning_scene", "/compute_fk", "/check_state_validity"):
        rospy.wait_for_service(name, timeout=10)
    get = rospy.ServiceProxy("/get_planning_scene", GetPlanningScene)
    mask = Parts(components=Parts.ROBOT_STATE | Parts.ROBOT_STATE_ATTACHED_OBJECTS |
                 Parts.WORLD_OBJECT_GEOMETRY | Parts.OCTOMAP)
    scene = get(mask).scene
    state = scene.robot_state
    if (state.attached_collision_objects or scene.world.collision_objects
            or scene.world.octomap.octomap.data):
        raise RuntimeError("run on a fresh empty scene before inserting the probe obstacle")
    indices = [state.joint_state.name.index(j) for j in JOINTS]
    state.joint_state.position = list(state.joint_state.position)
    fk = rospy.ServiceProxy("/compute_fk", GetPositionFK, persistent=True)
    valid = rospy.ServiceProxy("/check_state_validity", GetStateValidity, persistent=True)
    distances, angles = [], []
    for stage, i, q, expected in waypoints(arrays):
        for j, value in zip(indices, q):
            state.joint_state.position[j] = value
        result = fk(Header(frame_id="world"), [TIP], state)
        if result.error_code.val != 1 or list(result.fk_link_names) != [TIP]:
            raise RuntimeError("FK failed at {}[{}]".format(stage, i))
        actual = matrix(result.pose_stamped[0].pose)
        delta = np.linalg.inv(expected) @ actual
        distances.append(np.linalg.norm(delta[:3, 3]))
        angles.append(np.arccos(np.clip((np.trace(delta[:3, :3])-1.)/2, -1., 1.)))
        if not valid(robot_state=state).valid:
            raise RuntimeError("virtual arm state invalid at {}[{}]".format(stage, i))
    if max(distances) > 1e-5 or max(angles) > 1e-5:
        raise RuntimeError("MuJoCo and URDF end-effector frames disagree")
    return dict(waypoints=len(distances), max_translation_m=float(max(distances)),
                max_rotation_rad=float(max(angles)), scene="empty, virtual fingers at startup positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("runs/box.npz"))
    args = parser.parse_args()
    rospy.init_node("check_recorded_fk", anonymous=True)
    with np.load(args.rows, allow_pickle=False) as data:
        print("RECORDED_FK", json.dumps(check(data), allow_nan=False))
