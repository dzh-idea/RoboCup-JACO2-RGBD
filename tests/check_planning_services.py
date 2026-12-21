"""After probe_moveit.py, validate both services on the isolated virtual arm only."""
from copy import deepcopy
from xml.etree import ElementTree

import numpy as np
import rospy
from geometry_msgs.msg import Point
from moveit_msgs.msg import PlanningSceneComponents as Parts
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetPositionFK
from sensor_msgs import point_cloud2
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from robocup_grasp.kinova import trajectory
from robocup_grasp.ros_scene import FINGERS, JOINTS, SUPPORT, TARGET, TIP, attachment, box, diff, matrix
from robocup_grasp.srv import PlanStage, PlanStageRequest, UpdateMap


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def check_cartesian(plan, req, state):
    """Exercise the actual planner and velocity contract without sending the result."""
    semantic = ElementTree.fromstring(rospy.get_param("/robot_description_semantic"))
    home = next(g for g in semantic.findall("group_state")
                if g.get("group") == "arm" and g.get("name") == "Home")
    named = {j.get("name"): float(j.get("value")) for j in home.findall("joint")}
    req = deepcopy(req)
    req.stage = "approach"
    req.start = [named[j] for j in JOINTS]
    target_state = deepcopy(state)
    target_state.joint_state.position = list(target_state.joint_state.position)
    for name, angle in named.items():
        target_state.joint_state.position[target_state.joint_state.name.index(name)] = angle
    # The named state is a verified endpoint of the preceding obstacle test.
    target_state.joint_state.position[target_state.joint_state.name.index(JOINTS[1])] += .01
    fk = rospy.ServiceProxy("/compute_fk", GetPositionFK)
    desired = fk(Header(frame_id=req.frame), [TIP], target_state)
    require(desired.error_code.val == 1, "could not obtain a reachable goal")
    req.goal = desired.pose_stamped[0].pose
    checked = plan(req)
    require(checked.success, "Cartesian preview failed: " + checked.message)
    jt = checked.trajectory.joint_trajectory
    path = trajectory(jt, req.start, JOINTS, req.speed_scale)
    require(len(path) >= 3 and np.isfinite(path).all(), "invalid Cartesian trajectory")
    np.testing.assert_allclose(path[0], req.start, atol=.005, rtol=0)
    # Query FK on the returned trajectory endpoint, independent of the IK solver.
    # This is a planning residual. No measured robot pose is available here.
    for name, angle in zip(JOINTS, path[-1]):
        target_state.joint_state.position[target_state.joint_state.name.index(name)] = angle
    endpoint = fk(Header(frame_id=req.frame), [TIP], target_state)
    require(endpoint.error_code.val == 1, "endpoint FK failed")
    delta = np.linalg.inv(matrix(req.goal)) @ matrix(endpoint.pose_stamped[0].pose)
    distance = np.linalg.norm(delta[:3, 3])
    rotation = np.arccos(np.clip((np.trace(delta[:3, :3])-1)/2, -1., 1.))
    require(distance < .001 and rotation < .01, "unexpected Cartesian residual")
    print("Cartesian IK and timed feedback contract", len(path), "samples",
          jt.points[-1].time_from_start.to_sec(), "s, planned endpoint residual",
          distance * 1e3, "mm", np.degrees(rotation), "deg")


def main():
    rospy.init_node("check_virtual_grasp_services", anonymous=True)
    require(rospy.get_param("/move_group/allow_trajectory_execution", None) is False
            and rospy.get_param("/move_group/controller_list", None) == []
            and rospy.get_param("/joint_state_publisher/zeros/j2s7s300_joint_2", None) == 3.1415,
            "requires the synthetic probe instance with trajectory execution disabled")
    get = rospy.ServiceProxy("/get_planning_scene", GetPlanningScene)
    apply = rospy.ServiceProxy("/apply_planning_scene", ApplyPlanningScene)
    mapper = rospy.ServiceProxy("/robocup_grasp/update_map", UpdateMap)
    rospy.wait_for_service("/robocup_grasp/plan_stage", timeout=15)
    plan = rospy.ServiceProxy("/robocup_grasp/plan_stage", PlanStage)
    mask = Parts(components=Parts.WORLD_OBJECT_GEOMETRY | Parts.ROBOT_STATE | Parts.OCTOMAP)
    initial = get(mask).scene
    require(initial.world.octomap.octomap.data and not initial.world.collision_objects
            and not initial.robot_state.attached_collision_objects, "use a fresh virtual scene after the map probe")
    frame = initial.world.octomap.header.frame_id
    joint = initial.robot_state.joint_state
    q = dict(zip(joint.name, joint.position))
    pose = np.eye(4)
    pose[:3, 3] = [1.5, 1.5, -.2]
    add = diff()
    add.world.collision_objects = [box(SUPPORT, frame, pose, [.1, .1, .01])]
    pose[2, 3] += .03
    req = PlanStageRequest(stage="open", frame=frame, preview=True, speed_scale=.10,
                           start=[q[j] for j in JOINTS], fingers=[q[j] for j in FINGERS],
                           finger_goal=[0., 0., 0.], target=box(TARGET, frame, pose, [.03]*3))
    try:
        require(apply(add).success, "could not apply support fixture")
        bad = deepcopy(req)
        bad.speed_scale = .8
        rejected = plan(bad)
        require(not rejected.success and "speed" in rejected.message, "out-of-range speed accepted")
        checked = plan(req)
        require(checked.success and np.isfinite(checked.clearance) and checked.clearance >= 0,
                "hand preview failed: " + checked.message)
        require([o.id for o in get(mask).scene.world.collision_objects] == [SUPPORT],
                "private preview leaked a hypothetical object")
        print("Virtual PlanStage speed refusal, hand clearance and isolated preview passed")
        check_cartesian(plan, req, initial.robot_state)
        release = deepcopy(req)
        relative = np.eye(4)
        relative[2, 3] = .18
        release.stage = "release"
        release.payload = attachment(relative, [.03]*3)
        loaded = plan(release)
        require(loaded.success, "attached-body preview failed: " + loaded.message)
        release.payload.touch_links = []
        refusal = plan(release)
        require(not refusal.success and "attachment" in refusal.message,
                "incomplete touch-link policy accepted")
        world = get(mask).scene
        require(not world.robot_state.attached_collision_objects
                and [o.id for o in world.world.collision_objects] == [SUPPORT],
                "hypothetical payload appeared in public planning scene")
        print("Private payload preview and touch-link policy passed")
        stamp = rospy.wait_for_message("/joint_states", JointState, timeout=5).header.stamp
        cloud = point_cloud2.create_cloud_xyz32(Header(stamp=stamp, frame_id=frame), [(0., 0., .1)])
        cloud.fields[1].offset = 2
        invalid = mapper(cloud, Point(0., 0., .5))
        require(not invalid.success and "overlapping" in invalid.message, "unexpected map result: " + invalid.message)
        require(get(mask).scene.world.octomap.octomap.data == initial.world.octomap.octomap.data,
                "invalid cloud changed the map")
        print("Overlapping PointCloud2 fields rejected; previous OctoMap preserved")
    finally:
        add.world.collision_objects[0].operation = add.world.collision_objects[0].REMOVE
        require(apply(add).success, "remove the synthetic support before continuing")


if __name__ == "__main__":
    main()
