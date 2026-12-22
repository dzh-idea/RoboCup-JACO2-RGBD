"""After probe_moveit.py, validate both services on the isolated virtual arm only."""
from copy import deepcopy
from xml.etree import ElementTree

import numpy as np
import rospy
from geometry_msgs.msg import Point
from moveit_msgs.msg import PlanningSceneComponents as Parts
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetPositionFK, GetStateValidity
from sensor_msgs import point_cloud2
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

from robocup_grasp.kinova import trajectory
from robocup_grasp.ros_scene import FINGERS, JOINTS, SUPPORT, TARGET, TIP, attachment, box, diff, matrix
from robocup_grasp.srv import PlanStage, PlanStageRequest, UpdateMap


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def check_self_contact(plan, req, state):
    """Find a folded, in-bounds state using the installed mesh and SRDF."""
    robot = ElementTree.fromstring(rospy.get_param("/robot_description"))
    joints = {j.get("name"): j for j in robot.findall("joint")}
    limits = [joints[name].find("limit") for name in JOINTS]
    bounds = [(float(lim.get("lower", "-3.14")), float(lim.get("upper", "3.14")))
              for lim in limits]
    validate = rospy.ServiceProxy("/check_state_validity", GetStateValidity)
    sample = deepcopy(state)
    sample.joint_state.position = list(sample.joint_state.position)
    rng = np.random.RandomState(307)
    trial = deepcopy(req)
    for _ in range(128):
        q = [rng.uniform(lo, hi) for lo, hi in bounds]
        q[3] = bounds[3][0] + .01  # folded elbow
        for joint, angle in zip(JOINTS, q):
            sample.joint_state.position[sample.joint_state.name.index(joint)] = angle
        result = validate(robot_state=sample)
        pairs = [(p.contact_body_1, p.contact_body_2) for p in result.contacts
                 if p.contact_body_1.startswith("j2s7s300_") and p.contact_body_2.startswith("j2s7s300_")]
        if not result.valid and pairs:
            trial.start = q
            rejected = plan(trial)
            require(not rejected.success and "collision" in rejected.message,
                    "planner allowed a self-collision: " + rejected.message)
            print("Independent self-collision rejected", pairs[0], "q", q)
            return
    raise RuntimeError("no in-bounds self-contact fixture found")


def check_lift(plan, req, state, apply, original):
    """Start at exact support contact, then challenge a submillimetre intrusion."""
    fk = rospy.ServiceProxy("/compute_fk", GetPositionFK)
    start = fk(Header(frame_id=req.frame), [TIP], state)
    require(start.error_code.val == 1, "no virtual tip pose")
    tip = matrix(start.pose_stamped[0].pose)
    relative = np.eye(4)
    relative[:3, :3] = tip[:3, :3].T
    relative[2, 3] = .18
    top = tip @ relative
    top[2, 3] -= .020  # 15 mm payload half-height and 5 mm support half-height
    lift = deepcopy(req)
    lift.stage = "lift"
    lift.payload = attachment(relative, [.03]*3)
    np.testing.assert_allclose(lift.payload.object.primitives[0].dimensions, [.03]*3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix(lift.payload.object.primitive_poses[0]), relative, atol=1e-10)
    lift.goal = start.pose_stamped[0].pose
    lift.goal.position.z += .009
    fixture = diff()
    try:
        for offset in (.00025, 0.):
            table = top.copy()
            table[2, 3] += offset
            fixture.world.collision_objects = [box(SUPPORT, req.frame, table, [.05, .05, .01])]
            require(apply(fixture).success, "could not update support height")
            answer = plan(lift)
            if offset:
                require(not answer.success and "penetrates" in answer.message,
                        "accepted 0.25 mm intrusion: " + answer.message)
            else:
                require(answer.success and answer.clearance == 0., "exact lift contact: " + answer.message)
                require(len(answer.trajectory.joint_trajectory.points) >= 3, "missing lifted samples")
        print("Full 30 mm payload, 0.25 mm intrusion rejected, exact contact lift passed",
              len(answer.trajectory.joint_trajectory.points), "samples")
    finally:
        require(apply(original).success, "restore the original synthetic support")


def check_map_updates(mapper, get, mask, frame):
    count = []
    for x in (1.25, 1.41):
        stamp = rospy.wait_for_message("/joint_states", JointState, timeout=5).header.stamp
        points = [(x+i*.004, .95+j*.004, .3) for i in range(-12, 13) for j in range(-12, 13)]
        cloud = point_cloud2.create_cloud_xyz32(Header(stamp=stamp, frame_id=frame), points)
        origin = Point(x, .95, .7)
        result = mapper(cloud, origin)
        require(result.success and result.stamp == stamp, "map update failed: " + result.message)
        count.append(result.occupied)
    require(count[-1] > count[0], "new view did not add the displaced obstacle")
    before = get(mask).scene.world.octomap.octomap.data
    stale = mapper(cloud, origin)
    require(not stale.success and "out-of-order" in stale.message, "duplicate scan accepted")
    require(get(mask).scene.world.octomap.octomap.data == before, "duplicate scan changed the map")
    print("Displaced occupancy patches 160 mm apart", count, "duplicate scan rejected")


def check_cartesian(plan, req, state, apply, original):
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
    check_lift(plan, req, target_state, apply, original)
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
        check_self_contact(plan, req, initial.robot_state)
        check_cartesian(plan, req, initial.robot_state, apply, add)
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
        check_map_updates(mapper, get, mask, frame)
    finally:
        add.world.collision_objects[0].operation = add.world.collision_objects[0].REMOVE
        require(apply(add).success, "remove the synthetic support before continuing")


if __name__ == "__main__":
    main()
