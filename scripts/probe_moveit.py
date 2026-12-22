#!/usr/bin/env python3
"""Plan twice on a dedicated MoveIt instance and prove an OctoMap contact.

This test changes the planning scene. Never connect this instance to controllers.
No trajectory, finger, or base commands are constructed here.
"""
import argparse
import copy
import json
from math import atan2, ceil, cos, dist, isfinite, sin
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import rospy
from geometry_msgs.msg import Point
from moveit_msgs.msg import (Constraints, JointConstraint, MotionPlanRequest,
                             MoveItErrorCodes as Code, PlanningSceneComponents)
from moveit_msgs.srv import (GetMotionPlan, GetPlanningScene, GetPositionFK,
                             GetStateValidity)
from sensor_msgs import point_cloud2
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Header

from robocup_grasp.srv import UpdateMap
from robocup_grasp.geometry import deproject
from robocup_grasp.kinova import CONTINUOUS, JOINTS


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def connect(name, service):
    rospy.wait_for_service(name, timeout=10)
    return rospy.ServiceProxy(name, service, persistent=service is GetStateValidity)


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_scene():
    parts = PlanningSceneComponents
    mask = parts.ROBOT_STATE_ATTACHED_OBJECTS | parts.ROBOT_STATE | parts.OCTOMAP
    return connect("/get_planning_scene", GetPlanningScene)(parts(components=mask)).scene


def make_request(start, goal_name):
    semantic = ElementTree.fromstring(rospy.get_param("/robot_description_semantic"))
    goal = next((g for g in semantic.findall("group_state")
                 if g.get("group") == "arm" and g.get("name") == goal_name), None)
    require(goal is not None, "unknown arm goal in robot_description_semantic")
    constraints = Constraints()
    for j in goal.findall("joint"):
        constraints.joint_constraints.append(JointConstraint(
            joint_name=j.get("name"), position=float(j.get("value")),
            tolerance_above=0.0001, tolerance_below=0.0001, weight=1.0))
    require(len(constraints.joint_constraints) == 7, "expected the seven-axis Kinova")
    return MotionPlanRequest(group_name="arm", start_state=start,
                             allowed_planning_time=8.0, num_planning_attempts=3,
                             goal_constraints=[constraints])


def samples(req, trajectory):
    """Check interior points of every motion and limit spacing to 0.02 rad."""
    joints = trajectory.joint_names
    path = [list(p.positions) for p in trajectory.points]
    goal = {j.joint_name: j.position for j in req.goal_constraints[0].joint_constraints}
    require(len(path) >= 2 and len(joints) == 7 and set(joints) == set(goal) == set(JOINTS),
            "empty or incomplete MoveIt trajectory")
    state = copy.deepcopy(req.start_state)
    indices = [state.joint_state.name.index(j) for j in joints]
    poses = list(state.joint_state.position)
    for row in path:
        require(len(row) == 7 and all(map(isfinite, row)), "invalid trajectory")
    def delta(name, d):
        return atan2(sin(d), cos(d)) if JOINTS.index(name) in CONTINUOUS else d

    for target, values in (([poses[i] for i in indices], path[0]),
                           ([goal[j] for j in joints], path[-1])):
        for name, expect, actual in zip(joints, target, values):
            require(abs(delta(name, expect-actual)) <= 0.001, "planner changed endpoint")
    yield copy.deepcopy(state)
    for a, b in zip(path, path[1:]):
        changes = [delta(name, y-x) for name, x, y in zip(joints, a, b)]
        # Even a short segment can cross a thin occupied voxel.
        steps = max(2, ceil(max(map(abs, changes)) / 0.02))
        for n in range(1, steps + 1):
            for i, x, change in zip(indices, a, changes):
                poses[i] = x + change * n / steps
            state.joint_state.position = poses
            yield copy.deepcopy(state)


def check_route(validate, states):
    for index, state in enumerate(states):
        result = validate(robot_state=state)
        if not result.valid:
            pairs = [[c.contact_body_1, c.contact_body_2] for c in result.contacts]
            return {"index": index, "contacts": pairs}
    return None


def checked_detour(req, plan, valid, report, folder):
    """Keep rejected paths separate from accepted ones. Bound stochastic retries."""
    report["replan_checks"] = []
    for attempt in range(1, 4):
        response = plan(req).motion_plan_response
        code = response.error_code.val
        trial = {"code": code}
        report["replan_checks"].append(trial)
        report["replan_code"] = code
        if code != Code.SUCCESS:
            if code not in (Code.PLANNING_FAILED, Code.TIMED_OUT):
                break
            continue
        trajectory = response.trajectory.joint_trajectory
        states = list(samples(req, trajectory))
        trial.update(samples=len(states), collision=check_route(valid, states))
        if trial["collision"] is not None:
            save_trajectory(folder / ("rejected_%d.json" % attempt), trajectory)
            continue
        save_trajectory(folder / "detour.json", trajectory)
        report["detour_samples"] = len(states)
        return True
    return False


def save_trajectory(path, trajectory):
    save(path, dict(joints=trajectory.joint_names,
                    positions=[p.positions for p in trajectory.points],
                    time_s=[p.time_from_start.to_sec() for p in trajectory.points]))


def synthetic_scan(frame, states):
    fk = connect("/compute_fk", GetPositionFK)

    def palm(state):
        links = ["j2s7s300_link_7", "j2s7s300_end_effector"]
        result = fk(Header(frame_id=frame), links, state)
        require(result.error_code.val == Code.SUCCESS and list(result.fk_link_names) == links,
                "FK failed for the Kinova palm")
        a, b = (p.pose.position for p in result.pose_stamped)
        # The local hand mesh spans z = -0.121 .. 0 m, EE lies at -0.160.
        return tuple(getattr(a, d) * 0.625 + getattr(b, d) * 0.375 for d in "xyz")

    endpoints = [palm(states[0]), palm(states[-1])]
    centres = [palm(s) for s in states[1:-1:max(1, len(states) // 40)]]
    require(centres, "need a path with interior samples")

    def clearance(p):
        return min(dist(p, end) for end in endpoints)

    x, y, z = max(centres, key=clearance)
    require(clearance((x, y, z)) > 0.20, "choose a goal with a longer palm path")
    # Model a 33 x 33 synthetic depth patch, optical +Z down in the world.
    # The surface is 400 mm below its camera with 4 mm lateral pixel pitch.
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = [x, y, z + .4]
    k = np.array([[100., 0., 16.], [0., 100., 16.], [0., 0., 1.]])
    depth = np.full((33, 33), 400, np.uint16)
    points = deproject(depth, k, .001, camera, {}).reshape(-1, 3)
    stamp = rospy.wait_for_message("/joint_states", JointState, timeout=5).header.stamp
    header = Header(frame_id=frame, stamp=stamp)
    return point_cloud2.create_cloud_xyz32(header, points), Point(x=x, y=y, z=z + 0.4)


def diagnostic(args):
    require(rospy.get_param("/move_group/allow_trajectory_execution", None) is False,
            "requires a dedicated move_group with allow_trajectory_execution=false")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = connect("/plan_kinematic_path", GetMotionPlan)
    valid = connect("/check_state_validity", GetStateValidity)
    update = connect("/robocup_grasp/update_map", UpdateMap)
    rospy.wait_for_message("/joint_states", JointState, timeout=5)
    scene = read_scene()
    require(not scene.robot_state.attached_collision_objects, "start with an empty hand")
    frame = scene.world.octomap.header.frame_id
    require(frame, "missing planning frame")
    req = make_request(scene.robot_state, args.goal)

    initial = plan(req).motion_plan_response
    require(initial.error_code.val == Code.SUCCESS, "no clear baseline")
    baseline = initial.trajectory.joint_trajectory
    old = list(samples(req, baseline))
    save_trajectory(args.out / "baseline.json", baseline)
    require(check_route(valid, old) is None, "planner returned a colliding baseline")
    if args.synthetic:
        cloud, origin = synthetic_scan(frame, old)
    else:
        require(args.origin is not None, "supply the camera centre in the planning frame")
        cloud = rospy.wait_for_message(args.cloud_topic, PointCloud2, timeout=60)
        origin = Point(*args.origin)
    result = update(cloud, origin)
    require(result.success and result.occupied > 0, result.message)
    require(valid(robot_state=old[0]).valid and valid(robot_state=old[-1]).valid,
            "blocked endpoint: choose another test path")
    contact = check_route(valid, old)
    require(contact and any("<octomap>" in pair for pair in contact["contacts"]),
            "no verified OctoMap contact on baseline")
    report = dict(frame=frame, source="synthetic" if args.synthetic else args.cloud_topic,
                  stamp_ns=result.stamp.to_nsec(), occupied_leaves=result.occupied,
                  baseline_samples=len(old), first_collision=contact)
    report["verified"] = checked_detour(req, plan, valid, report, args.out)
    save(args.out / "result.json", report)
    print(json.dumps(report))
    require(report["verified"], "no collision-free detour, diagnostic saved in result.json")


if __name__ == "__main__":
    rospy.init_node("robocup_octomap_probe", anonymous=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", required=True, help="named SRDF arm state")
    parser.add_argument("--out", type=Path, required=True, help="new evidence directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--cloud-topic", help="XYZ32 cloud in the planning frame")
    parser.add_argument("--origin", type=float, nargs=3, help="camera XYZ metres")
    diagnostic(parser.parse_args(rospy.myargv()[1:]))
