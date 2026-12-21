// Plans on a private snapshot. No action client, motion topic, or global ACM edit.
#include <robocup_grasp/PlanStage.h>
#include <moveit/kinematic_constraints/utils.h>
#include <moveit/planning_pipeline/planning_pipeline.h>
#include <moveit/planning_interface/planning_interface.h>
#include <moveit/robot_trajectory/robot_trajectory.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/conversions.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <moveit_msgs/GetPlanningScene.h>
#include <ros/ros.h>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace {
using State = moveit::core::RobotState;
using Scene = planning_scene::PlanningScene;
using Trajectory = robot_trajectory::RobotTrajectory;
using Call = robocup_grasp::PlanStage;
const std::string tip = "j2s7s300_end_effector", object = "robocup_target";
const std::vector<std::string> pads = {"j2s7s300_link_finger_tip_1",
                                       "j2s7s300_link_finger_tip_2",
                                       "j2s7s300_link_finger_tip_3"};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

Eigen::Isometry3d transform(const geometry_msgs::Pose& p) {
  const auto& o = p.orientation;
  Eigen::Quaterniond q(o.w, o.x, o.y, o.z);
  require(std::abs(q.norm() - 1.) < 1e-5, "invalid goal rotation");
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() = q.normalized().toRotationMatrix();
  t.translation() << p.position.x, p.position.y, p.position.z;
  require(t.matrix().allFinite(), "invalid goal translation");
  return t;
}

void fingers(State& state, const boost::array<double, 3>& values) {
  for (int i = 0; i < 3; ++i) {
    require(std::isfinite(values[i]), "invalid finger state");
    state.setVariablePosition("j2s7s300_joint_finger_" + std::to_string(i+1), values[i]);
  }
  state.update();
}

class Planner {
  ros::NodeHandle nh_;
  robot_model_loader::RobotModelLoader loader_{"robot_description"};
  moveit::core::RobotModelPtr model_ = loader_.getModel();
  planning_pipeline::PlanningPipelinePtr pipeline_;
  ros::ServiceClient get_;
  ros::ServiceServer server_;
  const moveit::core::JointModelGroup* group_;

  // A fresh full snapshot includes the occupancy map, ACM, attached bodies and
  // scene geometry. Candidate attachments never leave this service call.
  planning_scene::PlanningScenePtr snapshot(const Call::Request& r, bool carrying) {
    moveit_msgs::GetPlanningScene get;
    get.request.components.components = 0; // MoveIt returns all components
    require(get_.call(get), "get_planning_scene failed");
    auto& msg = get.response.scene;
    require(!msg.world.octomap.octomap.data.empty(), "empty MoveIt OctoMap");
    auto scene = std::make_shared<Scene>(model_);
    require(scene->setPlanningSceneMsg(msg), "invalid MoveIt scene");
    auto& state = scene->getCurrentStateNonConst();
    require(scene->getWorld()->hasObject("robocup_support"), "support absent");
    if (r.preview) {
      require(!state.hasAttachedBody(object), "unexpected attached object");
      scene->getWorldNonConst()->removeObject(object);
      if (carrying) {
        require(r.payload.object.id == object && r.payload.link_name == tip &&
                r.payload.touch_links == pads && r.payload.object.header.frame_id == tip,
                "invalid hypothetical attachment");
        require(scene->processAttachedCollisionObjectMsg(r.payload), "preview attachment failed");
      } else {
        require(r.target.id == object && scene->processCollisionObjectMsg(r.target),
                "preview world target failed");
      }
    }
    require(state.hasAttachedBody(object) == carrying &&
            scene->getWorld()->hasObject(object) != carrying, "payload state mismatch");
    auto& acm = scene->getAllowedCollisionMatrixNonConst();
    // In the private clone only. Finger links proximal to the pads stay checked.
    acm.removeEntry(object);
    if (r.stage == "close") {
      for (const auto& pad : pads) acm.setEntry(object, pad, true);
    }
    return scene;
  }

  static void check(Scene& scene, State& s, double& clearance) {
    s.update();
    require(s.satisfiesBounds(), "joint limit");
    require(!scene.isStateColliding(s), "collision in scene");
    const double d = scene.distanceToCollision(s);
    require(std::isfinite(d) && d >= 0., "invalid collision distance");
    clearance = std::min(clearance, d);
  }

  void solveIK(State& next, const Eigen::Isometry3d& t, Scene& scene) {
    const auto valid = [&scene](State* s, const moveit::core::JointModelGroup* group,
                                const double* vals) {
      s->setJointGroupPositions(group, vals);
      s->update();
      return s->satisfiesBounds() && !scene.isStateColliding(*s);
    };
    require(next.setFromIK(group_, t, tip, .08, valid), "no collision-free IK");
    next.update();
    const auto delta = t.inverse() * next.getGlobalLinkTransform(tip);
    require(delta.translation().norm() < .001 && Eigen::AngleAxisd(delta.linear()).angle() < .01,
            "IK residual exceeds tolerance");
  }

  void linear(Scene& scene, const State& start, const Eigen::Isometry3d& end, Trajectory& out) {
    const Eigen::Isometry3d from = start.getGlobalLinkTransform(tip);
    const Eigen::Quaterniond qa(from.linear()), qb(end.linear());
    require(qa.angularDistance(qb) <= .035, "unexpected rotation on linear segment");
    const double length = (end.translation()-from.translation()).norm();
    require(length > .0001 && length < .5, "invalid Cartesian segment");
    const int n = std::ceil(length / .003);
    State current(start);
    out.addSuffixWayPoint(start, 0.);
    for (int i = 1; i <= n; ++i) {
      const double f = double(i) / n;
      Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
      t.translation() = from.translation() + f * (end.translation()-from.translation());
      t.linear() = qa.slerp(f, qb).toRotationMatrix();
      State next(current);
      solveIK(next, t, scene);
      require(current.distance(next, group_) < .45, "Cartesian joint jump");
      current = next;
      out.addSuffixWayPoint(next, 0.);
    }
    require(out.getWayPointCount() == size_t(n+1), "incomplete Cartesian path");
  }

  void freeMotion(const planning_scene::PlanningScenePtr& scene, const State& start,
                  const State& goal, bool loaded, Trajectory& out) {
    planning_interface::MotionPlanRequest req;
    planning_interface::MotionPlanResponse res;
    req.group_name = "arm";
    req.allowed_planning_time = 2.;
    req.num_planning_attempts = 2;
    moveit::core::robotStateToRobotStateMsg(start, req.start_state, true);
    req.goal_constraints.push_back(kinematic_constraints::constructGoalConstraints(goal, group_, .0005));
    if (loaded) {
      moveit_msgs::OrientationConstraint c;
      c.header.frame_id = model_->getModelFrame();
      c.link_name = tip;
      Eigen::Quaterniond q(start.getGlobalLinkTransform(tip).linear());
      c.orientation.x = q.x(); c.orientation.y = q.y();
      c.orientation.z = q.z(); c.orientation.w = q.w();
      c.absolute_x_axis_tolerance = c.absolute_y_axis_tolerance = .075;
      c.absolute_z_axis_tolerance = .075;
      c.weight = 1.;
      req.path_constraints.orientation_constraints.push_back(c);
    }
    require(pipeline_->generatePlan(scene, req, res) && res.trajectory_ &&
            res.error_code_.val == moveit_msgs::MoveItErrorCodes::SUCCESS, "OMPL failed");
    out = *res.trajectory_;
    require(out.getWayPointCount() >= 2 &&
            out.getFirstWayPoint().distance(start, group_) < .005 &&
            out.getLastWayPoint().distance(goal, group_) < .008, "OMPL endpoints mismatch");
  }

  bool plan(Call::Request& r, Call::Response& res) {
    try {
      const std::string& name = r.stage;
      static const std::set<std::string> stages{"open","pregrasp","approach","close","lift",
                                                 "transfer","descend","release","retreat","standby"};
      require(stages.count(name) && r.frame == model_->getModelFrame(), "stage or frame mismatch");
      require(r.speed_scale > 0. && r.speed_scale <= .35, "invalid speed");
      const bool loaded = name == "lift" || name == "transfer" || name == "descend" || name == "release";
      const bool hand = name == "open" || name == "close" || name == "release";
      auto scene = snapshot(r, loaded);
      State start = scene->getCurrentState();
      for (double q : r.start) require(std::isfinite(q), "nonfinite joint");
      start.setJointGroupPositions(group_, r.start.data());
      fingers(start, r.fingers);
      scene->setCurrentState(start);
      res.clearance = 1.;
      check(*scene, start, res.clearance);
      if (hand) {
        State sample(start);
        for (int i=1; i<=60; ++i) {
          auto values = r.fingers;
          for (int j=0; j<3; ++j) values[j] += (r.finger_goal[j]-values[j])*i/60.;
          fingers(sample, values);
          check(*scene, sample, res.clearance);
        }
      } else {
        Trajectory path(model_, "arm");
        const bool free = name == "standby" || name == "pregrasp" || name == "transfer";
        if (free) {
          State goal(start);
          if (name == "standby") {
            require(goal.setToDefaultValues(group_, "Home"), "missing SRDF Home");
            goal.update();
          } else {
            solveIK(goal, transform(r.goal), *scene);
          }
          check(*scene, goal, res.clearance);
          freeMotion(scene, start, goal, loaded, path);
        } else {
          linear(*scene, start, transform(r.goal), path);
        }
        // Interpolate the exact returned joint path; collision-check the entire
        // robot, including stationary fingers and any attached payload.
        State sample(start);
        Trajectory checked(model_, "arm");
        checked.addSuffixWayPoint(path.getFirstWayPoint(), 0.);
        for (size_t i=1; i<path.getWayPointCount(); ++i) {
          const auto& a = path.getWayPoint(i-1);
          const auto& b = path.getWayPoint(i);
          // Also retime the interpolated samples. A two-waypoint move with
          // zero boundary velocities cannot drive the Kinova velocity stream.
          const double distance = a.distance(b, group_);
          require(std::isfinite(distance), "invalid waypoint distance");
          if (distance < 1e-9) continue;
          const int n = std::max(2, int(std::ceil(distance / .006)));
          for (int j=1; j<=n; ++j) {
            a.interpolate(b, double(j)/n, sample);
            require(sample.hasAttachedBody(object) == loaded, "lost payload in trajectory");
            check(*scene, sample, res.clearance);
            checked.addSuffixWayPoint(sample, 0.);
            if (loaded) {
              const auto& rotation = start.getGlobalLinkTransform(tip).linear();
              Eigen::Matrix3d delta = rotation.transpose()*sample.getGlobalLinkTransform(tip).linear();
              require(Eigen::AngleAxisd(delta).angle() < .14, "payload tilt limit");
            }
          }
        }
        trajectory_processing::IterativeParabolicTimeParameterization retime;
        require(checked.getWayPointCount() >= 3 &&
                retime.computeTimeStamps(checked, r.speed_scale, r.speed_scale), "retiming failed");
        checked.getRobotTrajectoryMsg(res.trajectory);
      }
      res.success = true;
    } catch (const std::exception& e) {
      res.success = false;
      res.message = e.what();
    }
    return true;
  }

public:
  Planner() {
    require(model_ && model_->hasLinkModel(tip), "missing J2S7S300 description");
    group_ = model_->getJointModelGroup("arm");
    require(group_ && group_->getVariableCount() == 7 && group_->getSolverInstance(),
            "missing seven-axis arm group or IK solver");
    for (std::size_t i = 0; i < 7; ++i)
      require(group_->getVariableNames().at(i) == "j2s7s300_joint_" + std::to_string(i + 1),
              "unexpected arm joint order");
    for (int i = 1; i <= 3; ++i)
      require(model_->hasJointModel("j2s7s300_joint_finger_" + std::to_string(i)),
              "missing J2S7S300 finger joint");
    for (const auto& pad : pads) require(model_->hasLinkModel(pad), "missing fingertip");
    pipeline_.reset(new planning_pipeline::PlanningPipeline(model_, ros::NodeHandle("/move_group")));
    pipeline_->displayComputedMotionPlans(false);
    get_ = nh_.serviceClient<moveit_msgs::GetPlanningScene>("/get_planning_scene");
    server_ = nh_.advertiseService("/robocup_grasp/plan_stage", &Planner::plan, this);
  }
};
}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "robocup_stage_planner");
  try {
    Planner planner;
    ros::spin();
  } catch (const std::exception& e) {
    ROS_FATAL("%s", e.what());
    return 1;
  }
}

