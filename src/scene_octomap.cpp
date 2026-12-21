// Stationary snapshots only. MoveIt must be the sole scene for this arm task,
// with no competing occupancy publisher. There is no motion client in this node.
#include "occupancy.hpp"

#include <geometric_shapes/bodies.h>
#include <geometry_msgs/Pose.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>
#include <moveit_msgs/ApplyPlanningScene.h>
#include <moveit_msgs/GetPlanningScene.h>
#include <moveit_msgs/PlanningSceneComponents.h>
#include <octomap_msgs/conversions.h>
#include <robocup_grasp/UpdateMap.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <sensor_msgs/PointCloud2.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <utility>

namespace {
using Cloud = sensor_msgs::PointCloud2;
using Joints = sensor_msgs::JointState;
using Map = octomap_msgs::OctomapWithPose;
using Update = robocup_grasp::UpdateMap;

void require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}

// MoveIt converts OctomapWithPose back to a full map and does not reproduce
// the incoming header timestamp. Check origin, format and payload explicitly.
bool sameMap(const Map& a, const Map& b) {
  return a.header.frame_id == b.header.frame_id && a.origin == b.origin &&
         a.octomap.resolution == b.octomap.resolution &&
         a.octomap.binary == b.octomap.binary && a.octomap.id == b.octomap.id &&
         a.octomap.data == b.octomap.data;
}

std::unique_ptr<octomap::OcTree> loadTree(const Map& previous, const std::string& frame,
                                          double resolution) {
  if (previous.octomap.data.empty()) return std::make_unique<octomap::OcTree>(resolution);
  geometry_msgs::Pose identity;
  identity.orientation.w = 1;
  require(previous.header.frame_id == frame && previous.origin == identity &&
              previous.octomap.id == "OcTree" &&
              std::abs(previous.octomap.resolution - resolution) < 1e-9,
          "existing map has incompatible frame, pose, type or resolution");
  std::unique_ptr<octomap::AbstractOcTree> decoded(octomap_msgs::msgToMap(previous.octomap));
  auto* tree = dynamic_cast<octomap::OcTree*>(decoded.get());
  require(tree && tree->size(), "could not decode existing MoveIt OctoMap");
  decoded.release();
  return std::unique_ptr<octomap::OcTree>(tree);
}

double angle(const Joints& msg, const std::string& name) {
  const auto it = std::find(msg.name.begin(), msg.name.end(), name);
  require(it != msg.name.end() && msg.name.size() == msg.position.size() &&
              std::count(msg.name.begin(), msg.name.end(), name) == 1,
          "missing or ambiguous position for " + name);
  const double value = msg.position.at(it - msg.name.begin());
  require(std::isfinite(value), "invalid position for " + name);
  return value;
}

std::vector<octomap::point3d> maskRobot(const Cloud& cloud, const bodies::BodyVector& robot) {
  const std::size_t step = cloud.point_step;
  require(!cloud.is_bigendian && step >= 12 && cloud.width && cloud.height &&
              cloud.row_step >= step * cloud.width &&
              cloud.data.size() == std::size_t(cloud.row_step) * cloud.height,
          "invalid PointCloud2 layout");
  std::array<std::size_t, 3> offsets;
  for (std::size_t j = 0; j < 3; ++j) {
    const auto named = [j](const sensor_msgs::PointField& f) {
      return f.name == std::string(1, "xyz"[j]);
    };
    const auto it = std::find_if(cloud.fields.begin(), cloud.fields.end(), named);
    require(it != cloud.fields.end() && it->datatype == sensor_msgs::PointField::FLOAT32 &&
                it->count == 1 && it->offset <= step - sizeof(float) &&
                std::count_if(cloud.fields.begin(), cloud.fields.end(), named) == 1,
            "PointCloud2 must have FLOAT32 x, y and z");
    offsets[j] = it->offset;
    for (std::size_t i = 0; i < j; ++i)
      require(offsets[i] + sizeof(float) <= offsets[j] || offsets[j] + sizeof(float) <= offsets[i],
              "overlapping PointCloud2 fields");
  }
  std::vector<octomap::point3d> points;
  points.reserve(std::size_t(cloud.width) * cloud.height);
  for (std::size_t v = 0; v < cloud.height; ++v) {
    for (std::size_t u = 0; u < cloud.width; ++u) {
      const auto* raw = cloud.data.data() + v * cloud.row_step + u * step;
      float xyz[3];
      for (std::size_t j = 0; j < 3; ++j) {
        std::memcpy(xyz + j, raw + offsets[j], sizeof(float));
      }
      const Eigen::Vector3d p(xyz[0], xyz[1], xyz[2]);
      if (p.allFinite() && !robot.containsPoint(p)) points.emplace_back(p.x(), p.y(), p.z());
    }
  }
  return points;
}

class SnapshotNode {
 public:
  SnapshotNode() : private_nh_("~"), loader_("robot_description", false), model_(loader_.getModel()) {
    require(model_ && !model_->getLinkModelsWithCollisionGeometry().empty(),
            "missing robot_description or collision geometry");
    private_nh_.param("resolution", resolution_, 0.005);
    private_nh_.param("max_range", range_, 2.0);
    private_nh_.param("max_age", age_, 5.0);
    private_nh_.param("self_padding", padding_, 0.008);
    private_nh_.param("min_points", minimum_, 100);
    require(resolution_ > 0 && std::isfinite(resolution_) && range_ > 0 &&
                std::isfinite(range_) && age_ > 0 && std::isfinite(age_) &&
                padding_ >= 0 && std::isfinite(padding_) && minimum_ > 0,
            "invalid map parameters");
    std::string topic;
    private_nh_.param<std::string>("joint_states", topic, "/joint_states");
    joints_ = nh_.subscribe(topic, 100, &SnapshotNode::observeJoints, this);
    read_ = nh_.serviceClient<moveit_msgs::GetPlanningScene>("/get_planning_scene");
    write_ = nh_.serviceClient<moveit_msgs::ApplyPlanningScene>("/apply_planning_scene");
    update_ = nh_.advertiseService("/robocup_grasp/update_map", &SnapshotNode::update, this);
  }

 private:
  void observeJoints(const Joints::ConstPtr& msg) {
    if (msg->header.stamp.isZero()) return;
    history_.push_back(msg);
    while (!history_.empty() &&
           (history_.size() > 5000 ||
            (msg->header.stamp - history_.front()->header.stamp).toSec() > age_ + 0.2)) {
      history_.pop_front();
    }
  }

  void fresh(ros::Time stamp) const {
    const double delay = (ros::Time::now() - stamp).toSec();
    require(!stamp.isZero() && delay >= 0 && delay <= age_,
            "missing, future or expired point cloud timestamp");
  }

  void robotAt(ros::Time stamp, const Joints& current, bodies::BodyVector& robot) const {
    Joints::ConstPtr captured;
    double nearest = 0.10;
    for (const auto& joints : history_) {
      const double skew = std::abs((joints->header.stamp - stamp).toSec());
      if (skew <= nearest) {
        captured = joints;
        nearest = skew;
      }
    }
    require(bool(captured), "no stamped joint state within 100 ms of depth");
    moveit::core::RobotState state(model_);
    state.setToDefaultValues();
    for (const auto* joint : model_->getActiveJointModels()) {
      require(joint->getVariableCount() == 1, "expected fixed base and single-DOF joints");
      const double at_capture = angle(*captured, joint->getName());
      const double at_scene = angle(current, joint->getName());
      require(joint->distance(&at_capture, &at_scene) <= 0.015,
              "arm moved or stale planning state for " + joint->getName());
      state.setJointPositions(joint, &at_capture);
    }
    require(state.satisfiesBounds(), "self-filter state exceeds joint limits");
    state.update();
    for (const auto* link : model_->getLinkModelsWithCollisionGeometry()) {
      const auto& shapes = link->getShapes();
      for (std::size_t i = 0; i < shapes.size(); ++i) {
        robot.addBody(shapes[i].get(), state.getCollisionBodyTransform(link, i), padding_);
      }
    }
    require(robot.getCount() > 0, "empty self filter");
  }

  moveit_msgs::PlanningScene scene() {
    using Parts = moveit_msgs::PlanningSceneComponents;
    moveit_msgs::GetPlanningScene request;
    request.request.components.components = Parts::ROBOT_STATE | Parts::OCTOMAP;
    require(read_.call(request), "get_planning_scene failed");
    return std::move(request.response.scene);
  }

  bool update(Update::Request& req, Update::Response& out) {
    try {
      const auto& header = req.cloud.header;
      require(header.frame_id == model_->getModelFrame(), "cloud is outside planning frame");
      require(header.stamp > last_stamp_, "out-of-order scan");
      fresh(header.stamp);
      const auto before = scene();
      bodies::BodyVector robot;
      robotAt(header.stamp, before.robot_state.joint_state, robot);
      auto tree = loadTree(before.world.octomap, header.frame_id, resolution_);
      const auto& c = req.sensor_origin;
      const auto stats = robocup_grasp::integrateScan(
          *tree, maskRobot(req.cloud, robot), octomap::point3d(c.x, c.y, c.z), range_, minimum_);

      moveit_msgs::ApplyPlanningScene apply;
      auto& diff = apply.request.scene;
      diff.is_diff = true;
      diff.robot_state.is_diff = true;
      auto& map = diff.world.octomap;
      map.header = header;
      map.origin.orientation.w = 1;
      require(octomap_msgs::fullMapToMsg(*tree, map.octomap) && !map.octomap.data.empty(),
              "OctoMap serialization failed");
      map.octomap.header = header;
      require(sameMap(before.world.octomap, scene().world.octomap),
              "conflicting occupancy writer");
      fresh(header.stamp);
      require(write_.call(apply) && apply.response.success, "apply_planning_scene failed");
      last_stamp_ = header.stamp;
      require(sameMap(map, scene().world.octomap), "MoveIt OctoMap readback mismatch");
      fresh(header.stamp);
      out.success = true;
      out.stamp = header.stamp;
      out.occupied = stats.occupied;
      out.resolution = map.octomap.resolution;
      out.message = std::to_string(stats.endpoints) + " filtered endpoints, map verified";
    } catch (const std::exception& error) {
      out.success = false;
      out.message = error.what();
      ROS_ERROR_STREAM("Map rejected: " << out.message);
    }
    return true;  // Service transport completed. Callers must check out.success.
  }

  ros::NodeHandle nh_, private_nh_;
  robot_model_loader::RobotModelLoader loader_;
  moveit::core::RobotModelConstPtr model_;
  double resolution_, range_, age_, padding_;
  int minimum_;
  ros::Subscriber joints_;
  std::deque<Joints::ConstPtr> history_;
  ros::ServiceClient read_, write_;
  ros::ServiceServer update_;
  ros::Time last_stamp_;
};
}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "scene_octomap");
  try {
    SnapshotNode node;
    ros::spin();  // Serialize joint history updates and map transactions.
    return 0;
  } catch (const std::exception& error) {
    ROS_FATAL_STREAM(error.what());
    return 1;
  }
}
