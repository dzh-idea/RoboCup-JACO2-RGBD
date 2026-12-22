// Runs without ROS. This tests OctoMap and a small swept-box path checker,
// not MoveIt, an articulated robot, perception or sensor calibration.
#include "../src/occupancy.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace {
using Point = octomap::point3d;
using Path = std::vector<Point>;
using robocup_grasp::integrateScan;
const Point sensor(0, 0, 0.70f);
const Point empty_tool(0.018f, 0.020f, 0.025f);   // half lengths [m]
const Point carried(0.030f, 0.065f, 0.050f);       // tool + payload
const Point start(-0.18f, 0, 0.15f), goal(0.18f, 0, 0.15f);

void require(bool result, const char* message) {
  if (!result) throw std::runtime_error(message);
}

enum class Scene { Table, Block, Moved, Gate };

// Synthetic pinhole rays from the camera through the z=0 support.
// A raised surface replaces, rather than supplements, the hidden table hit.
Path sample(Scene scene) {
  Path cloud;
  for (int i = -80; i <= 80; ++i) {
    for (int j = -64; j <= 64; ++j) {
      const Point table(i * 0.004f, j * 0.004f, 0);
      const Point top = sensor + (table - sensor) * ((sensor.z() - start.z()) / sensor.z());
      const bool block = scene == Scene::Block && std::abs(top.x()) < 0.035f &&
                         std::abs(top.y()) < 0.055f;
      const bool gate = scene == Scene::Gate && std::abs(top.x()) < 0.06f &&
                        std::abs(top.y()) > 0.05f;
      const bool moved = scene == Scene::Moved && std::abs(top.x()) < 0.035f &&
                         std::abs(top.y() + 0.115f) < 0.055f;
      cloud.push_back(block || moved || gate ? top : table);
    }
  }
  cloud.emplace_back(0.1f, 0, std::numeric_limits<float>::quiet_NaN());
  cloud.emplace_back(0, 0, 3.f);         // out of range
  cloud.emplace_back(0, 0, start.z());   // one isolated speck, on the route
  return cloud;
}

// Slab intersection with the occupied leaf expanded by the half size of
// the translating box. This checks the complete segment between waypoints.
bool hit(const Point& a, const Point& b, const Point& extent,
         const Point& centre, double leaf_size) {
  double t0 = 0, t1 = 1;
  for (int axis = 0; axis < 3; ++axis) {
    const double half = extent(axis) + 0.5 * leaf_size;
    const double delta = b(axis) - a(axis), offset = centre(axis) - a(axis);
    if (std::abs(delta) < 1e-9) {
      if (std::abs(offset) > half) return false;
      continue;
    }
    double enter = (offset - half) / delta, exit = (offset + half) / delta;
    if (enter > exit) std::swap(enter, exit);
    t0 = std::max(t0, enter);
    t1 = std::min(t1, exit);
    if (t0 > t1) return false;
  }
  return true;
}

bool clear(const octomap::OcTree& tree, const Path& path, const Point& extent) {
  if (path.size() < 2) return false;
  for (auto it = tree.begin_leafs(); it != tree.end_leafs(); ++it) {
    if (!tree.isNodeOccupied(*it)) continue;
    for (std::size_t i = 1; i < path.size(); ++i) {
      if (hit(path[i - 1], path[i], extent, it.getCoordinate(), it.getSize())) return false;
    }
  }
  return true;
}

Path plan(const octomap::OcTree& tree, const Point& extent) {
  if (clear(tree, {start, goal}, extent)) return {start, goal};
  // Search fixed-height lateral offsets inside the test workspace.
  for (int i = 1; i <= 6; ++i) {
    for (auto sign : {-1, 1}) {
      Point offset(0, sign * i * 0.02f, 0);
      Path via{start, start + offset, goal + offset, goal};
      if (clear(tree, via, extent)) return via;
    }
  }
  return {};
}

void save(const std::string& prefix, const std::string& name, const Path& path) {
  if (prefix.empty()) return;
  std::ofstream out(prefix + name + ".csv");
  out << "x_m,y_m,z_m\n";
  for (const auto& p : path) out << p.x() << ',' << p.y() << ',' << p.z() << '\n';
  out.close();
  require(out.good(), "cannot save probe path");
}

void run(const std::string& prefix) {
  octomap::OcTree tree(0.005);
  // Several scans deliberately build up strong prior free evidence.
  const auto table = sample(Scene::Table);
  for (int i = 0; i < 6; ++i) integrateScan(tree, table, sensor, 1.0, 100);
  auto before = integrateScan(tree, table, sensor, 1.0, 100);
  const Path original = plan(tree, empty_tool);
  require(original.size() == 2, "expected direct route");
  save(prefix, "baseline", original);
  std::cout << "table occupied_leaves=" << before.occupied << " direct=clear\n";

  auto after = integrateScan(tree, sample(Scene::Block), sensor, 1.0, 100);
  require(!clear(tree, original, empty_tool), "old route must collide");
  const auto via = plan(tree, empty_tool);
  require(via.size() == 4 && clear(tree, via, empty_tool), "missing detour");
  save(prefix, "detour", via);
  std::cout << "block occupied_leaves=" << after.occupied
            << " old_route=collision detour_y_m=" << via.at(1).y() << '\n';

  // A later narrow observation should not erase the off-screen obstacle.
  Path partial;
  for (const auto& p : table) if (p.x() < -0.2f) partial.push_back(p);
  integrateScan(tree, partial, sensor, 1.0, 100);
  require(!clear(tree, original, empty_tool), "lost off-screen obstacle");
  bool rejected = false;
  try {
    integrateScan(tree, {}, sensor, 1.0, 100);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected && !clear(tree, original, empty_tool), "invalid scan replaced map");
  std::cout << "partial_view=preserved empty_scan=rejected\n";

  // Move the obstacle onto the previous detour. A new hit must invalidate it
  // immediately. The old obstacle clears only with repeated free-space rays.
  const auto moved = sample(Scene::Moved);
  integrateScan(tree, moved, sensor, 1.0, 100);
  require(!clear(tree, via, empty_tool), "route through moved obstacle was retained");
  require(!clear(tree, original, empty_tool), "one miss erased the old obstacle");
  int scans = 1;
  while (scans < 6 && !clear(tree, original, empty_tool)) {
    integrateScan(tree, moved, sensor, 1.0, 100);
    ++scans;
  }
  require(clear(tree, original, empty_tool) && !clear(tree, via, empty_tool),
          "successive scans failed to relocate the obstacle");
  std::cout << "moved_y_m=-0.115 old_detour=collision direct=clear scans=" << scans << '\n';

  octomap::OcTree gate(0.005);
  integrateScan(gate, sample(Scene::Gate), sensor, 1.0, 100);
  require(clear(gate, original, empty_tool), "empty tool should pass");
  require(!clear(gate, original, carried) && plan(gate, carried).empty(),
          "payload should block the narrow route");
  std::cout << "gate=100mm empty=40mm:clear loaded=130mm:blocked\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc == 2 ? argv[1] : "");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
