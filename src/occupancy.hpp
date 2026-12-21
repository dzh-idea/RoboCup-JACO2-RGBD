#pragma once

#include <octomap/OcTree.h>
#include <octomap/Pointcloud.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace robocup_grasp {

struct ScanStats {
  std::size_t endpoints = 0;
  std::size_t occupied = 0;
};

inline bool finitePoint(const octomap::point3d& p) {
  return std::isfinite(p.x()) && std::isfinite(p.y()) && std::isfinite(p.z());
}

// Reject a lone depth return, but keep thin adjacent features, including diagonals.
using Counts = std::unordered_map<octomap::OcTreeKey, std::size_t,
                                  octomap::OcTreeKey::KeyHash>;

inline bool hasNeighbour(const Counts& counts, const octomap::OcTreeKey& k) {
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (!(dx || dy || dz)) continue;
        if (counts.count(octomap::OcTreeKey(k[0] + dx, k[1] + dy, k[2] + dz))) {
          return true;
        }
      }
    }
  }
  return false;
}

// Integrate into a local copy of the previous map. Callers only publish the
// copy after validating the whole scan. No rays are emitted for missing data.
inline ScanStats integrateScan(octomap::OcTree& tree,
                               const std::vector<octomap::point3d>& points,
                               const octomap::point3d& origin, double max_range,
                               std::size_t min_endpoints) {
  octomap::OcTreeKey key;
  if (!finitePoint(origin) || !tree.coordToKeyChecked(origin, key) ||
      !std::isfinite(max_range) || max_range <= 0 || min_endpoints == 0) {
    throw std::invalid_argument("invalid sensor origin, range or endpoint limit");
  }
  Counts counts;
  for (const auto& p : points) {
    if (!finitePoint(p)) continue;
    const double range = (p - origin).norm();
    if (range > max_range || range <= tree.getResolution()) continue;
    if (tree.coordToKeyChecked(p, key)) ++counts[key];
  }
  octomap::Pointcloud filtered;
  filtered.reserve(counts.size());
  for (const auto& bin : counts) {
    if (bin.second > 1 || hasNeighbour(counts, bin.first)) {
      filtered.push_back(tree.keyToCoord(bin.first));
    }
  }
  if (filtered.size() < min_endpoints) {
    throw std::runtime_error("insufficient distinct depth endpoints after filtering");
  }
  tree.insertPointCloud(filtered, origin, -1., true);
  // A newly observed obstacle must block a formerly free route on this scan.
  // OctoMap may otherwise require multiple hits to undo accumulated misses.
  for (std::size_t i = 0; i < filtered.size(); ++i) {
    const auto* node = tree.search(filtered[i]);
    if (!node || !tree.isNodeOccupied(node)) {
      tree.setNodeValue(filtered[i], tree.getProbHitLog(), true);
    }
  }
  tree.updateInnerOccupancy();
  tree.prune();
  ScanStats stats;
  stats.endpoints = filtered.size();
  for (auto it = tree.begin_leafs(); it != tree.end_leafs(); ++it) {
    if (tree.isNodeOccupied(*it)) ++stats.occupied;
  }
  if (!stats.occupied) throw std::runtime_error("OctoMap has no occupied leaves");
  return stats;
}

}  // namespace robocup_grasp
