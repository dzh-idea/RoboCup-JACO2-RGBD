"""Portable inference-only point operators for an external PointNet++ backend.

CPU implementation using NumPy / SciPy / PyTorch. No training or gradient API.
Indices are local to each batch. Neighbourhoods retain input order.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree


def furthest_point_sampling(xyz, count):
    coords = xyz.numpy()
    ids = np.empty((len(coords), count), np.int64)
    for b, cloud in enumerate(coords):
        distances = np.full(len(cloud), np.inf)
        current = 0
        for i in range(count):
            ids[b, i] = current
            delta = cloud - cloud[current]
            np.minimum(distances, np.einsum("ij,ij->i", delta, delta), out=distances)
            current = distances.argmax()
    return torch.from_numpy(ids)


def gather_points(features, idx):
    return features.gather(2, idx.long()[:, None].expand(-1, features.shape[1], -1))


def group_points(features, idx):
    return gather_points(features, idx.flatten(1)).reshape(
        features.shape[0], features.shape[1], *idx.shape[1:])


def three_nn(query, reference):
    distances, ids = torch.cdist(query, reference, compute_mode="donot_use_mm_for_euclid_dist").topk(
        3, dim=-1, largest=False)
    return distances.square(), ids


def three_interpolate(features, idx, weights):
    return (group_points(features, idx) * weights[:, None]).sum(-1)


def knn(ref, query, k=1):
    # Training-time helper imported by label_generation. The KNN API is one-based.
    return torch.cdist(query.transpose(1, 2), ref.transpose(1, 2)).topk(
        k, dim=-1, largest=False).indices.transpose(1, 2) + 1


def _query(centres, points, distance, count, cylinder=None):
    result = np.zeros((*centres.shape[:2], count), dtype=np.int64)
    for b, xyz in enumerate(points.numpy()):
        tree = cKDTree(xyz)
        for j, p in enumerate(centres[b].numpy()):
            ids = np.asarray(tree.query_ball_point(p, distance, return_sorted=True), dtype=int)
            if cylinder is not None:
                axes, radius, lo, hi = cylinder
                local = (xyz[ids]-p) @ axes[b, j]
                keep = (local[:, 0] > lo) & (local[:, 0] < hi)
                ids = ids[keep & (np.square(local[:, 1:]).sum(1) < radius**2)]
            if len(ids):
                result[b, j].fill(ids[0])
                result[b, j, :min(count, len(ids))] = ids[:count]
    return torch.from_numpy(result)


def ball_query(centres, points, radius, count):
    return _query(centres, points, radius, count)


def cylinder_query(centres, points, rot, radius, lo, hi, count):
    distance = np.hypot(radius, max(abs(lo), abs(hi)))
    return _query(centres, points, distance, count,
                  (rot.numpy().reshape(*rot.shape[:2], 3, 3), radius, lo, hi))

