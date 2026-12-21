"""Single-observation tabletop geometry. All transforms map child to parent, in m."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ObjectEstimate:
    pose: np.ndarray         # world_T_object, origin at centre of the bounding volume
    size: np.ndarray         # extents along object X, Y, Z
    mask: np.ndarray         # only pixels belonging to this connected component
    normal: np.ndarray       # fitted support normal, oriented upwards
    symmetric: bool
    points: np.ndarray       # observed surface in world coordinates
    top_normal: np.ndarray


@dataclass
class Candidate:
    ee: np.ndarray           # world_T_ee, not world_T_tcp
    width: float             # measured object span, before opening clearance
    stability: float         # geometric heuristic, not a probability
    proposal_index: Optional[int] = None  # position in the filtered network rows


def offline_config():
    """Dimensions for the synthetic fixture only. No robot calibration is implied."""
    return dict(min_width=0.012, max_width=0.110, pair_span=0.024,
                finger_clearance=0.004, grasp_depth=0.035, finger_below_tcp=0.012,
                max_age=0.5, tf_tolerance=0.025)


def _number(value, name, allow_zero=False):
    try:
        x = float(value)
    except (ValueError, TypeError):
        raise ValueError("missing or nonnumeric " + name) from None
    if not np.isfinite(x) or x < 0 or (x == 0 and not allow_zero):
        raise ValueError("invalid " + name)
    return x


def rigid(matrix, name="transform"):
    t = np.asarray(matrix, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError("missing or invalid " + name)
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(r) < 0):
        raise ValueError(name + " is not a right-handed rigid transform")
    return t


def check_extrinsic(camera, expected):
    """Compare transforms in metres and radians, independent of the world axes."""
    measured = rigid(camera, "optical TF")
    expected = rigid(expected, "calibrated camera extrinsic")
    distance = np.linalg.norm(measured[:3, 3]-expected[:3, 3])
    delta = expected[:3, :3].T @ measured[:3, :3]
    angle = np.arccos(np.clip((np.trace(delta)-1.)/2, -1., 1.))
    if distance > .002 or angle > .002:
        raise ValueError("TF inconsistent with measured camera extrinsics")


def check_stamp(stamp, tf_stamp, now, config):
    stamp = _number(stamp, "image timestamp")
    tf_stamp = _number(tf_stamp, "TF timestamp")
    now = _number(now, "current time")
    age = _number(config.get("max_age", 0.5), "max_age")
    skew = _number(config.get("tf_tolerance", 0.025), "tf_tolerance", True)
    if abs(tf_stamp - stamp) > skew:
        raise ValueError("TF timestamp outside image tolerance")
    if min(stamp, tf_stamp) < now - age or max(stamp, tf_stamp) > now + skew:
        raise ValueError("stale or future image/TF")


def deproject(depth, K, scale, T_world_camera, config):
    """Rectified, color-aligned optical image (+X right, +Y down, +Z forward)."""
    raw = np.asarray(depth)
    if raw.ndim != 2 or raw.dtype.kind not in "iuf" or not raw.size:
        raise ValueError("expected non-empty H x W aligned depth")
    k = np.asarray(K, dtype=float)
    h, w = raw.shape
    if (k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not (0 <= k[0, 2] < w and 0 <= k[1, 2] < h)
            or not np.allclose(k[2], [0, 0, 1])
            or abs(k[0, 1]) + abs(k[1, 0]) > 1e-7):
        raise ValueError("invalid rectified intrinsics or depth resolution")
    t = rigid(T_world_camera, "camera TF")
    z = raw.astype(float) * _number(scale, "metres per depth unit")
    near = _number(config.get("min_depth", 0.1), "min_depth")
    far = _number(config.get("max_depth", 3.0), "max_depth")
    good = np.isfinite(z) & (z >= near) & (z <= far)
    if near >= far or not np.any(good):
        raise ValueError("no valid depth in range, check units and alignment")
    z[~good] = np.nan
    v, u = np.ogrid[:h, :w]
    xyz = np.stack(((u - k[0, 2]) * z / k[0, 0],
                    (v - k[1, 2]) * z / k[1, 1], z), axis=-1)
    return xyz @ t[:3, :3].T + t[:3, 3]


def _normal(points, tolerance, label):
    """Require a spatially supported plane, with one residual outlier pass."""
    cloud = points
    for _ in range(2):
        if len(cloud) < 20:
            raise ValueError("insufficient plane samples on " + label)
        centred = cloud - np.mean(cloud, axis=0)
        values, axes = np.linalg.eigh(centred.T @ centred / len(cloud))
        if values[1] < (0.002 ** 2) or values[0] > 0.20 * values[1]:
            raise ValueError("poorly constrained normal on " + label)
        up = axes[:, 0]
        if up[2] < 0:
            up = -up
        cloud = cloud[np.abs(centred @ up) <= tolerance]
    if len(cloud) < max(20, len(points) * 0.7):
        raise ValueError("excessive plane residual on " + label)
    return up


def _components(cloud, mask, jump):
    """4-connected regions in the organized cloud, split also at 3D jumps.

    Label horizontal runs in bulk. Union only distinct contacting run pairs
    from consecutive rows, avoiding a Python loop for every foreground pixel.
    """
    left = np.zeros_like(mask)
    left[:, 1:] = (mask[:, :-1] & mask[:, 1:] &
                   (np.linalg.norm(np.diff(cloud, axis=1), axis=2) <= jump))
    labels = np.cumsum(mask & ~left).reshape(mask.shape) * mask
    vertical = (mask[1:] & mask[:-1] &
                (np.linalg.norm(np.diff(cloud, axis=0), axis=2) <= jump))
    pairs = np.column_stack((labels[:-1][vertical], labels[1:][vertical]))
    parent = np.arange(labels.max() + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.unique(pairs, axis=0):
        parent[root(b)] = root(a)
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    return parent[labels]


def _foreground(world, box, table_z, config):
    h, w = world.shape[:2]
    b = np.asarray(box, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError("invalid detection box")
    x, y = np.floor(b[:2]).astype(int)
    x2, y2 = np.ceil(b[2:]).astype(int)
    if not (0 < x < x2 < w and 0 < y < y2 < h):
        raise ValueError("inverted or clipped detection box")
    # Inspect a margin to reject truncation and sample independently visible table.
    pad = max(12, int(max(x2 - x, y2 - y) * 0.3))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    patch = np.s_[y0:y2 + pad, x0:x2 + pad]
    cloud = world[patch]
    inside = np.zeros(cloud.shape[:2], dtype=bool)
    inside[y - y0:y2 - y0, x - x0:x2 - x0] = True
    above = cloud[:, :, 2] - table_z
    band = _number(config.get("table_band", 0.007), "table_band")
    table = cloud[~inside & (np.abs(above) <= band)]
    if len(table) < max(60, np.sum(~inside) * 0.1):
        raise ValueError("support surface missing near target")
    normal = _normal(table, band * 0.6, "table")
    if (normal[2] < np.cos(np.deg2rad(3))
            or abs(np.median(table[:, 2]) - table_z) > band * 0.6):
        raise ValueError("support disagrees with horizontal table calibration")

    jump = _number(config.get("depth_jump", 0.012), "depth_jump")
    labels = _components(cloud, above > band, jump)
    counts = np.bincount(labels[inside])
    counts[0] = 0
    best = counts.argmax()
    required = max(40, int(_number(config.get("min_points", 90), "min_points")))
    if counts[best] < max(required, inside.sum() * 0.08):
        raise ValueError("insufficient foreground depth in detection")
    if counts.sum() - counts[best] > counts[best] * 0.15:
        raise ValueError("ambiguous foreground components in detection")
    selected = labels == best
    if selected.sum() - counts[best] > counts[best] * 0.10:
        raise ValueError("target merges with outside obstacle or incomplete box")
    v, u = np.nonzero(selected)
    if (min(u.min(), v.min()) == 0 or u.max() == selected.shape[1] - 1
            or v.max() == selected.shape[0] - 1):
        raise ValueError("foreground extends beyond observation")
    if (abs((u.max() + u.min()) / 2 + x0 - (x + x2) / 2) > (x2 - x) * 0.22
            or abs((v.max() + v.min()) / 2 + y0 - (y + y2) / 2) > (y2 - y) * 0.22):
        raise ValueError("depth component displaced from detection")
    mask = np.zeros((h, w), dtype=bool)
    mask[patch] = selected
    return mask, normal


def _footprint(xy):
    """PCA for elongated targets. Check radial widths before accepting free yaw."""
    centred = xy - np.mean(xy, axis=0)
    values, axes = np.linalg.eigh(centred.T @ centred / len(xy))
    if values[0] < 0.002 ** 2:
        raise ValueError("insufficient lateral extent")
    symmetric = False
    axis = axes[:, -1]
    if values[1] / values[0] < 1.30:
        angles = np.arange(36) * np.pi / 36
        directions = np.array([np.cos(angles), np.sin(angles)])
        widths = np.ptp(centred @ directions, axis=0)
        if widths.max() / widths.min() <= 1.09:
            symmetric = True
            axis = np.array([1., 0.])  # yaw-free bounding volume only
        else:
            # A square has an unstable PCA basis but stable opposite edges.
            areas = widths[:18] * widths[18:]
            if areas.max() / areas.min() < 1.35:
                raise ValueError("unresolved footprint symmetry")
            axis = directions[:, areas.argmin()]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    basis = np.column_stack((axis, [-axis[1], axis[0]]))
    projected = xy @ basis
    mid = (projected.min(axis=0) + projected.max(axis=0)) / 2
    size = np.ptp(projected, axis=0)
    occupied = np.histogram2d(*projected.T, bins=10)[0]
    if np.count_nonzero(occupied) < 50:
        raise ValueError("sparse or fragmented object footprint")
    if symmetric:
        size[:] = 2 * np.max(np.linalg.norm(projected - mid, axis=1))
    return basis, mid @ basis.T, size, symmetric


def estimate(depth, K, scale, T_world_camera, stamp, tf_stamp, now, box, table_z, config):
    """Fit an upright object resting on a measured, horizontal support plane."""
    check_stamp(stamp, tf_stamp, now, config)
    if table_z is None or not np.isfinite(float(table_z)):
        raise ValueError("missing table height")
    table_z = float(table_z)
    world = deproject(depth, K, scale, T_world_camera, config)
    mask, normal = _foreground(world, box, table_z, config)
    points = world[mask]
    # Avoid using a single highest return to set contact depth. Never erase
    # suspicious high returns from the map merely because they are in the ROI.
    high = np.percentile(points[:, 2], 98)
    cap = points[np.abs(points[:, 2] - high) <= 0.005]
    top_normal = _normal(cap, 0.003, "object top")
    if top_normal @ normal < np.cos(np.deg2rad(20)):
        raise ValueError("top surface not suitable for overhead approach")
    top = float(np.median(cap[:, 2]))
    height = top - table_z
    mask &= world[:, :, 2] <= top + 0.006
    points = world[mask]
    basis, centre, extents, symmetric = _footprint(points[:, :2])
    # Account for half a pixel on both boundaries of the silhouette.
    pitch = np.median(np.asarray(depth)[mask]) * float(scale) / min(np.diag(K)[:2])
    pose = np.eye(4)
    pose[:2, :2] = basis
    pose[:3, 3] = [*centre, table_z + height / 2]
    return ObjectEstimate(pose, np.r_[extents + pitch, height], mask,
                          normal, symmetric, points, top_normal)


def _tangent(axis, normal):
    vector = axis - normal * (axis @ normal)
    return vector / np.linalg.norm(vector)


def _closing_axes(obj, current_tcp):
    if not obj.symmetric:
        for i in np.argsort(obj.size[:2]):
            axis = _tangent(obj.pose[:3, i], obj.normal)
            yield axis
            yield -axis
    else:
        ref = current_tcp[:3, 0]
        if abs(ref @ obj.normal) > 0.98:
            ref = current_tcp[:3, 1]
        x = _tangent(ref, obj.normal)
        y = np.cross(-obj.normal, x)
        for theta in np.arange(8) * np.pi / 4:
            yield np.cos(theta) * x + np.sin(theta) * y


def candidates(obj, T_ee_tcp, T_world_ee, config):
    """Sample a two-against-one fingertip arrangement. +X points to single pad."""
    offset = rigid(T_ee_tcp, "TCP calibration")
    current = rigid(T_world_ee, "current EE pose") @ offset
    inverse = np.linalg.inv(offset)
    min_w, max_w, span, clearance, depth, below = [
        _number(config.get(k), k, k in ("min_width", "finger_below_tcp"))
        for k in ("min_width", "max_width", "pair_span", "finger_clearance",
                  "grasp_depth", "finger_below_tcp")]
    if max_w <= min_w + 2 * clearance:
        raise ValueError("invalid gripper aperture limits")
    h = obj.size[2]
    if h < depth + below + clearance:
        raise ValueError("insufficient finger clearance above support")

    centre = obj.pose[:3, 3]
    relative = obj.points - centre
    relative[:, 2] = 0  # extruded footprint model, see docs/geometry.md
    out = []
    for x in _closing_axes(obj, current):
        z = -obj.normal
        y = np.cross(z, x)
        face_x, face_y = relative @ x, relative @ y
        width = float(obj.size[0] if obj.symmetric else
                      obj.size[np.argmax(np.abs(obj.pose[:2, :2].T @ x[:2]))])
        if not min_w <= width <= max_w - 2 * clearance:
            continue
        # Verify opposed material at all three pad positions and reject edge grips.
        if np.min([face_y.max(), -face_y.min()]) < span / 2 + clearance:
            continue
        reach = []
        for sign, pad_y in ((1, 0), (-1, span / 2), (-1, -span / 2)):
            band = np.abs(face_y - pad_y) <= clearance
            if np.any(band):
                reach.append(np.max(sign * face_x[band]) * 2 / width)
        if len(reach) != 3 or min(reach) < 0.50:
            continue
        tcp = np.eye(4)
        tcp[:3, :3] = np.column_stack((x, y, z))
        tcp[:3, 3] = centre + obj.normal * (h / 2 - depth)
        quality = (0.55 * min(1., min(reach)) + 0.25 * (1 - width / max_w)
                   + 0.20 * (obj.normal @ obj.top_normal))
        out.append(Candidate(tcp @ inverse, width, float(quality)))
    if not out:
        raise ValueError("no candidate meets aperture and three-pad contact constraints")
    # Tie-break equivalent directions by distance on SO(3), avoiding PCA sign flips.
    def key(c):
        alignment = np.trace(current[:3, :3].T @ (c.ee @ offset)[:3, :3])
        return (-round(c.stability, 2) if not obj.symmetric else 0, -alignment)
    return sorted(out, key=key)


def project_lock(world_camera, k, centre, shape):
    """Follow a locked world point through wrist motion, never a stale screen pixel."""
    t = rigid(world_camera)
    cam = t[:3,:3].T @ (np.asarray(centre) - t[:3,3])
    uvz = np.asarray(k) @ cam
    if not np.isfinite(uvz).all() or uvz[2] <= 0:
        raise ValueError("locked centre behind camera")
    u, v = uvz[:2]/uvz[2]
    if not (0 <= u < shape[1] and 0 <= v < shape[0]):
        raise ValueError("locked centre outside current view")
    return f"{u:.6f},{v:.6f}"


def synthetic_scene(angle_deg=0, center=(0.40, 0.), table_z=0.,
                    size=(0.090, 0.042, 0.080), stamp=10., cylindrical=False):
    """Render a synthetic top-down depth image. No detector or TF is run here."""
    h, w, f = 400, 480, 360.
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [*center, table_z + 0.6]
    length, width, height = size
    v, u = np.ogrid[:h, :w]
    x = (u - w / 2) * (0.6 - height) / f
    y = (h / 2 - v) * (0.6 - height) / f
    a = np.deg2rad(angle_deg)
    major = x * np.cos(a) + y * np.sin(a)
    minor = -x * np.sin(a) + y * np.cos(a)
    if cylindrical:
        mask = x ** 2 + y ** 2 <= (width / 2) ** 2
    else:
        mask = (np.abs(major) <= length / 2) & (np.abs(minor) <= width / 2)
    depth = np.where(mask, round((0.6 - height) * 1000), 600).astype(np.uint16)
    v, u = np.nonzero(mask)
    box = [int(u.min() - 4), int(v.min() - 4), int(u.max() + 5), int(v.max() + 5)]
    return dict(depth=depth, K=k, scale=0.001, T_world_camera=transform,
                stamp=stamp, tf_stamp=stamp, now=stamp, box=box, table_z=table_z)
