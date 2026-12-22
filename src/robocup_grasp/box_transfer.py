"""Transfer a measured box and camera-frame proposals into an isolated virtual cell.

The source contains a single camera view and no arm transform. The projection
below defines a simulation frame, never a calibration. Neither the original
clutter nor the unknown physical robot is modelled by this single-object test.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import geometry
from .graspnet_adapter import adapt, select_roi
from .offline import Simulation, fixture_config
from .task import Task


@dataclass
class BoxFit:
    camera: np.ndarray       # T_virtual_camera, not a measured arm transform
    pose: np.ndarray         # T_virtual_box
    size: np.ndarray         # long edge, short edge, height, m
    top: np.ndarray          # connected top face, at the source image resolution
    points: np.ndarray       # actual top returns expressed in the simulation frame
    diagnostics: dict


def support_frame(points, centre_xy):
    """Robustly fit the table, pointing +Z at the camera and +X along image right."""
    cloud = np.asarray(points, dtype=float)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 500
            or not np.isfinite(cloud).all() or np.any(cloud[:, 2] <= 0)):
        raise ValueError("expected positive-depth camera cloud")
    centre_xy = np.asarray(centre_xy, dtype=float)
    if centre_xy.shape != (2,) or not np.isfinite(centre_xy).all():
        raise ValueError("expected a finite virtual table centre")
    # Bounded, deterministic RANSAC. No trust in the single largest depth bin.
    rng = np.random.default_rng(29)
    sample = cloud[rng.choice(len(cloud), min(len(cloud), 12000), replace=False)]
    a, b, c = cloud[rng.choice(len(cloud), (3, 128), replace=False)]
    normals = np.cross(b-a, c-a)
    norms = np.linalg.norm(normals, axis=1)
    valid = (norms > .001) & (np.abs(normals[:, 2]) > .7 * norms)
    if not valid.any():
        raise ValueError("insufficient noncollinear support samples")
    normals = normals[valid] / norms[valid, None]
    offsets = (a[valid]*normals).sum(axis=1)
    residual = np.abs(sample @ normals.T - offsets)
    best = np.argmax((residual < .004).sum(axis=0))
    surface = cloud[np.abs(cloud @ normals[best] - offsets[best]) < .004]
    for _ in range(4):
        if len(surface) < .25 * len(cloud):
            raise ValueError("table does not dominate the workspace")
        values, axes = np.linalg.eigh(np.cov(surface.T))
        if values[1] < .04**2:
            raise ValueError("support span is too small")
        normal = axes[:, 0]
        if normal[2] > 0:
            normal = -normal
        centre = surface.mean(axis=0)
        errors = (cloud-centre) @ normal
        surface = cloud[np.abs(errors) < .004]
    right = np.array([1., 0., 0.]) - normal[0]*normal
    if normal[2] >= -.7 or normal @ centre >= -.05:
        raise ValueError("support normal or camera height is inconsistent")
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = [right, np.cross(normal, right), normal]
    pose[:3, 3] = np.r_[centre_xy, 0.] - pose[:3, :3] @ centre
    return geometry.rigid(pose), len(surface)


def fit_box(xyz, workspace, box, centre_xy):
    """Extract one well-supported rectangular top above a dominant table."""
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[:2] != workspace.shape
            or workspace.dtype.kind != "b"):
        raise ValueError("expected aligned organized XYZ and boolean workspace")
    h, w = workspace.shape
    bounds = np.asarray(box, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all():
        raise ValueError("invalid detector region")
    x, y, end_x, end_y = np.rint(bounds).astype(int)
    if not (0 < x < end_x < w and 0 < y < end_y < h):
        raise ValueError("clipped or inverted detector region")
    camera, inliers = support_frame(xyz[workspace], centre_xy)
    roi = np.zeros_like(workspace)
    roi[y:end_y, x:end_x] = workspace[y:end_y, x:end_x]
    heights = xyz @ camera[2, :3] + camera[2, 3]
    foreground = heights[roi & (heights > .012)]
    if len(foreground) < 200:
        raise ValueError("insufficient depth above the table")
    high = np.percentile(foreground, 95)
    top = roi & (np.abs(heights-high) <= .005)
    _, labels, counts, _ = cv2.connectedComponentsWithStats(top.astype(np.uint8), connectivity=8)
    if len(counts) < 2:
        raise ValueError("no connected top face")
    cap = labels == 1 + counts[1:, cv2.CC_STAT_AREA].argmax()
    if cap.sum() < max(200, top.sum() * .9, len(foreground) * .4):
        raise ValueError("fragmented or ambiguous box top")
    # A box cropped by the detection must not acquire an artificially small width.
    band = np.abs(heights-high) <= .005
    rim = cv2.dilate(cap.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~roi
    if np.count_nonzero(rim & band) > .001 * cap.sum():
        raise ValueError("top face extends past the detector region")
    pts = xyz[cap] @ camera[:3, :3].T + camera[:3, 3]
    values, axes = np.linalg.eigh(np.cov(pts[:, :2].T))
    if values[0] <= .002**2 or values[1] < 1.5 * values[0]:
        raise ValueError("unresolved long edge on the measured top")
    axis = axes[:, 1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    basis = np.column_stack((axis, [-axis[1], axis[0]]))
    local = pts[:, :2] @ basis
    low, high = np.percentile(local, [.1, 99.9], axis=0)
    extent = high-low
    bins = np.histogram2d(*local.T, bins=16, range=np.stack((low, high), axis=1))[0]
    height = float(np.median(pts[:, 2]))
    if (np.count_nonzero(bins) < .94*bins.size or np.percentile(abs(pts[:, 2]-height), 95) > .004
            or np.any(extent < .012) or height < .02):
        raise ValueError("object lacks a flat, filled rectangular top")
    pose = np.eye(4)
    pose[:2, :2] = basis
    pose[:3, 3] = [*(basis @ ((high+low)/2)), height/2]
    size = np.r_[extent, height]
    diagnostics = dict(table_inliers=inliers, top_pixels=int(cap.sum()),
                       occupied_top_bins=int(np.count_nonzero(bins)),
                       virtual_T_camera=camera.tolist(), virtual_T_object=pose.tolist(),
                       size_m=size.tolist())
    return BoxFit(camera, pose, size, cap, pts, diagnostics)


class BoxCell(Simulation):
    """Generate two overhead depth views of the fitted box on an empty virtual table."""

    def __init__(self, cfg, fit, rows, obstacles=()):
        super().__init__(cfg, obstacles=obstacles)
        self.fit = fit
        self.rows = rows

    def observe(self, log, recheck):
        self.counter += 1
        # Re-observe from a different synthetic view. No recording is restamped.
        centre = np.asarray(self.cfg["bounds"]).reshape(2, 2).mean(axis=1)
        camera = np.diag([1., -1., -1., 1.])
        if recheck:
            hand = self.fk(self.state())[:2, 3]
            centre = .8*centre + .2*hand
        camera[:3, 3] = [*centre, .85 if recheck else .9]
        k = np.array([[640., 0, 400], [0, 640., 360], [0, 0, 1.]])
        size = self.fit.size
        pose = self.fit.pose
        v, u = np.ogrid[:720, :800]
        dz = camera[2, 3]-size[2]
        dx = (u-k[0, 2])*dz/k[0, 0] + centre[0]-pose[0, 3]
        dy = (k[1, 2]-v)*dz/k[1, 1] + centre[1]-pose[1, 3]
        top = ((np.abs(dx*pose[0, 0] + dy*pose[1, 0]) <= size[0]/2)
               & (np.abs(dx*pose[0, 1] + dy*pose[1, 1]) <= size[1]/2))
        if not top.any():
            raise ValueError("box outside virtual view")
        y, x = np.nonzero(top)
        roi = [x.min()-4, y.min()-4, x.max()+5, y.max()+5]
        depth = np.where(top, dz, camera[2, 3])
        tick = float(self.counter)
        obj = geometry.estimate(depth, k, 1., camera, tick, tick, tick, roi, 0., self.cfg)
        if (np.linalg.norm(obj.pose[:3, 3]-pose[:3, 3]) > .003
                or np.max(abs(obj.size-size)) > .003
                or abs(obj.pose[:3, 0] @ pose[:3, 0]) < np.cos(np.deg2rad(2))):
            raise ValueError("rendered proxy disagrees with the recorded geometry")
        self.world = geometry.deproject(depth, k, 1., camera, self.cfg)
        self.observation = dict(source="simulated overhead depth of fitted box",
                                virtual_T_camera=camera.tolist(), recheck=recheck,
                                size=obj.size.tolist(), axis=obj.pose[:3, 0].tolist())
        log.append(self.observation)
        return obj

    def propose(self, obj):
        stats = dict(input="same single-view network proposals", rows=len(self.rows))
        self.observation["graspnet"] = stats
        # Test all three pad bands against the actual observed material. Rendering
        # the virtual proxy must not fill missing returns or create new contacts.
        measured = replace(obj, points=self.fit.points)
        return adapt(self.rows, measured, self.fit.camera, self.cfg, stats)


def transfer(xyz, workspace, box, k, rows, network_config, place, evidence):
    """Use only the isolated simulation configuration, never a live ROS backend."""
    cfg = fixture_config()
    cfg.update(generator="graspnet", graspnet=network_config)
    centre = np.asarray(cfg["bounds"]).reshape(2, 2).mean(axis=1)
    fit = fit_box(xyz, workspace, box, centre)
    selected, counts = select_roi(rows, fit.top, k, network_config["score"], xyz[:, :, 2])
    if not len(selected):
        raise ValueError("no scored proposal agrees with the measured top-face depth")
    cell = BoxCell(cfg, fit, selected)
    result = Task(cell, cfg, place, "simulate").run()
    result.update(source="one recorded view, isolated box in a virtual cell, no robot TF or ROS",
                  destination_m=np.asarray(place, dtype=float).tolist(),
                  registration=fit.diagnostics, top_face=dict(
                      scored_roi=counts["decoded"], supported=counts["score"]))
    if evidence is not None:
        evidence.update(top_face_rows=selected, top_mask=fit.top, virtual_top_m=fit.points,
                        virtual_T_camera=fit.camera, virtual_T_object=fit.pose)
        for stage, path in cell.paths.items():
            evidence["joint_" + stage] = path
            # Export the simulator's own transforms for an independent check
            # against the Kinova URDF in a planning-only Noetic session.
            evidence["fk_" + stage] = np.stack([cell.fk(q) for q in path])
    return result
