"""Local GraspNet baseline inference. Keep upstream source and weights external."""
from collections import Counter
import hashlib
import importlib
from pathlib import Path
import sys

import numpy as np

from .geometry import Candidate, rigid


def load_model(source, checkpoint, expected, device):
    import torch
    src = Path(source).resolve()
    model = Path(checkpoint)
    if not (src/"models/graspnet.py").is_file() or not model.is_file():
        raise FileNotFoundError("GraspNet requires baseline/models/graspnet.py and checkpoint-rs.tar")
    if not expected or hashlib.sha256(model.read_bytes()).hexdigest() != expected.lower():
        raise ValueError("verify RealSense checkpoint SHA-256")
    # The upstream modules use flat absolute imports. Bind only during startup,
    # before starting any ROS threads. No edits to the external checkout.
    if device != "cpu" and not (device.startswith("cuda") and torch.cuda.is_available()):
        raise RuntimeError("GraspNet device unavailable: " + device)
    overlays = {}
    if device == "cpu":
        from . import pointops
        overlays = {"pointnet2._ext": pointops, "knn_modules": pointops}
    old_path = list(sys.path)
    names = ("graspnet","backbone","modules","pointnet2_modules","pytorch_utils",
             "pointnet2_utils","label_generation","loss","loss_utils","pointnet2",*overlays)
    saved = {n:sys.modules.pop(n) for n in names if n in sys.modules}
    try:
        sys.path[:0] = [str(src/p) for p in ("models","utils","pointnet2","knn","")]
        sys.modules.update(overlays)
        module = importlib.import_module("graspnet")
        net = module.GraspNet(is_training=False).to(device)
        state = torch.load(str(model), weights_only=True, map_location="cpu")
        net.load_state_dict(state["model_state_dict"], strict=True)
        return net.eval(), module.pred_decode, state.get("epoch")
    finally:
        sys.path[:] = old_path
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def clean_cloud(camera_points, voxel):
    import open3d as o3d
    pts = np.asarray(camera_points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not 0 < voxel <= .01:
        raise ValueError("expected camera-frame XYZ cloud and voxel size in metres")
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:,2] > 0)]
    if len(pts) < 200:
        raise ValueError("not enough RGB-D samples for GraspNet")
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    small = pc.voxel_down_sample(voxel)
    if len(small.points) < 200:
        raise ValueError("insufficient distinct voxels")
    filtered, _ = small.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    valid = np.asarray(filtered.points)
    if len(valid) < 200:
        raise ValueError("insufficient inliers")
    return valid.copy(), dict(input=len(pts), voxels=len(small.points), inliers=len(valid))


def select_roi(rows, mask, k, threshold, depth_m, evidence=None):
    """Match a seed to the visible surface before applying grasp insertion depth.

    Require a valid return at that pixel. A 6 mm bound allows two nominal
    3 mm sampling voxels while keeping foreground and background apart.
    """
    rows, mask, k = np.asarray(rows), np.asarray(mask), np.asarray(k, dtype=float)
    if (not 0 <= threshold <= 1 or rows.ndim != 2 or rows.shape[1] != 17
            or rows.dtype.kind not in "iuf"):
        raise ValueError("invalid GraspNet output or threshold")
    if (mask.ndim != 2 or mask.dtype.kind != "b" or not mask.size or k.shape != (3, 3)
            or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0., 0., 1.])):
        raise ValueError("invalid GraspNet mask or camera matrix")
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite GraspNet predictions")
    depth = np.asarray(depth_m)
    if depth.shape != mask.shape or depth.dtype.kind != "f":
        raise ValueError("expected aligned optical depth in floating-point metres")
    h, w = mask.shape
    pts = rows[:,13:16]
    uvz = pts @ k.T
    uv = np.rint(uvz[:,:2] / np.maximum(uvz[:, 2:], 1e-6))
    x, y = uv.T
    inside = (pts[:,2] > 1e-6) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok = np.flatnonzero(inside)
    inside[ok] = mask[y[ok].astype(int), x[ok].astype(int)]
    scored = np.flatnonzero(inside & (rows[:,0] >= threshold))
    observed = depth[y[scored].astype(int), x[scored].astype(int)]
    confirmed = (np.isfinite(observed) & (observed > 0)
                 & (np.abs(observed - pts[scored, 2]) <= .006))
    keep = scored[confirmed]
    selected = rows[keep]
    order = np.argsort(-selected[:,0], kind="stable")
    if evidence is not None:
        evidence.update(roi_indices=np.flatnonzero(inside), scored_indices=scored,
                        observed_depth_m=observed, score_indices=keep[order])
    return selected[order], dict(decoded=len(rows), roi=int(inside.sum()), scored=len(scored),
                                 rejected_depth=len(scored)-len(selected), score=len(selected))


def adapt(rows, obj, world_camera, cfg, stats):
    """Map parallel-jaw proposals to three-pad TCP; validate the observed contact bands."""
    camera = rigid(world_camera)
    accepted = []
    failures = Counter()
    offset = np.linalg.inv(rigid(cfg["T_ee_tcp"]))
    span, tol = cfg["pair_span"], cfg["finger_clearance"]
    limit = cfg["graspnet"]["max_candidates"]
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("expected 1..64 GraspNet candidates")
    for index, row in enumerate(rows):
        if np.shape(row) != (17,) or not np.isfinite(row).all():
            raise ValueError("malformed GraspNet candidate")
        raw = np.eye(4)
        raw[:3, :3] = row[4:13].reshape(3,3)
        raw[:3, 3] = row[13:16]
        world = camera @ rigid(raw)
        # GraspNet's local +X points into the object; Y is its opening axis.
        t = world.copy()
        t[:3,:3] = world[:3,[1,2,0]]
        t[:3,3] += t[:3,2]*float(row[3])
        if row[3] <= 0 or -t[:3,2] @ obj.normal < np.cos(np.deg2rad(25)):
            failures["approach"] += 1
            continue
        if (t[2,3]-cfg["finger_below_tcp"]-cfg["table_z"] <= tol
                or t[2,3] > cfg["table_z"]+obj.size[2]-tol):
            failures["depth"] += 1
            continue
        # A parallel-jaw seed is not a three-finger contact. Align only
        # near-normal closures, preserve approach tilt along the paired pads
        # and keep the network's depth and longitudinal offset.
        x = t[:3,0].copy()
        if obj.symmetric:
            x[2] = 0.
            x /= np.linalg.norm(x)
            width = float(obj.size[0])
        else:
            alignment = obj.pose[:3,:2].T @ x
            axis = int(np.argmax(abs(alignment)))
            x = obj.pose[:3,axis]*np.sign(alignment[axis])
            width = float(obj.size[axis])
        if x @ t[:3,0] < np.cos(np.deg2rad(15)):
            failures["oblique_closure"] += 1
            continue
        shift = (obj.pose[:3,3]-t[:3,3]) @ x
        # Bound lateral refinement by the sampling resolution and object size.
        if abs(shift) > min(2*cfg["graspnet"]["voxel"], width/6):
            failures["off_center"] += 1
            continue
        t[:3,3] += x*shift
        z = t[:3,2] - x*(t[:3,2] @ x)
        z /= np.linalg.norm(z)
        t[:3,:3] = np.column_stack((x, np.cross(z, x), z))
        footprint = obj.points.copy()
        footprint[:,2] = t[2,3]
        local = (footprint-t[:3,3]) @ t[:3,:3]
        low, high = local[:,0].min(), local[:,0].max()
        if (not cfg["min_width"] <= width <= cfg["max_width"] - 2*tol
                or row[1] < width - 2*tol or row[1] > cfg["max_width"]
                or abs(high+low) > 2*tol):
            failures["width_or_center"] += 1
            continue
        # Include the tilted TCP sweep in the support check.
        if t[2,3] - abs(t[2,0])*width/2 - abs(t[2,1])*span/2 <= cfg["table_z"]+cfg["finger_below_tcp"]+tol:
            failures["finger_floor"] += 1
            continue
        for side in (1,-1):
            grip = t.copy()
            grip[:3,:2] *= side
            ok = True
            for sign, y in ((1,0),(-1,span/2),(-1,-span/2)):
                band = local[abs(local[:,1]*side-y) < tol,0]
                if not len(band) or np.max(sign*side*band) < .32*width:
                    ok = False
            if not ok:
                failures["pad_support"] += 1
                continue
            ee = grip @ offset
            if any(np.linalg.norm(ee[:3,3]-c.ee[:3,3]) < .012 and
                   np.trace(ee[:3,:3].T @ c.ee[:3,:3]) > 1+2*np.cos(np.deg2rad(15))
                   for c in accepted):
                failures["near_duplicate"] += 1
                continue
            accepted.append(Candidate(ee, width, float(np.clip(row[0], 0, 1)), index))
            if len(accepted) >= limit:
                break
        if len(accepted) >= limit:
            break
    stats.update(rejected=dict(failures), three_pad=len(accepted))
    if not accepted:
        raise ValueError("no GraspNet proposal meets three-finger constraints")
    return accepted


class GraspNetwork:
    def __init__(self, cfg):
        self.cfg = cfg
        net = cfg["graspnet"]
        self.device = net["device"]
        self.net, self.decode, self.epoch = load_model(net["source"], net["checkpoint"],
                                                      net["sha256"], self.device)

    def predict(self, camera_points, evidence=None):
        import torch
        points, stats = clean_cloud(camera_points, self.cfg["graspnet"]["voxel"])
        ids = np.random.default_rng(7).choice(len(points), 20000, replace=len(points)<20000)
        selected = points[ids].astype(np.float32)
        if evidence is not None:
            evidence.update(clean_camera_m=points, network_indices=ids)
        sample = torch.from_numpy(selected[None]).to(self.device)
        with torch.inference_mode():
            output = self.net({"point_clouds":sample})
            rows = self.decode(output)[0].detach().cpu().numpy()
        stats["epoch"] = self.epoch
        return rows, stats

    def propose(self, xyz, world_camera, k, obj, report):
        camera = rigid(world_camera)
        # Include neighbouring clutter for context. Use the full-resolution
        # target mask afterwards, without cropping the collision scene.
        context = (np.abs(xyz-obj.pose[:3,3]) <= obj.size/2+.16).all(axis=2)
        cloud = (xyz[context]-camera[:3,3]) @ camera[:3,:3]
        rows, stats = self.predict(cloud)
        report["graspnet"] = stats
        # Optical Z is the projection on the current camera's forward axis.
        # World Z and camera range are both wrong for a tilted wrist.
        depth_m = (xyz-camera[:3, 3]) @ camera[:3, 2]
        selected, counts = select_roi(rows, obj.mask, k, self.cfg["graspnet"]["score"], depth_m)
        stats.update(counts)
        if not len(selected):
            raise ValueError("no scored GraspNet seed agrees with observed target depth")
        return adapt(selected, obj, camera, self.cfg, stats)

