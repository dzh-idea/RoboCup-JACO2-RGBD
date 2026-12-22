"""Synthetic depth fixtures, MuJoCo kinematics, and real RGB-D file replay."""
import numpy as np

from . import geometry as geo
from .task import HELD, STAGES, Plan, above, as_candidate, destination
from .validation import check_tag, support_and_map


def fixture_config():
    return dict(geo.offline_config(), bounds=[.12, .75, -.50, .50],
                table_z=0., T_ee_tcp=np.eye(4), approach=.10, lift=.14,
                release_gap=.002, observations=2, task_timeout=60., table_band=.004)


class Simulation:
    def __init__(self, cfg, angle=0., cylinder=False, obstacles=(), tagged=False):
        self.cfg = cfg
        if tagged and cylinder:
            raise ValueError("the tag fixture requires a box")
        self.tagged = tagged
        self.angle = angle
        self.cylinder = cylinder
        self.obstacles = obstacles
        self.counter = 0
        self.attachment = None
        self.paths = {}
        self.running = False
        self.pending = None

    def self_check(self, guard):
        guard()

    def observe(self, log, recheck):
        self.counter += 1
        detection = None
        if self.tagged:
            from .tag_fixture import tagged_scene
            sample, detection = tagged_scene(self.angle, stamp=10.+self.counter)
        else:
            sample = geo.synthetic_scene(self.angle, stamp=10.+self.counter, cylindrical=self.cylinder)
        obj = geo.estimate(**sample, config=self.cfg)
        if detection is not None:
            check_tag(detection, sample["T_world_camera"], obj)
        self.world = geo.deproject(*(sample[k] for k in ("depth","K","scale","T_world_camera")), self.cfg)
        source = ("synthetic color + depth, AprilTag ROI" if self.tagged else
                  "synthetic depth + known mask bounds; no detector")
        log.append(dict(source=source,
                        size=obj.size.tolist(), axis=obj.pose[:3, 0].tolist(),
                        stamp=sample["stamp"], recheck=recheck))
        if detection is not None:
            hit = detection["selected"]
            log[-1]["apriltag"] = dict(id=hit["id"], family=hit["family"],
                                      reprojection_px=hit["reprojection_px"],
                                      depth_disagreement_m=detection["depth_disagreement_m"],
                                      depth_roi=sample["box"])
        self.sample, self.observation = sample, log[-1]
        return obj

    def propose(self, obj):
        return self.cfg["network"].propose(self.world, self.sample["T_world_camera"],
                                           self.sample["K"], obj, self.observation)

    def prepare(self, obj, dest):
        from .simulator import Simulator
        support_and_map(self.world, obj, dest, self.cfg)
        self.sim = Simulator(obj, self.cfg["table_z"], obstacles=self.obstacles)
        self.q = self.sim.initial.copy()

    def refresh(self, obj, dest):
        from .simulator import Simulator
        support_and_map(self.world, obj, dest, self.cfg)
        self.sim = Simulator(obj, self.cfg["table_z"], obstacles=self.obstacles)
        self.sim.check_empty([self.q], obj.pose)

    def start_execution(self):
        if self.running or self.paths or self.attachment is not None:
            raise ValueError("invalid simulation transition")
        self.running = True

    def state(self):
        return self.q.copy()

    def fk(self, q):
        return self.sim.fk(q)

    def plan(self, q, stage, goal, world, relative, width, preview=False):
        from .simulator import ObstacleCollision
        try:
            plan = Plan(*self.sim.plan(q, stage, goal, world, relative, width))
        except ObstacleCollision as error:
            if stage != "transfer" or not self.obstacles:
                raise
            plan = self._overpass(q, goal, world, relative, width, error)
        if not preview:
            self.pending = (stage, plan)
        return plan

    def _overpass(self, q, goal, world, relative, width, collision):
        """Raise only for obstacles actually hit. Recheck every object on each leg."""
        from .simulator import ObstacleCollision
        start = self.fk(q)
        bottom = min(p[2, 3] - abs(p[2, :3]) @ self.sim.half
                     for p in (start @ relative, goal @ relative))
        hit = collision.obstacle
        rise = 0.
        blockers = []
        # A new attempt requires a strictly higher obstruction. The 150 mm
        # vertical limit and the finite number of objects bound this search.
        while hit not in blockers:
            centre, size = self.obstacles[hit]
            top = float(centre[2] + size[2]/2.)
            if not rise < top + .015 - bottom <= .15:
                break
            rise = float(top + .015 - bottom)
            blockers.append(hit)
            parts = [q[None, :]]
            clearance = float("inf")
            try:
                for waypoint in (above(start, rise), above(goal, rise), goal):
                    path, gap = self.sim.plan(parts[-1][-1], "transfer", waypoint, world, relative, width)
                    parts.append(path[1:])
                    clearance = min(clearance, gap)
            except ObstacleCollision as error:
                hit = error.obstacle
                continue
            return Plan(np.vstack(parts), clearance, detour=dict(
                direct_rejection=str(collision), rise_m=rise, obstacle_top_m=top,
                obstacle_indices=blockers))
        raise ValueError("no bounded vertical detour for " + str(collision))

    def verify(self, stage, q):
        if (not self.running or len(self.paths) >= len(STAGES)
                or stage != STAGES[len(self.paths)]
                or (stage in HELD) != (self.attachment is not None)):
            raise ValueError("unexpected simulation stage or payload")
        if not np.array_equal(q, self.q):
            raise ValueError("start state changed")

    def perform(self, stage, plan):
        self.verify(stage, plan.path[0])
        if not self.pending or self.pending[0] != stage or self.pending[1] is not plan:
            raise ValueError("simulation requires a checked stage plan")
        self.pending = None
        self.paths[stage] = plan.path
        self.q = plan.path[-1].copy()
        if stage == "standby":
            self.running = False
        if stage == "close":
            return "grip_confirmed"  # simulator verified three pad contacts
        if stage in ("open", "release"):
            return "open_confirmed"
        return "arrived"

    def attach(self, relative):
        self.attachment = relative

    def detach(self, placed):
        self.attachment = None
        self.placed = placed

    def halt(self):
        self.pending = None
        self.running = False


def replay(path, detector, target, selector, place, cfg):
    """Use a recorded capture clock, never restamp recordings as live data."""
    with np.load(path, allow_pickle=False) as f:
        rgb, depth, k = f["rgb"], f["depth"], f["K"]
        cam = geo.rigid(f["T_world_camera"])
        ee = geo.rigid(f["T_world_ee"])
        stamp, tf_stamp = float(f["stamp"]), float(f["tf_stamp"])
        times = [stamp, float(f["depth_stamp"]), float(f.get("info_stamp", stamp))]
        geo.check_stamp(stamp, float(f.get("ee_tf_stamp", tf_stamp)), stamp, cfg)
        if (rgb.shape[:2] != depth.shape or str(f["frame"]) != cfg["frame"]
                or str(f["optical_frame"]) != cfg["optical_frame"]
                or not np.isfinite(times).all() or min(times) <= 0
                or max(times)-min(times) > cfg["tf_tolerance"]
                or float(f["scale"]) != cfg["depth_scale"]):
            raise ValueError("recorded frames, time, alignment or depth scale mismatch")
    expected = ee @ cfg["T_ee_camera"] if cfg["mount"] == "eye_in_hand" else cfg["T_world_camera"]
    geo.check_extrinsic(cam, expected)
    if hasattr(detector, "set_intrinsics"):
        detector.set_intrinsics(k)
    report = detector.detect(rgb, stamp, target, selector)
    result = dict(mode="offline", status="failed", observation=report)
    if report["selected"] is None:
        return dict(result, error=report["reason"])
    try:
        obj = geo.estimate(depth, k, cfg["depth_scale"], cam, stamp, tf_stamp, stamp,
                           report["selected"]["box"], cfg["table_z"], cfg)
        check_tag(report, cam, obj)
        dest = destination(obj, place, cfg["bounds"], cfg["table_z"])
        points = geo.deproject(depth, k, cfg["depth_scale"], cam, cfg)
        support_and_map(points, obj, dest, cfg)
        if cfg["generator"] == "graspnet":
            cs = cfg["network"].propose(points, cam, k, obj, report)
        else:
            cs = geo.candidates(obj, cfg["T_ee_tcp"], ee, cfg)
        result.update(status="geometry_only", candidates=[as_candidate(c, cfg) for c in cs],
                      world_T_object=obj.pose.tolist(), size=obj.size.tolist())
    except ValueError as err:
        result["error"] = str(err)
    return result

