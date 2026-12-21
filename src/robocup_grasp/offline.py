"""Synthetic depth fixtures, MuJoCo kinematics, and real RGB-D file replay."""
import numpy as np

from . import geometry as geo
from .task import HELD, STAGES, Plan, as_candidate, destination
from .validation import check_tag, support_and_map


def fixture_config():
    return dict(geo.offline_config(), bounds=[.12, .75, -.50, .50],
                table_z=0., T_ee_tcp=np.eye(4), approach=.10, lift=.14,
                release_gap=.002, observations=2, task_timeout=60., table_band=.004)


class Simulation:
    def __init__(self, cfg, angle=0., cylinder=False, obstacles=()):
        self.cfg = cfg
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
        sample = geo.synthetic_scene(self.angle, stamp=10.+self.counter, cylindrical=self.cylinder)
        obj = geo.estimate(**sample, config=self.cfg)
        self.world = geo.deproject(*(sample[k] for k in ("depth","K","scale","T_world_camera")), self.cfg)
        log.append(dict(source="synthetic depth + known mask bounds; no detector",
                        size=obj.size.tolist(), axis=obj.pose[:3, 0].tolist(),
                        stamp=sample["stamp"], recheck=recheck))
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

    def plan(self, *args, preview=False):
        plan = Plan(*self.sim.plan(*args))
        if not preview:
            self.pending = (args[1], plan)
        return plan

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
    if not np.allclose(cam, expected, atol=.002):
        raise ValueError("capture does not match calibrated extrinsic")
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

