"""Shared task logic. Only the selected executor can send commands."""
from dataclasses import dataclass
from time import monotonic

import numpy as np

from . import geometry


STAGES = ("open", "pregrasp", "approach", "close", "lift", "transfer",
          "descend", "release", "retreat", "standby")
HELD = frozenset(("lift", "transfer", "descend", "release"))


class Blocked(ValueError):
    """An infeasible candidate or a task precondition that no longer holds."""


@dataclass
class Plan:
    path: np.ndarray
    clearance: float
    command: object = None
    duration: float = 0.
    detour: dict = None

    def check(self, q):
        a = np.asarray(self.path)
        if (a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isfinite(a).all()
                or not np.isfinite([self.clearance, self.duration]).all()
                or self.clearance < 0 or self.duration < 0
                or not np.allclose(a[0], q, atol=0.005, rtol=0)):
            raise Blocked("invalid trajectory, clearance or initial state")
        return float(np.abs(np.diff(a, axis=0)).sum())


def above(t, delta):
    t = t.copy()
    t[2, 3] += delta
    return t


def destination(obj, place, bounds, table_z):
    """Object bottom centre; preserve the observed yaw."""
    x, y, z = np.asarray(place, dtype=float)
    if not np.isfinite([x, y, z, table_z]).all() or abs(z - table_z) > 1e-5:
        raise Blocked("place z must equal the calibrated support height")
    pose = obj.pose.copy()
    pose[:3, 3] = [x, y, table_z + obj.size[2] / 2]
    xmin, xmax, ymin, ymax = bounds
    for point in (obj.pose, pose):
        a, b = point[:2, 3]
        u, v = abs(point[:2, :2]) @ (obj.size[:2] / 2)
        if not (xmin < a-u and a+u < xmax and ymin < b-v and b+v < ymax):
            raise Blocked("footprint outside measured support")
    return pose


def same_object(a, b):
    """Reject drift as well as an identity swap at a changed viewpoint."""
    if (a.symmetric != b.symmetric or np.linalg.norm(a.pose[:3, 3]-b.pose[:3, 3]) > .005
            or np.max(np.abs(a.size-b.size)) > .006):
        return False
    return a.symmetric or abs(a.pose[:3, 0] @ b.pose[:3, 0]) >= np.cos(np.deg2rad(7))


def poses(cand, dest, relative, cfg):
    # relative = EE_T_object. The placement height is a measured support,
    # with a small bounded release clearance, never the EE's z coordinate.
    drop = above(dest, cfg["release_gap"]) @ np.linalg.inv(relative)
    pre = cand.ee.copy()
    pre[:3, 3] -= (cand.ee @ cfg["T_ee_tcp"])[:3, 2] * cfg["approach"]
    retreat = drop.copy()
    retreat[:3, 3] -= (drop @ cfg["T_ee_tcp"])[:3, 2] * cfg["approach"]
    return dict(open=None, pregrasp=pre, approach=cand.ee, close=cand.ee,
                lift=above(cand.ee, cfg["lift"]), transfer=above(drop, cfg["lift"]),
                descend=drop, release=drop, retreat=retreat, standby=None)


def as_candidate(c, cfg):
    tcp = c.ee @ cfg["T_ee_tcp"]
    item = dict(ee=c.ee.tolist(), closing_axis=tcp[:3, 0].tolist(),
                approach_axis=tcp[:3, 2].tolist(), width=float(c.width),
                stability=float(c.stability))
    if getattr(c, "proposal_index", None) is not None:
        item["proposal_index"] = c.proposal_index
    return item


class Task:
    def __init__(self, backend, config, place, mode, cancelled=lambda: False):
        self.io, self.cfg, self.place, self.mode = backend, config, place, mode
        self.cancelled = cancelled
        self.deadline = monotonic() + config["task_timeout"]
        self.log = dict(mode=mode, status="failed", events=[], candidates=[],
                        payload="empty", attached=False, observations=[])
        self.step = "self_check"
        self.relative = None

    def guard(self):
        if self.cancelled():
            raise InterruptedError("cancel requested")
        if monotonic() >= self.deadline:
            raise TimeoutError("task timeout")

    def budget(self, duration):
        remaining = self.deadline - monotonic()
        if hasattr(self.io, "scene_remaining"):
            remaining = min(remaining, self.io.scene_remaining())
        if duration >= remaining:
            raise Blocked("planned duration exceeds remaining scene or task time")

    def event(self, name, **data):
        self.log["events"].append(dict(stage=name, **data))

    def observe(self, recheck=False):
        self.step = "recheck" if recheck else "observe"
        for n in range(self.cfg["observations"]):
            self.guard()
            try:
                obj = self.io.observe(self.log["observations"], recheck)
                if recheck:
                    if not same_object(self.obj, obj):
                        raise Blocked("target moved or identity changed")
                    if self.obj.pose[:3, 0] @ obj.pose[:3, 0] < 0:
                        obj.pose[:3, :2] *= -1  # same PCA line, preserve frame handedness
                self.guard()
                self.event(self.step, attempt=n+1, center=obj.pose[:3, 3].tolist())
                return obj
            except ValueError as error:
                self.event(self.step, attempt=n+1, rejection=str(error))
                if n + 1 == self.cfg["observations"]:
                    raise

    def plan(self, q, stage, c, rel, preview=False):
        self.guard()
        goal = poses(c, self.dest, rel, self.cfg)[stage]
        world = self.dest if stage in ("retreat", "standby") else self.obj.pose
        plan = self.io.plan(q, stage, goal, world, rel if stage in HELD else None,
                            c.width, preview=preview)
        self.guard()
        return plan, plan.check(q)

    def choose(self, q):
        self.step = "preview"
        candidates = self.propose(q)
        best = None
        for i, c in enumerate(candidates):
            item = as_candidate(c, self.cfg)
            self.log["candidates"].append(item)
            rel = np.linalg.inv(c.ee) @ self.obj.pose
            travel, gap, start = 0., float("inf"), q.copy()
            seconds = {}
            try:
                for stage in STAGES:
                    plan, cost = self.plan(start, stage, c, rel, preview=True)
                    seconds[stage] = plan.duration
                    self.budget(sum(seconds.values()))
                    travel += cost
                    start = plan.path[-1]
                    if stage in ("pregrasp", "transfer", "standby"):
                        gap = min(gap, plan.clearance)
                score = c.stability + 2.0 * min(gap, 0.06) - 0.018 * travel
                item.update(joint_travel_rad=travel, clearance_m=float(gap), score=float(score))
                if any(seconds.values()):
                    item["planned_arm_seconds"] = seconds
                if best is None or score > best[0]:
                    best = (score, i, c, seconds)
            except ValueError as err:
                item["rejected"] = stage + ": " + str(err)
        if best is None:
            raise Blocked("all candidates failed full-route checks")
        _, i, c, self.durations = best
        self.budget(sum(self.durations.values()))
        self.log["selected"] = i
        self.event("selected", index=i)
        return c

    def propose(self, q):
        if self.cfg.get("generator") == "graspnet":
            return self.io.propose(self.obj)
        return geometry.candidates(self.obj, self.cfg["T_ee_tcp"], self.io.fk(q), self.cfg)

    def relock(self, c):
        # The same physical contact must still be feasible in the new view.
        # Respect the sign of the single-vs-paired finger arrangement.
        ref = c.ee @ self.cfg["T_ee_tcp"]
        matches = []
        for new in self.propose(self.io.state()):
            tcp = new.ee @ self.cfg["T_ee_tcp"]
            delta = np.linalg.inv(ref) @ tcp
            d = np.linalg.norm(delta[:3,3])
            angle = np.arccos(np.clip((np.trace(delta[:3,:3])-1.)/2, -1., 1.))
            if d <= .004 and angle <= .03 and abs(new.width-c.width) <= .002:
                matches.append((d + angle*.05, new))
        if not matches:
            raise Blocked("contact no longer supported after recheck")
        chosen = min(matches, key=lambda m: m[0])[1]
        self.event("relocked", **as_candidate(chosen, self.cfg))
        return chosen

    def check_remaining(self, c, rel):
        """Use the new snapshot to rule out blocked exits before closing the hand."""
        self.step = "recheck_route"
        q = self.io.state()
        elapsed = 0.
        for stage in STAGES[STAGES.index("approach"):]:
            try:
                plan, _ = self.plan(q, stage, c, rel, preview=True)
            except ValueError as exc:
                raise Blocked("updated route blocked at {}: {}".format(stage, exc)) from exc
            q = plan.path[-1]
            self.durations[stage] = plan.duration
            elapsed += plan.duration
            self.budget(elapsed)
        self.event(self.step, planned_arm_seconds=elapsed)

    def verify_placement(self):
        """After the hand clears the view, require a supported object at the drop."""
        self.step = "verify_placement"
        for n in range(self.cfg["observations"]):
            self.guard()
            try:
                seen = self.io.observe(self.log["observations"], False)
                if (np.linalg.norm(seen.pose[:3,3]-self.dest[:3,3]) > .006
                        or np.max(abs(seen.size-self.obj.size)) > .006
                        or seen.symmetric != self.obj.symmetric
                        or (not seen.symmetric and abs(seen.pose[:3,0] @ self.dest[:3,0])
                            < np.cos(np.deg2rad(8)))):
                    raise ValueError("object not verified at destination")
                self.guard()
                self.event(self.step, measured=seen.pose[:3,3].tolist())
                self.log["payload"] = "placement_verified"
                return
            except ValueError as error:
                self.event(self.step, attempt=n+1, rejection=str(error))
                if n+1 == self.cfg["observations"]:
                    raise

    def execute(self, c):
        self.io.start_execution()
        rel = np.linalg.inv(c.ee) @ self.obj.pose
        for stage in STAGES:
            if stage == "standby" and self.mode == "hardware":
                self.verify_placement()
            if stage == "approach":
                self.obj = self.observe(True)
                self.dest = destination(self.obj, self.place, self.cfg["bounds"], self.cfg["table_z"])
                self.io.refresh(self.obj, self.dest)
                c = self.relock(c)
                rel = np.linalg.inv(c.ee) @ self.obj.pose
                self.check_remaining(c, rel)
            self.step = stage
            self.guard()
            q = self.io.state()
            plan, _ = self.plan(q, stage, c, rel)
            self.io.verify(stage, q)
            self.guard()
            # Known lower bound only. Finger action and replanning time may
            # still exceed the deadline, so live monitors remain active.
            self.budget(plan.duration + sum(self.durations[k] for k in STAGES[STAGES.index(stage)+1:]))
            if stage == "close":
                self.log["payload"] = "grip_uncertain"
            if stage == "release":
                actual = geometry.rigid(self.io.fk(q) @ rel)
                if (np.linalg.norm(actual[:2, 3]-self.dest[:2, 3]) > .004
                        or not -0.0001 <= actual[2, 3]-self.dest[2, 3] <= .004
                        or actual[2, 2] < np.cos(np.deg2rad(1.0))
                        or (not self.obj.symmetric and abs(actual[:3, 0] @ self.dest[:3, 0])
                            < np.cos(np.deg2rad(8)))):
                    raise Blocked("release pose outside support tolerance")
                self.log["payload"] = "release_uncertain"
            # The executor raises on cancellation, stale feedback, timeout or failed motion.
            self.guard()
            feedback = self.io.perform(stage, plan)
            outcome = dict(feedback=feedback, joint_samples=len(plan.path),
                           clearance_m=float(plan.clearance))
            if plan.detour is not None:
                outcome["detour"] = plan.detour
            self.event(stage, **outcome)
            if stage == "close":
                if feedback != "grip_confirmed":
                    raise Blocked("grasp not confirmed; no lift")
                self.log["payload"] = "held"
                self.step = "attach"
                rel = np.linalg.inv(self.io.fk(self.io.state())) @ self.obj.pose
                self.relative = rel
                self.io.attach(rel)
                self.log["attached"] = True
                self.event("attach", ee_T_object=rel.tolist())
            elif stage == "release":
                if feedback != "open_confirmed":
                    raise Blocked("release not confirmed; no retreat")
                self.log["payload"] = "released"
                self.step = "detach"
                placed = actual.copy()
                placed[2, 3] = self.dest[2, 3]
                self.io.detach(placed)
                self.log["attached"] = False
                self.event("detach", world_T_object=placed.tolist())
                self.dest = placed
            elif stage == "open" and feedback != "open_confirmed":
                raise Blocked("opening not confirmed")
            elif stage != "open" and feedback != "arrived":
                raise Blocked("missing motion confirmation")
            self.guard()

    def run(self):
        try:
            self.guard()
            self.io.self_check(self.guard)
            self.event("self_check")
            self.obj = self.observe()
            self.step = "check_place"
            self.dest = destination(self.obj, self.place, self.cfg["bounds"], self.cfg["table_z"])
            self.io.prepare(self.obj, self.dest)
            self.event("check_place", bottom_center=list(self.place))
            c = self.choose(self.io.state())
            self.guard()
            if self.mode == "plan":
                self.log["status"] = "planned"
            elif self.mode in ("simulate", "hardware"):
                self.execute(c)
                self.log["status"] = "simulated" if self.mode == "simulate" else "completed"
            else:
                raise Blocked("unsupported execution mode")
        except (Exception, KeyboardInterrupt) as err:
            self.log.update(failed_at=self.step, error=str(err) or type(err).__name__)
            try:
                self.io.halt()
            except Exception as stop_error:
                self.log["stop_error"] = str(stop_error)
            if self.log["payload"] in ("held", "grip_uncertain", "release_uncertain"):
                self.log["recovery"] = "Stop, maintain grip if held, inspect payload and scene in place"
            if self.step in ("attach", "detach", "verify_placement") or self.log["payload"] in (
                    "release_uncertain", "grip_uncertain"):
                self.log["scene_requires_inspection"] = True
        return self.log

