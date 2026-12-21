"""Render the table-height obstacle example from its JSON and joint archive."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.offline import fixture_config
from robocup_grasp.simulator import Simulator, _PAD
from robocup_grasp.task import STAGES, HELD, above


INK, SLATE, GREEN, AMBER = "#102d48", "#466378", "#008076", "#f39222"
W, H = 568, 420


@lru_cache(None)
def font(pt, bold):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold
                   else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, pt)
        except OSError:
            continue
    return ImageFont.load_default(size=pt)


def wall_example(report):
    r = json.loads(report.read_text(encoding="utf-8"))
    e = {ev["stage"]: ev for ev in r["events"]}
    if (r["status"] != "simulated" or "detour" not in e["transfer"]
            or "apriltag" not in r["observations"][0] or len(r["virtual_obstacles"]) != 1):
        raise ValueError("expected the tagged simulation with one wall and a detour")
    box = r["virtual_obstacles"][0]
    wall = np.array([box["centre_m"], box["size_m"]])
    obj = SimpleNamespace(size=np.array(r["observations"][0]["size"]))
    sim = Simulator(obj, 0, [wall])
    with np.load(report.with_suffix(".npz"), allow_pickle=False) as data:
        if tuple(data.files) != STAGES:
            raise ValueError("expected a full ten-stage path")
        paths = {stage: data[stage] for stage in STAGES}
    if any(e[s]["joint_samples"] != len(paths[s]) for s in STAGES):
        raise ValueError("joint archive does not match the report")
    rel = np.array(e["attach"]["ee_T_object"])
    initial = sim.fk(paths["close"][-1]) @ rel
    final = np.array(e["detach"]["world_T_object"])
    cfg = fixture_config()
    release = above(final, cfg["release_gap"])
    if not np.allclose(sim.fk(paths["release"][-1]) @ rel, release, atol=1e-5):
        raise ValueError("detached object pose does not match forward kinematics")
    opened = np.full(3, cfg["max_width"] / 2 + _PAD)
    closed = np.full(3, e["relocked"]["width"] / 2 + _PAD)
    # Re-run contact checks on the sampled states used to draw the animation.
    samples, trace = [], []
    for stage, count in zip(STAGES, [1, 16, 7, 5, 9, 24, 9, 5, 7, 17]):
        points = paths[stage]
        if stage in ("close", "release"):
            points = np.repeat(points, 45, axis=0)
            grips = np.linspace(opened, closed, 45)
            if stage == "release":
                grips = grips[::-1]
        else:
            grips = [closed if stage in HELD else opened] * len(points)
        selected = set(np.linspace(0, len(points) - 1, count).round().astype(int))
        for i, (q, pads) in enumerate(zip(points, grips)):
            pose = initial if stage not in ("retreat", "standby") else final
            if stage in HELD:
                pose = sim.fk(q) @ rel
            yz = (pose[1, 3], pose[2, 3] - abs(pose[2, :3]) @ sim.half)
            if stage in HELD or stage == "retreat" and i == 0:
                trace.append(yz)
            if i in selected:
                samples.append((stage, q, pads, pose, yz))
    return sim, e["transfer"], wall * 1000, np.array(trace) * 1000, samples


def style(m, names):
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    m.vis.headlight.ambient[:] = .80
    m.vis.headlight.diffuse[:] = .65
    for i, name in enumerate(names):
        rgb = (.07, .19, .33)
        if name == "table":
            rgb = (.85, .88, .92)
        elif name.startswith("obstacle"):
            rgb = (.35, .46, .58)
        elif name == "target":
            rgb = (1., .48, .06)
        elif name.startswith("tip"):
            rgb = (0., .63, .56)
        elif name in ("arm1", "arm3", "arm5", "arm7"):
            rgb = (.12, .27, .44)
        m.geom_rgba[i] = (*rgb, 1.)


def guides(scene, sim):
    """Render the table grid and three wrist-to-pad guides outside the collision model."""
    axis = sim.data.body("hand").xmat.reshape(3, 3)[:, 2]
    wrist = sim.data.body("hand").xpos - .078 * axis
    for i in range(1, 4):
        pad = sim.data.body("pad%d" % i).xpos - .042 * axis
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.array([0., .48, .50, 1.], np.float32))
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, .005, wrist, pad)
        scene.ngeom += 1
    for a in np.arange(-.5, 1.01, .1):
        for start, end in [((a, -.5, .0001), (a, 1., .0001)),
                           ((-.5, a, .0001), (1., a, .0001))]:
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array([.78, .84, .9, .56], np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_LINE, 1, np.array(start), np.array(end))
            scene.ngeom += 1


def annotate(rgb, stage, yz, trace, wall, transfer):
    im = Image.new("RGB", (1000, 536), "white")
    im.paste(Image.fromarray(rgb), (0, 66))
    d = ImageDraw.Draw(im)

    def label(x, y, text, size=16, color=INK, bold=False):
        d.text((x, y), text, fill=color, font=font(size, bold), anchor="lm")

    d.rectangle((0, 0, 1000, 65), fill=INK)
    label(24, 32, "JACO2   /   Pick and place", 26, "white", True)
    label(600, 33, "MUJOCO    /    KINEMATIC SIMULATION", 17, "#97e2d7", True)
    step = STAGES.index(stage)
    label(22, 97, f"{step+1:02d}   {stage.capitalize()}", 21, INK, True)
    label(600, 103, "Payload height", 25, INK, True)
    label(600, 134, "Lower face above the table (mm)", 16, SLATE)

    def xy(y, z):
        return 653 + 1.28*y, 350 - .89*z

    for z in (0, 50, 100, 150, 200):
        d.line([xy(-5, z), xy(232, z)], fill="#dae3e9")
        label(600, xy(0, z)[1], str(z), 14, SLATE)
    y0, width = wall[:, 1]
    top = transfer["detour"]["obstacle_top_m"] * 1000
    d.rectangle([xy(y0 - width/2, top), xy(y0 + width/2, 0)], fill="#7391af")
    d.line([xy(*p) for p in trace], fill=GREEN, width=4, joint="curve")
    x, y = xy(*np.multiply(yz, 1000))
    d.ellipse((x-8, y-8, x+8, y+8), fill=AMBER, outline=INK, width=2)
    label(636, 374, "Pick", 15, SLATE)
    label(745, 374, f"{top:.0f} mm wall", 15, SLATE)
    label(914, 374, "Place", 15, SLATE)
    label(600, 419, "Extra lift", 16, SLATE)
    label(788, 419, "Transfer samples", 16, SLATE)
    label(600, 451, f"{transfer['detour']['rise_m']*1000:.0f} mm", 26, GREEN, True)
    label(788, 451, str(transfer["joint_samples"]), 26, GREEN, True)
    for i in range(10):
        d.rectangle((i*100, 486, 97 + i*100, 490), fill=GREEN if i <= step else "#dbe5ee")
    label(22, 512, "Sampled joint path   /   Playback speed varies", 15, SLATE)
    label(600, 512, "Horizontal axis follows the table Y coordinate", 15, SLATE)
    return im.quantize(colors=192, dither=Image.Dither.NONE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sim, transfer, wall, trace, samples = wall_example(args.report)
    style(sim.model, sim.names)
    camera = mj.MjvCamera()
    camera.lookat[:] = (.22, .10, .29)
    camera.distance, camera.elevation, camera.azimuth = 1.24, -28., 160.
    frames = []
    with mj.Renderer(sim.model, height=H, width=W) as renderer:
        for stage, q, pads, pose, yz in samples:
            sim._check(q, pads, pose, stage in HELD or stage == "close",
                       stage in ("lift", "transfer", "descend"))
            renderer.update_scene(sim.data, camera=camera)
            guides(renderer.scene, sim)
            frames.append(annotate(renderer.render(), stage, yz, trace, wall, transfer))
    duration = [80] * len(frames)
    duration[0] = duration[-1] = 560
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   loop=0, duration=duration, optimize=True)


if __name__ == "__main__":
    main()
