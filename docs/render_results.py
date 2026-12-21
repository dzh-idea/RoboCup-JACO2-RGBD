"""Plot one tagged MuJoCo run and the independent standalone OctoMap probe."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.simulator import Simulator
from robocup_grasp.task import STAGES

INK, MUTED = "#173142", "#435f70"
TEAL, BLUE, ORANGE, VIOLET = "#00766d", "#3764bc", "#b54b22", "#845599"


def hand_positions(folder):
    report = json.loads((folder / "tagged.json").read_text(encoding="utf-8"))
    view = report["observations"][0]
    yaw = np.rad2deg(np.arctan2(*view["axis"][1::-1]))
    if (report["status"] != "simulated" or report["generator"] != "geometry"
            or "apriltag" not in view or abs(yaw % 180 - 45) > 1):
        raise ValueError("expected the 45 degree tagged geometry example")
    sim = Simulator(SimpleNamespace(size=np.array(view["size"])), 0.)
    with np.load(folder / "tagged.npz", allow_pickle=False) as data:
        if tuple(data.files) != STAGES:
            raise ValueError("expected all ten stages")
        for left, right in zip(STAGES, STAGES[1:]):
            np.testing.assert_allclose(data[left][-1], data[right][0], atol=1e-6)
        paths = {stage: np.array([sim.fk(q)[1:3, 3] * 1000 for q in data[stage]])
                 for stage in STAGES}
        close = report["candidates"][report["selected"]]["ee"]
        np.testing.assert_allclose(sim.fk(data["close"][-1]), close, atol=2e-4)
        return paths


def route(path):
    with path.open(encoding="utf-8") as stream:
        pts = np.array([[float(r[k]) for k in ("x_m", "y_m", "z_m")]
                        for r in csv.DictReader(stream)]) * 1000
    if len(pts) < 2 or not np.isfinite(pts).all() or not np.allclose(pts[:, 2], 150):
        raise ValueError("expected a finite probe path at z = 150 mm")
    return pts[:, :2]


def render(folder):
    hand = hand_positions(folder)
    clear = route(folder / "scan_baseline.csv")
    detour = route(folder / "scan_detour.csv")
    np.testing.assert_allclose(clear[[0, -1]], detour[[0, -1]])
    if np.abs(detour[:, 1]).max() <= 55:
        raise ValueError("missing detour")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="530" '
           'viewBox="0 0 1240 530" font-family="Arial, sans-serif">',
           '<title>Two independent simulations with distances in millimeters</title>',
           '<desc>Hand motion in a MuJoCo pick and place, and tool center paths '
           'before and after an obstacle is inserted in a separate OctoMap test.</desc>',
           '<rect width="1240" height="530" fill="#f8fbfd"/>',
           '<path d="M620 26 V504" stroke="#c9d7df" stroke-width="2"/>']

    def text(x, y, label, size=18, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(path, color, width=4, dash="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in path)
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" '
                   f'stroke-linecap="round" stroke-linejoin="round" fill="none" '
                   f'stroke-dasharray="{dash}"/>')

    def dot(point):
        x, y = point
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{INK}" '
                   'stroke="#ffffff" stroke-width="2"/>')

    def axes(left, xlim, ylim, xticks, yticks, horizontal, vertical):
        def pixel(x, y):
            return (left + 476 * (x - xlim[0]) / (xlim[1] - xlim[0]),
                    415 - 260 * (y - ylim[0]) / (ylim[1] - ylim[0]))
        text(left, 137, vertical, 17, MUTED)
        for t in xticks:
            x, y = pixel(t, ylim[0])
            line([(x, y), (x, 155)], "#d5e0e7", 1)
            text(x, y + 25, t, 16, MUTED, "middle")
        for t in yticks:
            x, y = pixel(xlim[0], t)
            line([(x, y), (x + 476, y)], "#d5e0e7", 1)
            text(x - 12, y + 5, t, 16, MUTED, "end")
        line([(left, 155), (left, 415), (left+476, 415)], "#839bac", 1.5)
        text(left+238, 469, horizontal, 18, MUTED, "middle")
        return pixel

    text(37, 42, "Pick and place", 28, INK, bold=True)
    text(37, 74, "MuJoCo   /   45° tagged box   /   hand frame", 19, MUTED)
    text(657, 42, "A new obstacle on the route", 28, INK, bold=True)
    text(657, 74, "OctoMap   /   5 mm voxels   /   tool center at z = 150 mm", 19, MUTED)
    a = axes(86, (-250, 250), (0, 560), range(-200, 201, 100), range(0, 501, 100),
             "Lateral position, y (mm)", "Height, z (mm)")
    b = axes(706, (-200, 200), (-120, 120), range(-180, 181, 60), range(-100, 101, 50),
             "Forward position, x (mm)", "Lateral position, y (mm)")

    for stages, color, dash in [
            (("pregrasp", "approach"), BLUE, "none"),
            (("retreat", "standby"), VIOLET, "8 7"),
            (("lift", "transfer", "descend"), TEAL, "none")]:
        line([a(*yz) for stage in stages for yz in hand[stage]], color, 4, dash)
    for key, label, dx, dy in [
            ("open", "Home", 8, 29), ("close", "Grip", -12, 5), ("release", "Release", -12, 5)]:
        point = a(*hand[key][-1])
        dot(point)
        text(point[0] + dx, point[1] + dy, label, 17, INK, "end" if dx < 0 else "start", True)

    # Nominal raised rectangle in tests/octomap_probe.cpp. Paths are tool centres.
    x0, y0 = b(-35, 55)
    x1, y1 = b(35, -55)
    svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
               'fill="#fbe2d4" stroke="#c47d57" stroke-width="1.5"/>')
    text(*b(0, 18), "Block", 17, "#773915", "middle", True)
    line([b(*xy) for xy in clear], ORANGE, 4, "9 7")
    line([b(*xy) for xy in detour], TEAL)
    for xy, title in zip(clear[[0, -1]], ("Start", "Goal")):
        x, y = b(*xy)
        dot((x, y))
        text(x, y-15, title, 17, INK, "middle", True)
    offset = detour[np.argmax(np.abs(detour[:, 1])), 1]
    text(*b(0, offset + np.sign(offset)*23), f"{abs(offset):.0f} mm offset", 17, TEAL, "middle", True)
    for x, label, color, dash in [
            (64, "Approach", BLUE, "none"), (243, "Carry", TEAL, "none"),
            (391, "Return", VIOLET, "8 7"), (723, "Original route", ORANGE, "9 7"),
            (974, "Detour", TEAL, "none")]:
        line([(x, 499), (x+40, 499)], color, 4, dash)
        text(x+51, 505, label, 18)
    return "\n".join(svg + ["</svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/paths.svg"))
    args = parser.parse_args()
    if args.out.suffix.lower() != ".svg":
        parser.error("choose a new .svg output")
    figure = render(args.runs)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(figure + "\n")
