"""Measure signed tip clearance along a 14 mrad joint interval in MuJoCo."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp import geometry
from robocup_grasp.simulator import ObstacleCollision, Simulator

INK, MUTED, TEAL, RUST = "#173142", "#435f70", "#00766d", "#b54b22"


def measure():
    obj = geometry.estimate(**geometry.synthetic_scene(), config=geometry.offline_config())
    obstacle = ((.26201064, -.15528251, .51936603), (.001, .001, .001))
    sim = Simulator(obj, 0., [obstacle])
    start, end = sim.initial.copy(), sim.initial
    start[0] += .014
    values = []
    for q in np.linspace(start, end, 101):
        try:
            sim.check_empty([q], obj.pose)
        except ObstacleCollision:
            pass  # Read signed contact distances even on a rejected state.
        contacts = [c.dist for c in sim.data.contact
                    if {sim.names[i] for i in c.geom} == {"tip1", "obstacle_0"}]
        values.append(1000*min(contacts))
    if not min(values[0], values[-1]) > 0 > values[50]:
        raise RuntimeError("expected two clear endpoints and a colliding midpoint")
    return values


def render(values):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="420" '
           'viewBox="0 0 1070 420" font-family="Arial, sans-serif">',
           '<title>Simulated fingertip clearance between two arm waypoints</title>',
           '<rect width="1070" height="420" rx="16" fill="#f5f9fb"/>']

    def text(x, y, label, color=MUTED, size=17, anchor="start", weight=400):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{label}</text>')

    def y(mm):
        return 185-775*mm

    text(34, 41, "A fingertip can graze an obstacle between two clear waypoints", INK, 26, weight=700)
    text(34, 72, "MuJoCo   /   Joint 1 returns 14 mrad toward home   /   Signed distance to a 1 mm obstacle")
    svg.append('<rect x="108" y="185" width="910" height="155" fill="#ffede4"/>')
    for mm in (.1, .05, 0., -.05, -.1, -.15, -.2):
        color = "#9fb4bf" if mm == 0 else "#d7e3e8"
        svg.append(f'<path d="M108 {y(mm):.1f}h910" stroke="{color}" stroke-width="1.3"/>')
        text(94, y(mm)+5, f"{mm:.2f}", anchor="end", size=15)
    text(94, 93, "mm", size=14, anchor="end")
    for tick in (0, 25, 50, 75, 100):
        text(108+9.1*tick, 375, f"{tick}%", anchor="middle", size=16)
    text(563, 403, "Progress along the joint interval", anchor="middle")
    path = " ".join(f"{108+i*9.1:.2f},{y(v):.2f}" for i, v in enumerate(values))
    svg.append(f'<polyline points="{path}" fill="none" stroke="{INK}" stroke-width="4"/>')
    for i, anchor in ((0, "start"), (50, "middle"), (100, "end")):
        x, height = 108+i*9.1, y(values[i])
        color = TEAL if values[i] > 0 else RUST
        svg.append(f'<circle cx="{x}" cy="{height:.2f}" r="7" fill="{color}" stroke="white" stroke-width="2"/>')
        text(x, height-16, f"{values[i]:+.3f} mm", color, 18, anchor, 700)
    text(126, 284, "Penetration", RUST, 16, weight=700)
    return "\n".join(svg+["</svg>", ""])


if __name__ == "__main__":
    values = measure()
    target = Path("runs/clearance.svg")
    target.parent.mkdir(exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render(values))
    print("Tip distances at start, midpoint and end (mm)", values[0], values[50], values[-1])
