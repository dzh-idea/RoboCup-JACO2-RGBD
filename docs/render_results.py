"""Render the README comparison from saved numeric results using the standard library."""
import csv
import json
from math import atan2, degrees
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def points(name):
    with (ROOT / name).open(encoding="utf-8") as src:
        return [(float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(src)]


def run():
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="344"
        viewBox="0 0 1060 344" font-family="Arial, sans-serif" fill="#14334a">
      <title>Grasp axes from the two GraspNet simulations and paths from the separate OctoMap test</title>
      <rect width="1060" height="344" fill="#f5f8fa"/>
      <path d="M501 28 V316" stroke="#c6d2db"/>
      <g font-size="16" font-weight="bold" letter-spacing="1.6" fill="#00756c">
        <text x="36" y="45">01  /  GRASPNET + MUJOCO</text>
        <text x="539" y="45">02  /  OCTOMAP</text>
      </g>
      <g font-size="21" font-weight="bold">
        <text x="36" y="79">Selected closing axis</text>
        <text x="539" y="79">Same endpoints, new obstacle</text>
      </g>''']
    for i, name in enumerate(("gn0", "gn45")):
        data = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
        obs = data["observations"][0]
        axis = obs["axis"]
        closing = data["candidates"][data["selected"]]["closing_axis"]
        w, h = [v*1510 for v in obs["size"][:2]]
        yaw = degrees(atan2(axis[1], axis[0]))
        angle = degrees(atan2(closing[1], closing[0]))
        svg.append(f'''<g transform="translate({137+i*217},190)">
          <g transform="rotate({-yaw:.3f})">
            <rect x="{-w/2}" y="{-h/2}" width="{w}" height="{h}" rx="3"
                  stroke="#447392" stroke-width="2" fill="#d9e8f0"/>
            <path d="M-78 0 H78" stroke-dasharray="5 5" stroke="#447392" stroke-width="2"/>
          </g>
          <g transform="rotate({-angle:.3f})" fill="#00756c">
            <path d="M-64 -2 H51 V-8 L68 0 L51 8 V2 H-64 Z"/>
            <circle r="5"/>
          </g>
          <text y="112" font-size="17" text-anchor="middle">{yaw:.0f}° yaw · {obs["graspnet"]["three_pad"]} poses</text>
        </g>''')
    base, route = points("scan_baseline.csv"), points("scan_detour.csv")
    assert base[0] == route[0] and base[-1] == route[-1]
    def polyline(path):
        return " ".join(f"{780+x*1130:.2f},{180-y*1130:.2f}" for x, y in path)

    # Block footprint in tests/octomap_probe.cpp. Paths refer to tool centre.
    svg.append(f'''<rect x="740.45" y="117.85" width="79.1" height="124.3"
         fill="#f8dfce" stroke="#b14f2b" stroke-width="2"/>
      <g fill="none" stroke-width="4" stroke-linejoin="round">
        <polyline points="{polyline(base)}" stroke="#b14f2b" stroke-dasharray="8 6"/>
        <polyline points="{polyline(route)}" stroke="#00756c"/>
      </g>
      <path d="M772 172 l16 16 m0 -16 l-16 16" stroke="#a33f17" stroke-width="4"/>
      <circle cx="576.6" cy="180" r="6"/><circle cx="983.4" cy="180" r="6"/>
      <g font-size="16" text-anchor="middle">
        <text x="576.6" y="155">Start</text><text x="983.4" y="155">Goal</text>
        <text x="780" y="302" fill="#00756c">Detour · {abs(min(y for _,y in route))*1000:.0f} mm offset</text>
      </g></svg>''')
    (ROOT / "comparison.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    run()

