"""Ablate the selected GraspNet proposal in a local box-transfer recording."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robocup_grasp.box_transfer import BoxCell, BoxFit
from robocup_grasp.offline import fixture_config
from robocup_grasp.task import STAGES, Task


def contact(report):
    return next(event for event in report["events"] if event["stage"] == "relocked")


def check(report, arrays, network):
    """Keep the fitted geometry and destination fixed while changing the proposals."""
    trial = report["simulation"]
    if trial["status"] != "simulated" or trial["payload"] != "released":
        raise ValueError("a completed simulated box transfer is required")
    np.testing.assert_array_equal(arrays["decoded"][arrays["score_indices"]], arrays["roi_score"])
    fit = BoxFit(arrays["virtual_T_camera"], arrays["virtual_T_object"],
                 np.asarray(trial["registration"]["size_m"]), arrays["top_mask"],
                 arrays["virtual_top_m"], trial["registration"])
    rows = arrays["top_face_rows"]
    chosen = contact(trial)
    index = chosen["proposal_index"]
    row = rows[index]
    matches = np.flatnonzero(np.all(arrays["decoded"] == row, axis=1))
    if len(matches) != 1 or matches[0] not in arrays["score_indices"]:
        raise ValueError("selected contact cannot be traced to one scored GraspNet prediction")
    np.testing.assert_allclose(chosen["stability"], np.clip(row[0], 0., 1.))

    def replay(seeds):
        cfg = fixture_config()
        cfg.update(generator="graspnet", graspnet=network)
        cell = BoxCell(cfg, fit, seeds)
        outcome = Task(cell, cfg, trial["destination_m"], "simulate").run()
        return outcome, cell.paths

    repeated, paths = replay(rows)
    if repeated["status"] != "simulated" or list(paths) != list(STAGES):
        raise AssertionError("unchanged proposals did not reproduce the transfer")
    for stage in STAGES:
        np.testing.assert_allclose(paths[stage], arrays["joint_"+stage], rtol=0., atol=1e-6)
    result = dict(decoded_index=int(matches[0]), top_face_index=int(index),
                  replayed_stages=len(paths))
    alternate, changed = replay(np.delete(rows, index, axis=0))
    result["without_selected"] = alternate["status"]
    if alternate["status"] == "simulated":
        delta = np.linalg.inv(chosen["ee"]) @ contact(alternate)["ee"]
        translation = np.linalg.norm(delta[:3, 3])*1000
        angle = np.degrees(np.arccos(np.clip((np.trace(delta[:3, :3])-1)/2, -1, 1)))
        if translation < .001 and angle < .001:
            raise AssertionError("removing the selected proposal left the grasp unchanged")
        result.update(contact_shift_mm=float(translation), contact_turn_deg=float(angle))
    elif changed or alternate["failed_at"] != "preview":
        raise AssertionError("unexpected failure after removing the selected proposal")
    empty, stopped = replay(rows[:0])
    if stopped or empty["status"] != "failed" or "no GraspNet proposal" not in empty["error"]:
        raise AssertionError("empty network proposals must stop the arm before motion")
    result.update(without_any=empty["status"], empty_motion_stages=len(stopped))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/box.json"))
    parser.add_argument("--rows", type=Path, default=Path("runs/box.npz"))
    parser.add_argument("--config", type=Path, default=Path("config/arm.example.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with np.load(args.rows, allow_pickle=False) as saved:
        output = check(json.loads(args.report.read_text(encoding="utf-8")), saved, config["graspnet"])
    print(json.dumps(output, indent=2, allow_nan=False))
