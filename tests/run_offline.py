"""Run the Python suite and check the public demo in a clean output directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robocup_grasp.task import STAGES


def check_demo():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "tagged.json"
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/arm_task.py"), "--mode", "simulate",
             "--detector", "apriltag", "--angle", "45", "--out", str(output)],
            cwd=folder, env=dict(os.environ, PYTHONUTF8="1"), capture_output=True,
            encoding="utf-8", timeout=120)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        report = json.loads(output.read_text(encoding="utf-8"))
        if report != json.loads(result.stdout):
            raise ValueError("saved report differs from standard output")
        completed = tuple(e["stage"] for e in report["events"] if "feedback" in e)
        if (report["status"] != "simulated" or report["payload"] != "released"
                or report["attached"] or completed != STAGES):
            raise ValueError("incomplete simulated pick and place")
        if not ElementTree.parse(output.with_suffix(".svg")).getroot().tag.endswith("}svg"):
            raise ValueError("invalid SVG report")
        with np.load(output.with_suffix(".npz"), allow_pickle=False) as paths:
            if tuple(paths.files) != STAGES:
                raise ValueError("missing joint paths")
            for stage in STAGES:
                path = paths[stage]
                if (path.ndim != 2 or path.shape[1] != 7 or not len(path)
                        or not np.isfinite(path).all()):
                    raise ValueError("invalid joint samples at " + stage)
            for left, right in zip(STAGES, STAGES[1:] + STAGES[:1]):
                np.testing.assert_allclose(paths[left][-1], paths[right][0], atol=1e-6, rtol=0)
        print("Verified the simulated round trip, stage feedback, SVG and seven-axis paths.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="fail if any test is skipped")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun:
        return 1
    if result.skipped and args.require_all:
        print("Install the full CPU inference dependencies to run all tests.", file=sys.stderr)
        return 1
    check_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
