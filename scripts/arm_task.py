#!/usr/bin/env python3
"""Run from checkout or through catkin's installed script."""
import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "src"
if (src / "robocup_grasp").is_dir():
    sys.path.insert(0, str(src))

if __name__ == "__main__":
    from robocup_grasp.cli import main
    sys.exit(main())

