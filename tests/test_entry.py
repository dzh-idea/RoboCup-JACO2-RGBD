"""Public entry and launch boundaries. No ROS master, drivers, or external models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]


class EntryTests(unittest.TestCase):
    def test_virtual_boxes_cannot_be_sent_to_a_real_backend(self):
        from contextlib import redirect_stderr
        import io
        from robocup_grasp.cli import parse
        wall = ["--obstacle", ".38", ".11", ".085", ".2", ".026", ".17"]
        real = ["--config", "arm.local.yaml", "--target", "box", "--place", ".4", ".2", "0"]
        with redirect_stderr(io.StringIO()):
            for args in (["--mode", "plan"] + real + wall,
                         ["--mode", "hardware", "--enable-real-motion"] + real + wall,
                         ["--sample", "frame.npz"] + real + wall,
                         wall[:-1] + ["nan"], wall[:-1] + ["0"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    parse(args)

    def test_existing_inputs_and_evidence_are_never_truncated(self):
        from contextlib import redirect_stderr
        import io
        from robocup_grasp.cli import parse
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            path = Path(tmp) / "sample.npz"
            path.write_bytes(b"keep this capture")
            with self.assertRaises(SystemExit):
                parse(["--out", str(path)])
            report = path.with_suffix(".json")
            with self.assertRaises(SystemExit):
                parse(["--mode", "simulate", "--out", str(report)])
            report.write_bytes(b"original")
            with self.assertRaises(SystemExit):
                parse(["--out", str(report)])
            self.assertEqual(path.read_bytes(), b"keep this capture")
            self.assertEqual(report.read_bytes(), b"original")

    def test_only_arm_includes_and_planning_guards(self):
        for filename in (ROOT / "launch").glob("*.launch"):
            doc = ET.parse(filename)
            for inc in doc.findall(".//include"):
                self.assertRegex(inc.get("file"), r"^\$\(find (robocup_grasp|j2s7s300_moveit_config)\)/launch/")
            if filename.name == "hardware_moveit.launch":
                self.assertEqual(doc.find("arg[@name='start_controllers']").get("default"), "false")
                self.assertFalse(doc.findall("./node"))
                group = doc.find("group")
                self.assertEqual(group.get("if"), "$(arg start_controllers)")
                self.assertEqual({n.get("type") for n in group.findall("node")},
                                 {"joint_trajectory_action_server", "gripper_command_action_server"})
            else:
                self.assertTrue(all(n.get("type") in {
                    "scene_octomap", "plan_stage", "joint_state_publisher", "robot_state_publisher"}
                    for n in doc.findall(".//node")))
                if filename.name != "arm_scene.launch":
                    flag = doc.find(".//arg[@name='allow_trajectory_execution']")
                    self.assertEqual(flag.get("value"), "false")

    def test_example_fails_before_ros_or_detection(self):
        result = subprocess.run(
            [sys.executable, "-B", "scripts/arm_task.py", "--mode", "plan", "--target", "bottle",
             "--place", ".37", ".22", "0", "--config", "config/arm.example.yaml"],
            cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"), capture_output=True,
            timeout=30, encoding="utf-8")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("T_ee_tcp", json.loads(result.stdout)["error"])

    def test_synthetic_invocation_cannot_accept_a_recorded_target(self):
        from robocup_grasp.cli import parse
        from contextlib import redirect_stderr
        import io
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse(["--mode", "simulate", "--generator", "graspnet", "--config",
                       "config/arm.example.yaml", "--target", "bottle"])

