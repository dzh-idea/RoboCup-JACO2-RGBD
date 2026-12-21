"""Fusion contracts only. For actual inference see scripts/detect_image.py."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from robocup_grasp.detection import ALIASES, Detector, associate


def row(x=0, label="bottle", score=.55):
    return dict(box=[x, 0, x+20, 50], label=label, score=score)


def joint(ys, ds, selector=None, known=True):
    return associate("joint", "bottle", known, ys, ds, .5, selector)


class DetectionTests(unittest.TestCase):
    def test_loader_lists_missing_files_and_rejects_unverified_weights(self):
        with tempfile.TemporaryDirectory() as location:
            model = Path(location) / "yolov8s.pt"
            with self.assertRaisesRegex(FileNotFoundError, "yolov8s.pt.*model.safetensors"):
                Detector("joint", dict(yolo_weights=model, dino_model=location))
            model.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                Detector("yolo", dict(yolo_weights=model))

    def test_unmatched_and_conflicting(self):
        self.assertEqual(joint([], [row()])[1], "single_hit_known_class")
        self.assertEqual(joint([row(35)], [row()])[1], "unmatched_or_ambiguous_boxes")
        self.assertEqual(joint([row(label="cup")], [row()])[1], "class_conflict")
        self.assertEqual(joint([row(label="cup")], [row()], known=False)[1],
                         "class_conflict")
        self.assertEqual(joint([], [row()], known=False)[1], "open_vocabulary_dino/unique")
        self.assertEqual(joint([], [row(label="cap")], known=False)[1], "target_not_found")
        self.assertEqual(joint([], [])[1], "target_not_found")

    def test_one_to_one_and_explicit_selection(self):
        objects = [row(), row(40)]
        self.assertEqual(joint(objects, objects)[1], "ambiguous_target")
        self.assertEqual(joint(objects, objects[::-1], "rightmost")[0]["box"][0], 40)
        self.assertEqual(joint(objects, objects, "8,2")[0]["box"][0], 0)
        self.assertEqual(joint(objects, objects, "30,2")[1], "selector_missed")
        self.assertEqual(joint(objects, [row()], "leftmost")[1], "count_conflict")
        self.assertIsNone(joint([row(), row(8)], [row(3), row(5)], "leftmost")[0])
        self.assertIsNone(joint([row(), row(8)], [row(), row(8)], "10,8")[0])
        self.assertEqual(joint([row(), row(10)], [row(4), row(10)])[1],
                         "unmatched_or_ambiguous_boxes")

    def test_per_network_dedup_equal_fusion(self):
        result, reason = joint([row(0, score=.5), row(1, score=.6)], [row(3, score=.99)])
        self.assertEqual(result["scores"], {"yolo": .6, "dino": .99})
        self.assertEqual(result["box"], [2, 0, 22, 50])
        self.assertEqual(reason, "dual_agreement/unique")

    def test_single_mode(self):
        self.assertEqual(associate("yolo", "bottle", True, [row()], [], .5)[1],
                         "yolo/unique")
        self.assertEqual(associate("dino", "bottle", False, [], [row()], .5)[1],
                         "dino/unique")
        self.assertEqual(associate("yolo", "bottle", True, [row(), row(label="cup")],
                                   [], .5, "leftmost")[1], "class_conflict")

    def test_alias_cycles_and_numeric_limits(self):
        with self.assertRaisesRegex(ValueError, "canonical"):
            Detector("joint", {"aliases": {"bottle": "water bottle"}})
        for value in (float("nan"), float("inf"), -1, 0, 2):
            with self.assertRaisesRegex(ValueError, "threshold"):
                Detector("joint", dict(match_iou=value))

    def test_frame_thresholds_and_aliases_without_inference(self):
        detector = object.__new__(Detector)
        detector.aliases, detector.mode = ALIASES, "joint"
        detector.yolo, detector.dino, detector.vocab = object(), object(), {"bottle"}
        detector.limits = dict(yolo_conf=.6, dino_conf=.3, text_conf=.25, match_iou=.5)
        detector._infer_yolo = Mock(return_value=[
            ("bottle", .5, [0, 0, 7, 7]), ("bottle", .65, [4, 1, 15, 13])])
        detector._infer_dino = Mock(return_value=[("water bottle", .4, [4, 1, 10, 9])])
        rgb = np.zeros((9, 10, 3), dtype=np.uint8)
        out = detector.detect(rgb, 12.7, " 水瓶 ")
        self.assertIs(detector._infer_dino.call_args.args[0], detector._infer_yolo.call_args.args[0])
        self.assertEqual(detector._infer_dino.call_args.args[1], "bottle.")
        self.assertEqual(len(out["yolo"]), 1)
        self.assertEqual(out["selected"]["box"], [4, 1, 10, 9])
        self.assertEqual(out["yolo"][0]["stamp"], out["dino"][0]["stamp"])
        self.assertEqual(out["selected"]["stamp"], 12.7)
        json.dumps(out, allow_nan=False)
        with self.assertRaises(ValueError):
            detector.detect(rgb, float("nan"), "水瓶")
        with self.assertRaises(ValueError):
            detector.detect(rgb.astype(float), 1, "水瓶")
        with self.assertRaises(ValueError):
            detector.detect(rgb, 1, "bottle. cup")
        detector._infer_dino.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            detector.detect(rgb, 1, "水瓶")
