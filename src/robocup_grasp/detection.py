"""Single-frame RGB inference. No ROS, camera, model downloads or motor APIs."""
import hashlib
import inspect
import math
import os
from pathlib import Path

import numpy as np


YOLO_SHA256 = "268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d"
DINO_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
DINO_FILES = ("config.json", "preprocessor_config.json", "added_tokens.json",
              "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
              "vocab.txt", "model.safetensors")
ALIASES = {"水瓶": "bottle", "瓶子": "bottle", "矿泉水瓶": "bottle",
           "water bottle": "bottle", "杯子": "cup", "苹果": "apple"}


def _words(value):
    if not isinstance(value, str) or not value.strip(" .\t\n"):
        raise ValueError("expected one nonempty object name")
    return " ".join(value.casefold().strip().rstrip(".").split())


def _iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / (area(a) + area(b) - w * h)


def _dedup(rows):
    # Ranking is strictly local to one network and one semantic class.
    unique = []
    for row in sorted(rows, key=lambda r: -r["score"]):
        if not any(row["label"] == prev["label"] and
                   _iou(row["box"], prev["box"]) >= 0.85 for prev in unique):
            unique.append(row)
    return unique


def _select(rows, selector):
    if not rows:
        return None, "target_not_found"
    if selector in ("leftmost", "rightmost"):
        ordered = sorted(rows, key=lambda r: r["box"][0] + r["box"][2],
                         reverse=selector == "rightmost")
        if len(ordered) > 1:
            a, b = (entry["box"] for entry in ordered[:2])
            if abs(a[0] + a[2] - b[0] - b[2]) < 4:
                return None, "ambiguous_horizontal_order"
        return ordered[0], selector
    if selector is not None:
        try:
            u, v = map(float, selector.split(","))
        except (AttributeError, ValueError) as exc:
            raise ValueError("select leftmost, rightmost or pixel x,y") from exc
        if not math.isfinite(u) or not math.isfinite(v):
            raise ValueError("invalid pixel selector")
        rows = [r for r in rows if r["box"][0] <= u < r["box"][2]
                and r["box"][1] <= v < r["box"][3]]
        if not rows:
            return None, "selector_missed"
    if len(rows) != 1:
        return None, "ambiguous_target"
    return rows[0], "unique" if selector is None else "unique_pixel"


def associate(mode, target, known, yolo, dino, match_iou, selector=None):
    """Return (selected, reason) from already normalized, thresholded boxes."""
    if mode not in ("yolo", "dino", "joint"):
        raise ValueError("detector must be yolo, dino or joint")
    # Reject competing labels on the same region, including two predictions
    # from a single detector. Never let an explicit selector override a conflict.
    rows = (yolo if mode != "dino" else []) + (dino if mode != "yolo" else [])
    for hit in rows:
        if hit["label"] == target and any(
                r["label"] != target and _iou(hit["box"], r["box"]) >= match_iou
                for r in rows):
            return None, "class_conflict"
    yolo, dino = _dedup(yolo), _dedup(dino)
    ys = [y for y in yolo if y["label"] == target]
    ds = [d for d in dino if d["label"] == target]
    if mode == "joint":
        if known:
            if not ys and not ds:
                return None, "target_not_found"
            if not ys or not ds:
                return None, "single_hit_known_class"
            if len(ys) != len(ds):
                return None, "count_conflict"
            candidates, used = [], set()
            for y in ys:
                matches = [(i, d) for i, d in enumerate(ds)
                           if _iou(y["box"], d["box"]) >= match_iou]
                if len(matches) != 1 or matches[0][0] in used:
                    return None, "unmatched_or_ambiguous_boxes"
                index, d = matches[0]
                used.add(index)
                candidates.append({
                    "label": target, "sources": ["yolo", "dino"],
                    "box": [(a + b) / 2 for a, b in zip(y["box"], d["box"])],
                    "iou": _iou(y["box"], d["box"]),
                    "scores": {"yolo": y["score"], "dino": d["score"]},
                })
            policy = "dual_agreement"
        else:
            candidates, policy = ds, "open_vocabulary_dino"
    elif mode == "yolo":
        candidates, policy = ys, "yolo"
    else:
        candidates, policy = ds, "dino"
    selected, reason = _select(candidates, selector)
    return selected, policy + "/" + reason if selected else reason


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != str(expected).lower():
        raise ValueError("unverified model {} (SHA-256 mismatch)".format(path))


class Detector:
    def __init__(self, mode, config):
        if mode not in ("yolo", "dino", "joint"):
            raise ValueError("detector must be yolo, dino or joint")
        self.mode = mode
        self.device = config.get("device", "cpu")
        self.aliases = dict(ALIASES)
        self.aliases.update({_words(k): _words(v)
                             for k, v in config.get("aliases", {}).items()})
        if any(self.aliases.get(v, v) != v for v in self.aliases.values()):
            raise ValueError("alias values must be canonical names, not other aliases")
        self.limits = {key: float(config.get(key, val)) for key, val in
                       dict(yolo_conf=0.35, dino_conf=0.35, text_conf=0.25,
                            match_iou=0.5).items()}
        if not all(0 < x <= 1 for x in self.limits.values()):
            raise ValueError("invalid detector threshold (expected 0 < t <= 1)")
        self.yolo, self.dino, self.vocab = None, None, set()
        y = Path(config.get("yolo_weights", "models/yolov8s.pt"))
        d = Path(config.get("dino_model", "models/grounding-dino-tiny"))
        required = ([y] if mode != "dino" else []) + (
            [d / f for f in DINO_FILES] if mode != "yolo" else [])
        missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
        if missing:
            raise FileNotFoundError("missing detector files: " + ", ".join(missing))
        if mode != "dino":
            if y.suffix != ".pt":
                raise ValueError("expected an Ultralytics .pt detector")
            _verify(y, config.get("yolo_sha256", YOLO_SHA256))
        if mode != "yolo":
            _verify(d / "model.safetensors", config.get("dino_sha256", DINO_SHA256))
        try:
            import torch
            torch_device = torch.device(self.device)
            if torch_device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA unavailable")
            if torch_device.type not in ("cuda", "cpu"):
                raise ValueError("select cpu or cuda:<index>")
            if mode != "dino":
                os.environ["YOLO_AUTOINSTALL"] = "false"
                os.environ["YOLO_OFFLINE"] = "true"
                from ultralytics import YOLO
                self.yolo = YOLO(str(y.resolve())).to(self.device)
                if self.yolo.task != "detect":
                    raise ValueError("YOLO model is not an object detector")
                self.vocab = {self._label(name) for name in self.yolo.names.values()}
            if mode != "yolo":
                from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor
                self.processor = GroundingDinoProcessor.from_pretrained(
                    str(d.resolve()), local_files_only=True)
                self.dino = GroundingDinoForObjectDetection.from_pretrained(
                    str(d.resolve()), local_files_only=True, use_safetensors=True,
                    disable_custom_kernels=True).to(self.device).eval()
        except Exception as exc:
            raise RuntimeError("cannot load {} on {}: {} (check requirements-vision.txt)"
                               .format(mode, self.device, exc)) from exc

    def _label(self, raw):
        name = _words(raw)
        return self.aliases.get(name, name)

    def _infer_yolo(self, rgb):
        # Ultralytics' numpy input is BGR. xyxy is scaled back to the original image.
        result = self.yolo.predict(source=rgb[:, :, ::-1].copy(), device=self.device,
                                   conf=self.limits["yolo_conf"], save=False,
                                   verbose=False)[0]
        if tuple(result.orig_shape) != rgb.shape[:2]:
            raise ValueError("YOLO returned a different image size")
        if not len(result.boxes.cls) == len(result.boxes.conf) == len(result.boxes.xyxy):
            raise ValueError("invalid YOLO result lengths")
        return [(result.names[int(c)], float(s), box)
                for c, s, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                     result.boxes.xyxy.tolist())]

    def _infer_dino(self, rgb, prompt):
        import torch
        from PIL import Image
        inputs = self.processor(images=Image.fromarray(rgb), text=prompt,
                                return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.dino(**inputs)
        post = self.processor.post_process_grounded_object_detection
        # Transformers 4.46 (Python 3.8) and 4.53 expose different keyword names.
        threshold = ("box_threshold" if "box_threshold" in inspect.signature(post).parameters
                     else "threshold")
        result = post(outputs, inputs.input_ids, target_sizes=[rgb.shape[:2]],
                      text_threshold=self.limits["text_conf"],
                      **{threshold: self.limits["dino_conf"]})[0]
        labels = result["text_labels"] if "text_labels" in result else result["labels"]
        if not len(labels) == len(result["scores"]) == len(result["boxes"]):
            raise ValueError("invalid Grounding DINO result lengths")
        return list(zip(labels, result["scores"].tolist(), result["boxes"].tolist()))

    def detect(self, rgb, stamp, target, selector=None):
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
                rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
            raise ValueError("expected H x W x 3 uint8 RGB")
        stamp = float(stamp)
        if not math.isfinite(stamp) or stamp < 0:
            raise ValueError("invalid capture timestamp")
        name = self._label(target)
        if any(char in name for char in ".;?!"):
            raise ValueError("provide a single target phrase")
        prompt = name + "."
        h, w = rgb.shape[:2]
        report = dict(mode=self.mode, stamp=stamp, size_wh=[w, h], target=name,
                      requested=target, prompt=prompt, selector=selector,
                      thresholds=self.limits.copy(), yolo=[], dino=[])
        frame = rgb.copy()
        for source in ("yolo", "dino"):
            if getattr(self, source) is None:
                continue
            detections = (self._infer_yolo(frame) if source == "yolo"
                          else self._infer_dino(frame, prompt))
            for raw, score, box in detections:
                if not 0 <= score <= 1 or len(box) != 4 or not np.isfinite(box).all():
                    raise ValueError("invalid {} prediction".format(source))
                if score < self.limits[source + "_conf"]:
                    continue
                bounds = np.clip(box, 0, [w, h, w, h]).astype(float).tolist()
                if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                    raise ValueError("degenerate {} box".format(source))
                label = self._label(raw) if raw.strip(" .") else ""
                report[source].append(dict(source=source, stamp=stamp, text=raw, label=label,
                                           score=float(score), box=bounds))
        selected, reason = associate(self.mode, name, name in self.vocab, report["yolo"],
                                     report["dino"], self.limits["match_iou"], selector)
        report.update(selected=dict(selected, stamp=stamp) if selected else None, reason=reason)
        return report
