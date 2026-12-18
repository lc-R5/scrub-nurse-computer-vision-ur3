"""Evaluate the rule-based detector (colour stickers + background subtraction) on the same
splits as YOLO, against the human-reviewed labels.

Usage:  python -m evaluation.eval_rule_based

Two uses:
- Baseline: the non-learned method in the comparison rules vs classical ML vs deep learning.
- Label quality: on train/val it measures how often the automatic "teacher" labels agreed
  with the human-reviewed ones (caveat: the reviewed labels started from the teacher's, so
  this agreement is an upper bound).
A detection is correct if it has the right class and IoU >= 0.5 with a labelled box.
Writes results/training/rule_based_summary.json.
"""
import json
import time
from pathlib import Path

import cv2

from colour_detector.color_markers import load_ranges
from dataset.autolabel import CLASSES, propose
from dataset.capture import RAW_DIR

DATA = Path("data/yolo")
OUT = Path("results/training")
IOU_MIN = 0.5


def iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def read_labels(path: Path, w: int, h: int):
    boxes = []
    for line in path.read_text().split("\n"):
        if line.strip():
            c, cx, cy, bw, bh = map(float, line.split())
            boxes.append([int(c), (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])
    return boxes


def match(pred, truth):
    """Greedy one-to-one matching by IoU. Returns (tp, fp, fn, per-class tp/fn)."""
    used, tp = set(), 0
    per_class = {c: {"tp": 0, "fn": 0} for c in CLASSES}
    for p in pred:
        best, best_j = 0.0, None
        for j, t in enumerate(truth):
            if j not in used and t[0] == p[0]:
                v = iou(p[1:], t[1:])
                if v > best:
                    best, best_j = v, j
        if best_j is not None and best >= IOU_MIN:
            used.add(best_j)
            tp += 1
    for j, t in enumerate(truth):
        per_class[CLASSES[t[0]]]["tp" if j in used else "fn"] += 1
    return tp, len(pred) - tp, len(truth) - tp, per_class


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ranges = load_ranges()
    summary = {}
    for split in ("train", "val", "test", "nosticker"):
        images = sorted((DATA / "images" / split).glob("*.png"))
        if not images:
            continue
        tp = fp = fn = 0
        per_class = {c: {"tp": 0, "fn": 0} for c in CLASSES}
        ms = []
        for img_path in images:
            session, stem = img_path.stem.split("_", 1)
            bg = cv2.imread(str(RAW_DIR / session / "background.png"))
            frame = cv2.imread(str(img_path))
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            boxes, _, _ = propose(frame, bg, ranges, stickers=True)  # the rule needs stickers
            ms.append((time.perf_counter() - t0) * 1000)
            pred = [b for b in boxes if b[0] >= 0]
            a, b, c, pc = match(pred, read_labels(DATA / "labels" / split / f"{img_path.stem}.txt", w, h))
            tp, fp, fn = tp + a, fp + b, fn + c
            for k in CLASSES:
                per_class[k]["tp"] += pc[k]["tp"]
                per_class[k]["fn"] += pc[k]["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary[split] = {
            "images": len(images), "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn,
            "recall_per_class": {k: round(v["tp"] / max(v["tp"] + v["fn"], 1), 3) for k, v in per_class.items()},
            "ms_per_image": round(sum(ms) / len(ms), 1),
        }
        print(f"{split:10s} P={precision:.3f} R={recall:.3f} F1={f1:.3f}  (TP {tp}, FP {fp}, FN {fn})")
    (OUT / "rule_based_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {OUT}/rule_based_summary.json")


if __name__ == "__main__":
    main()
