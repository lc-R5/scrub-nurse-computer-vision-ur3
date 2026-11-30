"""Choose the YOLO confidence threshold on VALIDATION with a safety criterion, then check it on test.

Usage:  python -m evaluation.select_threshold [--exp E1]   (default: the model selected by evaluate)

For the robot, handing over the WRONG instrument (false positive) is worse than an ERROR that
a human resolves (false negative). So the threshold is the lowest confidence whose validation
precision is >= TARGET_PRECISION (keeping as much recall as possible); if none reaches it, the
threshold with the best F1 is used. A detection is correct if class matches and IoU >= 0.5.
Writes results/training/threshold.json and threshold_curve.png.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from evaluation.eval_rule_based import match, read_labels

DATA = Path("data/yolo")
OUT = Path("results/training")
TARGET_PRECISION = 0.95
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def predictions(model, split):
    rows = []
    for img_path in sorted((DATA / "images" / split).glob("*.png")):
        h, w = cv2.imread(str(img_path)).shape[:2]
        r = model.predict(str(img_path), imgsz=416, conf=0.01, device="cpu", verbose=False)[0]
        dets = [(int(c), float(p), [x0, y0, x1 - x0, y1 - y0])
                for (x0, y0, x1, y1), p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        rows.append((dets, read_labels(DATA / "labels" / split / f"{img_path.stem}.txt", w, h)))
    return rows


def scores(rows, t):
    tp = fp = fn = 0
    for dets, truth in rows:
        pred = [[c, *b] for c, p, b in dets if p >= t]
        a, b, c, _ = match(pred, truth)
        tp, fp, fn = tp + a, fp + b, fn + c
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp")
    args = parser.parse_args()
    summary_path = OUT / "yolo_summary.json"
    exp = args.exp or json.loads(summary_path.read_text()).get("_selection", {}).get("selected", "E1")
    model = YOLO(f"runs/yolo/{exp}/weights/best.pt")

    sets = {s: predictions(model, s) for s in ("val", "test", "nosticker") if (DATA / "images" / s).exists()}
    curves = {s: np.array([scores(rows, t) for t in THRESHOLDS]) for s, rows in sets.items() if rows}
    val = curves["val"]
    ok = np.where(val[:, 0] >= TARGET_PRECISION)[0]
    idx = int(ok[0]) if len(ok) else int(np.argmax(val[:, 2]))
    rule = f"lowest threshold with validation precision >= {TARGET_PRECISION}" if len(ok) else "best validation F1"
    t = float(THRESHOLDS[idx])
    result = {"model": exp, "rule": rule, "threshold": t,
              "at_threshold": {s: dict(zip(("precision", "recall", "f1"), np.round(c[idx], 3).tolist()))
                               for s, c in curves.items()},
              "at_0.25_default": {s: dict(zip(("precision", "recall", "f1"),
                                              np.round(c[list(THRESHOLDS).index(0.25)], 3).tolist()))
                                  for s, c in curves.items()}}
    (OUT / "threshold.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.4), dpi=140, sharey=True)
    for ax, (s, c) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(THRESHOLDS, c[:, 0], label="precision")
        ax.plot(THRESHOLDS, c[:, 1], label="recall")
        ax.plot(THRESHOLDS, c[:, 2], "--", label="F1")
        ax.axvline(t, color="k", lw=1)
        ax.set_title({"val": "validation (choose)", "test": "test, stickers", "nosticker": "test, no stickers"}[s])
        ax.set_xlabel("confidence threshold")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{exp}: threshold {t} chosen on validation ({rule})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_curve.png")


if __name__ == "__main__":
    main()
