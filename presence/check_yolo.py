"""Script 2 of 3: is each instrument on the tray? YOLO only (shape, no stickers needed).

Usage (from the repository root):
    python -m presence.check_yolo --camera 2                                   # default weights
    python -m presence.check_yolo --camera 2 --weights runs/yolo/LAB4/weights/best.pt
    python -m presence.check_yolo --folder tests/data/lab_2026-12-17
    python -m presence.check_yolo --image snap.png --conf 0.6

Weights: `.pt` runs with Ultralytics, `.onnx` with OpenCV DNN only (no torch needed).
Default: runs/yolo/LAB4/weights/best.onnx (4 classes, bootstrap model trained on the lab
photos of 17 Dec 2026; see docs/vision_presence.md). Older E1-E3 weights have no
'hemostat' class: that tool is then reported as NO_CLASS (never confirmed).

States: PRESENT (best box of the class >= --conf), UNCERTAIN (0.25 <= conf < --conf, or
two boxes of the same class), ABSENT.
"""
import argparse
from pathlib import Path

from presence import tools as T
from presence import yolo as Y
from presence.cli import Status, add_common_args, parse_roi, run

UNCERTAIN_FROM = 0.25


def statuses_from_yolo(results: dict) -> dict[str, Status]:
    out = {}
    for name, r in results.items():
        center = r.box.center if r.box else None
        if not r.supported:
            out[name] = Status(name, "NO_CLASS", False, 0.0, None, f"model has no class '{name}'")
        elif r.present and r.candidates == 1:
            out[name] = Status(name, "PRESENT", True, r.confidence, center, f"box {r.confidence:.2f}")
        elif r.present:
            out[name] = Status(name, "UNCERTAIN", False, r.confidence, center, f"{r.candidates} boxes")
        elif r.confidence >= UNCERTAIN_FROM:
            out[name] = Status(name, "UNCERTAIN", False, r.confidence, center, f"low box {r.confidence:.2f}")
        else:
            out[name] = Status(name, "ABSENT", False, r.confidence, None, "no box")
    return out


def make_checker(tools, detector: Y.YoloPresence, roi=None):
    def checker(frame):
        boxes = detector.detect(frame)
        if roi:
            boxes = [b for b in boxes if roi[0] <= b.center[0] < roi[2] and roi[1] <= b.center[1] < roi[3]]
        results = detector.check(frame, tools, boxes)
        return statuses_from_yolo(results), Y.draw(frame, boxes, detector.conf)
    return checker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--weights", type=Path, default=Y.DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=Y.CONF_MIN, help="presence threshold")
    parser.add_argument("--imgsz", type=int, help="inference size (default: from the weights, 416)")
    args = parser.parse_args()
    tools = T.select(args.tools, args.all)
    detector = Y.YoloPresence(args.weights, args.imgsz, args.conf)
    missing = [t.name for t in tools if t.name not in detector.names]
    print(f"YOLO {args.weights} ({detector.model.backend}), classes: {detector.names}")
    if missing:
        print(f"WARNING: no class for {missing}: they can never be confirmed by this model")
    run(args, make_checker(tools, detector, parse_roi(args.roi)), "YOLO check", tools)


if __name__ == "__main__":
    main()
