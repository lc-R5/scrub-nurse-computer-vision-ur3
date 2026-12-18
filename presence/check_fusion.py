"""Script 3 of 3: is each instrument on the tray? Colour crosses AND YOLO, one decision.

Usage (from the repository root):
    python -m presence.check_fusion --camera 2
    python -m presence.check_fusion --folder tests/data/lab_2026-12-17
    python -m presence.check_fusion --camera 2 --weights runs/yolo/LAB4/weights/best.pt
    python -m presence.check_fusion --camera 2 --allow-colour-only   # 3-class weights
    python -m presence.check_fusion --camera 2 --policy colour_led   # YOLO not trained on this scene

Decision (presence/fusion.py): PRESENT only when the colour cross and a YOLO box of the
same class agree, in the same place. One says yes and the other no -> UNCERTAIN; the
sticker lies on another instrument or away from the box -> CONFLICT; both no -> ABSENT.
Only PRESENT is "confirmed" (what the robot may act on).
"""
import argparse
from pathlib import Path

import cv2

from presence import colour as C
from presence import fusion as F
from presence import tools as T
from presence import yolo as Y
from presence.cli import Status, add_common_args, parse_roi, run


def make_checker(tools, ranges, detector: Y.YoloPresence, roi=None, allow_colour_only=False, policy="strict"):
    def checker(frame):
        colour_results, _ = C.check(frame, ranges, tools, roi)
        boxes = detector.detect(frame)
        if roi:
            boxes = [b for b in boxes if roi[0] <= b.center[0] < roi[2] and roi[1] <= b.center[1] < roi[3]]
        yolo_results = detector.check(frame, tools, boxes)
        fused = F.check(colour_results, yolo_results, boxes, detector.conf, allow_colour_only, policy)
        view = C.draw(Y.draw(frame, boxes, detector.conf), colour_results)
        if roi:
            cv2.rectangle(view, roi[:2], roi[2:], (0, 255, 255), 1)
        statuses = {n: Status(n, r.state, r.confirmed, r.score, r.center,
                              f"{r.reason} | colour {r.colour.confidence:.2f} yolo {r.yolo.confidence:.2f}")
                    for n, r in fused.items()}
        return statuses, view
    return checker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--weights", type=Path, default=Y.DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=Y.CONF_MIN, help="YOLO presence threshold")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--allow-colour-only", action="store_true",
                        help="confirm tools the YOLO model has no class for, from colour alone")
    parser.add_argument("--policy", choices=F.POLICIES, default="strict",
                        help="strict: both must agree (default); colour_led: colour decides, YOLO can veto")
    args = parser.parse_args()
    tools = T.select(args.tools, args.all)
    ranges = C.load_ranges()
    detector = Y.YoloPresence(args.weights, args.imgsz, args.conf)
    print(f"YOLO {args.weights} ({detector.model.backend}), classes: {detector.names}")
    checker = make_checker(tools, ranges, detector, parse_roi(args.roi), args.allow_colour_only, args.policy)

    def tuner_factory():
        from colour_detector.color_markers import Tuner
        return Tuner(ranges)

    def on_write():
        C.save_ranges(ranges, note=f"HSV ranges written to {C.CONFIG_PATH}")

    run(args, checker, "Fusion check", tools, tuner_factory, on_write)


if __name__ == "__main__":
    main()
