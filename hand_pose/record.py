"""Record your own hand samples (same format as the public data) to retrain Model 2.

Usage (from the repository root, .venv-hand environment):
    python -m hand_pose.record --camera 0 --session s01_bare_hands
    python -m hand_pose.record --camera 0 --session s02_blue_gloves --mirror
    python -m hand_pose.train --own hand_pose/data/own

Keys: 1 open_palm, 2 fist, 3 point, 4 ok -> records that label continuously (about 10
frames per second) until space; q quits. Move the hand around (angle, distance, both
hands) while recording. Record one SESSION per condition (light, gloves, person): the
training uses the last session as test and the one before as validation, so the score
says how well it works in a condition it has not seen.
Rows: label, 21 x (x, y) relative to the wrist and divided by the largest value.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from hand_pose.features import CONNECTIONS, canonical
from hand_pose.train import CLASSES

OWN = Path(__file__).resolve().parent / "data" / "own"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--session", required=True, help="name, e.g. s01_bare_hands")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--rate", type=float, default=10.0, help="saved frames per second")
    args = parser.parse_args()
    from hand_pose.landmarker import HandLandmarker
    OWN.mkdir(parents=True, exist_ok=True)
    path = OWN / f"{args.session}.csv"
    landmarker = HandLandmarker()
    cap = cv2.VideoCapture(int(args.camera)) if args.camera.isdigit() else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    label, last, counts = None, 0.0, [0, 0, 0, 0]
    try:
        with path.open("a") as f:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.mirror:
                    frame = cv2.flip(frame, 1)
                hands = landmarker(frame)
                view = frame.copy()
                if hands:
                    pts = hands[0]["landmarks"]
                    for a, b in CONNECTIONS:
                        cv2.line(view, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), (0, 255, 0), 2)
                    now = time.monotonic()
                    if label is not None and now - last >= 1.0 / args.rate:
                        row = canonical(pts, align=False)
                        f.write(f"{label}," + ",".join(f"{v:.6f}" for v in row) + "\n")
                        counts[label] += 1
                        last = now
                status = (f"REC {CLASSES[label]}" if label is not None else "paused") + "   " + \
                    "  ".join(f"{i + 1}:{c}={counts[i]}" for i, c in enumerate(CLASSES))
                cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 180) if label is not None else (0, 0, 0), -1)
                cv2.putText(view, status, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.imshow("Record hand samples", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("1") <= key <= ord("4"):
                    label = key - ord("1")
                elif key == ord(" "):
                    label = None
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    print(f"{path}: {dict(zip(CLASSES, counts))} new rows")


if __name__ == "__main__":
    main()
