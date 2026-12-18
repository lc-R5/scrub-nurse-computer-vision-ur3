"""Capture a labelled dataset session with the camera.

Usage (from the repository root):
    python -m dataset.capture --camera 2                  # new session, stickers on
    python -m dataset.capture --camera 2 --no-stickers    # test session without stickers
    python -m dataset.capture --camera 2 --note "dim light, pieces close together"

Each session is saved to data/raw/<session>/: background.png, NNNN.png + NNNN.json.
One session = one set of conditions (lighting, layout...). Sessions are later used to
split train/val/test, so the test data never contains near-copies of training frames.

Keys:
    b      take the background photo (EMPTY table) - required first
    space  save the current frame
    a      auto-save on/off: saves whenever the scene has been still for ~0.5 s and has
           changed since the last save (rearrange pieces, take your hands out, wait)
    t      show/hide the colour tuning panel (same as phase 1)
    w      save the colour values to config/hsv_ranges.json
    q      quit
The "diff threshold" slider sets how different from the background a pixel must be to
count as an object: raise it if shadows/noise appear, lower it if thin parts are missed.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from colour_detector.color_markers import CONFIG_PATH, Tuner, load_ranges, open_camera
from dataset.autolabel import DIFF_THRESHOLD, draw_boxes, propose, write_annotation

RAW_DIR = Path("data/raw")
STILL_FRAMES = 15  # frames without motion before auto-save
MOTION_LIMIT = 2.0  # mean grey-level change between frames that counts as motion
CHANGE_MIN = 3.0  # mean grey-level change from the last saved frame to save again


def next_session_name() -> str:
    existing = sorted(p.name for p in RAW_DIR.glob("s*") if p.is_dir())
    return f"s{len(existing) + 1:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--session", help="session name (default: next sNN)")
    parser.add_argument("--no-stickers", action="store_true", help="stickers removed (boxes unnamed)")
    parser.add_argument("--note", default="", help="conditions of this session, for the report")
    args = parser.parse_args()

    stickers = not args.no_stickers
    session = RAW_DIR / (args.session or next_session_name())
    session.mkdir(parents=True, exist_ok=True)
    (session / "session.json").write_text(json.dumps(
        {"stickers": stickers, "note": args.note, "created": time.strftime("%Y-%m-%d %H:%M")}, indent=2))
    count = len(list(session.glob("[0-9]*.png")))
    print(f"Session {session} ({'stickers' if stickers else 'NO stickers'}), {count} images so far")

    ranges = load_ranges()
    bg_path = session / "background.png"
    background = cv2.imread(str(bg_path)) if bg_path.exists() else None
    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    cv2.namedWindow("Capture")
    cv2.createTrackbar("diff threshold", "Capture", DIFF_THRESHOLD, 100, lambda _: None)
    auto, still, prev_gray, last_saved, tuner = False, 0, None, None, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if tuner:
                tuner.update()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            moving = prev_gray is not None and np.abs(gray - prev_gray).mean() > MOTION_LIMIT
            still = 0 if moving else still + 1
            prev_gray = gray

            boxes, flags, mask = [], [], None
            if background is not None:
                threshold = cv2.getTrackbarPos("diff threshold", "Capture")
                boxes, flags, mask = propose(frame, background, ranges, stickers, threshold)
            view = draw_boxes(frame, boxes, flags)
            status = (f"{session.name}  saved:{count}  auto:{'ON' if auto else 'off'}  "
                      f"{'MOVING' if moving else 'still'}  "
                      + ("" if background is not None else "press b with EMPTY table"))
            cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(view, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(view, "b=background  space=save  a=auto  t=colours  w=save colours  q=quit",
                        (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow("Capture", view)
            if mask is not None:
                cv2.imshow("Foreground", mask)

            changed = last_saved is None or np.abs(gray - last_saved).mean() > CHANGE_MIN
            auto_ok = auto and still >= STILL_FRAMES and changed and boxes and not flags
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                background = frame.copy()
                cv2.imwrite(str(bg_path), background)
                print("Background saved")
            elif key == ord("a"):
                auto = not auto
            elif key == ord("t"):
                if tuner:
                    tuner.close()
                    tuner = None
                else:
                    tuner = Tuner(ranges)
            elif key == ord("w"):
                CONFIG_PATH.parent.mkdir(exist_ok=True)
                CONFIG_PATH.write_text(json.dumps(ranges, indent=2))
                print(f"Colour values saved to {CONFIG_PATH}")
            elif (key == ord(" ") or auto_ok) and background is not None:
                count += 1
                stem = session / f"{count:04d}"
                cv2.imwrite(f"{stem}.png", frame)
                write_annotation(Path(f"{stem}.json"), boxes, flags)
                last_saved = gray
                print(f"Saved {stem}.png  boxes:{len(boxes)}  flags:{flags or '-'}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
