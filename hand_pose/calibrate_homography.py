"""Measure the table-plane homography: image pixel -> robot base X, Y (metres).

Needed only to turn the hand target into robot coordinates (hand_pose.live). It is the
"calibration: homography pixel -> robot coordinates" block of the project architecture,
valid for points on the table plane and for this camera pose only.

Procedure (supervised, robot at low speed):
    1. Put >= 4 small marks on the table, spread over the handover area (not in a line).
    2. For each mark, jog the robot TCP tip onto it and note X, Y from the pendant
       (Base frame, in mm).
    3. python -m hand_pose.calibrate_homography --camera 2
       click each mark in the image, type its X Y in mm in the terminal; q when done.
Writes config/hand_homography.json, with a workspace box (the marks' extent) that clamps
every target, and prints the reprojection error.
"""
import argparse
import json

import cv2
import numpy as np

from hand_pose.handover import HOMOGRAPHY_PATH, TablePlane


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--image", help="use a saved frame instead of the camera")
    parser.add_argument("--z", type=float, default=None, help="handover height above the table (m), stored")
    args = parser.parse_args()
    if args.image:
        frame = cv2.imread(args.image)
    else:
        cap = cv2.VideoCapture(int(args.camera)) if args.camera.isdigit() else cv2.VideoCapture(args.camera)
        for _ in range(10):  # let auto-exposure settle
            ok, frame = cap.read()
        cap.release()
    if frame is None:
        raise SystemExit("No image")
    img_pts, rob_pts, view = [], [], frame.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            txt = input(f"Pixel ({x}, {y}) -> robot X Y in mm (e.g. 350 -120): ").split()
            try:
                rob_pts.append((float(txt[0]) / 1000.0, float(txt[1]) / 1000.0))
                img_pts.append((x, y))
                cv2.circle(view, (x, y), 6, (0, 255, 0), 2)
                cv2.putText(view, f"{txt[0]},{txt[1]}", (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            except (ValueError, IndexError):
                print("Ignored: type two numbers")

    cv2.namedWindow("Homography")
    cv2.setMouseCallback("Homography", on_mouse)
    while True:
        cv2.imshow("Homography", view)
        if (cv2.waitKey(30) & 0xFF) == ord("q"):
            break
    cv2.destroyAllWindows()
    if len(img_pts) < 4:
        raise SystemExit("Need at least 4 points; nothing written")
    r = np.array(rob_pts)
    data = {"image_points": img_pts, "robot_points": rob_pts, "z_handover": args.z,
            "frame_size": [frame.shape[1], frame.shape[0]],
            "workspace": {"x": [float(r[:, 0].min()), float(r[:, 0].max())],
                          "y": [float(r[:, 1].min()), float(r[:, 1].max())]}}
    plane = TablePlane(img_pts, rob_pts, data["workspace"])
    HOMOGRAPHY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HOMOGRAPHY_PATH.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Written {HOMOGRAPHY_PATH}; reprojection RMS {plane.rms_m * 1000:.1f} mm "
          "(with exactly 4 points it is always 0: add a 5th point to measure the error)")


if __name__ == "__main__":
    main()
