"""Live demo of Model 2: hand state + where the robot would deliver. Never moves the robot.

Usage (from the repository root, in the .venv-hand environment, see hand_pose/landmarker.py):
    python -m hand_pose.live --camera 0                 # laptop webcam
    python -m hand_pose.live --camera 0 --mirror        # selfie view (easier to try)
    python -m hand_pose.live --camera 2 --homography config/hand_homography.json
    python -m hand_pose.live --camera 0 --ros           # also publish /ur3e/hand_target (String JSON)

Screen: hand skeleton, state + probability, palm centre, the proposed target (green
circle) and the action: HOLD / DELIVER_TO_PALM / PLACE_AT_POINT / RELEASE / DONE_RETURN.
Keys: s save snapshot (image + JSON in results/hand/), q quit.
The /ur3e/hand_target topic is not subscribed by the robot program: it shows the interface
an adaptive DEL_PLACE would use (docs/hand_pose.md).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from hand_pose.features import CONNECTIONS, canonical
from hand_pose.handover import HOMOGRAPHY_PATH, HandoverPlanner, TablePlane
from hand_pose.mlp import DEFAULT_MODEL, HandMLP

ROOT = Path(__file__).resolve().parents[1]
STATE_BGR = {"open_palm": (0, 190, 0), "fist": (0, 120, 255), "point": (255, 140, 0), "ok": (200, 0, 200)}


def classify(model: HandMLP, landmarks_px: np.ndarray):
    return model.predict(canonical(landmarks_px, model.align))


def draw(view, landmarks, state, prob, cmd):
    pts = [tuple(int(v) for v in p) for p in landmarks]
    col = STATE_BGR.get(state, (200, 200, 200))
    for a, b in CONNECTIONS:
        cv2.line(view, pts[a], pts[b], col, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(view, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    x0, y0 = int(landmarks[:, 0].min()), int(landmarks[:, 1].min())
    cv2.putText(view, f"{state} {prob:.2f}", (x0, max(18, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    palm = cmd.extra.get("palm") if cmd.extra else None
    if palm:
        cv2.drawMarker(view, tuple(int(v) for v in palm), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    if cmd.target_px:
        t = tuple(int(v) for v in cmd.target_px)
        cv2.circle(view, t, 16, (0, 255, 0), 3)
        cv2.circle(view, t, 3, (0, 255, 0), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--mirror", action="store_true", help="flip the image (selfie view)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="hand state MLP (JSON)")
    parser.add_argument("--homography", type=Path, default=HOMOGRAPHY_PATH)
    parser.add_argument("--frames", type=int, default=8, help="stable frames before an action")
    parser.add_argument("--ros", action="store_true", help="publish /ur3e/hand_target (String JSON)")
    args = parser.parse_args()

    from hand_pose.landmarker import HandLandmarker
    model = HandMLP(args.model)
    threshold = float(model.meta.get("rejection", {}).get("threshold", 0.9))
    plane = TablePlane.load(args.homography) if args.homography.exists() else None
    print(f"Hand model {args.model.name}: {model.meta.get('architecture')}, reject below {threshold:.2f}; "
          f"table homography: {'yes, rms %.1f mm' % (plane.rms_m * 1000) if plane else 'no (pixels only)'}")
    planner = HandoverPlanner(plane, args.frames, threshold)
    landmarker = HandLandmarker()
    pub = node = None
    if args.ros:
        import rclpy
        from std_msgs.msg import String
        rclpy.init()
        node = rclpy.create_node("ur3e_hand_target")
        pub = node.create_publisher(String, "/ur3e/hand_target", 10)
    cap = cv2.VideoCapture(int(args.camera)) if args.camera.isdigit() else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    last_action, fps_t, fps = None, time.monotonic(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            t0 = time.perf_counter()
            hands = landmarker(frame)
            view = frame.copy()
            state = prob = None
            if hands:
                lm = hands[0]["landmarks"]
                state, prob, _ = classify(model, lm)
                cmd = planner.update(state, prob, lm)
                draw(view, lm, state, prob, cmd)
            else:
                cmd = planner.update(None, 0.0)
            ms = (time.perf_counter() - t0) * 1000
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-3)
            fps_t = now
            text = f"{cmd.action}  ({cmd.reason})"
            if cmd.target_robot:
                text += f"  robot x={cmd.target_robot[0]:.3f} y={cmd.target_robot[1]:.3f} m"
            cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(view, f"{fps:4.1f} fps {ms:3.0f} ms | {text}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if cmd.action != "HOLD" else (255, 255, 255), 1)
            if cmd.action != last_action:
                print(json.dumps({"t": round(now, 2), **cmd.to_json()}, default=float))
                last_action = cmd.action
            if pub is not None:
                from std_msgs.msg import String
                pub.publish(String(data=json.dumps(cmd.to_json(), default=float)))
            cv2.imshow("Hand state and handover target (demo)", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                out = ROOT / "results" / "hand"
                out.mkdir(parents=True, exist_ok=True)
                stem = out / time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"{stem}.png", view)
                Path(f"{stem}.json").write_text(json.dumps(
                    {"state": state, "prob": prob, "command": cmd.to_json(),
                     "landmarks": hands[0]["landmarks"].tolist() if hands else None}, indent=2, default=float))
                print(f"Saved {stem}.*")
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    main()
