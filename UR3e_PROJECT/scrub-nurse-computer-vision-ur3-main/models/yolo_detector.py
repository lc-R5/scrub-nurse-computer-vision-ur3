"""Model 1: instrument detector (YOLO).

Live demo (from the repository root):
    python -m models.yolo_detector --camera 2                      # uses runs/yolo/E2
    python -m models.yolo_detector --camera 2 --weights runs/yolo/E1/weights/best.pt
Keys: 1/2/3 request pliers/scissors/forceps, s save snapshot, q quit.
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Detection:
    name: str
    conf: float
    center: tuple[float, float]  # pixels


DEFAULT_WEIGHTS = Path("runs/yolo/E2/weights/best.pt")
CONF_THRESHOLD = 0.5  # detections below this are ignored (uncertain -> ERROR in the state machine)


class InstrumentDetector:
    def __init__(self, weights: Path = DEFAULT_WEIGHTS, conf: float = 0.25, imgsz: int = 416):
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz = YOLO(str(weights)), conf, imgsz
        self.last = None

    def __call__(self, frame) -> list[Detection]:
        self.last = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False)[0]
        out = []
        for box, c, cls in zip(self.last.boxes.xyxy.tolist(), self.last.boxes.conf.tolist(),
                               self.last.boxes.cls.tolist()):
            x0, y0, x1, y1 = box
            out.append(Detection(self.last.names[int(cls)], float(c), ((x0 + x1) / 2, (y0 + y1) / 2)))
        return out


def main() -> None:
    import cv2

    from colour_detector.color_markers import REQUEST_KEYS, open_camera

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args()

    detector = InstrumentDetector(Path(args.weights))
    cap = open_camera(args.camera)
    out_dir = Path("results/yolo_live")
    banner, until = None, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            dets = detector(frame)
            ms = (time.perf_counter() - t0) * 1000
            view = detector.last.plot()
            cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(view, f"YOLO {Path(args.weights).parent.parent.name}  {len(dets)} detections  {ms:.0f} ms",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if banner and time.time() < until:
                text, bgr = banner
                h = view.shape[0]
                cv2.rectangle(view, (0, h - 34), (view.shape[1], h), bgr, -1)
                cv2.putText(view, text, (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("YOLO instruments", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in REQUEST_KEYS:  # same LOCATE rule as the state machine
                name = REQUEST_KEYS[key]
                best = max((d for d in dets if d.name == name), key=lambda d: d.conf, default=None)
                if best is None:
                    banner = (f"REQUEST {name}: MISSING -> ERROR", (0, 0, 220))
                elif best.conf < CONF_THRESHOLD:
                    banner = (f"REQUEST {name}: UNCERTAIN ({best.conf:.2f}) -> ERROR", (0, 140, 255))
                else:
                    c = (int(best.center[0]), int(best.center[1]))
                    banner = (f"REQUEST {name}: FOUND {best.conf:.2f} at {c} -> PICK", (0, 160, 0))
                until = time.time() + 3
                print(banner[0])
            if key == ord("s") or key in REQUEST_KEYS:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{time.strftime('%H%M%S')}.png"
                cv2.imwrite(str(path), view)
                print(f"Saved {path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
