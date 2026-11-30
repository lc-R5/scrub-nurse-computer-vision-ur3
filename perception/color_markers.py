"""Phase 1: detect coloured stickers (red, green, blue) with OpenCV.

Pipeline per frame:
    blur -> BGR to HSV -> colour threshold -> morphology -> contours
    -> keep the largest blob per colour -> centroid (image moments)

Usage (from the repository root):
    python -m perception.color_markers                 # live camera 0
    python -m perception.color_markers --camera 1      # another camera
    python -m perception.color_markers --image a.jpg   # a single image

Keys in live mode:
    s  save a snapshot (raw, annotated, masks, JSON) to results/phase1/
    t  show/hide the HSV tuning sliders
    w  write the tuned HSV values to config/hsv_ranges.json
    q  quit
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

CONFIG_PATH = Path("config/hsv_ranges.json")
RESULTS_DIR = Path("results/phase1")

# Per colour: [H_min, H_max, S_min, V_min] on the OpenCV scale (H 0-179, S and V 0-255).
# If H_min > H_max the hue range wraps around 0 (needed for red).
# Low V_min accepts pieces in shadow; low S_min accepts washed-out pieces under strong light.
DEFAULT_RANGES = {
    "red": [165, 12, 80, 40],
    "green": [35, 90, 50, 35],
    "blue": [90, 135, 70, 35],
}
HOLD_FRAMES = 15  # keep a marker this many frames after it disappears (~0.5 s at 30 fps)
CONFIRM_FRAMES = 3  # frames a new marker must be seen before it is shown
SMOOTHING = 0.4  # weight of the newest centre in the moving average (1 = no smoothing)
DRAW_BGR = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 80, 0)}
MIN_AREA = 150  # pixels; smaller blobs are treated as noise
KERNEL = np.ones((5, 5), np.uint8)


@dataclass
class Marker:
    color: str
    center: tuple[int, int]  # pixels
    area: float  # pixels
    bbox: tuple[int, int, int, int]  # x, y, w, h


def load_ranges() -> dict[str, list[int]]:
    if CONFIG_PATH.exists():
        return {**DEFAULT_RANGES, **json.loads(CONFIG_PATH.read_text())}
    return {k: list(v) for k, v in DEFAULT_RANGES.items()}


def color_mask(hsv: np.ndarray, h_min: int, h_max: int, s_min: int, v_min: int) -> np.ndarray:
    if h_min <= h_max:
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, 255, 255))
    else:  # hue wraps around 0
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (179, 255, 255))
        mask |= cv2.inRange(hsv, (0, s_min, v_min), (h_max, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)  # remove speckles
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)  # fill small holes


def detect(frame: np.ndarray, ranges: dict[str, list[int]], min_area: float = MIN_AREA):
    """Return ({colour: Marker or None}, {colour: mask})."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    markers, masks = {}, {}
    for color, rng in ranges.items():
        mask = color_mask(hsv, *rng)
        masks[color] = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not contours:
            markers[color] = None  # missing piece
            continue
        c = max(contours, key=cv2.contourArea)
        m = cv2.moments(c)
        center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
        bbox = tuple(int(v) for v in cv2.boundingRect(c))
        markers[color] = Marker(color, center, float(cv2.contourArea(c)), bbox)
    return markers, masks


class Stabilizer:
    """Temporal filter so markers don't flicker when the light changes.

    - A marker appears only after CONFIRM_FRAMES consecutive detections.
    - It is kept for HOLD_FRAMES frames after it stops being detected.
    - Its centre is an exponential moving average, so it doesn't jitter.
    """

    def __init__(self, hold=HOLD_FRAMES, confirm=CONFIRM_FRAMES, alpha=SMOOTHING):
        self.hold, self.confirm, self.alpha = hold, confirm, alpha
        self.shown: dict[str, Marker] = {}
        self.hits: dict[str, int] = {}
        self.misses: dict[str, int] = {}

    def update(self, markers: dict) -> dict:
        out = {}
        for color, mk in markers.items():
            prev = self.shown.get(color)
            if mk is not None:
                self.hits[color] = self.hits.get(color, 0) + 1
                self.misses[color] = 0
                if prev is not None:
                    a = self.alpha
                    cx = round(a * mk.center[0] + (1 - a) * prev.center[0])
                    cy = round(a * mk.center[1] + (1 - a) * prev.center[1])
                    self.shown[color] = Marker(color, (cx, cy), mk.area, mk.bbox)
                elif self.hits[color] >= self.confirm:
                    self.shown[color] = mk
            else:
                self.misses[color] = self.misses.get(color, 0) + 1
                if self.misses[color] > self.hold:  # really gone: reset
                    self.shown.pop(color, None)
                    self.hits[color] = 0
            out[color] = self.shown.get(color)
        return out


def annotate(frame: np.ndarray, markers: dict, latency_ms: float) -> np.ndarray:
    out = frame.copy()
    for color, mk in markers.items():
        if mk is None:
            continue
        x, y, w, h = mk.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), DRAW_BGR[color], 2)
        cv2.drawMarker(out, mk.center, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, f"{color} {mk.center}", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, DRAW_BGR[color], 2)
    status = "  ".join(f"{c}:{'OK' if m else 'MISSING'}" for c, m in markers.items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, f"{status}   {latency_ms:.1f} ms", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def masks_view(frame: np.ndarray, masks: dict) -> np.ndarray:
    """Each colour's mask painted in its colour, on black."""
    view = np.zeros_like(frame)
    for color, mask in masks.items():
        view[mask > 0] = DRAW_BGR[color]
    return view


def save_snapshot(frame, annotated, masks, markers, latency_ms) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"{stem}_raw.png", frame)
    cv2.imwrite(f"{stem}_annotated.png", annotated)
    cv2.imwrite(f"{stem}_masks.png", masks_view(frame, masks))
    data = {c: (asdict(m) if m else None) for c, m in markers.items()}
    Path(f"{stem}.json").write_text(json.dumps({"latency_ms": latency_ms, "markers": data}, indent=2))
    return stem


class Tuner:
    """Trackbar window to adjust one colour's HSV range at a time."""
    WIN = "HSV tuning"
    FIELDS = [("H min", 179), ("H max", 179), ("S min", 255), ("V min", 255)]

    def __init__(self, ranges):
        self.ranges, self.colors, self.current = ranges, list(ranges), -1
        cv2.namedWindow(self.WIN)
        cv2.createTrackbar("colour 0=R 1=G 2=B", self.WIN, 0, len(self.colors) - 1, lambda _: None)
        for name, top in self.FIELDS:
            cv2.createTrackbar(name, self.WIN, 0, top, lambda _: None)

    def update(self):
        idx = cv2.getTrackbarPos("colour 0=R 1=G 2=B", self.WIN)
        color = self.colors[idx]
        if idx != self.current:  # colour switched: load its values into the sliders
            self.current = idx
            for (name, _), v in zip(self.FIELDS, self.ranges[color]):
                cv2.setTrackbarPos(name, self.WIN, v)
        self.ranges[color] = [cv2.getTrackbarPos(n, self.WIN) for n, _ in self.FIELDS]

    def close(self):
        cv2.destroyWindow(self.WIN)


def run_image(path: str, ranges) -> None:
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Cannot read {path}")
    t0 = time.perf_counter()
    markers, masks = detect(frame, ranges)
    latency = (time.perf_counter() - t0) * 1000
    annotated = annotate(frame, markers, latency)
    print(f"Saved {save_snapshot(frame, annotated, masks, markers, latency)}_*")
    for c, m in markers.items():
        print(f"  {c:5s} {m.center if m else 'MISSING'}")


def run_camera(index: int, ranges) -> None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {index}. Try --camera 1")
    tuner = None
    stabilizer = Stabilizer()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if tuner:
                tuner.update()
            t0 = time.perf_counter()
            raw, masks = detect(frame, ranges)
            markers = stabilizer.update(raw)
            latency = (time.perf_counter() - t0) * 1000
            annotated = annotate(frame, markers, latency)
            cv2.imshow("Phase 1 - colour markers", annotated)
            cv2.imshow("Masks", masks_view(frame, masks))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                print(f"Saved {save_snapshot(frame, annotated, masks, markers, latency)}_*")
            elif key == ord("t"):
                if tuner:
                    tuner.close()
                    tuner = None
                else:
                    tuner = Tuner(ranges)
            elif key == ord("w"):
                CONFIG_PATH.parent.mkdir(exist_ok=True)
                CONFIG_PATH.write_text(json.dumps(ranges, indent=2))
                print(f"HSV ranges written to {CONFIG_PATH}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--image")
    args = parser.parse_args()
    ranges = load_ranges()
    if args.image:
        run_image(args.image, ranges)
    else:
        run_camera(args.camera, ranges)


if __name__ == "__main__":
    main()
