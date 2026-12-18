"""Phase 1: detect coloured stickers (red, green, blue, white) with OpenCV.

Pipeline per frame:
    blur -> BGR to HSV -> colour threshold -> morphology -> contours
    -> keep the best CROSS-shaped blob per colour (presence/colour.py) -> centroid

Since 17 December 2026 the markers are coloured crosses on round disks (red = forceps,
green = scissors, blue = hemostat, white = pliers). The shape and disk tests of
presence/colour.py replace the old "largest blob" rule, which reported the hemostat as
present when it was absent (grey plastic, pale table and aluminium match blue/white).

Usage (from the repository root):
    python -m colour_detector.color_markers                 # live camera 0
    python -m colour_detector.color_markers --camera 1      # another camera
    python -m colour_detector.color_markers --camera /dev/v4l/by-id/usb-...-video-index0  # stable name (Linux)
    python -m colour_detector.color_markers --image a.jpg   # a single image

Keys in live mode:
    1/2/3/4  request pliers / scissors / forceps / hemostat (shows FOUND or MISSING, auto-saves)
    s  save a snapshot (raw, annotated, masks, JSON) to results/phase1/
    t  show/hide the colour tuning panel (open by default)
    w  save the tuned values to config/hsv_ranges.json (loaded on next start)
    r  reset the values to the built-in defaults
    q  quit
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from models.yolo_detector import Detection
from presence import colour as _presence

CONFIG_PATH = Path("config/hsv_ranges.json")
RESULTS_DIR = Path("results/phase1")

# Per colour: [H_min, H_max, S_min, V_min, S_max] on the OpenCV scale (H 0-179, S and V 0-255).
# If H_min > H_max the hue range wraps around 0 (needed for red).
# Low V_min accepts pieces in shadow; low S_min accepts washed-out pieces under strong light.
# S_max is 255 for coloured stickers; white has no hue, so it is "any hue, low S, high V".
# Values measured on the lab photos of 2026-12-17: see presence/colour.py and
# docs/vision_presence.md. Re-measure on the day with `python -m presence.calibrate`.
DEFAULT_RANGES = {k: list(v) for k, v in _presence.DEFAULT_RANGES.items()}
HOLD_FRAMES = 15  # keep a marker this many frames after it disappears (~0.5 s at 30 fps)
CONFIRM_FRAMES = 3  # frames a new marker must be seen before it is shown
SMOOTHING = 0.4  # weight of the newest centre in the moving average (1 = no smoothing)
# Which instrument carries each sticker, and the key that requests it.
INSTRUMENTS = {"red": "forceps", "green": "scissors", "blue": "hemostat", "white": "pliers"}
REQUEST_KEYS = {ord("1"): "pliers", ord("2"): "scissors", ord("3"): "forceps", ord("4"): "hemostat"}
BANNER_SECONDS = 3.0
DRAW_BGR = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 80, 0), "white": (255, 255, 255)}
MIN_AREA = 150  # pixels; smaller blobs are treated as noise
KERNEL = np.ones((5, 5), np.uint8)


@dataclass
class Marker:
    color: str
    center: tuple[int, int]  # pixels
    area: float  # pixels
    bbox: tuple[int, int, int, int]  # x, y, w, h


def load_ranges() -> dict[str, list[int]]:
    ranges = {k: list(v) for k, v in DEFAULT_RANGES.items()}
    if CONFIG_PATH.exists():
        ranges.update(json.loads(CONFIG_PATH.read_text()))
    # files saved before the white sticker existed have 4 values per colour: add S_max
    return {k: list(v) + [255] * (5 - len(v)) for k, v in ranges.items()}


def color_mask(hsv: np.ndarray, h_min: int, h_max: int, s_min: int, v_min: int,
               s_max: int = 255) -> np.ndarray:
    if h_min <= h_max:
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, s_max, 255))
    else:  # hue wraps around 0
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (179, s_max, 255))
        mask |= cv2.inRange(hsv, (0, s_min, v_min), (h_max, s_max, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)  # remove speckles
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)  # fill small holes


def detect(frame: np.ndarray, ranges: dict[str, list[int]], min_area: float = MIN_AREA):
    """Return ({colour: Marker or None}, {colour: mask}).

    A colour's marker is its best cross-shaped blob on a disk (score >= 0.5), not simply
    its largest blob: see presence/colour.py.
    """
    found, masks = _presence.find_markers(frame, ranges)
    markers = {}
    for color, cands in found.items():
        good = [mk for mk in cands if mk.score >= _presence.SCORE_MIN and mk.area >= min_area]
        mk = good[0] if good else None
        markers[color] = Marker(color, mk.center, mk.area, mk.bbox) if mk else None
    return markers, masks


def to_detections(markers: dict) -> list[Detection]:
    """Convert colour markers to the Detection objects the state machine uses.

    A sticker is either found or not, so confidence is 1.0.
    """
    return [Detection(INSTRUMENTS.get(c, c), 1.0, mk.center)
            for c, mk in markers.items() if mk is not None]


def locate(markers: dict, instrument: str) -> Detection | None:
    """Same rule as the LOCATE state: best detection with the requested name."""
    matches = [d for d in to_detections(markers) if d.name == instrument]
    return max(matches, key=lambda d: d.conf, default=None)


def request_banner(instrument: str, found: Detection | None) -> tuple[str, tuple]:
    if found is None:
        return f"REQUEST {instrument}: MISSING -> ERROR", (0, 0, 220)
    return f"REQUEST {instrument}: FOUND at {found.center} -> PICK", (0, 160, 0)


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


def annotate(frame: np.ndarray, markers: dict, latency_ms: float,
             highlight: str | None = None, banner: tuple[str, tuple] | None = None) -> np.ndarray:
    out = frame.copy()
    for color, mk in markers.items():
        if mk is None:
            continue
        name = INSTRUMENTS.get(color, color)
        x, y, w, h = mk.bbox
        thick = 4 if name == highlight else 2
        if name == highlight:
            cv2.circle(out, mk.center, max(w, h), (0, 255, 255), 2)
        cv2.rectangle(out, (x, y), (x + w, y + h), DRAW_BGR[color], thick)
        cv2.drawMarker(out, mk.center, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, f"{name} {mk.center}", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, DRAW_BGR[color], 2)
    status = "  ".join(f"{INSTRUMENTS.get(c, c)}:{'OK' if m else 'MISSING'}"
                       for c, m in markers.items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, f"{status}   {latency_ms:.1f} ms", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if banner:
        text, bgr = banner
        h = out.shape[0]
        cv2.rectangle(out, (0, h - 34), (out.shape[1], h), bgr, -1)
        cv2.putText(out, text, (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    else:
        cv2.putText(out, "1=pliers 2=scissors 3=forceps 4=hemostat  s=save  q=quit", (8, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def masks_view(frame: np.ndarray, masks: dict) -> np.ndarray:
    """Each colour's mask painted in its colour, on black."""
    view = np.zeros_like(frame)
    for color, mask in masks.items():
        view[mask > 0] = DRAW_BGR[color]
    return view


def save_snapshot(frame, annotated, masks, markers, latency_ms, extra=None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / (time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}")
    cv2.imwrite(f"{stem}_raw.png", frame)
    cv2.imwrite(f"{stem}_annotated.png", annotated)
    cv2.imwrite(f"{stem}_masks.png", masks_view(frame, masks))
    data = {INSTRUMENTS.get(c, c): (asdict(m) if m else None) for c, m in markers.items()}
    record = {"latency_ms": latency_ms, "markers": data, **(extra or {})}
    Path(f"{stem}.json").write_text(json.dumps(record, indent=2))
    return stem


class Tuner:
    """Colour tuning panel: sliders for all three colours at once.

    Each colour has H min, H max (hue band), S min (raise to reject grey/white or
    washed-out areas) and V min (lower to accept pieces in shadow). The panel image
    shows each colour's hue band and its current values.
    """
    WIN = "Colour tuning"
    FIELDS = [("H min", 179), ("H max", 179), ("S min", 255), ("V min", 255), ("S max", 255)]

    def __init__(self, ranges):
        self.ranges = ranges
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        for color, values in ranges.items():
            for (name, top), v in zip(self.FIELDS, values):
                cv2.createTrackbar(f"{color} {name}", self.WIN, v, top, lambda _: None)

    def update(self):
        for color in self.ranges:
            self.ranges[color] = [cv2.getTrackbarPos(f"{color} {n}", self.WIN)
                                  for n, _ in self.FIELDS]
        cv2.imshow(self.WIN, self.legend())

    def set(self, ranges):
        for color, values in ranges.items():
            for (name, _), v in zip(self.FIELDS, values):
                cv2.setTrackbarPos(f"{color} {name}", self.WIN, v)

    def legend(self) -> np.ndarray:
        """One row per colour: hue strip (selected band bright) + current values."""
        row_h, width = 34, 540
        img = np.full((row_h * len(self.ranges), width, 3), 30, np.uint8)
        hues = np.arange(180, dtype=np.uint8)
        for i, (color, (h_lo, h_hi, s_lo, v_lo, s_hi)) in enumerate(self.ranges.items()):
            inside = (hues >= h_lo) & (hues <= h_hi) if h_lo <= h_hi else (hues >= h_lo) | (hues <= h_hi)
            hsv = np.stack([hues, np.full(180, 255, np.uint8),
                            np.where(inside, 255, 60).astype(np.uint8)], axis=-1)
            strip = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2BGR)
            y = i * row_h
            img[y + 6:y + row_h - 6, 10:190] = cv2.resize(strip, (180, row_h - 12),
                                                          interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, f"{color:5s} H {h_lo}-{h_hi}  S {s_lo}-{s_hi}  V>={v_lo}", (200, y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, DRAW_BGR[color], 1)
        return img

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
        print(f"  {INSTRUMENTS.get(c, c):9s} {m.center if m else 'MISSING'}")


def available_cameras(max_index: int = 10) -> list[int]:
    """Indices of cameras that open and return a frame (OpenCV warnings silenced)."""
    devices = sorted(int(d.name[5:]) for d in Path("/dev").glob("video*") if d.name[5:].isdigit())
    candidates = devices or range(max_index)  # on Linux, only probe devices that exist
    previous = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    found = []
    try:
        for i in candidates:
            cap = cv2.VideoCapture(i)
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
            cap.release()
    finally:
        cv2.utils.logging.setLogLevel(previous)
    return found


def open_camera(source: str) -> cv2.VideoCapture:
    """Open a camera by number ("2") or by device path ("/dev/v4l/by-id/...")."""
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source, cv2.CAP_V4L2)


def run_camera(index: str, ranges) -> None:
    cap = open_camera(index)
    if not cap.isOpened():
        working = available_cameras()
        raise SystemExit(f"Cannot open camera {index} (wrong number, or another program is using it).\n"
                         f"Cameras that give an image now: {working or 'none'}")
    tuner = Tuner(ranges)  # tuning panel open by default
    stabilizer = Stabilizer()
    request, banner, banner_until = None, None, 0.0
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
            if time.time() > banner_until:
                request, banner = None, None
            annotated = annotate(frame, markers, latency, request, banner)
            cv2.imshow("Phase 1 - colour markers", annotated)
            cv2.imshow("Masks", masks_view(frame, masks))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in REQUEST_KEYS:  # simulate the surgeon requesting an instrument
                request = REQUEST_KEYS[key]
                found = locate(markers, request)
                banner, banner_until = request_banner(request, found), time.time() + BANNER_SECONDS
                print(banner[0])
                annotated = annotate(frame, markers, latency, request, banner)
                result = {"request": request, "found": found is not None,
                          "position_px": found.center if found else None,
                          "next_state": "PICK" if found else "ERROR"}
                print(f"Saved {save_snapshot(frame, annotated, masks, markers, latency, result)}_*")
            elif key == ord("s"):
                print(f"Saved {save_snapshot(frame, annotated, masks, markers, latency)}_*")
            elif key == ord("t"):
                if tuner:
                    tuner.close()
                    tuner = None
                else:
                    tuner = Tuner(ranges)
            elif key == ord("r"):  # back to the built-in defaults
                ranges.update({k: list(v) for k, v in DEFAULT_RANGES.items()})
                if tuner:
                    tuner.set(ranges)
                print("HSV ranges reset to defaults")
            elif key == ord("w"):
                CONFIG_PATH.parent.mkdir(exist_ok=True)
                CONFIG_PATH.write_text(json.dumps(ranges, indent=2))
                print(f"HSV ranges written to {CONFIG_PATH}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0",
                        help="camera number, or a stable path such as /dev/v4l/by-id/usb-...-video-index0")
    parser.add_argument("--image")
    args = parser.parse_args()
    ranges = load_ranges()
    if args.image:
        run_image(args.image, ranges)
    else:
        run_camera(args.camera, ranges)


if __name__ == "__main__":
    main()
