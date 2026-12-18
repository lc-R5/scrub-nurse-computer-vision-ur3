"""Shared runner of the three presence scripts: camera, single images or a folder.

Each script only builds a `checker(frame) -> (statuses, overlay)`; everything else
(camera, keys, voting over frames, saving, folder evaluation) lives here so the three
methods are compared under exactly the same conditions.

Keys in camera mode:
    1 / 2 / 3 (/ 4)  request forceps / scissors / hemostat (/ pliers): the answer is given
                     after --frames consecutive frames (FOUND, MISSING or UNCERTAIN)
    s  save a snapshot (raw, annotated, JSON) to results/presence/
    t  colour tuning sliders (colour and fusion scripts)   w  write them to config/hsv_ranges.json
    q  quit
"""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from presence import tools as T

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "presence"
STATE_BGR = {"PRESENT": (0, 170, 0), "ABSENT": (90, 90, 90), "UNCERTAIN": (0, 165, 255),
             "CONFLICT": (0, 0, 230), "COLOUR_ONLY": (200, 120, 0), "NO_CLASS": (120, 0, 120)}


@dataclass
class Status:
    name: str
    state: str  # PRESENT / ABSENT / UNCERTAIN / CONFLICT / COLOUR_ONLY
    confirmed: bool  # what the robot may act on
    confidence: float
    center: tuple | None
    info: str = ""


def add_common_args(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", default=None, help="camera number or /dev/v4l/by-id/... path (default 0)")
    src.add_argument("--image", nargs="+", help="one or more image files")
    src.add_argument("--folder", help="every image in a folder; uses labels.json there if present")
    parser.add_argument("--tools", help="comma-separated names (default forceps,scissors,hemostat)")
    parser.add_argument("--all", action="store_true", help="also check the pliers (white cross)")
    parser.add_argument("--roi", help="x0,y0,x1,y1: only look inside this rectangle (tray)")
    parser.add_argument("--frames", type=int, default=10, help="consecutive frames to answer a request")
    parser.add_argument("--width", type=int, help="camera width (e.g. 1280)")
    parser.add_argument("--height", type=int, help="camera height (e.g. 960)")
    parser.add_argument("--save-dir", type=Path, default=RESULTS)
    parser.add_argument("--no-window", action="store_true", help="print only (camera mode)")
    parser.add_argument("--json", action="store_true", help="print one JSON line per image")


def parse_roi(text: str | None):
    if not text:
        return None
    vals = [int(v) for v in text.split(",")]
    if len(vals) != 4 or vals[0] >= vals[2] or vals[1] >= vals[3]:
        raise SystemExit("--roi must be x0,y0,x1,y1 with x0 < x1 and y0 < y1")
    return tuple(vals)


def open_camera(source: str, width: int | None = None, height: int | None = None) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source, cv2.CAP_V4L2)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def overlay_status(view: np.ndarray, statuses: dict, title: str, banner=None) -> np.ndarray:
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(view, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    y = h - 50 - 32 * (len(statuses) - 1)  # bottom-left: the tray's top row holds markers
    for st in statuses.values():
        tool = T.BY_NAME[st.name]
        text = f"{tool.id} {st.name:9s} {st.state:11s} {st.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(view, (6, y - 20), (14 + tw, y + 7), STATE_BGR.get(st.state, (60, 60, 60)), -1)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 32
    if banner:
        text, bgr = banner
        cv2.rectangle(view, (0, h - 36), (w, h), bgr, -1)
        cv2.putText(view, text, (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return view


def to_json(statuses: dict) -> dict:
    return {n: {"id": T.BY_NAME[n].id, "state": s.state, "confirmed": s.confirmed,
                "confidence": round(float(s.confidence), 3),
                "center": [round(float(v), 1) for v in s.center] if s.center else None, "info": s.info}
            for n, s in statuses.items()}


def save(save_dir: Path, frame, view, statuses, extra=None) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = save_dir / (time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}")
    cv2.imwrite(f"{stem}_raw.png", frame)
    cv2.imwrite(f"{stem}_annotated.png", view)
    Path(f"{stem}.json").write_text(json.dumps({"tools": to_json(statuses), **(extra or {})}, indent=2))
    return stem


class RequestVote:
    """Answer a request only after N consecutive frames (same idea as the vision node gate)."""

    def __init__(self, n: int):
        self.n, self.name, self.history = n, None, []

    def start(self, name: str):
        self.name, self.history = name, []

    def update(self, statuses: dict):
        if self.name is None:
            return None
        st = statuses[self.name]
        self.history.append(st.confirmed)
        if not st.confirmed and st.state not in ("ABSENT",):
            self.history[-1] = None  # uncertain frame
        if len(self.history) < self.n:
            return None
        h, name = self.history[-self.n:], self.name
        self.name = None
        if all(v is True for v in h):
            return name, "FOUND", (0, 150, 0)
        if all(v is False for v in h):
            return name, "MISSING", (0, 0, 200)
        return name, "UNCERTAIN (not confirmed)", (0, 140, 255)


def list_images(args) -> list[Path]:
    if args.image:
        return [Path(p) for p in args.image]
    folder = Path(args.folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))


def run_images(args, checker, title) -> int:
    paths = list_images(args)
    labels = {}
    if args.folder and (Path(args.folder) / "labels.json").exists():
        labels = json.loads((Path(args.folder) / "labels.json").read_text()).get("images", {})
    errors = checked = 0
    out_dir = args.save_dir / title.split()[0].lower()
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"Cannot read {p}")
            continue
        t0 = time.perf_counter()
        statuses, view = checker(frame)
        ms = (time.perf_counter() - t0) * 1000
        view = overlay_status(view, statuses, f"{title}  {p.name}  {ms:.0f} ms")
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{p.stem}_annotated.jpg"), view)
        marks = []
        for n, s in statuses.items():
            flag = ""
            if p.name in labels:
                expected = n in labels[p.name]["present"]
                if s.confirmed != expected:
                    flag, errors = " <-- WRONG", errors + 1
                checked += 1
            marks.append(f"{n}={s.state}({s.confidence:.2f}){flag}")
        if args.json:
            print(json.dumps({"image": p.name, "ms": round(ms, 1), "tools": to_json(statuses)}))
        else:
            print(f"{p.name:30s} {ms:6.0f} ms  " + "  ".join(marks))
    if checked:
        print(f"\nLabelled decisions: {checked - errors}/{checked} correct "
              f"(a decision is correct when 'confirmed' equals the truth)")
    print(f"Annotated images: {out_dir}")
    return errors


def run_camera(args, checker, title, tools, tuner_factory=None, on_write=None) -> None:
    cap = open_camera(args.camera or "0", args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera} (wrong number, or another program uses it)")
    vote, banner, until = RequestVote(args.frames), None, 0.0
    keys = {ord(str(t.id)): t.name for t in tools}
    tuner = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                break
            if tuner:
                tuner.update()
            t0 = time.perf_counter()
            statuses, view = checker(frame)
            ms = (time.perf_counter() - t0) * 1000
            answer = vote.update(statuses)
            if answer:
                name, verdict, bgr = answer
                banner, until = (f"REQUEST {T.BY_NAME[name].id} {name}: {verdict}", bgr), time.time() + 3
                print(banner[0])
                save(args.save_dir, frame, view, statuses, {"request": name, "verdict": verdict})
            if vote.name:
                banner, until = (f"REQUEST {vote.name}: checking {len(vote.history)}/{vote.n} frames",
                                 (80, 80, 80)), time.time() + 1
            if time.time() > until:
                banner = None
            if args.no_window:
                if answer:
                    print(json.dumps(to_json(statuses)))
                continue
            view = overlay_status(view, statuses, f"{title}  {ms:.0f} ms   keys: "
                                  + " ".join(f"{t.id}={t.name}" for t in tools) + "  s=save q=quit", banner)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in keys and vote.name is None:
                vote.start(keys[key])
            elif key == ord("s"):
                print(f"Saved {save(args.save_dir, frame, view, statuses)}_*")
            elif key == ord("t") and tuner_factory:
                if tuner:
                    tuner.close()
                    tuner = None
                else:
                    tuner = tuner_factory()
            elif key == ord("w") and on_write:
                on_write()
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


def run(args, checker, title, tools, tuner_factory=None, on_write=None) -> None:
    if args.image or args.folder:
        raise SystemExit(1 if run_images(args, checker, title) else 0)
    if args.no_window and args.camera is None:
        args.camera = "0"
    run_camera(args, checker, title, tools, tuner_factory, on_write)
