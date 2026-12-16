"""Review and correct the automatic labels.

Usage:
    python -m dataset.review                 # all sessions, images not yet reviewed
    python -m dataset.review --session s06   # one session
    python -m dataset.review --all           # include already reviewed images
    python -m dataset.review --relabel       # first re-run auto-labelling on images not yet
                                              # reviewed (e.g. after fixing the colour values)

Mouse:
    left drag      draw a new box with the current class
    right click    delete the box under the cursor
Keys:
    1 / 2 / 3 / 4  pliers / scissors / forceps / hemostat: renames the box under the cursor,
                   or sets the class for new boxes if the cursor is not on a box
    space / enter  accept and go to the next image
    p              previous image
    x              reject the image (moved to <session>/rejected/)
    q              save and quit
White boxes are "unknown" (no-sticker sessions, or touching objects): name them with 1/2/3/4.
"""
import argparse
from pathlib import Path

import cv2

import json

from colour_detector.color_markers import load_ranges
from dataset.autolabel import CLASS_BGR, CLASSES, draw_boxes, propose, read_annotation, write_annotation
from dataset.capture import RAW_DIR

WIN = "Review"


class State:
    def __init__(self):
        self.boxes, self.mouse, self.drag_start, self.drag_end = [], (0, 0), None, None
        self.current = 0

    def box_at(self, x, y):
        for i in range(len(self.boxes) - 1, -1, -1):
            _, bx, by, bw, bh = self.boxes[i]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return i
        return None


def on_mouse(event, x, y, _flags, st: State):
    st.mouse = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        st.drag_start, st.drag_end = (x, y), (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and st.drag_start:
        st.drag_end = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and st.drag_start:
        (x0, y0), (x1, y1) = st.drag_start, (x, y)
        if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
            st.boxes.append([st.current, min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)])
        st.drag_start = st.drag_end = None
    elif event == cv2.EVENT_RBUTTONDOWN:
        i = st.box_at(x, y)
        if i is not None:
            st.boxes.pop(i)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--relabel", action="store_true")
    parser.add_argument("--threshold", type=int, default=None, help="diff threshold for --relabel")
    args = parser.parse_args()

    sessions = [RAW_DIR / args.session] if args.session else sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    items = [p for s in sessions for p in sorted(s.glob("[0-9]*.png"))]
    if args.relabel:
        ranges, changed = load_ranges(), 0
        for p in items:
            ann = read_annotation(p.with_suffix(".json"))
            bg = cv2.imread(str(p.parent / "background.png"))
            if ann.get("reviewed") or bg is None:
                continue
            meta = p.parent / "session.json"
            stickers = json.loads(meta.read_text()).get("stickers", True) if meta.exists() else True
            kwargs = {"threshold": args.threshold} if args.threshold else {}
            boxes, flags, _ = propose(cv2.imread(str(p)), bg, ranges, stickers, **kwargs)
            changed += boxes != ann["boxes"]
            write_annotation(p.with_suffix(".json"), boxes, flags)
        print(f"Re-labelled; {changed} images got different boxes")
    if not args.all:
        items = [p for p in items if not read_annotation(p.with_suffix(".json")).get("reviewed")]
    if not items:
        raise SystemExit("Nothing to review.")
    print(f"{len(items)} images to review")

    st = State()
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse, st)
    i = 0
    while 0 <= i < len(items):
        path = items[i]
        ann = read_annotation(path.with_suffix(".json"))
        st.boxes = [list(b) for b in ann["boxes"]]
        img = cv2.imread(str(path))
        action = None
        while action is None:
            view = draw_boxes(img, st.boxes)
            if st.drag_start:
                cv2.rectangle(view, st.drag_start, st.drag_end, CLASS_BGR[st.current], 1)
            unknown = sum(b[0] < 0 for b in st.boxes)
            bar = (f"{path.parent.name}/{path.name}  {i + 1}/{len(items)}  new box: {CLASSES[st.current]}"
                   + (f"  UNKNOWN: {unknown}" if unknown else ""))
            cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(view, bar, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(WIN, view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                cls = key - ord("1")
                j = st.box_at(*st.mouse)
                if j is not None:
                    st.boxes[j][0] = cls
                else:
                    st.current = cls
            elif key in (ord(" "), 13, 10):
                action = "next"
            elif key == ord("p"):
                action = "prev"
            elif key == ord("x"):
                action = "reject"
            elif key == ord("q"):
                action = "quit"

        if action == "reject":
            rejected = path.parent / "rejected"
            rejected.mkdir(exist_ok=True)
            path.rename(rejected / path.name)
            path.with_suffix(".json").rename(rejected / path.with_suffix(".json").name)
            items.pop(i)
            continue
        write_annotation(path.with_suffix(".json"), st.boxes, [], reviewed=True)
        if action == "quit":
            break
        i += 1 if action == "next" else -1
        i = max(i, 0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
