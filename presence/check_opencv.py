"""Script 1 of 3: is each instrument on the tray? Colour crosses only (OpenCV, no AI).

Usage (from the repository root):
    python -m presence.check_opencv --camera 2                       # live, keys 1/2/3
    python -m presence.check_opencv --camera 2 --width 1280 --height 960
    python -m presence.check_opencv --folder tests/data/lab_2026-12-17   # evaluate on photos
    python -m presence.check_opencv --image snap.png --all           # also the pliers (white)

States: PRESENT (one cross of that colour, shape score >= 0.5), ABSENT, UNCERTAIN
(two crosses of the same colour, or a blob that is almost a cross: score 0.3-0.5).
Colour values: config/hsv_ranges.json (re-measure them with `python -m presence.calibrate`).
"""
import argparse

import cv2

from presence import colour as C
from presence import tools as T
from presence.cli import Status, add_common_args, parse_roi, run

UNCERTAIN_FROM = 0.3


def statuses_from_colour(results: dict) -> dict[str, Status]:
    out = {}
    for name, r in results.items():
        mk = r.marker
        if r.present and r.candidates == 1:
            out[name] = Status(name, "PRESENT", True, r.confidence, mk.center, f"cross score {r.confidence:.2f}")
        elif r.present:
            out[name] = Status(name, "UNCERTAIN", False, r.confidence, mk.center,
                               f"{r.candidates} crosses of colour {r.colour}")
        elif r.confidence >= UNCERTAIN_FROM:
            out[name] = Status(name, "UNCERTAIN", False, r.confidence, None, f"best blob score {r.confidence:.2f}")
        else:
            out[name] = Status(name, "ABSENT", False, r.confidence, None, "no cross of this colour")
    return out


def make_checker(tools, ranges, roi=None, show_masks=False):
    def checker(frame):
        results, masks = C.check(frame, ranges, tools, roi)
        view = C.draw(frame, results)
        if roi:
            cv2.rectangle(view, roi[:2], roi[2:], (0, 255, 255), 1)
        if show_masks:
            cv2.imshow("Masks", C.masks_view(frame, masks))
        return statuses_from_colour(results), view
    return checker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--masks", action="store_true", help="show the colour masks window (camera mode)")
    args = parser.parse_args()
    tools = T.select(args.tools, args.all)
    ranges = C.load_ranges()
    checker = make_checker(tools, ranges, parse_roi(args.roi), args.masks and not (args.image or args.folder))

    def tuner_factory():  # the sliders edit `ranges` in place, so the checker sees them at once
        from colour_detector.color_markers import Tuner
        return Tuner(ranges)

    def on_write():
        C.save_ranges(ranges, note=f"HSV ranges written to {C.CONFIG_PATH}")

    run(args, checker, "OpenCV colour check", tools, tuner_factory, on_write)


if __name__ == "__main__":
    main()
