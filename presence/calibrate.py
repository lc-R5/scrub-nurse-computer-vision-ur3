"""Re-measure the HSV ranges on the day, from one frame with every marker visible.

Usage (from the repository root), with ALL instruments on the tray and the camera at its
detection pose (CAMERA_DETECT), nothing moving:
    python -m presence.calibrate --camera 2                 # c = calibrate, w = write, q = quit
    python -m presence.calibrate --image snap.png --write   # from a saved photo
    python -m presence.calibrate --camera 2 --colours red,green,blue

How: each cross is found with WIDE ranges plus the shape and disk tests (so the search
does not depend on the current ranges), then its pixels are measured:
    H range  = 1st-99th percentile of the cross, +-6
    S_min    = halfway between the disk around it (95th pct) and the cross (5th pct)
    V_min    = cross 2nd percentile - 25 (white: halfway between disk and tape)
By default the current ranges are only WIDENED to cover what was measured (never narrowed:
on simulated light changes, single-frame ranges were less robust than the defaults);
--replace uses the measured ranges as they are. The new ranges are checked on the same
frame (one cross per colour, nothing else) before they can be written. The previous file is kept as config/hsv_ranges.backup.json.
"""
import argparse
import json
import math

import cv2
import numpy as np

from presence import colour as C
from presence.cli import open_camera

# Never widen S below these: grey plastic reaches S 125 under the lab's blue-ish light.
S_FLOOR = {"blue": 130, "green": 60, "red": 60}
# Never widen hue past these: beyond 12 the cream disk and cardboard under warm light turn
# "red"; green and blue must not meet the blue-ish white tape / each other.
HUE_LIMIT = {"red": (155, 12), "green": (55, 100), "blue": (98, 130)}
WIDE = {"red": [150, 20, 50, 20, 255], "green": [45, 100, 60, 8, 255],
        "blue": [95, 135, 80, 30, 255], "white": [0, 179, 0, 170, 140]}


def pct(a, q):
    return float(np.percentile(a, q)) if a.size else float("nan")


def measure(frame: np.ndarray, colour: str, current: list[int]):
    """Find the cross; return (marker, cross pixels HSV, disk pixels HSV).

    Search with the current ranges first, then wider ones (the light may have changed);
    a cross counts only if it is the single good one at that width.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mk = None
    for rng in (current, _between(current, WIDE[colour]), WIDE[colour]):
        markers, _ = C.find_markers(frame, {colour: rng}, [colour], hsv=hsv)
        good = [m for m in markers[colour] if m.score >= 0.9]
        if len(good) == 1:
            mk = good[0]
            break
    if mk is None:
        return None, None, None
    inner = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(inner, [mk.contour], -1, 255, -1)
    inner = cv2.erode(inner, np.ones((5, 5), np.uint8))  # edges mix with the disk
    # the disk: a circle around the cross's centre, minus the (dilated) cross itself
    r = int(math.sqrt(mk.area) * 0.62)
    disk = np.zeros_like(inner)
    cv2.circle(disk, mk.center, r, 255, -1)
    filled = np.zeros_like(inner)
    cv2.drawContours(filled, [mk.contour], -1, 255, -1)
    disk &= cv2.bitwise_not(cv2.dilate(filled, np.ones((9, 9), np.uint8)))
    return mk, hsv[inner > 0].astype(int), hsv[disk > 0].astype(int)


def _between(a: list[int], b: list[int]) -> list[int]:
    """Halfway between the current and the wide range (hue limits stay those of `b`)."""
    return [b[0], b[1], (a[2] + b[2]) // 2, (a[3] + b[3]) // 2, (a[4] + b[4]) // 2]


def propose(colour: str, cross: np.ndarray, disk: np.ndarray) -> list[int]:
    """Ranges with generous margins: tight enough to drop the disk, loose for the light."""
    h, s, v = cross[:, 0], cross[:, 1], cross[:, 2]
    if colour == "white":
        v_disk = pct(disk[:, 2], 97) if disk.size else pct(v, 3) - 60
        v_min = int(round((pct(v, 3) + v_disk) / 2))
        s_max = int(min(140, pct(s, 98) + 20))
        return [0, 179, 0, max(120, v_min), s_max]
    if colour == "red":  # hue wraps: work in -90..89
        hw = np.where(h > 90, h - 180, h)
        h_min, h_max = int(round(pct(hw, 1) - 8)) % 180, int(round(pct(hw, 99) + 8)) % 180
    else:
        h_min, h_max = max(0, int(pct(h, 1) - 8)), min(179, int(pct(h, 99) + 8))
    s_disk = pct(disk[:, 1], 95) if disk.size else 0.0
    s_min = int(min(max(40.0, s_disk + 20), pct(s, 5) - 10))
    v_min = max(8, int(pct(v, 1) - 35))
    return [h_min, h_max, max(40, s_min), v_min, 255]


def widen(colour: str, cur: list[int], meas: list[int], disk: np.ndarray) -> list[int]:
    """Only widen the current range so that it covers what was measured.

    The default ranges plus the shape and disk tests were robust on all simulated light
    changes, while ranges measured on a single frame were narrower and less robust. So by
    default the calibration never narrows a limit; it only opens it where today's light
    puts the sticker outside it, and never past the disk (S) of the marker.
    """
    if colour == "white":
        return [0, 179, 0, min(cur[3], meas[3]), max(cur[4], meas[4])]

    def hue_span(lo, hi):  # list of hues covered, wrap-aware
        return set(range(lo, hi + 1)) if lo <= hi else set(range(lo, 180)) | set(range(0, hi + 1))
    hues = hue_span(cur[0], cur[1]) | hue_span(meas[0], meas[1])
    lo_lim, hi_lim = HUE_LIMIT.get(colour, (0, 179))
    if colour == "red":
        signed = sorted(h - 180 if h > 90 else h for h in hues)
        h_min, h_max = max(signed[0], lo_lim - 180) % 180, min(signed[-1], hi_lim) % 180
    else:
        h_min, h_max = max(min(hues), lo_lim), min(max(hues), hi_lim)
    s_floor = int(pct(disk[:, 1], 95) + 15) if disk is not None and disk.size else 40
    s_min = max(min(cur[2], meas[2]), min(cur[2], s_floor), cur[2] - 40,  # widen S by 40 at most
                min(cur[2], S_FLOOR.get(colour, 40)))
    return [h_min, h_max, s_min, min(cur[3], meas[3]), max(cur[4], meas[4])]


def calibrate(frame: np.ndarray, colours, current: dict, replace: bool = False) -> tuple[dict, list[str]]:
    new, report = dict(current), []
    for colour in colours:
        mk, cross, disk = measure(frame, colour, current[colour])
        if mk is None:
            report.append(f"{colour:5s}: NO cross found (is the instrument on the tray, sticker visible?) "
                          f"-> kept {current[colour]}")
            continue
        meas = propose(colour, cross, disk)
        new[colour] = meas if replace else widen(colour, current[colour], meas, disk)
        report.append(f"{colour:5s}: cross at {mk.center} score {mk.score:.2f}  "
                      f"H {int(pct(cross[:, 0], 1))}-{int(pct(cross[:, 0], 99))} "
                      f"S {int(pct(cross[:, 1], 5))}+ V {int(pct(cross[:, 2], 2))}+ "
                      f"(disk S95 {int(pct(disk[:, 1], 95)) if disk.size else '-'})  "
                      f"{current[colour]} -> {new[colour]}")
    return new, report


def verify(frame, ranges, colours) -> list[str]:
    problems = []
    markers, _ = C.find_markers(frame, ranges, colours)
    for colour in colours:
        good = [m for m in markers[colour] if m.score >= C.SCORE_MIN]
        if len(good) != 1:
            problems.append(f"{colour}: {len(good)} crosses with the new ranges (expected 1)")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera")
    src.add_argument("--image")
    parser.add_argument("--colours", default="red,green,blue,white")
    parser.add_argument("--write", action="store_true", help="image mode: write config if the check passes")
    parser.add_argument("--replace", action="store_true",
                        help="use the measured ranges as they are (default: only widen the current ones)")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    args = parser.parse_args()
    colours = [c.strip() for c in args.colours.split(",")]
    current = C.load_ranges()

    def do(frame):
        new, report = calibrate(frame, colours, current, args.replace)
        print("\n".join(report))
        problems = verify(frame, new, colours)
        print("Check on this frame: " + ("OK" if not problems else "; ".join(problems)))
        return new, problems

    def write(new):
        backup = C.CONFIG_PATH.with_name("hsv_ranges.backup.json")
        if C.CONFIG_PATH.exists():
            backup.write_text(C.CONFIG_PATH.read_text())
        C.save_ranges(new, note=f"Written {C.CONFIG_PATH} (previous values in {backup.name})")
        current.update(new)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Cannot read {args.image}")
        new, problems = do(frame)
        print(json.dumps(new))
        if args.write:
            if problems:
                raise SystemExit("Not written: fix the problems above (all instruments visible?)")
            write(new)
        return

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    pending = None
    print("Put ALL instruments on the tray. c = calibrate on this frame, w = write, q = quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ranges = pending[0] if pending else current
            results, _ = C.check(frame, ranges, _tools(colours))
            view = C.draw(frame, results)
            cv2.putText(view, "c=calibrate  w=write  q=quit" + ("   (new values shown, not written)" if pending else ""),
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("HSV calibration", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                pending = do(frame)
            elif key == ord("w"):
                if pending is None:
                    print("Press c first")
                elif pending[1]:
                    print("Not written: the check failed on the calibration frame")
                else:
                    write(pending[0])
                    pending = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _tools(colours):
    from presence.tools import BY_COLOUR
    return [BY_COLOUR[c] for c in colours if c in BY_COLOUR]


if __name__ == "__main__":
    main()
