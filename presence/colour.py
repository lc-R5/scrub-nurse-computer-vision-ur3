"""Colour-sticker presence check (OpenCV only), with a CROSS shape test.

Pipeline per frame and colour:
    blur -> BGR to HSV -> colour threshold -> morphology -> contours
    -> shape test of every blob (is it a cross?) -> best blob = the marker

Why a shape test: a colour threshold alone also fires on other things of that colour. In
the lab photos of 17 December 2026 the grey plastic of the pliers and the hemostat turns
blue-ish under the cool light (S up to ~125), skin and cardboard reach the red hues, and
aluminium profiles are as white as the white tape. None of them is a cross. A cross has
a very stable signature in all eight photos:

    property                          8 lab photos (all 16 crosses)   accepted
    4 deep concavities (inner corners)  4                             4 (3 = partly hidden)
    aspect ratio of the rotated box     0.82 - 1.00                   >= 0.6
    area / rotated box area ("fill")    0.52 - 0.62                   0.42 - 0.75
    area / convex hull ("solidity")     0.66 - 0.77                   0.55 - 0.88
    area / image area                   0.85 % - 1.6 %                0.15 % - 8 %

Second test, the disk: the cross is printed on a plain round disk, so the image just
outside its 4 inner corners (between the arms) must be the disk: not the sticker colour,
not dark, not very saturated, and alike in the 4 places. Velcro, aluminium profiles or a
sleeve fail it even when a blob happens to look like a cross.

Each blob gets a score in [0, 1] (product of soft memberships of both tests); a marker is
present when its best blob scores >= SCORE_MIN. The score is the "colour confidence" used
by the fusion.

HSV ranges: config/hsv_ranges.json, [H_min, H_max, S_min, V_min, S_max] on the OpenCV
scale (H 0-179). H_min > H_max wraps around 0 (red). The defaults below were measured on
the lab photos (see docs/vision_presence.md); `python -m presence.calibrate` re-measures
them on the day.
"""
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "hsv_ranges.json"

# Measured on the 8 lab photos of 2026-12-17 (sticker pixels, 0.5-99.5 percentiles):
#   red    H 169..6 (wraps)  S 82-252  V 55-160   cardboard reaches H 5-8 (shape test rejects it)
#   green  H 74..100         S 75-255  V 34-138   very dark under the tray light
#   blue   H 105..111        S 101-255 V 108-250  grey plastic: H 104-110, S up to 125 (!)
#   white  H 92..107         S 40-87   V 239-255  blue-ish, over-exposed tape; grey disk V <= 190
# Choices (checked on 768 decisions with simulated light changes, evaluation/eval_presence.py):
#   red    H from 160: a cooler light turns the pink-red sticker magenta
#   green  S >= 110: the blue-ish white tape (H 92-107) is then never green; V >= 12: gamma
#   blue   S >= 150: above the grey plastic; if a blue-ish light makes the grey disk blue too,
#          _split_disk() separates the (more saturated) cross from its disk
#   white  V >= 225, S <= 90, both adapted to exposure and tint at run time (adaptive_white)
DEFAULT_RANGES = {
    "red": [160, 10, 85, 45, 255],
    "green": [62, 96, 110, 12, 255],
    "blue": [100, 125, 150, 60, 255],
    "white": [0, 179, 0, 225, 90],
}
DRAW_BGR = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 80, 0), "white": (255, 255, 255)}

SCORE_MIN = 0.5  # a blob is a marker from this score
AREA_FRAC = (0.0015, 0.08)  # blob area / image area (hard limits)
MIN_AREA_PX = 150  # never consider smaller blobs (noise)
DEFECT_DEPTH = 0.12  # a concavity counts if deeper than this x sqrt(area)


@dataclass
class Marker:
    colour: str
    center: tuple[int, int]  # pixels
    area: float  # pixels
    bbox: tuple[int, int, int, int]  # x, y, w, h
    score: float  # 0..1, cross-likeness
    metrics: dict = field(default_factory=dict)
    contour: np.ndarray | None = field(default=None, repr=False)

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("contour", None)
        return d


@dataclass
class ColourResult:
    colour: str
    present: bool
    confidence: float  # best blob score, 0 if none
    marker: Marker | None
    candidates: int  # blobs that pass SCORE_MIN (more than 1 = suspicious)


def load_ranges(path: Path = CONFIG_PATH) -> dict[str, list[int]]:
    """Defaults, overridden by the JSON file. Old files with 4 values get S_max = 255."""
    ranges = {k: list(v) for k, v in DEFAULT_RANGES.items()}
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text())
        ranges.update({k: list(v) for k, v in data.items() if not k.startswith("_")})
    return {k: (list(v) + [255] * (5 - len(v)))[:5] for k, v in ranges.items()}


def save_ranges(ranges: dict, path: Path = CONFIG_PATH, note: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'  "{k}": {json.dumps([int(x) for x in v])}' for k, v in ranges.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")  # one colour per line: easy to diff
    if note:
        print(note)


def colour_mask(hsv: np.ndarray, h_min: int, h_max: int, s_min: int, v_min: int,
                s_max: int = 255) -> np.ndarray:
    if h_min <= h_max:
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, s_max, 255))
    else:  # hue wraps around 0 (red)
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (179, s_max, 255))
        mask |= cv2.inRange(hsv, (0, s_min, v_min), (h_max, s_max, 255))
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)  # remove speckles
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)  # fill small holes (tape seams)


def _band(x: float, lo: float, hi: float, soft: float) -> float:
    """1 inside [lo, hi], falling linearly to 0 at lo-soft / hi+soft."""
    if lo <= x <= hi:
        return 1.0
    d = lo - x if x < lo else x - hi
    return max(0.0, 1.0 - d / soft)


def concavities(contour: np.ndarray, area: float) -> list[tuple[float, tuple[int, int]]]:
    """Convexity defects as (depth / sqrt(area), deepest point), deepest first.

    For a cross the 4 deepest points are its inner corners, on the diagonals between arms.
    """
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 4:
        return []
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:  # self-intersecting contour
        return []
    if defects is None:
        return []
    # OpenCV 4 returns (N, 1, 4), OpenCV 5 returns (N, 4): reshape works for both.
    pts = contour.reshape(-1, 2)
    out = [(d / 256.0 / math.sqrt(area), (int(pts[f][0]), int(pts[f][1])))
           for _, _, f, d in defects.reshape(-1, 4).tolist()]
    return sorted(out, key=lambda x: x[0], reverse=True)


def cross_score(contour: np.ndarray, image_area: float) -> tuple[float, dict]:
    area = float(cv2.contourArea(contour))
    frac = area / image_area
    if area < MIN_AREA_PX or not (AREA_FRAC[0] <= frac <= AREA_FRAC[1]):
        return 0.0, {"area_frac": frac}
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    if hull_area <= 0 or w <= 0 or h <= 0:
        return 0.0, {"area_frac": frac}
    solidity = area / hull_area
    aspect = min(w, h) / max(w, h)
    fill = area / (w * h)
    corners = [p for d, p in concavities(contour, area) if d >= DEFECT_DEPTH]
    deep = len(corners)
    s_defects = 1.0 if deep in (4, 5) else 0.6 if deep == 3 else 0.0
    s_aspect = _band(aspect, 0.6, 1.0, 0.2)
    s_fill = _band(fill, 0.42, 0.75, 0.12)
    s_solid = _band(solidity, 0.55, 0.88, 0.1)
    score = s_defects * s_aspect * s_fill * s_solid
    metrics = {"area_frac": round(frac, 5), "solidity": round(solidity, 3), "aspect": round(aspect, 3),
               "fill": round(fill, 3), "concavities": deep, "_corners": corners[:4]}
    return score, metrics


def disk_score(contour: np.ndarray, corners: list, hsv: np.ndarray, mask: np.ndarray,
               corner_s_max: float = 140, corner_v_min: float = 70) -> tuple[float, dict]:
    """Is the cross printed on a plain disk? Looks at the disk between the cross arms.

    The stickers sit on a round, unsaturated disk (cream for forceps/scissors, grey for
    hemostat/pliers). The cross's inner corners (deepest concavities) point to the disk
    areas between the arms; a little further out along each one, the image must be: not
    the sticker colour, not dark, not very saturated, and alike in the 4 places.
    Cross-like noise on the velcro strip, on aluminium profiles or on a sleeve fails.
    """
    m = cv2.moments(contour)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    span = math.sqrt(m["m00"])
    r = max(2, int(0.06 * span))
    H, W = mask.shape
    patches = []
    for px, py in corners[:4]:
        dx, dy = px - cx, py - cy
        dist = math.hypot(dx, dy)
        if dist < 1:
            continue
        k = (dist + 0.22 * span) / dist  # step out from the inner corner, away from the arms
        qx, qy = int(round(cx + dx * k)), int(round(cy + dy * k))
        x0, x1, y0, y1 = max(0, qx - r), min(W, qx + r + 1), max(0, qy - r), min(H, qy + r + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        p = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        patches.append((float((mask[y0:y1, x0:x1] > 0).mean()), float(p[:, 1].mean()), float(p[:, 2].mean())))
    good = [p for p in patches if p[0] <= 0.35 and p[2] >= corner_v_min and p[1] <= corner_s_max]
    vs = [p[2] for p in good]
    spread = (max(vs) - min(vs)) if vs else 255.0
    n = len(good)
    score = (1.0 if n >= 4 else 0.75 if n == 3 else 0.0) * _band(spread, 0, 80, 50)
    return score, {"disk_corners": n, "disk_v_spread": round(spread, 1)}


def _score_blob(colour: str, c: np.ndarray, hsv: np.ndarray, mask: np.ndarray, area_img: float,
                corner_s_max: float = 140) -> Marker | None:
    corner_v_min = 70.0
    if colour == "white":  # the grey disk under white tape darkens with the exposure
        x, y, w, h = cv2.boundingRect(c)
        corner_v_min = max(40.0, 0.3 * float(np.median(hsv[y:y + h, x:x + w, 2][mask[y:y + h, x:x + w] > 0])))
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    score, metrics = cross_score(c, area_img)
    corners = metrics.pop("_corners", [])
    if score > 0:
        d_score, d_metrics = disk_score(c, corners, hsv, mask, corner_s_max, corner_v_min)
        score *= d_score
        metrics.update(d_metrics)
    center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
    bbox = tuple(int(v) for v in cv2.boundingRect(c))
    return Marker(colour, center, float(cv2.contourArea(c)), bbox, round(score, 3), metrics, c)


def _split_disk(colour: str, c: np.ndarray, hsv: np.ndarray, area_img: float) -> Marker | None:
    """A full disk instead of a cross: the disk took the sticker's colour.

    Happens with the hemostat's grey disk under blue-ish light (or darker exposure): grey
    becomes as blue as the threshold. The sticker is still MORE saturated than its disk, so
    split the blob at its own Otsu saturation threshold and test the most saturated part.
    """
    blob = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(blob, [c], -1, 255, -1)
    sat = hsv[..., 1][blob > 0]
    if sat.size < 50 or int(sat.max()) - int(sat.min()) < 40:
        return None
    t, _ = cv2.threshold(sat.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sub = cv2.bitwise_and(blob, cv2.inRange(hsv[..., 1], int(t) + 1, 255))
    k = np.ones((5, 5), np.uint8)
    sub = cv2.morphologyEx(cv2.morphologyEx(sub, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    best = max(cs, key=cv2.contourArea)
    if cv2.contourArea(best) < MIN_AREA_PX:
        return None
    mk = _score_blob(colour, best, hsv, sub, area_img, corner_s_max=t)
    if mk is not None:
        mk.metrics["split_s"] = int(t)
    return mk


def adaptive_white(hsv: np.ndarray, v_min: int, s_max: int) -> tuple[int, int]:
    """White has no hue: "the brightest unsaturated thing", so its limits follow the light.

    - Darker exposure: the tape falls below the fixed V_min. The brightest pixels of the
      frame (99.7th percentile: tape or a reflection) tell by how much. Never below 150,
      where grey plastic starts.
    - Tinted light (warm or cool): white surfaces get some saturation. The saturation of
      the brightest pixels measures the tint; S_max is raised by it (at most to 150).
    """
    v = hsv[::4, ::4, 2]
    top = float(np.percentile(v, 99.7))
    v_eff = int(min(v_min, max(150.0, top - 30.0)))
    bright = hsv[::4, ::4, 1][v >= max(v_eff, top - 15)]
    tint = float(np.median(bright)) if bright.size else 0.0
    s_eff = int(min(130, max(s_max, tint + 20)))
    return v_eff, s_eff


def find_markers(frame: np.ndarray, ranges: dict, colours=None, roi=None,
                 hsv: np.ndarray | None = None) -> tuple[dict[str, list[Marker]], dict[str, np.ndarray]]:
    """All scored blobs per colour (best first), and the masks.

    roi: optional (x0, y0, x1, y1); pixels outside it are ignored.
    """
    if hsv is None:
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h_img, w_img = frame.shape[:2]
    area_img = float(h_img * w_img)
    roi_mask = None
    if roi is not None:
        x0, y0, x1, y1 = roi
        roi_mask = np.zeros((h_img, w_img), np.uint8)
        roi_mask[max(0, y0):min(h_img, y1), max(0, x0):min(w_img, x1)] = 255
    out, masks = {}, {}
    for colour in (colours or ranges):
        rng = list(ranges[colour])
        if colour == "white":  # white has no hue: follow the light (see adaptive_white)
            rng[3], rng[4] = adaptive_white(hsv, rng[3], rng[4])
        mask = colour_mask(hsv, *rng)
        if roi_mask is not None:
            mask &= roi_mask
        masks[colour] = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA_PX:
                continue
            mk = _score_blob(colour, c, hsv, mask, area_img)
            if mk is None:
                continue
            if mk.score < SCORE_MIN and mk.metrics.get("solidity", 0) >= 0.85:
                better = _split_disk(colour, c, hsv, area_img)
                if better is not None and better.score > mk.score:
                    mk = better
            found.append(mk)
        found.sort(key=lambda mk: (mk.score, mk.area), reverse=True)
        out[colour] = found
    return out, masks


def check(frame: np.ndarray, ranges: dict, tools, roi=None) -> tuple[dict[str, ColourResult], dict]:
    """Presence per tool name, from its sticker colour. Returns (results, masks)."""
    colours = [t.colour for t in tools]
    markers, masks = find_markers(frame, ranges, colours, roi)
    results = {}
    for t in tools:
        cands = markers.get(t.colour, [])
        good = [mk for mk in cands if mk.score >= SCORE_MIN]
        best = good[0] if good else None
        results[t.name] = ColourResult(t.colour, best is not None, best.score if best else
                                       (cands[0].score if cands else 0.0), best, len(good))
    return results, masks


def draw(frame: np.ndarray, results: dict[str, ColourResult], show_rejected: bool = False) -> np.ndarray:
    out = frame.copy()
    for name, r in results.items():
        if r.marker is None:
            continue
        mk = r.marker
        x, y, w, h = mk.bbox
        bgr = DRAW_BGR.get(mk.colour, (255, 255, 255))
        cv2.drawContours(out, [mk.contour], -1, bgr, 2)
        cv2.drawMarker(out, mk.center, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, f"{name} {mk.score:.2f}", (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, bgr, 2)
    return out


def masks_view(frame: np.ndarray, masks: dict) -> np.ndarray:
    view = np.zeros_like(frame)
    for colour, mask in masks.items():
        view[mask > 0] = DRAW_BGR.get(colour, (255, 255, 255))
    return view
