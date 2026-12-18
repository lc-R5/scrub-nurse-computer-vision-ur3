"""Automatic labelling: background subtraction finds the objects, the colour sticker names them.

The phase 1 colour detector acts as a "teacher": it can name an instrument from its sticker,
but not outline it. Background subtraction against a photo of the empty table outlines every
object. Each object that contains a sticker gets that sticker's class; its bounding box is
the YOLO label. Objects without a sticker (hands, other things) are ignored, or proposed as
"unknown" boxes for sessions recorded without stickers (to be named in review.py).

Annotations are stored as JSON next to each image: {"boxes": [[cls, x, y, w, h], ...],
"flags": [...], "reviewed": bool}. cls = -1 means unknown.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from colour_detector.color_markers import INSTRUMENTS, detect
from presence import colour as _presence

CLASSES = ["pliers", "scissors", "forceps", "hemostat"]  # append only: label files store the index
# Box colours: pliers=blue, scissors=green, forceps=red, hemostat=yellow ("unknown" boxes are
# white). These are label colours, not sticker colours (stickers: colour_detector INSTRUMENTS).
CLASS_BGR = [(255, 80, 0), (0, 200, 0), (0, 0, 255), (0, 220, 255)]
UNKNOWN = -1
DIFF_THRESHOLD = 28  # colour difference that counts as "something on the table"
MIN_OBJECT_AREA = 800  # pixels; smaller foreground blobs are noise
PAD = 4  # pixels added around each box
STICKER_AREA = (60, 3000)  # pixels; a hand or a large red object is bigger than a sticker
STICKER_SOLIDITY = 0.8  # area / convex hull area; stickers are compact squares or circles


def sticker_centres(masks: dict, frame: np.ndarray | None = None, ranges: dict | None = None
                    ) -> list[tuple[str, tuple[int, int]]]:
    """All sticker-like blobs per colour, as (colour, centre).

    With `frame` and `ranges` (new markers, December 2026): the cross-on-a-disk test of
    presence/colour.py. Without them (old small square stickers): sticker-sized compact blobs
    of the masks. The old rule rejects the new crosses (too big, solidity ~0.7 < 0.8).
    """
    if frame is not None and ranges is not None:
        found, _ = _presence.find_markers(frame, ranges)
        return [(c, mk.center) for c, cands in found.items() for mk in cands if mk.score >= _presence.SCORE_MIN]
    found = []
    for color, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            hull = cv2.contourArea(cv2.convexHull(c))
            if not (STICKER_AREA[0] <= area <= STICKER_AREA[1]) or hull == 0:
                continue
            if area / hull < STICKER_SOLIDITY:
                continue
            m = cv2.moments(c)
            found.append((color, (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))))
    return found


def foreground_mask(frame: np.ndarray, background: np.ndarray, threshold: int = DIFF_THRESHOLD):
    f = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(background, (5, 5), 0).astype(np.float32)
    f *= b.mean() / max(f.mean(), 1.0)  # compensate the camera's automatic exposure
    diff = np.abs(f - b).max(axis=2)
    mask = (diff > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))


def propose(frame, background, ranges, stickers: bool = True, threshold: int = DIFF_THRESHOLD):
    """Return (boxes, flags, mask). boxes: [[cls, x, y, w, h], ...] in pixels."""
    mask = foreground_mask(frame, background, threshold)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    h_img, w_img = mask.shape
    flags, owners = [], {}

    if stickers:
        _, masks = detect(frame, ranges)
        seen = {}
        for color, (cx, cy) in sticker_centres(masks, frame, ranges):
            name = INSTRUMENTS[color]
            comp = labels[cy, cx]
            if comp == 0 or stats[comp, cv2.CC_STAT_AREA] < MIN_OBJECT_AREA:
                continue  # coloured speck on the table, not on an object
            seen.setdefault(name, set()).add(comp)
            if CLASSES.index(name) not in owners.get(comp, []):
                owners.setdefault(comp, []).append(CLASSES.index(name))
        for name, comps in seen.items():
            if len(comps) > 1:
                flags.append(f"{name}: sticker colour found on {len(comps)} objects")

    boxes = []
    for comp in range(1, n):
        x, y, w, h, area = stats[comp]
        if area < MIN_OBJECT_AREA:
            continue
        classes = owners.get(comp, [])
        if stickers and not classes:
            continue  # hand or other object: not labelled
        if len(classes) > 1:
            flags.append("objects touching: " + "+".join(CLASSES[c] for c in classes))
            cls = UNKNOWN
        else:
            cls = classes[0] if classes else UNKNOWN
        x0, y0 = max(x - PAD, 0), max(y - PAD, 0)
        x1, y1 = min(x + w + PAD, w_img), min(y + h + PAD, h_img)
        boxes.append([int(cls), int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
    return boxes, flags, mask


def draw_boxes(img, boxes, flags=(), thickness=2):
    out = img.copy()
    for cls, x, y, w, h in boxes:
        bgr = CLASS_BGR[cls] if cls >= 0 else (255, 255, 255)
        name = CLASSES[cls] if cls >= 0 else "unknown"
        cv2.rectangle(out, (x, y), (x + w, y + h), bgr, thickness)
        cv2.putText(out, name, (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2)
    for i, f in enumerate(flags):
        cv2.putText(out, f"! {f}", (8, 48 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return out


def write_annotation(path: Path, boxes, flags, reviewed=False):
    path.write_text(json.dumps({"boxes": boxes, "flags": flags, "reviewed": reviewed}))


def read_annotation(path: Path) -> dict:
    return json.loads(path.read_text())
