"""Landmarks -> features that do not depend on where the hand is, its size or its angle.

MediaPipe gives 21 landmarks: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16;
pinky 17-20 (each finger: base (MCP) ... tip).

    1. translate: wrist at the origin          (hand position does not matter)
    2. rotate: wrist -> middle-finger base points up   (in-plane angle does not matter)
    3. scale: largest coordinate = 1           (distance to the camera does not matter)

Steps 1 and 3 are those of the public dataset used for training (Kazuhito00 / kinivi
"keypoint.csv"); step 2 is ours. It makes the classifier work for a hand held at any angle
under a camera that looks down at the table (tested in hand_pose/train.py).
Position, angle and size are not thrown away: they are measured separately
(`geometry`) and used to place the robot, while the MLP only says WHAT the hand does.
"""
import math

import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 13, 17
PALM = (0, 5, 9, 13, 17)
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]], dtype=np.float64)  # row vectors: p @ R^T


def canonical(points: np.ndarray, align: bool = True) -> np.ndarray:
    """(21, 2) pixel or relative coordinates -> (42,) feature vector."""
    p = np.asarray(points, dtype=np.float64).reshape(21, 2)
    p = p - p[WRIST]
    if align:
        vx, vy = p[MIDDLE_MCP]
        if vx or vy:
            p = rotate(p, -math.atan2(vx, -vy))  # middle MCP straight up (negative y)
    m = np.abs(p).max()
    return (p / m if m > 0 else p).reshape(-1)


def mirror(points: np.ndarray) -> np.ndarray:
    """Left hand <-> right hand (flip x)."""
    p = np.asarray(points, dtype=np.float64).reshape(21, 2).copy()
    p[:, 0] *= -1
    return p


def geometry(points_px: np.ndarray) -> dict:
    """Where the hand is, in pixels: palm centre, index tip, orientation and size."""
    p = np.asarray(points_px, dtype=np.float64).reshape(21, 2)
    palm = p[list(PALM)].mean(axis=0)
    v = p[MIDDLE_MCP] - p[WRIST]
    return {
        "palm": (float(palm[0]), float(palm[1])),
        "index_tip": (float(p[INDEX_TIP][0]), float(p[INDEX_TIP][1])),
        "pointing": (float(p[INDEX_TIP][0] - p[INDEX_MCP][0]), float(p[INDEX_TIP][1] - p[INDEX_MCP][1])),
        "angle_deg": float(math.degrees(math.atan2(v[0], -v[1]))),  # 0 = fingers up in the image
        "size_px": float(np.linalg.norm(v)),  # wrist -> middle MCP, ~ palm length
    }
