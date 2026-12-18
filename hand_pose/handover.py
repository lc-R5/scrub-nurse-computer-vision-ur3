"""From "what the hand does" + "where the hand is" to a handover target for the robot.

Proposal only: nothing here moves the robot. The output is what the robot program would
need to adapt its delivery pose (DEL_PLACE) to the surgeon's hand.

The 4 hand states and what they mean for the handover (docs/hand_pose.md explains why):

| state      | surgeon means                      | robot action (proposal)                        |
|------------|------------------------------------|------------------------------------------------|
| open_palm  | "give it to me" (palm out, still)  | DELIVER_TO_PALM: go above the palm centre      |
| point      | "put it there"                     | PLACE_AT_POINT: put it where the finger points |
| fist       | "I have it" (hand closed on it)    | RELEASE: open the gripper / vacuum, retract    |
| ok         | "finished"                         | DONE_RETURN: take the instrument back          |

Safety rules of the planner: an action is proposed only if the same state has been seen
for `frames` consecutive frames, each with probability >= the model's rejection threshold,
and the palm moved less than `max_motion_px` meanwhile (the hand is still). Otherwise:
HOLD. The target is clamped to a workspace box in robot coordinates.

Pixel -> robot: a homography of the table plane (config/hand_homography.json, made with
`python -m hand_pose.calibrate_homography`); without it, targets are in pixels only.
"""
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hand_pose.features import geometry

ROOT = Path(__file__).resolve().parents[1]
HOMOGRAPHY_PATH = ROOT / "config" / "hand_homography.json"
ACTIONS = {"open_palm": "DELIVER_TO_PALM", "point": "PLACE_AT_POINT", "fist": "RELEASE", "ok": "DONE_RETURN"}
POINT_REACH = 1.5  # PLACE_AT_POINT target: index tip + this x palm length along the finger


@dataclass
class Command:
    action: str  # HOLD or one of ACTIONS
    state: str | None
    reason: str
    target_px: tuple[float, float] | None = None
    target_robot: tuple[float, float] | None = None  # metres, robot base frame (table plane)
    yaw_deg: float | None = None  # hand's long axis in the image (0 = fingers up)
    clamped: bool = False
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


class TablePlane:
    """Image pixel <-> robot XY on the table plane, from >= 4 measured point pairs."""

    def __init__(self, image_points, robot_points, workspace=None, z=None):
        import cv2
        src = np.asarray(image_points, np.float64)
        dst = np.asarray(robot_points, np.float64)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("need >= 4 image/robot point pairs")
        self.H, _ = cv2.findHomography(src, dst, 0)
        if self.H is None:
            raise ValueError("points are degenerate (collinear?)")
        self.workspace = workspace  # {"x": [min, max], "y": [min, max]} metres
        self.z = z
        err = np.linalg.norm(np.array([self.to_robot(*p) for p in src]) - dst, axis=1)
        self.rms_m = float(np.sqrt((err ** 2).mean()))

    @classmethod
    def load(cls, path: Path = HOMOGRAPHY_PATH):
        d = json.loads(Path(path).read_text())
        return cls(d["image_points"], d["robot_points"], d.get("workspace"), d.get("z_handover"))

    def to_robot(self, u: float, v: float) -> tuple[float, float]:
        q = self.H @ np.array([u, v, 1.0])
        return float(q[0] / q[2]), float(q[1] / q[2])

    def clamp(self, xy):
        if not self.workspace:
            return xy, False
        x = min(max(xy[0], self.workspace["x"][0]), self.workspace["x"][1])
        y = min(max(xy[1], self.workspace["y"][0]), self.workspace["y"][1])
        return (x, y), (x, y) != tuple(xy)


class HandoverPlanner:
    def __init__(self, plane: TablePlane | None = None, frames: int = 8, min_prob: float = 0.9,
                 max_motion_px: float = 25.0):
        self.plane, self.frames, self.min_prob, self.max_motion = plane, frames, min_prob, max_motion_px
        self.history: deque = deque(maxlen=frames)

    def reset(self):
        self.history.clear()

    def update(self, state: str | None, prob: float, landmarks_px=None) -> Command:
        if state is None or landmarks_px is None:
            self.reset()
            return Command("HOLD", None, "no hand")
        g = geometry(landmarks_px)
        if prob < self.min_prob:
            self.reset()
            return Command("HOLD", state, f"uncertain ({prob:.2f} < {self.min_prob:.2f})", extra=g)
        self.history.append((state, g["palm"]))
        if len(self.history) < self.frames or any(s != state for s, _ in self.history):
            return Command("HOLD", state, f"confirming {sum(s == state for s, _ in self.history)}/{self.frames}",
                           extra=g)
        palms = np.array([p for _, p in self.history])
        motion = float(np.linalg.norm(palms - palms.mean(axis=0), axis=1).max())
        if motion > self.max_motion:
            return Command("HOLD", state, f"hand moving ({motion:.0f} px)", extra=g)
        action = ACTIONS[state]
        target = None
        if action in ("DELIVER_TO_PALM", "RELEASE"):
            target = g["palm"]
        elif action == "PLACE_AT_POINT":
            dx, dy = g["pointing"]
            n = math.hypot(dx, dy) or 1.0
            target = (g["index_tip"][0] + dx / n * POINT_REACH * g["size_px"],
                      g["index_tip"][1] + dy / n * POINT_REACH * g["size_px"])
        cmd = Command(action, state, "stable", target, None, g["angle_deg"], extra=g)
        if target is not None and self.plane is not None:
            cmd.target_robot, cmd.clamped = self.plane.clamp(self.plane.to_robot(*target))
            if cmd.clamped:
                cmd.reason = "stable; target clamped to the workspace"
        return cmd
