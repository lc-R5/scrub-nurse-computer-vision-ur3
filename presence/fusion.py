"""Fusion of the colour check and YOLO: both must agree, in the same place.

The two methods fail in different ways, which is why combining them helps:
- colour: needs the sticker, but it is exact and fast; fooled by a cross-shaped blob of
  the same colour (unlikely after the shape test), blind if the sticker is covered.
- YOLO: recognises the instrument by its shape (works without stickers), but can confuse
  similar instruments or hallucinate one in an empty slot that looks like the training scene.

Decision for each requested tool (thresholds: colour >= 0.5, YOLO >= 0.5, "YOLO sure it is
not there" < 0.25):

| colour       | YOLO (same class)   | where                                | state       | robot  |
|--------------|---------------------|--------------------------------------|-------------|--------|
| present      | present             | sticker centre inside the YOLO box   | PRESENT     | go     |
| present      | present             | sticker outside the box              | CONFLICT    | no go  |
| present      | not in its own box  | sticker inside a box of ANOTHER tool | CONFLICT    | no go  |
| absent       | < 0.25              | -                                    | ABSENT      | no go  |
| present      | < 0.5               | -                                    | UNCERTAIN   | no go  |
| absent       | >= 0.25             | -                                    | UNCERTAIN   | no go  |
| any          | class not in model  | -                                    | COLOUR_ONLY | no go* |

* `allow_colour_only=True` lets COLOUR_ONLY confirm (e.g. 3-class weights without the
  hemostat). Only PRESENT confirms by default: a wrong "present" makes the robot go to an
  empty slot or pick the wrong instrument, which is worse than asking again.

Policy "colour_led" (option, for a scene YOLO was not trained on): the colour decides and
YOLO can only VETO. "colour present, YOLO silent" becomes COLOUR_ONLY and confirms;
CONFLICT (YOLO sees ANOTHER instrument under the sticker, or this instrument elsewhere)
still blocks, and YOLO alone never confirms anything.
The fused score is the mean of the two confidences (shown for information).
"""
from dataclasses import dataclass

from presence.colour import ColourResult
from presence.yolo import Box, YoloResult

YOLO_SURE_ABSENT = 0.25
BOX_MARGIN = 0.15  # the YOLO box is enlarged by this fraction before the "inside" test

STATE_BGR = {"PRESENT": (0, 170, 0), "ABSENT": (90, 90, 90), "UNCERTAIN": (0, 165, 255),
             "CONFLICT": (0, 0, 230), "COLOUR_ONLY": (200, 120, 0)}


@dataclass
class FusionResult:
    name: str
    state: str
    confirmed: bool  # what the robot may act on
    score: float
    center: tuple[float, float] | None
    reason: str
    colour: ColourResult
    yolo: YoloResult


def inside(point, xyxy, margin: float = BOX_MARGIN) -> bool:
    x, y = point
    xa, ya, xb, yb = xyxy
    mx, my = (xb - xa) * margin, (yb - ya) * margin
    return xa - mx <= x <= xb + mx and ya - my <= y <= yb + my


POLICIES = ("strict", "colour_led")


def decide(name: str, c: ColourResult, y: YoloResult, boxes: list[Box], yolo_conf: float = 0.5,
           allow_colour_only: bool = False, policy: str = "strict") -> FusionResult:
    score = (c.confidence + y.confidence) / 2
    center = c.marker.center if c.marker is not None else (y.box.center if y.box else None)

    def result(state, reason, confirmed=False):
        return FusionResult(name, state, confirmed, round(score, 3), center, reason, c, y)

    if not y.supported:
        ok = c.present and allow_colour_only
        return result("COLOUR_ONLY", f"YOLO model has no class '{name}'; colour "
                      + ("present" if c.present else "absent"), ok)
    if c.present:
        own = y.present and inside(c.marker.center, y.box.xyxy)
        # Boxes of neighbouring instruments can overlap; only a sticker that is NOT on a box
        # of its own class but IS on a confident box of another class is a conflict.
        others = [b for b in boxes if b.name != name and b.conf >= yolo_conf and inside(c.marker.center, b.xyxy, 0)]
        if others and not own:
            o = max(others, key=lambda b: b.conf)
            return result("CONFLICT", f"sticker lies on a '{o.name}' ({o.conf:.2f}) according to YOLO")
        if own:
            return result("PRESENT", "colour and YOLO agree", True)
        if y.present:
            return result("CONFLICT", "sticker and YOLO box are in different places")
        if policy == "colour_led":
            return result("COLOUR_ONLY", f"colour present, YOLO silent ({y.confidence:.2f}); colour-led policy", True)
        return result("UNCERTAIN", f"colour present, YOLO {y.confidence:.2f} < {yolo_conf}")
    if y.confidence >= YOLO_SURE_ABSENT:
        return result("UNCERTAIN", f"colour absent, YOLO {y.confidence:.2f}")
    return result("ABSENT", "colour and YOLO agree")


def check(colour_results: dict[str, ColourResult], yolo_results: dict[str, YoloResult], boxes: list[Box],
          yolo_conf: float = 0.5, allow_colour_only: bool = False, policy: str = "strict") -> dict[str, FusionResult]:
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    return {name: decide(name, colour_results[name], yolo_results[name], boxes, yolo_conf, allow_colour_only, policy)
            for name in colour_results}
