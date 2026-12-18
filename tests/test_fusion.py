"""Decision table of presence/fusion.py."""
import pytest

from presence import fusion as F
from presence.colour import ColourResult, Marker
from presence.yolo import Box, YoloResult


def colour(present, center=(100, 100)):
    mk = Marker("red", center, 1000.0, (80, 80, 40, 40), 1.0) if present else None
    return ColourResult("red", present, 1.0 if present else 0.0, mk, int(present))


def yolo(conf, xyxy=(50, 50, 150, 300), name="forceps", supported=True):
    box = Box(name, conf, ((xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2), xyxy) if conf > 0 else None
    return YoloResult(name, supported, conf >= 0.5, conf, box, int(conf >= 0.5)), [box] if box else []


@pytest.mark.parametrize("c,conf,state,ok", [
    (True, 0.9, "PRESENT", True),
    (True, 0.3, "UNCERTAIN", False),
    (True, 0.0, "UNCERTAIN", False),
    (False, 0.9, "UNCERTAIN", False),
    (False, 0.3, "UNCERTAIN", False),
    (False, 0.1, "ABSENT", False),
])
def test_table(c, conf, state, ok):
    y, boxes = yolo(conf)
    r = F.decide("forceps", colour(c), y, boxes)
    assert (r.state, r.confirmed) == (state, ok)


def test_sticker_outside_box_is_conflict():
    y, boxes = yolo(0.9, (400, 400, 500, 600))
    r = F.decide("forceps", colour(True, (100, 100)), y, boxes)
    assert r.state == "CONFLICT" and not r.confirmed


def test_sticker_on_another_instrument_is_conflict():
    y, _ = yolo(0.0)
    other = Box("scissors", 0.9, (100, 150), (50, 50, 150, 300))
    r = F.decide("forceps", colour(True), y, [other])
    assert r.state == "CONFLICT"


def test_overlapping_neighbour_box_is_not_a_conflict():
    y, boxes = yolo(0.9)
    boxes.append(Box("scissors", 0.9, (120, 150), (90, 50, 200, 300)))  # overlaps the forceps box
    assert F.decide("forceps", colour(True), y, boxes).state == "PRESENT"


def test_class_missing_from_model():
    y, boxes = yolo(0.0, supported=False)
    assert F.decide("forceps", colour(True), y, boxes).confirmed is False
    assert F.decide("forceps", colour(True), y, boxes, allow_colour_only=True).confirmed is True


def test_colour_led_policy():
    y, boxes = yolo(0.0)
    r = F.decide("forceps", colour(True), y, boxes, policy="colour_led")
    assert r.state == "COLOUR_ONLY" and r.confirmed
    y, boxes = yolo(0.9)  # YOLO alone never confirms
    assert not F.decide("forceps", colour(False), y, boxes, policy="colour_led").confirmed
    y, boxes = yolo(0.9, (400, 400, 500, 600))  # YOLO can still veto
    assert F.decide("forceps", colour(True), y, boxes, policy="colour_led").state == "CONFLICT"
