"""Colour presence check on the real lab photos of 2026-12-17 (python -m pytest tests)."""
import json

import cv2
import numpy as np
import pytest

from presence import colour as C
from presence import tools as T
from tests.conftest import LAB, ROOT

LABELS = json.loads((LAB / "labels.json").read_text())["images"]


def decisions(frame, ranges, tools=T.ALL_TOOLS):
    res, _ = C.check(frame, ranges, tools)
    return {n: r.present and r.candidates == 1 for n, r in res.items()}


def test_config_file_matches_defaults():
    """config/hsv_ranges.json is what the lab will load: it must hold the calibrated values."""
    assert C.load_ranges() == {k: list(v) for k, v in C.DEFAULT_RANGES.items()}


@pytest.mark.parametrize("name", sorted(LABELS))
def test_every_photo_every_tool(name):
    frame = cv2.imread(str(LAB / name))
    said = decisions(frame, C.load_ranges())
    truth = {t.name: t.name in LABELS[name]["present"] for t in T.ALL_TOOLS}
    assert said == truth


def test_robot_tools_never_falsely_present_under_light_changes():
    from evaluation.eval_presence import PERTURBATIONS
    ranges = C.load_ranges()
    for pname, fn in PERTURBATIONS.items():
        for name, lab in LABELS.items():
            said = decisions(fn(cv2.imread(str(LAB / name))), ranges, T.ROBOT_TOOLS)
            for t in T.ROBOT_TOOLS:
                if t.name not in lab["present"]:
                    assert not said[t.name], f"{pname} / {name}: {t.name} falsely present"


def test_robot_tools_found_under_light_changes():
    from evaluation.eval_presence import PERTURBATIONS
    ranges, missed, total = C.load_ranges(), 0, 0
    for fn in PERTURBATIONS.values():
        for name, lab in LABELS.items():
            said = decisions(fn(cv2.imread(str(LAB / name))), ranges, T.ROBOT_TOOLS)
            for t in T.ROBOT_TOOLS:
                if t.name in lab["present"]:
                    total += 1
                    missed += not said[t.name]
    assert missed / total <= 0.02, f"{missed}/{total} present tools missed"


def test_cross_shape_rejects_disks_and_bars():
    img = np.full((480, 640, 3), (150, 170, 190), np.uint8)
    cv2.circle(img, (150, 200), 60, (0, 0, 230), -1)  # red disk, not a cross
    cv2.rectangle(img, (350, 180), (600, 220), (230, 80, 0), -1)  # blue bar
    res, _ = C.check(img, C.load_ranges(), T.ROBOT_TOOLS)
    assert not res["forceps"].present and not res["hemostat"].present


def bgr(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def test_drawn_cross_on_disk_is_found():
    img = np.full((480, 640, 3), (150, 170, 190), np.uint8)
    cv2.circle(img, (320, 240), 80, (235, 240, 245), -1)  # cream disk
    green = bgr(84, 230, 110)  # the lab sticker: teal green, dark (pure green H=60 is not it)
    cv2.rectangle(img, (297, 172), (343, 308), green, -1)
    cv2.rectangle(img, (252, 217), (388, 263), green, -1)
    res, _ = C.check(img, C.load_ranges(), T.ROBOT_TOOLS)
    assert res["scissors"].present and abs(res["scissors"].marker.center[0] - 320) < 3


def test_old_four_value_config_still_loads(tmp_path):
    p = tmp_path / "hsv.json"
    p.write_text(json.dumps({"red": [165, 12, 80, 40]}))
    assert C.load_ranges(p)["red"] == [165, 12, 80, 40, 255]


def test_calibration_widens_only():
    from presence import calibrate as K
    frame = cv2.imread(str(LAB / "tray_missing_white.jpg"))
    cur = C.load_ranges()
    new, _ = K.calibrate(frame, ["red", "green", "blue"], cur)
    assert not K.verify(frame, new, ["red", "green", "blue"])
    for c in ("green", "blue"):
        assert new[c][0] <= cur[c][0] and new[c][1] >= cur[c][1]  # hue never narrower
        assert new[c][2] <= cur[c][2] and new[c][3] <= cur[c][3]  # S/V minimum never higher
