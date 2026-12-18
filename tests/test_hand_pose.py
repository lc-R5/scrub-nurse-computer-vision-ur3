"""Model 2 (hand state): features, NumPy MLP and handover planner. MediaPipe is not needed."""
import json
import math

import numpy as np
import pytest

from hand_pose.features import MIDDLE_MCP, canonical, geometry, mirror, rotate
from hand_pose.handover import HandoverPlanner, TablePlane
from hand_pose.mlp import DEFAULT_MODEL, HandMLP

RNG = np.random.default_rng(0)
HAND = RNG.uniform(-1, 1, (21, 2))
HAND[0] = 0
HAND[MIDDLE_MCP] = (0.1, -0.6)


def test_canonical_is_invariant_to_position_size_and_angle():
    ref = canonical(HAND)
    moved = rotate(HAND, math.radians(70)) * 333 + np.array([400, 250])
    assert np.allclose(canonical(moved), ref, atol=1e-9)
    p = ref.reshape(21, 2)
    assert abs(p[MIDDLE_MCP][0]) < 1e-9 and p[MIDDLE_MCP][1] < 0  # middle MCP straight up


def test_dataset_format_is_canonical_without_alignment():
    p = HAND * 50 + 300
    rel = (p - p[0]) / np.abs(p - p[0]).max()
    assert np.allclose(canonical(p, align=False), rel.reshape(-1))


def test_geometry():
    g = geometry(HAND * 100 + 200)
    assert g["size_px"] == pytest.approx(np.linalg.norm(HAND[MIDDLE_MCP] * 100))
    assert np.allclose(mirror(mirror(HAND)), HAND)


def test_model_file():
    m = HandMLP()
    data = json.loads(DEFAULT_MODEL.read_text())
    assert m.classes == ["open_palm", "fist", "point", "ok"]
    assert data["test"][data["selected"]]["macro_f1"] >= 0.9
    p = m.proba(np.zeros((3, 42)))
    assert p.shape == (3, 4) and np.allclose(p.sum(1), 1)


def test_model_on_real_test_frames():
    from hand_pose.train import block_split, load_public
    try:
        y, pts = load_public()
    except Exception:
        pytest.skip("public hand data not downloaded (python -m hand_pose.train)")
    te = block_split(y) == 2
    m = HandMLP()
    pred = m.proba(np.stack([canonical(p, m.align) for p in pts[te]])).argmax(1)
    assert (pred == y[te]).mean() >= 0.9


def plane():
    return TablePlane([(0, 0), (640, 0), (640, 480), (0, 480)], [(0.4, -0.3), (0.4, 0.3), (0.1, 0.3), (0.1, -0.3)],
                      {"x": [0.15, 0.35], "y": [-0.2, 0.2]})


def test_planner_needs_stable_still_and_confident_hand():
    pl = HandoverPlanner(plane(), frames=5, min_prob=0.9)
    hand = HAND * 60 + np.array([320, 240])
    actions = [pl.update("open_palm", 0.99, hand).action for _ in range(5)]
    assert actions[:4] == ["HOLD"] * 4 and actions[4] == "DELIVER_TO_PALM"
    assert pl.update("open_palm", 0.5, hand).action == "HOLD"  # not confident -> reset
    for k in range(5):  # moving hand
        cmd = pl.update("open_palm", 0.99, hand + k * 20)
    assert cmd.action == "HOLD" and "moving" in cmd.reason
    assert pl.update(None, 0.0).action == "HOLD"


def test_planner_targets_and_clamp():
    pl = HandoverPlanner(plane(), frames=1, min_prob=0.5)
    hand = HAND * 60 + np.array([320, 240])
    cmd = pl.update("open_palm", 0.99, hand)
    palm = geometry(hand)["palm"]
    assert cmd.target_px == pytest.approx(palm)
    assert 0.15 <= cmd.target_robot[0] <= 0.35 and -0.2 <= cmd.target_robot[1] <= 0.2
    assert pl.update("ok", 0.99, hand).target_px is None
    far = pl.update("point", 0.99, hand)
    assert far.action == "PLACE_AT_POINT" and far.target_px is not None
