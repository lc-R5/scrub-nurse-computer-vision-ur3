"""The robot IDs must be the same everywhere (vision node, selector, TCP server, URScript)."""
import re

from presence import tools as T
from tests.conftest import ROOT


def test_ids_and_colours():
    assert {t.name: (t.id, t.colour) for t in T.ROBOT_TOOLS} == {
        "forceps": (1, "red"), "scissors": (2, "green"), "hemostat": (3, "blue")}
    assert len({t.colour for t in T.ALL_TOOLS}) == len(T.ALL_TOOLS)


def test_vision_node_uses_the_same_ids():
    from integration.vision_tool_node import TOOL_IDS
    assert TOOL_IDS == {"forceps": 1, "scissors": 2, "hemostat": 3}


def test_legacy_demo_mapping_matches_stickers():
    from colour_detector.color_markers import INSTRUMENTS
    assert INSTRUMENTS == {t.colour: t.name for t in T.ALL_TOOLS}


def test_robot_project_ids_if_present():
    """When the repository sits next to ubuntu/ and robot/ (UR3e_PROJECT layout)."""
    sel = ROOT.parent / "ubuntu" / "vision_tool_selector.py"
    if not sel.exists():
        return
    text = sel.read_text()
    assert 'TOOLS = {1: "Forceps", 2: "Scissors", 3: "Hemostat"}' in text
    script = (ROOT.parent / "robot" / "receive_tool.script").read_text()
    assert re.search(r"tool_reply\[1\] == 1 or tool_reply\[1\] == 2 or tool_reply\[1\] == 3", script)
