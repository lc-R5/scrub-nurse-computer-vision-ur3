"""Single source of truth: instrument <-> robot ID <-> sticker colour <-> YOLO class.

Physical markers since 17 December 2026 (lab photos): every instrument carries a round
disk with a coloured CROSS. The hemostat moved from white to blue because the white range
also matched the pale table; the white cross is now on the pliers, which the robot program
does not handle.

| ID | Instrument | Cross colour | Used by the robot |
|----|------------|--------------|-------------------|
| 1  | forceps    | red          | yes               |
| 2  | scissors   | green        | yes               |
| 3  | hemostat   | blue         | yes               |
| 4  | pliers     | white        | no (demo only)    |

IDs 1-3 are the ones accepted by receive_tool.script, tool_server.py and the selector.
The YOLO class names are the dataset names (dataset/autolabel.py CLASSES).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    id: int  # robot / selector ID
    name: str  # YOLO class name, ROS name
    colour: str  # sticker colour, key in config/hsv_ranges.json


ROBOT_TOOLS = (Tool(1, "forceps", "red"), Tool(2, "scissors", "green"), Tool(3, "hemostat", "blue"))
EXTRA_TOOLS = (Tool(4, "pliers", "white"),)
ALL_TOOLS = ROBOT_TOOLS + EXTRA_TOOLS

BY_NAME = {t.name: t for t in ALL_TOOLS}
BY_ID = {t.id: t for t in ALL_TOOLS}
BY_COLOUR = {t.colour: t for t in ALL_TOOLS}


def select(names: str | None = None, include_extra: bool = False) -> tuple[Tool, ...]:
    """Tools to check: a comma-separated list of names, or the robot tools (+ pliers)."""
    if names:
        wanted = [n.strip().lower() for n in names.split(",") if n.strip()]
        unknown = [n for n in wanted if n not in BY_NAME]
        if unknown:
            raise ValueError(f"Unknown tool(s): {', '.join(unknown)}. Known: {', '.join(BY_NAME)}")
        return tuple(BY_NAME[n] for n in wanted)
    return ALL_TOOLS if include_extra else ROBOT_TOOLS
