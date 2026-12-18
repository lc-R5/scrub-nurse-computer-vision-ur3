"""End-to-end test of integration/vision_tool_node.py without ROS, camera or robot.

Fake rclpy / std_msgs modules and a fake camera that replays a lab photo: the node gets a
preview request for a tool and must publish its name only if the tool is on the tray.
"""
import sys
import types

import cv2
import pytest

from tests.conftest import LAB, ROOT


class Msg:
    def __init__(self, data=None):
        self.data = data


class FakeROS:
    def __init__(self, requests):
        self.requests, self.published, self.subs = list(requests), [], {}
        self.alive = True

    def module(self):
        ros = self
        rclpy = types.ModuleType("rclpy")

        class Node:
            def create_publisher(self, _t, topic, _q):
                return types.SimpleNamespace(publish=lambda m: ros.published.append((topic, m.data)))

            def create_subscription(self, _t, topic, _q, cb):
                ros.subs[topic] = cb

            def get_logger(self):
                return types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)

            def destroy_node(self):
                pass

        rclpy.init = lambda *a, **k: None
        rclpy.create_node = lambda name: Node()
        rclpy.ok = lambda: ros.alive
        rclpy.shutdown = lambda: setattr(ros, "alive", False)

        def spin_once(node, timeout_sec=0.0):
            if ros.requests and "/ur3e/vision_request" in ros.subs:
                ros.subs["/ur3e/vision_request"](Msg(ros.requests.pop(0)))
        rclpy.spin_once = spin_once
        std = types.ModuleType("std_msgs")
        msg = types.ModuleType("std_msgs.msg")
        msg.Int32 = msg.String = Msg
        std.msg = msg
        return {"rclpy": rclpy, "std_msgs": std, "std_msgs.msg": msg}


class FakeCap:
    def __init__(self, frame, n):
        self.frame, self.n = frame, n

    def isOpened(self):
        return True

    def read(self):
        self.n -= 1
        return (self.n >= 0), (self.frame.copy() if self.n >= 0 else None)

    def release(self):
        pass


def run_node(monkeypatch, photo, tool_id, detector="color", extra=()):
    ros = FakeROS([tool_id])
    for name, mod in ros.module().items():
        monkeypatch.setitem(sys.modules, name, mod)
    import presence.cli
    frame = cv2.imread(str(LAB / photo))
    monkeypatch.setattr(presence.cli, "open_camera", lambda *a, **k: FakeCap(frame, 20))
    from integration import vision_tool_node as node
    monkeypatch.setattr(sys, "argv", ["vision_tool_node", "--camera", "0", "--detector", detector,
                                      "--ros-preview", "--no-window", *extra])
    node.main()
    return [d for t, d in ros.published if t == "/ur3e/tool_name"]


@pytest.mark.parametrize("photo,tool_id,expected", [
    ("tray_missing_red.jpg", 3, ["hemostat"]),   # hemostat on the tray -> confirmed
    ("tray_missing_blue.jpg", 3, []),            # hemostat missing -> nothing published
    ("tray_missing_white.jpg", 1, ["forceps"]),
    ("tray_missing_red.jpg", 1, []),
])
def test_colour_preview(monkeypatch, photo, tool_id, expected):
    assert run_node(monkeypatch, photo, tool_id) == expected


@pytest.mark.parametrize("photo,tool_id,expected", [
    ("tray_missing_white.jpg", 2, ["scissors"]),
    ("tray_missing_green.jpg", 2, []),
])
def test_fusion_preview(monkeypatch, photo, tool_id, expected):
    weights = ROOT / "runs" / "yolo" / "LAB4" / "weights" / "best.onnx"
    if not weights.exists():
        pytest.skip("bootstrap YOLO weights not installed")
    assert run_node(monkeypatch, photo, tool_id, "fusion", ("--weights", str(weights))) == expected
