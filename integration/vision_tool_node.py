"""OpenCV check between the instrument request and the UR3e.

The robot picks each tool from a fixed waypoint, so only the tool number is sent. This node
looks at the tray and sends it only if the requested instrument is really there:

    key 1-4 -> instrument seen by the camera? -> robot READY? -> /ur3e/tool_request

Usage (from the repository root):
    python -m integration.vision_tool_node --camera 2 --dry-run   # camera only, no ROS
    source /opt/ros/humble/setup.bash                             # with the robot:
    python -m integration.vision_tool_node --camera 2             # ros2_tool_bridge.py running

Keys: 1 pliers, 2 scissors, 3 forceps, 4 hemostat (same numbers as the robot's tool_id), q quit.
"""
import argparse
import time
from collections import deque

import cv2

from colour_detector.color_markers import INSTRUMENTS, annotate, detect, load_ranges, open_camera

TOOL_IDS = {"pliers": 1, "scissors": 2, "forceps": 3, "hemostat": 4}
NAMES = {v: k for k, v in TOOL_IDS.items()}
FRAMES_REQUIRED = 10  # the instrument must be seen in all of the last N frames
STATUS_TIMEOUT = 2.0  # seconds; an older robot status is not trusted


class VisionGate:
    """Decides whether a tool request can be sent. No ROS and no window in here."""

    def __init__(self, ranges=None, frames=FRAMES_REQUIRED):
        self.ranges = ranges or load_ranges()
        self.history = deque(maxlen=frames)
        self.markers = {}

    def update(self, frame) -> None:
        # raw detections on purpose: the Stabilizer would keep showing a removed tool
        self.markers, _ = detect(frame, self.ranges)
        self.history.append({INSTRUMENTS[c] for c, m in self.markers.items() if m is not None})

    def available(self, name: str) -> bool:
        return (len(self.history) == self.history.maxlen
                and all(name in seen for seen in self.history))


class RobotLink:
    """ROS 2 side: reads /ur3e/status and publishes /ur3e/tool_request."""

    def __init__(self):
        import rclpy
        from std_msgs.msg import Int32, String

        self.rclpy, self.Int32 = rclpy, Int32
        rclpy.init()
        self.node = rclpy.create_node("ur3e_vision_tool_node")
        self.pub = self.node.create_publisher(Int32, "/ur3e/tool_request", 10)
        self.node.create_subscription(String, "/ur3e/status", self._on_status, 10)
        self.state, self.stamp, self.pending = "OFFLINE", 0.0, False

    def _on_status(self, msg):
        self.state, self.stamp = msg.data, time.monotonic()
        if self.state != "READY":
            self.pending = False  # the request was taken

    def poll(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def status(self) -> str:
        if time.monotonic() - self.stamp > STATUS_TIMEOUT:
            return "OFFLINE"
        return "SENT" if self.pending else self.state

    def send(self, tool_id: int):
        self.pending = True  # one request per READY, never resent
        self.pub.publish(self.Int32(data=tool_id))

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class DryRunLink:
    """Stands in for the robot: always READY, only prints."""

    def poll(self):
        pass

    def status(self) -> str:
        return "READY"

    def send(self, tool_id: int):
        print(f"[dry run] would publish /ur3e/tool_request: {tool_id}")

    def close(self):
        pass


def handle_request(tool_id: int, gate: VisionGate, link) -> tuple[bool, str]:
    name = NAMES[tool_id]
    if not gate.available(name):
        return False, f"{name}: NOT SEEN -> not sent"
    if link.status() != "READY":
        return False, f"{name}: robot {link.status()} -> not sent"
    link.send(tool_id)
    return True, f"{name}: sent tool {tool_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0", help="camera number or /dev/v4l/by-id/... path")
    parser.add_argument("--dry-run", action="store_true", help="no ROS and no robot")
    args = parser.parse_args()

    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    gate = VisionGate()
    link = DryRunLink() if args.dry_run else RobotLink()
    banner, until = None, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            gate.update(frame)
            latency = (time.perf_counter() - t0) * 1000
            link.poll()
            if time.time() > until:
                banner = (f"robot {link.status()}   1-4 request, q quit", (60, 60, 60))
            cv2.imshow("Vision tool node", annotate(frame, gate.markers, latency, banner=banner))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("4"):
                sent, text = handle_request(key - ord("0"), gate, link)
                print(text)
                banner, until = (text, (0, 160, 0) if sent else (0, 0, 220)), time.time() + 3
    finally:
        cap.release()
        cv2.destroyAllWindows()
        link.close()


if __name__ == "__main__":
    main()
