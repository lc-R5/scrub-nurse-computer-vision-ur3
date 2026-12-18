#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String
from tool_server import ToolServer

class Bridge(Node):
    def __init__(self):
        super().__init__('ur3e_tool_bridge')
        self.declare_parameter('bind_ip', '192.168.56.1')
        self.declare_parameter('robot_ip', '192.168.56.101')
        self.declare_parameter('port', 5000)
        self.server = ToolServer(self.get_parameter('bind_ip').value,
                                 self.get_parameter('port').value,
                                 self.get_parameter('robot_ip').value)
        self.status = self.create_publisher(String, '/ur3e/status', 10)
        self.sub = self.create_subscription(Int32, '/ur3e/tool_request', self.receive, 1)
        self.timer = self.create_timer(0.05, self.tick)
        self.heartbeat = self.create_timer(0.5, self.publish_state)
        self.get_logger().info('Listening; start robot program locally')

    def publish_state(self):
        self.status.publish(String(data=self.server.state))

    def publish_events(self):
        # Publish every transition even if both TCP lines arrive in one recv().
        for state in self.server.drain_events():
            self.get_logger().info(f'Robot: {state}')
            self.status.publish(String(data=state))

    def tick(self):
        self.server.poll()
        self.publish_events()

    def receive(self, msg):
        self.server.poll()
        self.publish_events()
        ok, reason = self.server.request(msg.data)
        if ok:
            self.get_logger().info(reason)
        else:
            self.get_logger().warning(reason)
        self.publish_events()
        self.publish_state()


def main():
    rclpy.init()
    node = None
    try:
        node = Bridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.server.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
