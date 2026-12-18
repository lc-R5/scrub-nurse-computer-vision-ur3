#!/usr/bin/env python3
"""Optional Ubuntu GUI. Requires tkinter and a sourced ROS 2 environment."""
import time
import tkinter as tk
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String

TOOLS = {1: "Forceps", 2: "Scissors", 3: "Hemostat"}

def main():
    rclpy.init()
    node = Node('ur3e_tool_selector')
    pub = node.create_publisher(Int32, '/ur3e/tool_request', 10)
    root = tk.Tk()
    root.title('UR3e - Surgical Tool Assistant')
    label = tk.StringVar(value='OFFLINE')
    tk.Label(root, textvariable=label, font=('Sans', 18)).pack(padx=30, pady=20)
    buttons = []
    state = 'OFFLINE'
    last = 0.0
    pending = False
    def refresh():
        ready = state == 'READY' and not pending and time.monotonic()-last < 2
        for b in buttons:
            b.configure(state=tk.NORMAL if ready else tk.DISABLED)
    def request(n):
        nonlocal pending
        if state != 'READY' or pending or time.monotonic()-last >= 2:
            return
        pending = True
        label.set('REQUEST SENT - awaiting state')
        refresh()
        pub.publish(Int32(data=n))
    def update(msg):
        nonlocal state, last, pending
        state = msg.data
        last = time.monotonic()
        if state != 'READY':
            pending = False
        label.set(state if not pending else 'REQUEST SENT - awaiting state')
        refresh()
    sub = node.create_subscription(String, '/ur3e/status', update, 10)
    for i in TOOLS:
        b = tk.Button(root, text=f'{i} · {TOOLS[i]}', width=22, command=lambda n=i: request(n), state=tk.DISABLED)
        b.pack(padx=20, pady=5)
        buttons.append(b)
    def tick():
        rclpy.spin_once(node, timeout_sec=0.0)
        if time.monotonic()-last >= 2:
            label.set('OFFLINE / no status')
        refresh()
        root.after(50, tick)
    root.after(50, tick)
    try:
        root.mainloop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
