"""Tool presence check for the UR3e tray: colour rules, YOLO, and their fusion.

The three entry points share this package:
    python -m presence.check_opencv   # colour stickers only (OpenCV)
    python -m presence.check_yolo     # YOLO only
    python -m presence.check_fusion   # both, with an explicit decision rule
"""
