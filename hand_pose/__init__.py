"""Model 2: the surgeon's hand. MediaPipe Hand Landmarker (21 points) + a small MLP.

Not used in the lab session: a stand-alone demonstrator of the "adaptive delivery" stage
of the project (deliver the instrument where the hand is). See docs/hand_pose.md.

    python -m hand_pose.train            # train + evaluate the MLP (real landmark data)
    python -m hand_pose.live --camera 0  # live demo: hand state + handover target
    python -m hand_pose.record --camera 0  # record your own samples (keys 1-4)
"""
