# Changelog

## 18 December 2026 (last lab session)

- New markers: coloured crosses on round disks. The hemostat is now **blue** (the white
  range matched the pale table), the pliers carry the white cross. Mapping updated in every
  module; single source of truth `presence/tools.py`.
- `presence/`: three scripts with the same interface - `check_opencv` (colour), `check_yolo`,
  `check_fusion` (colour AND YOLO, in the same place) - plus `calibrate` (HSV on the day).
- Colour ranges measured on 8 lab photos; new cross and disk tests; adaptive steps for a
  grey disk that turns blue and for white. 96.6 % correct over 24 lighting conditions,
  0 false PRESENT for the robot instruments (was 73.7 %, 63).
- YOLO11n LAB4 (4 classes) bootstrapped from the 4 tray photos (`dataset/synth_lab_photos.py`,
  `models/train_lab_yolo.py`); ONNX backend with OpenCV DNN (no torch needed).
- `integration/vision_tool_node.py`: `--detector fusion`, `--fusion-policy colour_led`, `.onnx` weights.
- `dataset/autolabel.py` accepts the cross markers (the old rule rejected them).
- `hand_pose/`: Model 2 demonstrator (MediaPipe landmarks + MLP, 4 states, handover planner,
  live demo, recorder, homography calibration). Test macro-F1 0.946 on real landmarks.
- `tests/` (pytest, 43 tests) with the 8 labelled lab photos; `evaluation/eval_presence.py`.
- Docs: `docs/LAB_DAY.md`, `docs/vision_presence.md`, `docs/hand_pose.md`.

## December 2026

- Added a fourth instrument class, `hemostat` (small scissor-handled clamps, white sticker).
  Data collection is still in progress; the reported results use the first three classes.
- Added `integration/vision_tool_node.py`, the OpenCV check before a tool request is sent to
  the UR3e (not yet tested with the robot).
- Added a roadmap to the README.

## Earlier

- Colour-rule detector, HOG + classical ML baselines and fine-tuned YOLO11n (E1-E3).
- TAIA report, Universitat de Girona.
- Documented the project history and roadmap through pull requests.
