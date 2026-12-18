# Surgical Instrument Detection — AI part of a UR3 Robotic Scrub Nurse

Recognise and locate surgical instruments (pliers, scissors, forceps, and since December 2026 a
fourth class, `hemostat`: small scissor-handled clamps) in a camera image, comparing three
approaches on the same real data. The results table below was obtained with the first three
classes (TAIA report); the lab presence check of December 2026 uses all four.

1. **Colour rules** (no learning): a marker on each instrument. Since 17 December 2026 it is a
   coloured **cross on a round disk**: red = forceps, green = scissors, **blue = hemostat**,
   white = pliers (before: small square stickers, blue = pliers, white = hemostat).
2. **Classical machine learning**: HOG features + k-NN / SVM / random forest / logistic regression.
3. **Deep learning**: YOLO11n, fine-tuned with transfer learning.

> **Scope:** this repository is the **AI / computer-vision part** of the project, plus a small
> ROS 2 node that connects it to the robot program. Robot motion is not included. A hand-state
> model (MediaPipe + MLP) is included as a stand-alone demonstrator (`hand_pose/`).

**Lab session of 18 December 2026:** start with [`docs/LAB_DAY.md`](docs/LAB_DAY.md)
(commands and risk list).

Report: [`docs/report/report.pdf`](docs/report/report.pdf) — TAIA, Universitat de Girona.

## Results

Same held-out test images for every method.

| Method | With stickers | Without stickers |
|---|---|---|
| Colour rules (F1) | 0.81 | 0.45 |
| HOG + k-NN, boxes given (macro-F1) | 0.84 | 0.98 |
| **YOLO11n E3**, selected on validation (mAP@0.5) | 0.81 | **0.99** |

Without stickers only the learned models still work: they recognise the instruments by shape.

### Presence check on the lab tray (December 2026, 3 robot instruments + pliers)

768 decisions per method: 8 lab photos x 4 instruments x 24 lighting conditions
(`python -m evaluation.eval_presence --methods legacy,colour,yolo,fusion`;
details in [`docs/vision_presence.md`](docs/vision_presence.md)).

| Method | Correct | False PRESENT (all / 3 robot tools) |
|---|---|---|
| Previous colour code (largest blob, old stickers) | 73.7 % | 181 / 63 |
| **Colour crosses + disk test** (`presence.check_opencv`) | **96.6 %** | 2 / **0** |
| YOLO11n LAB4, bootstrap from 4 photos (`presence.check_yolo`) | 87.5 % (tray photos 100 %, other scene 0 %) | 1 / 1 |
| **Fusion, colour AND YOLO** (`presence.check_fusion`) | 85.3 % | **0 / 0** |

### Hand state (Model 2, demonstrator)

MediaPipe landmarks + MLP 42-128-64-4, 4 states (open palm, fist, point, OK) on 4787
real frames, block split: test macro-F1 **0.946**; with rejection below 0.93, 88 % of frames
answered at 97.5 % accuracy. See [`docs/hand_pose.md`](docs/hand_pose.md).

## Repository structure

| Folder | What it contains |
|---|---|
| `colour_detector/` | **Approach 1.** HSV colour rules, temporal filter, tuning sliders, live demo |
| `dataset/` | Building the dataset: `capture` (camera sessions), `autolabel` (colour rules + background subtraction label the images), `review` (human correction), `make_dataset` (split without leakage), `synth_lab_photos` (bootstrap YOLO data from the 4 tray photos) |
| `models/` | **Approaches 2 and 3.** `train_classic` (HOG + classical ML), `train_yolo` (experiments E1, E2, E3), `train_lab_yolo` (LAB4, exports ONNX), `yolo_detector` (live YOLO demo) |
| `presence/` | **Lab presence check** of the 3 robot instruments: `check_opencv`, `check_yolo`, `check_fusion` (one script per method), `calibrate` (HSV on the day), `tools` (IDs and colours) |
| `hand_pose/` | **Model 2**: MediaPipe hand landmarks + MLP (4 states), handover planner, live demo, recorder, homography |
| `integration/` | `vision_tool_node`: on-demand colour, YOLO or fusion detector for the UR3e selector |
| `evaluation/` | `evaluate` (metrics, model selection on validation), `eval_rule_based`, `compare_all`, `select_threshold`, `learning_curve`, `eval_presence` (lab photos x lighting conditions) |
| `tests/` | `python -m pytest tests -q`; `tests/data/lab_2026-12-17/` = the 8 labelled lab photos |
| `docs/` | Report (`docs/report/`), `LAB_DAY.md`, `vision_presence.md`, `hand_pose.md`, figure scripts |
| `config/` | Colour thresholds measured on the lab photos (`hsv_ranges.json`) |
| `data/`, `runs/`, `results/` | Images, trained models and outputs (created when running; not in git) |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lab presence check (December 2026)

```bash
python -m pytest tests -q                                            # sanity check, no camera
python -m presence.check_opencv --camera 2                           # colour only
python -m presence.check_yolo   --camera 2                           # YOLO only (runs/yolo/LAB4/weights/best.onnx)
python -m presence.check_fusion --camera 2                           # both, one decision
python -m presence.check_opencv --folder tests/data/lab_2026-12-17 --all   # score on the lab photos
python -m presence.calibrate --camera 2                              # re-measure colours if one is missed
```
Keys: `1/2/3` request forceps/scissors/hemostat (answer after 10 frames), `s` save, `q` quit.
The LAB4 weights (`runs/yolo/LAB4/weights/best.{onnx,pt,json}`) are not in git (`runs/` is
ignored): copy them from the lab ZIP or rebuild with `python -m dataset.synth_lab_photos &&
python -m models.train_lab_yolo`.

Hand demo (separate environment): `pip install -r hand_pose/requirements.txt`, then
`python -m hand_pose.live --camera 0 --mirror`.

## How to run (in order)

Use your camera number in `--camera` (on Linux, a stable path from `ls /dev/v4l/by-id/` also works).

```bash
# Approach 1: colour rules (live). Keys: 1/2/3/4 request an instrument, t sliders, s save, q quit
python -m colour_detector.color_markers --camera 2

# Dataset
python -m dataset.capture --camera 2 --note "normal light"   # one run per session (b = background, a = auto-save)
python -m dataset.capture --camera 2 --no-stickers            # test session without stickers
python -m dataset.review                                      # check and fix the labels
python -m dataset.make_dataset                                # train / val / test split

# Approaches 2 and 3: training
python -m models.train_classic                                # HOG + classical ML
python -m models.train_yolo                                   # YOLO E1, E2, E3

# Evaluation (writes results/training/)
python -m evaluation.evaluate                                 # metrics; selects the model on validation
python -m evaluation.eval_rule_based                          # colour rules on the same test data
python -m evaluation.compare_all                              # one comparison table and figure
python -m evaluation.select_threshold                         # confidence threshold (safety criterion)
python -m evaluation.learning_curve                           # does more data help?

# Live YOLO demo (works without stickers)
python -m models.yolo_detector --camera 2 --weights runs/yolo/E3/weights/best.pt
```

## Robot integration (ROS 2)

The existing `integration/vision_tool_node.py` is the detector integration for
`UR3e_VISION_PROJECT_EXCHANGE_CHRONOMETER.zip`. No additional adapter is needed.
The original standalone model demos retain their own keyboard shortcuts; the
integration node and the UR3e selector use these IDs:

| ID | Tool | Sticker (colour mode) |
|---|---|---|
| 1 | forceps | red |
| 2 | scissors | green |
| 3 | hemostat | blue (cross) |

The selector requests vision on demand. The node checks fresh frames and
requires 10 consecutive matching observations before confirming. It **never**
publishes to `/ur3e/tool_request`: only the UR3e selector can issue that request.
The model detects the requested class; it does not calculate robot coordinates.

### Camera-only and ROS preview (no robot motion)

Run all detector commands from the root of this computer-vision repository.
Replace camera index 2 with the actual camera index/device path.

```bash
python3 -m integration.vision_tool_node --camera 2 --detector color --dry-run
```

Press 1–3 in the camera window to request an instrument; q quits.
For the unified selector preview, source ROS 2 Humble in each terminal, then:

```bash
# Terminal A: from the computer-vision repository root
source /opt/ros/humble/setup.bash
python3 -m integration.vision_tool_node --camera 2 --detector color --ros-preview
```

```bash
# Terminal B: from the extracted UR3e project ubuntu/ directory
source /opt/ros/humble/setup.bash
python3 vision_tool_selector.py --ros-preview
```

Preview uses `/ur3e/vision_request` (Int32) and `/ur3e/tool_name` (String).
It simulates the exchange after detection and does not need the bridge.
Use a Python environment that can import both rclpy and the vision dependencies
(on Ubuntu 22.04 / ROS Humble, use the system Python 3.10, or a compatible
virtual environment with access to ROS). Only one process should open the camera.

To select YOLO instead, use `--detector yolo --weights runs/yolo/E3/weights/best.pt`.
The actual weights are not included in this archive. Train them or copy your
trained file to that path. The historical evaluation covers three classes;
live YOLO refuses weights whose class list does not contain all three configured names (forceps, scissors, hemostat).

### Lab integration (only after supervised verification)

The robot uses fixed inventory waypoints. ROI checking is now optional.
The default detector searches the full camera frame. A positive detection then
confirms the instrument class only, not its correct pickup position or pose.
Before live use, independently verify and maintain the fixed inventory positions
(for example, a validated fixture and checks that confirm each tool is in its
taught position before each request). Validate the detector, waypoints, vacuum,
safety limits and communications under supervision. No ROI configuration is
required if those positions are independently verified.

```bash
# Detector terminal, repository root; only after physical setup verification.
source /opt/ros/humble/setup.bash
python3 -m integration.vision_tool_node --camera 2 --detector color --live --confirm-fixed-inventory
```

The confirmation flag is an operator acknowledgement, not a sensor or interlock.
To enable the optional ROI check instead, calibrate with the camera at the verified
CAMERA_DETECT pose and no motion in progress:

```bash
python3 -m integration.vision_tool_node --camera 2 --calibrate
python3 -m integration.vision_tool_node --camera 2 --detector color --live --roi-config config/inventory_rois.json
```

Select three separate inventory regions in the displayed order and confirm each
selection with Enter or Space. The ROI file is used only if explicitly supplied
with --roi-config. A missing or invalid explicit file is rejected. Recalibrate
if the camera or frame size changes. ROIs are not a safety-rated check or
camera-to-robot calibration.

Use the robot ZIP instructions to configure networking, start its bridge, and
validate the no-motion communication test. After physical setup verification,
the matching selector mode is `--live --confirm-empty-start`. Do not run the
old manual selector simultaneously. The detector requires a recent READY
heartbeat and a matching detection; the ROI check is applied only if enabled.

Live ROS topics:
- Request: `/ur3e/vision_request_v2` (String JSON), e.g.
  `{"request_id":"abc","tool_id":2}`.
- Detection: `/ur3e/tool_detection` (String JSON), e.g.
  `{"request_id":"abc","tool_id":2,"present":true}`.
- Robot status: `/ur3e/status` (String).
- A negative result or timeout does not authorise a robot request; the selector
  handles the failure. No automatic retries or movement commands are issued.
- RETURN_DONE and DONE originate from the robot/bridge, not the detector;
  the selector's chronometer does not control movements.

## Roadmap

- [x] Lab presence check of the 3 robot instruments: colour, YOLO and fusion scripts (Dec 2026).
- [x] Bootstrap 4-class YOLO (LAB4) from the lab photos; ONNX backend without torch.
- [x] Hand-state model (MediaPipe + MLP) and handover planner (demonstrator).
- [ ] Capture and label real tray sessions with the cross markers; retrain YOLO beyond one scene.
- [ ] Re-run E1-E3 with four classes and update the results table.
- [ ] Connect the hand target to an adaptive DEL_PLACE in the robot program.
- [ ] Add a short demo GIF of the live YOLO detector.

## Main AI decisions

| Decision | Choice | Why |
|---|---|---|
| Labelling | Colour rules label automatically, a human reviews | ~400 boxes without drawing them by hand |
| Split | Contiguous blocks / sessions, never random frames | Consecutive frames are near-copies (data leakage) |
| Extra test set | A session without stickers | Checks that models learn shape, not sticker colour |
| Classical ML | HOG, ×8 rotation augmentation, grid search with grouped CV | Shape features; fair model selection |
| Deep learning | YOLO11n, COCO-pretrained, 416 px, early stopping | Real time on CPU; few images |
| Augmentation | E1 default, E2 rotation + colour, E3 colour without rotation | E3 tests why E2 produced looser boxes |
| Model selection | Validation fitness only; test confirms | Avoid an optimistic test score |
| Threshold | Precision-oriented, chosen on validation | A wrong instrument is worse than an error |

The report is built with
`pandoc docs/report/report.md -o docs/report/report.pdf --pdf-engine=xelatex`.
