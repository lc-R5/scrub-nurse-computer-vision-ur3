# Surgical Instrument Detection — AI part of a UR3 Robotic Scrub Nurse

Recognise and locate surgical instruments (pliers, scissors, forceps, and since December 2026 a
fourth class, `hemostat`: small scissor-handled clamps) in a camera image, comparing three
approaches on the same real data. The results below were obtained with the first three classes;
the data for `hemostat` is still being collected.

1. **Colour rules** (no learning): a coloured sticker on each instrument (blue = pliers,
   green = scissors, red = forceps, white = hemostat).
2. **Classical machine learning**: HOG features + k-NN / SVM / random forest / logistic regression.
3. **Deep learning**: YOLO11n, fine-tuned with transfer learning.

> **Scope:** this repository is the **AI / computer-vision part** of the project, plus a small
> ROS 2 node that connects it to the robot program. Robot motion, camera-to-robot calibration
> and hand detection are not included.

Report: [`docs/report/report.pdf`](docs/report/report.pdf) — TAIA, Universitat de Girona.

## Results

Same held-out test images for every method.

| Method | With stickers | Without stickers |
|---|---|---|
| Colour rules (F1) | 0.81 | 0.45 |
| HOG + k-NN, boxes given (macro-F1) | 0.84 | 0.98 |
| **YOLO11n E3**, selected on validation (mAP@0.5) | 0.81 | **0.99** |

Without stickers only the learned models still work: they recognise the instruments by shape.

## Repository structure

| Folder | What it contains |
|---|---|
| `colour_detector/` | **Approach 1.** HSV colour rules, temporal filter, tuning sliders, live demo |
| `dataset/` | Building the dataset: `capture` (camera sessions), `autolabel` (colour rules + background subtraction label the images), `review` (human correction), `make_dataset` (split without leakage) |
| `models/` | **Approaches 2 and 3.** `train_classic` (HOG + classical ML), `train_yolo` (experiments E1, E2, E3), `yolo_detector` (live YOLO demo) |
| `integration/` | `vision_tool_node`: OpenCV check between an instrument request and the UR3e |
| `evaluation/` | `evaluate` (metrics, model selection on validation), `eval_rule_based`, `compare_all`, `select_threshold`, `learning_curve` |
| `docs/` | Report (`docs/report/`) and figure scripts |
| `config/` | Tuned colour thresholds (`hsv_ranges.json`) |
| `data/`, `runs/`, `results/` | Images, trained models and outputs (created when running; not in git) |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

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

`integration/vision_tool_node.py` sends a tool number (1 pliers, 2 scissors, 3 forceps,
4 hemostat) to `/ur3e/tool_request` only if the colour detector has seen that sticker in the
last 10 frames and the robot reports `READY` on `/ur3e/status`. Those topics belong to the
`ros2_tool_bridge.py` script of the robot project, which is not part of this repository.
The robot picks from fixed positions: the camera confirms that the instrument is visible,
not that it is in its place.

```bash
python -m integration.vision_tool_node --camera 2 --dry-run   # camera only, no robot
source /opt/ros/humble/setup.bash
python -m integration.vision_tool_node --camera 2             # with the bridge running
```

## Roadmap

- [ ] Collect and label the data for the fourth class, `hemostat`, and retrain E1-E3.
- [ ] Re-run the evaluation and update the results table with four classes.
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
