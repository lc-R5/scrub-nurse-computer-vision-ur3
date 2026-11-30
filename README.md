# Intelligent Surgical Instrument Delivery with a UR3 Robot

A *robotic scrub nurse* prototype: a UR3 arm uses computer vision to identify the requested
surgical instrument, pick it up and hand it to the surgeon, adapting the delivery to the
position of the surgeon's hand.

> Academic project in progress (BSc in Biomedical Engineering, University of Girona).
> **Status:** Phase 1 (colour markers) and Phase 2 (dataset, YOLO11n, classical ML, evaluation)
> implemented and evaluated on real data. Report: [`docs/report/report.pdf`](docs/report/report.pdf). Robot, calibration and hand
> modules are still skeletons.

## Structure

| Folder / file | Role |
|---|---|
| `command/` | Instrument request input (UR3 IO) |
| `perception/` | Colour marker detector (phase 1), YOLO detector and hand state (MediaPipe + MLP) |
| `config/` | Tuned HSV ranges (`hsv_ranges.json`, created from the tuning window) |
| `results/` | Snapshots from tests (not tracked by git) |
| `docs/` | Documentation figures and the scripts that generate them |
| `calibration/` | Homography: pixels to robot coordinates |
| `decision/` | State machine |
| `robot/` | UR3 and gripper control |
| `training/` | Dataset capture, auto-labelling, review, YOLO and classical ML training, evaluation |
| `data/` | Captured sessions and the built YOLO dataset (not tracked by git) |
| `runs/` | Training runs and weights (not tracked by git) |
| `main.py` | Assembles all modules in one loop |

## Workflow

`WAIT_COMMAND → LOCATE → PICK → WAIT_HAND → VERIFY`

A missing instrument, an uncertain detection or a failed delivery leads to `ERROR`.

## Roadmap

1. Colour marker detection with OpenCV ✅
2. Instrument identification with computer vision
3. UR3 communication and motion control
4. Camera-robot calibration and spatial localisation
5. Hand detection and tracking
6. Adaptive delivery based on hand position

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Phase 1: colour marker detection

Three pieces, each with a red, green or blue sticker. Each frame is blurred, converted to
HSV, thresholded per colour, cleaned with morphological opening/closing, and the largest
contour per colour gives the piece's centroid. A colour with no blob above `MIN_AREA`
pixels is reported as `MISSING`.

```bash
python -m perception.color_markers               # live camera (use --camera 1 if needed)
python -m perception.color_markers --image a.jpg # single image
```

On Linux, camera numbers can change when a camera is reconnected. Use its stable path
instead: `ls /dev/v4l/by-id/` and pass the entry ending in `video-index0`, e.g.
`--camera /dev/v4l/by-id/usb-<camera-name>-video-index0`.

| Key | Action |
|---|---|
| `1` / `2` / `3` | Request pliers / scissors / forceps (FOUND → PICK or MISSING → ERROR; auto-saves) |
| `s` | Save snapshot to `results/phase1/` (raw, annotated, masks, JSON) |
| `t` | Show/hide the colour tuning panel (open by default) |
| `w` | Save tuned values to `config/hsv_ranges.json` (loaded on next start) |
| `r` | Reset values to the built-in defaults |
| `q` | Quit |

**Instruments.** Each sticker identifies one instrument: blue = pliers, green = scissors,
red = forceps (`INSTRUMENTS` in `perception/color_markers.py`). Pressing `1`/`2`/`3`
simulates the surgeon's request: the markers are converted to the same `Detection` objects
the state machine uses, and the `LOCATE` rule decides between `PICK` (instrument found,
with its pixel position) and `ERROR` (instrument missing). Each request saves a snapshot
whose JSON records the request, the result and the next state.

**Stability.** A temporal filter (`Stabilizer`) stops markers flickering when the light
changes: a marker appears only after 3 detections, stays for 15 frames (~0.5 s) after it is
lost, and its centre is smoothed with a moving average. A piece that is really removed is
reported as `MISSING` after ~0.5 s.

**Tuning panel.** A *Colour tuning* window opens with the camera. It has four sliders per
colour, all visible at once: `H min`/`H max` (hue band), `S min` (raise to reject grey,
white or washed-out areas) and `V min` (lower to accept pieces in shadow). Changes apply
immediately; the panel shows each colour's hue band and current values.

![How the colour tuning sliders work](docs/images/hsv_tuning_guide.png)

*Regenerate with `python docs/make_tuning_figure.py`. Panel D uses a synthetic scene.*

**Lighting.** The default ranges accept low brightness (shadow) and low saturation
(strong light). Values saved with `w` in `config/hsv_ranges.json` override the defaults;
delete that file to go back to them.

HSV is used instead of RGB because hue separates colour from brightness, so detection is
more robust to lighting changes. Red needs two hue ranges because it wraps around 0.

## Phase 2: training the instrument detector

The colour detector is used as a **teacher** to label data automatically, and a YOLO
model is trained as the **student** to recognise the instruments by their shape.

```bash
pip install ultralytics scikit-learn matplotlib
python -m training.capture --camera 2 --note "normal light"   # one run per session
python -m training.review                                     # check / fix labels
python -m training.make_dataset                               # split by session
python -m training.train_yolo                                 # experiments E1, E2
python -m training.evaluate                                   # metrics + figures
python -m training.train_classic                              # classical ML baseline
python -m training.eval_rule_based                            # rule-based baseline
python -m training.compare_all                                # one table + figure
python -m training.select_threshold                           # safety threshold, chosen on validation
python -m training.learning_curve                             # does more data help?
```

| Step | What it does | Key decision |
|---|---|---|
| `capture` | Saves frames per *session* (one set of conditions); auto-saves when the scene is still | Each session = new lighting/layout, for honest testing |
| auto-labelling | Background subtraction outlines objects; a sticker-sized blob inside names them | No manual box drawing; hands are ignored (no sticker) |
| `review` | Fix or name boxes (no-sticker session has unknown boxes) | Human check of the teacher's labels |
| `make_dataset` | YOLO format, split **by session**: last → test, previous → val, no-sticker → extra test | Avoids near-duplicate frames in train and test (with < 3 sessions: 70/15/15 blocks of consecutive frames) |
| `train_yolo` | YOLO11n, COCO-pretrained, 416 px, early stopping. **E1** default augmentation vs **E2** task augmentation (any rotation, flips, lighting, random colour) vs **E3** = E2 without arbitrary rotation (ablation) | Transfer learning for a small dataset; E2 stops the model "cheating" with sticker colour |
| `evaluate` | Precision, recall, mAP on validation, test and the no-sticker set; **selects the model on validation**; CPU speed; figures | The no-sticker set tests whether the shape was learned |
| `eval_rule_based` | The colour detector scored as a detector on the same splits (precision/recall/F1 at IoU 0.5) | Non-learned baseline; also measures auto-label quality |
| `select_threshold` | Confidence threshold of the selected model: lowest with validation precision ≥ 0.95, then checked on test | A wrong instrument is worse than an ERROR |
| `learning_curve` | HOG + k-NN trained on 10–100 % of the training images (contiguous blocks) | Decide whether more data is the next step |
| `compare_all` | One table and chart: rules vs classical ML vs YOLO | Same test data for every method |
| `train_classic` | HOG (shape) and HOG+colour features with LogReg / k-NN / SVM / Random Forest, grid search with session-grouped CV | Classical ML vs deep learning on the same data |

Results and figures are written to `results/training/`.

**Results** (held-out test frames; full analysis in the report):

| Method | With stickers | Without stickers |
|---|---|---|
| Rule-based colour detector (F1) | 0.81 | 0.45 |
| HOG + k-NN, boxes given (macro-F1) | 0.84 | 0.98 |
| YOLO11n E1 (mAP@0.5) | 0.80 | 0.99 |
| YOLO11n E2 (mAP@0.5) | 0.79 | 0.99 |
| **YOLO11n E3, selected on validation** (mAP@0.5) | 0.81 | 0.99 |

The report is built with `pandoc docs/report/report.md -o docs/report/report.pdf --pdf-engine=xelatex`.

Live demo with the trained model (also without stickers):
`python -m perception.detector --camera 2` (E2 weights by default; `1`/`2`/`3` request an
instrument: FOUND → PICK, MISSING or UNCERTAIN (confidence < 0.5) → ERROR).
