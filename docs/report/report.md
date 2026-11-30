---
title: "Intelligent and Adaptive Surgical Instrument Delivery with Computer Vision and a UR3 Robot"
subtitle: "TAIA project report: instrument perception, from colour rules to deep learning"
author: "Lluís Francesc Collell Erra — BSc in Biomedical Engineering, Universitat de Girona"
date: "30 November 2026"
geometry: margin=2.2cm
fontsize: 11pt
papersize: a4
colorlinks: true
numbersections: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{booktabs}
---

**Abstract.** A robotic scrub nurse must know *which* surgical instrument is on the table and *where* it is before a UR3 arm can hand it to the surgeon. This report develops that perception module in three steps and compares them on the same real data. (1) A rule-based detector finds coloured stickers in HSV space; it runs in about 7 ms per frame and correctly answered all test requests, but it depends on the stickers and on manual colour tuning. (2) This detector is then reused as a *teacher*: together with background subtraction it labels a dataset automatically, which is reviewed by a human and split by capture session to avoid data leakage. (3) Two learned models are trained on it: a classical machine-learning pipeline (HOG features with logistic regression, k-NN, SVM and random forest, selected by grouped cross-validation) and a deep-learning detector (YOLO11n, fine-tuned with transfer learning) with two augmentation strategies. A test set recorded **without stickers** measures whether each model learned the instruments' shape or just the sticker colour (*shortcut learning*). {{ABSTRACT_RESULT}}

Code: <https://github.com/lc-R5/scrub-nurse-computer-vision-ur3> (complete code also attached as a zip).

# Introduction

During surgery, the scrub nurse prepares and hands instruments to the surgeon. Automating part of this repetitive task could improve efficiency without replacing clinical staff. Material waste is also relevant: a study of 55 procedures estimated that opened but unused supplies could reach 20.1 % of surgical supply costs [1]. The project is aligned with SDG 3 (health), SDG 8 (decent work), SDG 9 (innovation) and SDG 12 (responsible consumption).

The full system (Figure 1 of the architecture document) has a camera above the workspace, an instrument detector, a hand-state model, a pixel-to-robot calibration (homography), a state machine and the UR3 controller. **This report focuses on the instrument perception module**, which is the input to the rest of the system, and on the machine-learning decisions behind it. The available resources are one UR3, one USB camera, a laptop without GPU and three instruments (pliers, scissors and forceps), each mounted on a 3D-printed disc with a coloured sticker (blue, green and red).

**Objectives.** (O1) Detect and locate the three instruments in real time on a CPU. (O2) Report a missing instrument instead of guessing (the `LOCATE → ERROR` branch of the state machine). (O3) Train learned models and justify every training decision. (O4) Compare rule-based, classical ML and deep learning on the same held-out data.

# System architecture

The code mirrors the architecture: `command/` (request input), `perception/` (detectors), `calibration/` (homography), `decision/` (state machine), `robot/` (UR3 and gripper) and `training/` (dataset and training). The state machine cycles through `WAIT_COMMAND → LOCATE → PICK → WAIT_HAND → VERIFY`, and any missing, uncertain or failed step goes to `ERROR`. All detectors in this report produce the same `Detection(name, confidence, centre)` objects, and the requested instrument is located with the same rule as the `LOCATE` state: take the best detection with the requested name; if there is none, or its confidence is below a threshold, go to `ERROR`. Swapping the colour detector for YOLO therefore requires no change in the rest of the system.

# Phase 1: rule-based detection with colour stickers

## Method

Each frame is blurred (5×5 Gaussian), converted from BGR to **HSV** and thresholded per colour with a range `[H_min, H_max] × [S_min, 255] × [V_min, 255]`. HSV separates *which* colour (hue) from *how bright* (value), so a sticker in shadow keeps almost the same hue, which is not true in RGB. Red is split into two hue ranges because it wraps around 0°. The mask is cleaned with a morphological opening (removes specks) and closing (fills holes); the largest contour per colour is kept and its centroid, computed with image moments, is the instrument position. Each colour is mapped to an instrument (blue = pliers, green = scissors, red = forceps).

Two problems appeared in the first live tests and led to two design decisions:

- **Flicker.** With a flickering room light, markers appeared and disappeared. Lowering the frame rate would slow the robot, so a temporal filter was added instead: a marker is shown only after 3 detections, kept for 15 frames (~0.5 s) after it is lost, and its centre is smoothed with an exponential moving average (α = 0.4). A removed instrument is still reported as missing after ~0.5 s.
- **Lighting changes.** A tuning panel with sliders for all three colours lets the user adapt the thresholds in a few seconds (Figure 1), and the values are saved to a configuration file.

![How the HSV thresholds work. (A) hue band per colour; (B) S_min and V_min reject grey and dark pixels; (C) quick tuning guide; (D) the trade-off between missing pieces (too narrow) and false detections (too wide).](figures/hsv_tuning_guide.png){width=95%}

## Results on the real setup

The detector was tested live with request keys that simulate the surgeon asking for an instrument (Figure 2). Processing time was **6.0–7.5 ms per frame** on the laptop CPU.

![Phase 1 on the real setup. (a) Request for the pliers: FOUND → PICK. (b) Colour masks of the same frame; the pliers' handle produces a second, smaller blue blob, ignored because only the largest blob is kept. (c) Forceps removed: MISSING → ERROR. (d) Pieces moved and rotated: the pliers are found, but the green sticker of the scissors is missed (see text).](figures/phase1_requests.png){width=92%}

| # | Situation | Request | Answer | Correct |
|---|---|---|---|---|
| 1–3 | All present | pliers, scissors, forceps | 3 × FOUND → PICK | yes |
| 4 | Forceps removed | forceps | MISSING → ERROR | yes |
| 5 | Pliers and forceps removed | pliers | MISSING → ERROR | yes |
| 6 | Scissors removed, pliers moved | scissors | MISSING → ERROR | yes |
| 7 | All moved, pliers rotated | pliers | FOUND | yes |

: Phase 1 request test (7 requests, 7 correct answers).

All 7 requests were answered correctly, but the screenshots revealed two errors on the *status* of the scissors that no request exposed: once a small green blob at the image border was taken as the scissors while the real sticker was missed, and once the scissors were reported missing while present. Measuring the sticker's pixels explained both: in one frame its hue was **H ≈ 72**, above the tuned `H_max = 68`, and in the other its brightness was **V ≈ 31**, below `V_min = 35`. The green sticker turned out to be very saturated (S ≈ 250) but dark, so the right setting is a *high* `S_min` (reject the table) with a *low* `V_min` (accept the dark sticker): `H 40–85, S ≥ 120, V ≥ 20`.

## Limitations that motivate learning

The rule-based detector is fast and transparent, but: (i) it recognises the **sticker, not the instrument** — if a sticker falls off or is swapped, it is confidently wrong; (ii) it gives a point, not the instrument's extent or orientation; (iii) thresholds must be re-tuned when the lighting changes; (iv) any object with a similar colour (skin, an adhesive on the laptop) is a potential false positive; and (v) only a few colours can be told apart. A learned detector can address (i)–(iv).

# Dataset

## Capture protocol

A capture tool records **sessions**: each session is one set of conditions (lighting, layout) with a fixed camera and its own photo of the empty table. To make capture fast, an auto-save mode stores a frame when the scene has been still for ~0.5 s and differs from the last saved frame, so the user only rearranges the pieces and removes their hands. A separate session was recorded **with the stickers removed**.

## Automatic labelling: the colour detector as a teacher

Drawing boxes by hand is slow, so labels are generated automatically (*weak supervision*, Figure 3). **Background subtraction** against the empty-table photo outlines every object (per-pixel colour difference above a threshold, with exposure compensation and morphological cleaning); the **colour detector** then names each object by the sticker found inside it. The bounding box of the object (instrument and disc) becomes the YOLO label. Objects without a sticker, such as hands, are ignored. Testing this step revealed a real failure: skin falls inside the red hue range, and because the detector keeps the *largest* red blob, a hand was labelled as forceps. The fix was to accept only sticker-like blobs (60–3000 px² and solidity ≥ 0.8), which rejects hands.

![Automatic labelling during capture: boxes proposed for the three instruments (left) and the foreground mask from background subtraction (right). The large blob at the top-left is the user's arm/laptop, ignored because it carries no sticker.](figures/autolabel.png){width=92%}

## Human review

Every label was reviewed in a small tool (accept, rename, delete or draw boxes). The review found two systematic teacher errors: green stickers missed in frames captured before the green thresholds were fixed (corrected by re-running the labelling with the new thresholds), and **false positives from the background** — an adhesive on the laptop has a sticker-like green and was labelled as scissors when the laptop had moved after the background photo (Figure 4). The images of the no-sticker session cannot be labelled by colour at all, so their boxes were named manually; this is what makes them an independent test of shape recognition. {{LABEL_QUALITY}}

![Teacher error found in review: the laptop (top-left, green box) was labelled as scissors because of an adhesive with a sticker-like colour.](figures/review_false_positive.png){width=55%}

## Split and data leakage

Consecutive frames of one session are near-duplicates. A random split would put almost identical images in training and test, and the test score would be inflated (*data leakage*). The split is therefore done **by session**, or, when a session must be split, by **contiguous blocks** of frames in capture order (first 70 % train, next 15 % validation, last 15 % test), never by random frames. The no-sticker session is a second, harder test set.

{{DATASET_TABLE}}

# Models and training decisions

## Deep learning: YOLO11n detector

| Decision | Choice | Reason |
|---|---|---|
| Architecture | YOLO11n (≈2.6 M parameters) | Smallest YOLO; must run in real time on a laptop CPU; 3 classes do not need a larger network |
| Initialisation | COCO-pretrained (transfer learning) | ~100 images are far too few to train from scratch; the backbone already encodes edges, textures and shapes |
| Input size | 416 px (default 640) | Faster on CPU; instruments are large in the image |
| Epochs / stopping | up to {{EPOCHS}} epochs, early stopping (patience 10) on the validation set | Stop when validation performance no longer improves, to avoid overfitting |
| Optimiser, batch | Ultralytics default (auto), batch 8, seed 0 | Robust defaults; small batch for CPU memory; fixed seed for reproducibility |

: YOLO training decisions (common to both experiments).

The two experiments differ **only in data augmentation**, which is how prior knowledge about the task is given to the network:

- **E1 – default:** Ultralytics defaults (mosaic, horizontal flip, small hue/saturation/brightness changes).
- **E2 – task-specific:** the camera looks *down* on a table, so any in-plane rotation and vertical flips are realistic (`degrees=180`, `flipud=0.5`); brightness changes simulate lighting (`hsv_v=0.5`); and colour is randomised (`hsv_h=0.5`, `bgr=0.5`, i.e. strong hue shifts and red/blue channel swaps), so the sticker colour stops being a reliable cue and the network has to rely on shape.

**Hypothesis:** both experiments will score well on the test set with stickers, but E1 can take a *shortcut* [6] — learning the sticker colour instead of the instrument — and will therefore degrade more on the no-sticker test set.

## Classical machine learning: hand-crafted features

The classical pipeline classifies crops of the labelled boxes (so, unlike YOLO, it is *given* the location; on the robot the box would come from background subtraction). Decisions:

- **Features.** *HOG* (histogram of oriented gradients [3]) on a 64×64 grey crop describes the shape through edge orientations and ignores colour. A second variant, *HOG+colour*, adds an 18×4 hue–saturation histogram — the same "shape vs sticker" question as E1 vs E2.
- **Rotation.** HOG is not rotation invariant, so each training crop is augmented with the four 90° rotations and their mirrors (×8).
- **Models.** Logistic regression (linear baseline), k-NN (instance-based), SVM with RBF kernel (non-linear margin) and random forest (ensemble of trees), each with feature standardisation.
- **Model selection.** Grid search over the main hyper-parameters with **cross-validation grouped by session** (or by blocks of 10 consecutive frames), scored with **macro-F1**, which weighs the three classes equally. The test sets are used only once, at the end.

## Rule-based baseline and metrics

The Phase 1 detector (with background subtraction for the box) is evaluated on the same splits as a non-learned baseline. Detection metrics use **IoU ≥ 0.5** between a predicted and a labelled box of the same class: *precision* (fraction of detections that are correct), *recall* (fraction of instruments found), F1, and for YOLO **mAP@0.5** (area under the precision–recall curve, averaged over classes) and **mAP@0.5:0.95** (stricter localisation). For the robot, a false positive (handing over the wrong instrument) is worse than a false negative (an `ERROR` that a human resolves), so precision at the operating threshold matters most.

# Results

## Training

{{TRAINING_CURVES}}

## Test results

{{YOLO_RESULTS}}

{{CLASSIC_RESULTS}}

## Comparison of the three approaches

{{COMPARISON}}

# Discussion

{{DISCUSSION}}

**Limitations.** The dataset is small (one camera, one table, a few sessions recorded in one afternoon), so the results show trends rather than definitive performance; with only a few sessions, the test images come from the same day and setup as the training ones. Labels were produced semi-automatically and reviewed by one person. The no-sticker set is small. Finally, the 2D boxes give the position but not the grasp orientation that the UR3 needs.

# Conclusions and future work

A complete perception pipeline was built and tested on real data: a fast rule-based detector, an automatic labelling method that turns it into a teacher, a leakage-aware dataset, and two families of learned models whose training decisions were justified and compared on the same held-out data. {{CONCLUSION_RESULT}}

Next steps: (1) record more sessions (different days, lighting and backgrounds) to strengthen the evaluation; (2) use oriented bounding boxes (YOLO-OBB) or segmentation to obtain the grasp angle; (3) calibrate the camera to the UR3 with a homography on the table plane and close the loop with the robot; (4) add the hand-state model (MediaPipe landmarks and an MLP) planned in the architecture for adaptive delivery.

# References

1. Chasseigne V. et al. (2018). Assessing the costs of disposable and reusable supplies wasted during surgeries. *International Journal of Surgery*, 53, 18–23. doi:10.1016/j.ijsu.2018.02.004
2. Jocher G., Qiu J. Ultralytics YOLO11 documentation. <https://docs.ultralytics.com>
3. Dalal N., Triggs B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
4. Redmon J. et al. (2016). You Only Look Once: unified, real-time object detection. *CVPR*.
5. Pedregosa F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
6. Geirhos R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
7. Kaufman S. et al. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
8. Bradski G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*.
