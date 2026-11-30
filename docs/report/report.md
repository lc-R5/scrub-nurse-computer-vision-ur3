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

**Abstract.** A robotic scrub nurse must know *which* surgical instrument is on the table and *where* it is before a UR3 arm can hand it to the surgeon. This report develops that perception module in three steps and compares them on the same real data. (1) A rule-based detector finds coloured stickers in HSV space; it runs in about 7 ms per frame and correctly answered all test requests, but it depends on the stickers and on manual colour tuning. (2) This detector is then reused as a *teacher*: together with background subtraction it labels a dataset automatically, which is reviewed by a human and split by capture session to avoid data leakage. (3) Two learned models are trained on it: a classical machine-learning pipeline (HOG features with logistic regression, k-NN, SVM and random forest, selected by grouped cross-validation) and a deep-learning detector (YOLO11n, fine-tuned with transfer learning) with two augmentation strategies. A test set recorded **without stickers** measures whether each model learned the instruments' shape or just the sticker colour (*shortcut learning*). All choices (model, augmentation, confidence threshold) are made on the validation set only; the test sets are used to confirm them. On the test frames with stickers the three approaches performed similarly (YOLO11n mAP@0.5 = 0.80, rule-based F1 = 0.81, HOG + k-NN macro-F1 = 0.84 when given the boxes). Without stickers the rule-based detector collapsed (F1 = 0.45; it only found the pliers, through their blue handles), while YOLO kept mAP@0.5 = 0.99 and HOG + k-NN 0.98: the learned models recognise the instruments' shape. The shortcut hypothesis was not confirmed. An ablation showed that arbitrary-angle rotation loosened the boxes; the variant without it (E3) was selected on validation. A learning curve shows that performance still improves with more data, and a safety-oriented threshold analysis shows that the main bottleneck is label quality, not the model.

Code: <https://github.com/lc-R5/scrub-nurse-computer-vision-ur3> (complete code also attached as a zip).

# Introduction

During surgery, the scrub nurse prepares and hands instruments to the surgeon. Automating part of this repetitive task could improve efficiency without replacing clinical staff. Material waste is also relevant: a study of 55 procedures estimated that opened but unused supplies could reach 20.1 % of surgical supply costs [1]. The project is aligned with SDG 3 (health), SDG 8 (decent work), SDG 9 (innovation) and SDG 12 (responsible consumption).

The full system (Figure 1 of the architecture document) has a camera above the workspace, an instrument detector, a hand-state model, a pixel-to-robot calibration (homography), a state machine and the UR3 controller. **This report focuses on the instrument perception module**, which is the input to the rest of the system, and on the machine-learning decisions behind it. The available resources are one UR3, one USB camera, a laptop without GPU and three instruments (pliers, scissors and forceps), each mounted on a 3D-printed disc with a coloured sticker (blue, green and red).

**Objectives.** (O1) Detect and locate the three instruments in real time on a CPU. (O2) Report a missing instrument instead of guessing (the `LOCATE → ERROR` branch of the state machine). (O3) Train learned models and justify every training decision. (O4) Compare rule-based, classical ML and deep learning on the same held-out data.

# System architecture

The code has one module per block of the architecture (request input, detectors, homography, state machine, UR3 control, training). The state machine cycles through `WAIT_COMMAND → LOCATE → PICK → WAIT_HAND → VERIFY`, and any missing, uncertain or failed step goes to `ERROR`. All detectors in this report produce the same `Detection(name, confidence, centre)` objects, and the requested instrument is located with the same rule as the `LOCATE` state: take the best detection with the requested name; if there is none, or its confidence is below a threshold, go to `ERROR`. Swapping the colour detector for YOLO therefore requires no change in the rest of the system.

# Phase 1: rule-based detection with colour stickers

## Method

Each frame is blurred (5×5 Gaussian), converted from BGR to **HSV** and thresholded per colour with a range `[H_min, H_max] × [S_min, 255] × [V_min, 255]`. HSV separates *which* colour (hue) from *how bright* (value), so a sticker in shadow keeps almost the same hue, which is not true in RGB. Red is split into two hue ranges because it wraps around 0°. The mask is cleaned with a morphological opening (removes specks) and closing (fills holes); the largest contour per colour is kept and its centroid, computed with image moments, is the instrument position. Each colour is mapped to an instrument (blue = pliers, green = scissors, red = forceps).

Two problems in the first live tests led to two decisions: a **temporal filter** against light flicker (a marker must be seen in 3 frames, is kept 15 frames after it is lost, and its centre is smoothed), chosen instead of lowering the frame rate, which would slow the robot; and a **tuning panel** with sliders for the three colours, to adapt the thresholds when the lighting changes.


## Results on the real setup

The detector was tested live with keys that simulate the surgeon's request (Figure 1): it runs at **6–7.5 ms per frame** on the laptop CPU and answered **7 of 7 requests correctly** (FOUND → PICK when present, MISSING → ERROR when removed, also after moving and rotating the pieces).

![Phase 1 on the real setup. (a) Request: FOUND → PICK. (b) Colour masks; the pliers' handle gives a second, smaller blue blob, ignored because only the largest blob is kept. (c) Forceps removed: MISSING → ERROR. (d) Pieces moved and rotated; the green sticker of the scissors is missed (see text).](figures/phase1_requests.png){width=78%}

The screenshots, however, revealed two errors on the scissors' status that no request exposed: a green blob at the border taken as the scissors, and the scissors reported missing while present. Measuring the sticker's pixels explained both: in one frame its hue was **H ≈ 72**, above the tuned `H_max = 68`, and in the other its brightness was **V ≈ 31**, below `V_min = 35`. The green sticker turned out to be very saturated (S ≈ 250) but dark, so the right setting is a *high* `S_min` (reject the table) with a *low* `V_min` (accept the dark sticker): `H 40–85, S ≥ 120, V ≥ 20`.

## Limitations that motivate learning

The rule-based detector is fast and transparent, but it recognises the **sticker, not the instrument** (a lost or swapped sticker makes it confidently wrong), needs re-tuning when the light changes, confuses similar colours (skin, an adhesive on the laptop) and gives no orientation. A learned detector can address the first three.

# Dataset

## Capture protocol

A capture tool records **sessions** (one set of conditions, fixed camera, its own photo of the empty table) and auto-saves a frame whenever the scene is still. A separate session was recorded **with the stickers removed**.

## Automatic labelling: the colour detector as a teacher

Drawing boxes by hand is slow, so labels are generated automatically (*weak supervision*, Figure 2). **Background subtraction** against the empty-table photo outlines every object (per-pixel colour difference above a threshold, with exposure compensation and morphological cleaning); the **colour detector** then names each object by the sticker found inside it. The bounding box of the object (instrument and disc) becomes the YOLO label. Objects without a sticker, such as hands, are ignored. Testing this step revealed a real failure: skin falls inside the red hue range, and because the detector keeps the *largest* red blob, a hand was labelled as forceps. The fix was to accept only sticker-like blobs (60–3000 px² and solidity ≥ 0.8), which rejects hands.

![Automatic labelling during capture: boxes proposed for the three instruments (left) and the foreground mask from background subtraction (right). The large blob at the top-left is the user's arm/laptop, ignored because it carries no sticker.](figures/autolabel.png){width=78%}

## Human review

Every label was reviewed in a small tool. The review found two systematic teacher errors: green stickers missed before the green thresholds were fixed (re-labelled automatically), and **false positives from the background** (a green adhesive on the laptop labelled as scissors after the laptop moved). The images of the no-sticker session cannot be labelled by colour at all, so their boxes were named manually; this is what makes them an independent test of shape recognition. To quantify the teacher's quality, it was re-run afterwards on the reviewed images: against the human-reviewed labels it reached precision 0.89 and recall 0.85 on the training frames (Table 6), i.e. roughly one automatic box in seven had to be corrected, added or removed.


## Split and data leakage

Consecutive frames are near-duplicates, so a random split would put almost identical images in training and test and inflate the score (*data leakage*). The split is done **by session** or, within a session, by **contiguous blocks** (first 70 % train, next 15 % validation, last 15 % test), never by random frames.

Two sessions with stickers were recorded (s01, s02) plus one without stickers (s03). With only two sticker sessions, each was split into contiguous 70/15/15 blocks. Images that still contained an unnamed box were skipped.

| Split | Sessions | Images | Pliers | Scissors | Forceps | Skipped |
|---|---|---|---|---|---|---|
| train | s01, s02 (first 70 %) | 73 | 72 | 73 | 73 | 3 |
| val | s01, s02 (next 15 %) | 17 | 17 | 17 | 17 | 0 |
| test | s01, s02 (last 15 %) | 15 | 15 | 15 | 15 | 0 |
| test, no stickers | s03 | 21 | 21 | 21 | 21 | 1 |

: Final dataset (126 images, 377 boxes).

# Models and training decisions

## Deep learning: YOLO11n detector

| Decision | Choice | Reason |
|---|---|---|
| Architecture | YOLO11n (≈2.6 M parameters) | Smallest YOLO; must run in real time on a laptop CPU; 3 classes do not need a larger network |
| Initialisation | COCO-pretrained (transfer learning) | ~100 images are far too few to train from scratch; the backbone already encodes edges, textures and shapes |
| Input size | 416 px (default 640) | Faster on CPU; instruments are large in the image |
| Epochs / stopping | up to 40 epochs, early stopping (patience 10) on the validation set | Stop when validation performance no longer improves, to avoid overfitting |
| Optimiser, batch | Ultralytics default (auto), batch 8, seed 0 | Robust defaults; small batch for CPU memory; fixed seed for reproducibility |

: YOLO training decisions (common to all experiments).

The two experiments differ **only in data augmentation**, which is how prior knowledge about the task is given to the network:

- **E1 – default:** Ultralytics defaults (mosaic, horizontal flip, small hue/saturation/brightness changes).
- **E2 – task-specific:** the camera looks *down* on a table, so any in-plane rotation and vertical flips are realistic (`degrees=180`, `flipud=0.5`); brightness changes simulate lighting (`hsv_v=0.5`); and colour is randomised (`hsv_h=0.5`, `bgr=0.5`, i.e. strong hue shifts and red/blue channel swaps), so the sticker colour stops being a reliable cue and the network has to rely on shape.
- **E3 – ablation (added after E2):** E2 without the arbitrary-angle rotation (`degrees=0`), keeping flips and colour/lighting augmentation. It tests one specific hypothesis raised by E2's results (Section 7).

**Model selection protocol.** The experiment is chosen **on the validation set only**, with the same fitness that Ultralytics uses for early stopping (0.1·mAP@0.5 + 0.9·mAP@0.5:0.95, which rewards tight boxes). The two test sets are used afterwards, once, to confirm the choice; using them to choose would make the reported test score optimistic.

**Hypothesis:** both experiments will score well on the test set with stickers, but E1 can take a *shortcut* [6] — learning the sticker colour instead of the instrument — and will therefore degrade more on the no-sticker test set.

## Classical machine learning: hand-crafted features

The classical pipeline classifies crops of the labelled boxes (so, unlike YOLO, it is *given* the location; on the robot the box would come from background subtraction). Decisions:

- **Features.** *HOG* (histogram of oriented gradients [3]) on a 64×64 grey crop describes the shape through edge orientations and ignores colour. A second variant, *HOG+colour*, adds an 18×4 hue–saturation histogram — the same "shape vs sticker" question as E1 vs E2.
- **Rotation.** HOG is not rotation invariant, so each training crop is augmented with the four 90° rotations and their mirrors (×8).
- **Models.** Logistic regression, k-NN, SVM (RBF) and random forest, with feature standardisation.
- **Model selection.** Grid search over the main hyper-parameters with **cross-validation grouped by session** (or by blocks of 10 consecutive frames), scored with **macro-F1**, which weighs the three classes equally. The test sets are used only once, at the end.

## Rule-based baseline and metrics

The Phase 1 detector (with background subtraction for the box) is evaluated on the same splits as a non-learned baseline. Detection metrics use **IoU ≥ 0.5** between a predicted and a labelled box of the same class: *precision* (fraction of detections that are correct), *recall* (fraction of instruments found), F1, and for YOLO **mAP@0.5** (area under the precision–recall curve, averaged over classes) and **mAP@0.5:0.95** (stricter localisation). For the robot, a false positive (handing over the wrong instrument) is worse than a false negative (an `ERROR` that a human resolves), so precision at the operating threshold matters most.

# Results

## Training

Both experiments ran the full 40 epochs (≈13 s per epoch on the laptop CPU, ≈10 min per experiment); early stopping did not trigger because the validation fitness kept improving slowly. In E1 (Figure 3) the training losses fall steadily, validation mAP@0.5 rises quickly and plateaus at 0.82–0.86 from about epoch 12, and the stricter mAP@0.5:0.95 keeps improving until about epoch 32. The validation losses show a bump around epochs 13–20 before decreasing again, but there is no sustained divergence between training and validation, so the model is **not overfitting**: it is limited by the amount and quality of the data rather than by training time. E2 and E3 converge more slowly, as expected with stronger augmentation.

![Training curves of E1 (default augmentation). Top: training losses and validation precision/recall; bottom: validation losses and mAP.](figures/E1_results.png){width=80%}


## Test results

| Model | Set | P | R | mAP50 | mAP50-95 | Fitness |
|---|---|---|---|---|---|---|
| E1 default | **validation** | 0.799 | 0.799 | 0.816 | 0.581 | 0.605 |
| E2 task aug. | **validation** | 0.813 | 0.751 | 0.788 | 0.535 | 0.560 |
| E3 no rotation | **validation** | **0.886** | **0.823** | **0.909** | **0.648** | **0.674 (selected)** |
| E1 default | test, stickers | **0.784** | 0.844 | 0.804 | **0.516** | |
| E2 task aug. | test, stickers | 0.726 | 0.911 | 0.789 | 0.417 | |
| E3 no rotation | test, stickers | 0.571 | **0.913** | **0.808** | 0.504 | |
| E1 default | test, no stickers | **0.966** | **0.999** | **0.996** | **0.830** | |
| E2 task aug. | test, no stickers | 0.960 | 0.945 | 0.991 | 0.705 | |
| E3 no rotation | test, no stickers | 0.946 | 0.952 | 0.985 | 0.792 | |

: YOLO11n experiments (P = precision, R = recall, mAP50 = mAP@0.5, mAP50-95 = mAP@0.5:0.95, fitness = 0.1·mAP50 + 0.9·mAP50-95). The model is selected on validation; the test sets confirm. Inference: 20–30 ms per image on the laptop CPU.

**Selection.** E3 has the best validation fitness (0.674) and is selected. On the test sets it confirms the expected pattern: removing the arbitrary rotation restores tight boxes (mAP@0.5:0.95 0.50 vs 0.42 for E2 with stickers; 0.79 vs 0.71 without) while keeping the highest recall. It does not beat E1 on every test number — the test sets are small (15 and 21 images) and differences of a few points are within noise — which is precisely why the decision is made on validation and not by picking the best test score.

Per class (AP@0.5, E1, stickers): pliers 0.91, **scissors 0.54**, forceps 0.96. Almost all of the gap to a perfect score comes from the scissors. The predictions show why: the scissors are always found and correctly named, but the predicted box covers the disc and the handle rings and not always the long, thin, pale blades — and the reference labels themselves are inconsistent on this point (see Discussion). The confusion matrix shows almost no confusion *between* instruments; the errors are boxes that do not overlap the label enough (IoU < 0.5).



On the test set **without stickers** all models are almost perfect (mAP@0.5 ≈ 0.99, Figure 4): they recognise the instruments by their shape.

![YOLO11n E2 predictions on the no-sticker test session.](figures/predictions_E2_nosticker.png){width=75%}

| Features | Log. reg. | k-NN | SVM-RBF | Random forest | Selected | Test (stickers) acc / F1 | Test (no stickers) acc / F1 |
|---|---|---|---|---|---|---|---|
| HOG (shape) | 0.896 | **0.916** | 0.854 | 0.888 | k-NN | **0.844 / 0.841** | **0.984 / 0.984** |
| HOG + colour | **0.942** | 0.939 | 0.741 | 0.710 | Log. reg. | 0.756 / 0.759 | 0.952 / 0.952 |

: Classical ML: grouped cross-validation macro-F1 per classifier (model selection) and test results of the selected model.

With shape features alone, k-NN was selected (CV macro-F1 0.92) and reached 0.84 macro-F1 on the sticker test and 0.98 without stickers. Adding colour features **raised the cross-validation score** (0.94) **but lowered the test score** (0.76): the colour histogram fits the colour and lighting of the training frames, which do not transfer to new frames — a small-scale example of overfitting to a fragile cue, and the same lesson as the rule-based detector.


| Split | Precision | Recall | F1 | ms/image |
|---|---|---|---|---|
| train | 0.894 | 0.853 | 0.873 | 26.6 |
| val | 0.750 | 0.765 | 0.757 | 29.0 |
| test (stickers) | 0.818 | 0.800 | 0.809 | 32.4 |
| test (no stickers) | 0.905 | 0.302 | 0.452 | 29.7 |

: Rule-based detector (colour stickers + background subtraction) against the reviewed labels, IoU ≥ 0.5. Without stickers its recall is 0.91 for the pliers and 0 for scissors and forceps.

## Choosing the confidence threshold with a safety criterion

A detector outputs a confidence per box; the threshold decides what the robot believes. Because handing over the wrong instrument is worse than an `ERROR`, the threshold was chosen on validation as *the lowest confidence giving precision ≥ 0.95* (a correct detection = right class and IoU ≥ 0.5), for the selected model E3 (Figure 5).

![Precision, recall and F1 of E3 versus confidence threshold. The threshold is chosen on validation (left) and then checked on both test sets.](figures/threshold_curve.png){width=100%}

The safety target **can only be reached at a threshold of 0.9**, where precision is 1.0 on all three sets but recall collapses to 0.11–0.25: the robot would almost always answer `ERROR`. The best validation F1 (≈ 0.81) is at about 0.55–0.6, where precision is ≈ 0.88 (validation), 0.85 (test with stickers) and 0.96 (no stickers) with recall ≈ 0.75, 0.57 and 0.93. Two lessons follow. First, a precision-first requirement is not achievable with useful recall at this stage, so the 0.95 target cannot be met by tuning the threshold alone; it needs better data. Second, much of the "imprecision" is localisation (IoU < 0.5 on the scissors) rather than wrong classes, which matters less for picking than for the metric. The live demo therefore uses 0.5 (close to the F1 optimum) and relies on the `VERIFY` state of the state machine as a second safeguard.

## Learning curve: would more data help?

To decide what to improve next, the HOG + k-NN model (fast to retrain) was trained on growing fractions of the training images, taken as contiguous blocks and repeated with three offsets (Figure 6).

![Learning curve of HOG + k-NN: macro-F1 on both test sets versus number of training images (mean ± std over three block offsets).](figures/learning_curve.png){width=55%}

Performance grows clearly with data: from 0.71 to 0.86 macro-F1 on the sticker test and from 0.66 to 0.98 without stickers, with a large jump between 36 and 55 images and smaller gains after that. The variance across offsets also drops as data grows. The curve is flattening but has not clearly saturated on the harder sticker test, so **more and, above all, more varied data** (new sessions, lighting, backgrounds) is the most promising next step — more useful than a larger model, which would only add capacity to a data-limited problem.



## Comparison of the three approaches

| Method | Task (metric) | Test, stickers | Test, no stickers | ms |
|---|---|---|---|---|
| Rule-based (colour + background) | detection (F1, IoU 0.5) | 0.809 | 0.452 | 32.4 / image |
| Classical ML: HOG + k-NN | classification of given boxes (macro-F1) | **0.841** | 0.984 | 0.7 / crop |
| Classical ML: HOG + colour + log. reg. | classification of given boxes (macro-F1) | 0.759 | 0.952 | 0.05 / crop |
| YOLO11n E1 (deep learning) | detection (mAP@0.5) | 0.804 | **0.996** | 31.4 / image |
| YOLO11n E2 (deep learning) | detection (mAP@0.5) | 0.789 | 0.991 | 25.7 / image |
| YOLO11n E3, selected (deep learning) | detection (mAP@0.5) | **0.808** | 0.985 | 19.5 / image |

: Summary of all methods on the same test images. The metrics differ by task and are not strictly interchangeable: the classical models only classify boxes they are given, an easier task than detection.


# Discussion

**Learned models remove the dependency on stickers.** This is the central result. With stickers, the three approaches are similar (0.76–0.84). Without stickers, the rule-based detector loses scissors and forceps completely and keeps the pliers only because their handles happen to be blue, whereas YOLO (mAP@0.5 0.99) and HOG + k-NN (0.98) still recognise all three. For the robot this means an instrument can be identified even if a sticker falls off, and the threshold tuning of Phase 1 is no longer needed.

**The shortcut hypothesis was not confirmed.** E1, trained with stickers and only mild colour augmentation, did *not* learn the sticker as a shortcut: it is as good as E2 without stickers. A likely reason is that the stickers are small (about 10 × 10 px at the 416 px input) while the instruments are large and have very different shapes, and the pretrained backbone already favours shape and texture features. A related caution: all models score *higher* on the no-sticker session than on the sticker test frames. This is not because stickers hurt; the two sets differ in other ways — a different session and layout, and labels named carefully by hand instead of the noisier automatic labels. Comparisons between methods *on the same set* are fair; comparisons *between the two sets* should be read with care.

**Label quality limits the measured performance.** The scissors (AP 0.54) and the moderate mAP@0.5:0.95 (0.52) point to localisation disagreements rather than recognition errors: the thin, pale blades of the scissors are often missed by background subtraction, so the automatic boxes sometimes cover the whole instrument and sometimes only the disc and handles. The model learns this ambiguity and is then penalised for it. The teacher's measured agreement with the reviewed labels (F1 ≈ 0.87 on training frames) confirms that the labels are noisy. The best improvement is therefore not a bigger network but **more consistent labels**, e.g. a clear rule (always the whole instrument) and manual correction of the scissors boxes.

**Task-specific augmentation: a hypothesis tested by ablation.** E2 increased recall (0.91 vs 0.84) but reduced mAP@0.5:0.95 (0.42 vs 0.52 with stickers; 0.71 vs 0.83 without). The proposed cause was a side effect of rotating images that have axis-aligned boxes: after a rotation by an arbitrary angle, the new label is the bounding box of the rotated box, which is larger than the object, so the network learns looser boxes. The ablation E3 (E2 without that rotation) tested this directly: box quality came back (validation mAP@0.5:0.95 0.65 vs 0.54; test 0.50 vs 0.42) while the recall benefit of the other augmentations was kept, and E3 became the selected model. The augmentation encoded correct prior knowledge (orientation does not matter) but interacted badly with the label format; flips give orientation variety without that cost, and oriented boxes (YOLO-OBB) would allow full rotation.

**Classical ML vs deep learning.** HOG + k-NN is competitive here and runs in under 1 ms per crop, but it needs the box from elsewhere (background subtraction, which fails when objects touch or the camera moves). YOLO detects and classifies in one pass at 20–30 ms per image on a CPU, enough for real time next to the robot.

**Safety and what to improve next.** The threshold analysis and the learning curve point in the same direction. A precision ≥ 0.95 requirement could not be met with useful recall, and performance still grows with data; together with the label-quality analysis, this means the next effort should go into **more varied data and more consistent labels**, not into a bigger model. Until then, the system should keep a conservative operating point (≈ 0.5–0.6) and the `VERIFY` step, and treat uncertain detections as `ERROR`.

**Inconveniences and limitations.** Weak labels inherit the teacher's biases (boxes missing thin, pale parts); background subtraction needs a fixed camera; the dataset is small (one camera, one table, one afternoon), so test frames are closer to training frames than a new day would be, and results show trends rather than definitive performance; and 2D boxes give no grasp orientation for the UR3.

# Conclusions and future work

A complete perception pipeline was built and tested on real data: a fast rule-based detector, an automatic labelling method that turns it into a teacher, a leakage-aware dataset, and two families of learned models whose training decisions were justified and compared on the same held-out data. On real data, the learned models matched the rule-based detector when stickers were present and clearly outperformed it without them (YOLO mAP@0.5 0.99 vs rule-based F1 0.45), removing the need for stickers and manual colour tuning. Every choice was made with a protocol rather than by inspecting test scores: grouped cross-validation for the classical models, validation fitness for the YOLO experiments (E3 selected), and a validation-based, safety-oriented threshold. The experiments showed that an augmentation must match the label format (confirmed by ablation), that the main limitation is label quality for thin instruments rather than model capacity, and, through the learning curve, that more varied data is the most valuable next step.

Next steps: (1) record more sessions (different days, lighting and backgrounds), as indicated by the learning curve, and relabel the scissors with a consistent rule; (2) use oriented bounding boxes (YOLO-OBB) or segmentation to obtain the grasp angle; (3) calibrate the camera to the UR3 with a homography on the table plane and close the loop with the robot; (4) add the hand-state model (MediaPipe landmarks and an MLP) planned in the architecture for adaptive delivery.

# References

1. Chasseigne V. et al. (2018). Assessing the costs of disposable and reusable supplies wasted during surgeries. *International Journal of Surgery*, 53, 18–23. doi:10.1016/j.ijsu.2018.02.004
2. Jocher G., Qiu J. Ultralytics YOLO11 documentation. <https://docs.ultralytics.com>
3. Dalal N., Triggs B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
4. Redmon J. et al. (2016). You Only Look Once: unified, real-time object detection. *CVPR*.
5. Pedregosa F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
6. Geirhos R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
7. Kaufman S. et al. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
8. Bradski G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*.
