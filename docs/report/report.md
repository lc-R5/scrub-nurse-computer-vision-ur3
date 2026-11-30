---
title: "Recognising and locating surgical instruments in a camera image so that a robotic scrub nurse can pick the requested one"
subtitle: "TAIA project report — AI part: colour rules vs machine learning vs deep learning"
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
---

**Abstract.** The vision system of a robotic scrub nurse must recognise and locate three surgical instruments (pliers, scissors, forceps) from a camera image. We compare three approaches on the same real data: (1) colour rules that detect a sticker on each instrument, (2) classical machine learning (HOG features + k-NN, SVM, random forest, logistic regression) and (3) deep learning (YOLO11n). The colour rules are also used to label the training data automatically. All choices are made on a validation set; the test sets are used only to confirm them. With stickers, the three approaches perform similarly (≈ 0.8). Without stickers, the colour rules fail (F1 0.45) while YOLO (mAP@0.5 0.99) and HOG + k-NN (0.98) still recognise the instruments by their shape.

Code: <https://github.com/lc-R5/scrub-nurse-computer-vision-ur3> (also attached as a zip).

# Introduction and motivation


**Scope: this report covers only the AI / computer-vision part of the project.** Robot control and calibration are not included.

Input: one image from a USB camera above the table. Output: which instruments are present and where (pixel position), or `ERROR` if the requested one is missing or uncertain. Hardware: a laptop **without GPU**, so every model must run in real time on a CPU.

All detectors return the same object, `Detection(name, confidence, centre)`, and the requested instrument is chosen with one rule: the best detection with that name, or `ERROR` if there is none or its confidence is too low. So the three approaches are interchangeable.

**Motivation.** A first solution with coloured stickers works, but it depends on the stickers and on manual tuning. The question of this work is whether learned models (classical machine learning and deep learning) can recognise the instruments themselves, and how to choose and train them correctly with little data and no GPU.

The code follows the report: `colour_detector/` (approach 1), `dataset/` (section 2), `models/` (approaches 2 and 3) and `evaluation/` (section 4).


# Available data and knowledge


**Capture.** A capture tool saves images in **sessions** (fixed camera, one lighting/layout). It saves automatically when the scene is still. We recorded 2 sessions with stickers and 1 session **without stickers**.

**Automatic labelling.** Drawing ~400 boxes by hand is slow, so the colour rules act as a *teacher*: background subtraction (difference with a photo of the empty table) outlines each object, and the sticker inside it gives the class. Blobs without a sticker (hands) are ignored. A first version labelled a hand as forceps (skin looks red); it was fixed by accepting only sticker-sized, compact blobs.

![Automatic labelling: proposed boxes (left) and objects found by background subtraction (right).](figures/autolabel.png){width=75%}

**Human review.** All labels were checked in a review tool. About 1 in 7 automatic boxes needed a fix (missed green stickers, a laptop sticker labelled as scissors). The no-sticker images were named by hand, so they are an independent test of shape recognition.

## Data analysis and pre-processing

**Split.** Consecutive frames are almost identical, so a random split would leak test images into training (*data leakage*). We split in **contiguous blocks** of each session: first 70 % train, next 15 % validation, last 15 % test.

| Split | Images | Pliers | Scissors | Forceps |
|---|---|---|---|---|
| Train | 73 | 72 | 73 | 73 |
| Validation | 17 | 17 | 17 | 17 |
| Test (stickers) | 15 | 15 | 15 | 15 |
| Test (no stickers) | 21 | 21 | 21 | 21 |

: Dataset.


**Analysis.** The classes are balanced (one instance of each instrument per image). The main risks found are near-duplicate frames (handled by the block split), label noise from the automatic teacher (handled by the review) and the thin, pale scissors, which background subtraction often cuts. **Pre-processing:** YOLO images resized to 416 px; for classical ML, square crops resized to 64×64 grey; augmentation as described in Section 3.

# Proposal

## Architecture, algorithms and existing approaches

![Schema of the proposal: the colour rules label the data (teacher), two learned models are trained on it, and all three are evaluated on the same test images.](figures/schema.png){width=100%}

We compare three families of existing methods: hand-made rules (OpenCV colour segmentation), classical machine learning on hand-crafted features (HOG [2] with scikit-learn classifiers [3]) and a deep-learning detector (YOLO [1]).

**Approach 1 — colour rules (no learning).** Each instrument carries a coloured sticker (blue = pliers, green = scissors, red = forceps). Per frame: blur → convert to **HSV** → threshold each colour → clean the mask (morphological opening and closing) → keep the largest blob → its centre is the instrument position. HSV is used because the hue barely changes in shadow, unlike RGB.

Two additions came from live testing: a **temporal filter** (a marker must appear in 3 frames and is kept for 15 frames after being lost) to stop flickering, and a **slider panel** to retune the colour thresholds when the light changes.

**Approach 2 — classical machine learning.** The model classifies the crop inside each box (the box is given).

- **Features:** HOG (edge directions on a 64×64 grey crop = shape). Variant: HOG + colour histogram.
- **Augmentation:** each crop rotated by 0/90/180/270° and mirrored (×8), because HOG is not rotation invariant.
- **Models:** logistic regression, k-NN, SVM (RBF), random forest.
- **Selection:** grid search with cross-validation grouped by blocks of frames (no leakage), metric macro-F1. Test used once at the end.

**Approach 3 — deep learning (YOLO11n).**

| Decision | Choice | Reason |
|---|---|---|
| Model | YOLO11n (2.6 M parameters) | Smallest YOLO; real time on CPU; 3 classes are easy |
| Initialisation | Pretrained on COCO (transfer learning) | ~70 training images are too few to train from scratch |
| Image size | 416 px | Faster on CPU; instruments are large |
| Training | 40 epochs, early stopping (patience 10), batch 8, seed 0 | Avoid overfitting; reproducible |
| Selection | Best **validation** fitness (0.1·mAP50 + 0.9·mAP50-95) | Test only confirms the choice |

: YOLO training decisions.

Three experiments differ **only in data augmentation**:

- **E1:** default augmentation.
- **E2:** any rotation and vertical flips (the camera looks down, so orientation does not matter), brightness changes, and random colours (so the model cannot rely on sticker colour).
- **E3:** E2 without the rotation. Added after E2 gave looser boxes (see below).

## Initial prospection (code and first experiments)

The colour rules were implemented first and tested live with keys that simulate the surgeon's request.

![Colour rules on the real setup. (a) Request: FOUND → PICK. (b) Colour masks. (c) Instrument removed: MISSING → ERROR. (d) Pieces moved: the green sticker is missed.](figures/phase1_requests.png){width=75%}

**Result:** 6–7.5 ms per frame, 7 of 7 requests answered correctly. But the screenshots showed the green sticker being missed twice. Measuring its pixels explained why: its hue (72) was above the threshold (68) in one frame, and its brightness (31) below the threshold (35) in another. **Weaknesses:** it detects the sticker, not the instrument; it needs manual tuning; and similar colours (skin, a laptop sticker) cause false detections. This motivates learning.

# Experiments

## Methodology

- **Same test images for all methods**, plus an extra test session **without stickers** (does the model learn shape or sticker colour?).
- **Selection only on validation**: grouped cross-validation (classical ML, macro-F1) and validation fitness (YOLO). The test sets are used once, to confirm.
- **Metrics:** precision, recall, F1 and mAP at IoU ≥ 0.5 (mAP50-95 for box tightness); time per image on CPU.
- **Ablation:** E3 isolates the effect of rotation found in E2. **Learning curve:** decide whether more data is needed. **Threshold:** chosen with a safety criterion.

## Results

### Classical machine learning

| Features | Log. reg. | k-NN | SVM | Rand. forest | Selected | Test stickers | Test no stickers |
|---|---|---|---|---|---|---|---|
| HOG | 0.896 | **0.916** | 0.854 | 0.888 | k-NN | **0.84** | **0.98** |
| HOG + colour | **0.942** | 0.939 | 0.741 | 0.710 | Log. reg. | 0.76 | 0.95 |

: Cross-validation macro-F1 per model, and test macro-F1 of the selected model.

Adding colour **improved cross-validation but worsened the test**: colour fits the training frames but does not generalise. Shape (HOG) is the more reliable feature.

### Deep learning (YOLO11n)

**Training.** About 13 s per epoch on the CPU. The losses decrease steadily and validation mAP stabilises after ~15 epochs, with no sign of overfitting.

![E1 training curves: losses (left) and validation precision, recall and mAP (right).](figures/E1_results.png){width=80%}

| Model | Val. fitness | Val. mAP50 | Test mAP50 (stickers) | Test mAP50-95 (stickers) | Test mAP50 (no stickers) |
|---|---|---|---|---|---|
| E1 default | 0.605 | 0.82 | 0.80 | **0.52** | **1.00** |
| E2 rotation + colour | 0.560 | 0.79 | 0.79 | 0.42 | 0.99 |
| **E3 colour, no rotation** | **0.674 (selected)** | **0.91** | **0.81** | 0.50 | 0.99 |

: YOLO results. Inference 20–30 ms per image on CPU.

**Findings:**

- **E3 is selected on validation.** E2's random rotation made the boxes larger than the objects (rotating a box makes its bounding box bigger), so mAP50-95 dropped. Removing the rotation (E3) recovered tight boxes (test mAP50-95: 0.42 → 0.50). This ablation confirms the cause.
- **No shortcut learning.** Even E1 did not rely on the sticker colour: without stickers it still reaches mAP50 0.99.
- **Scissors are the weak class** (AP 0.54 with stickers). The model finds them, but the boxes disagree with the labels: their thin, pale blades were often missed by the automatic labelling, so the labels are inconsistent. The problem is the labels, not the model.

![YOLO predictions without stickers: the instruments are recognised by their shape.](figures/predictions_E2_nosticker.png){width=72%}

### Comparison, threshold and learning curve

| Method | With stickers | Without stickers | Time |
|---|---|---|---|
| Colour rules (F1) | 0.81 | 0.45 | 32 ms/image |
| HOG + k-NN (macro-F1, box given) | **0.84** | 0.98 | 0.7 ms/crop |
| YOLO11n E3 (mAP50) | 0.81 | **0.99** | 20 ms/image |

: All methods on the same test images.

With stickers, all methods are similar. **Without stickers, only the learned models work**: the colour rules only find the pliers (their handles are blue). HOG + k-NN is fast but needs the box from somewhere else; YOLO finds and classifies in one step, so **YOLO E3 is the chosen detector**.

**Confidence threshold.** For the robot, giving the wrong instrument is worse than an `ERROR`. We searched on validation for the lowest threshold with precision ≥ 0.95. It only happens at 0.9, where recall falls to ~0.1, which is not usable. The best F1 is at 0.5–0.6, so we use 0.5 and treat lower-confidence detections as `ERROR`.

![Precision, recall and F1 of E3 versus confidence threshold (chosen on validation, checked on test).](figures/threshold_curve.png){width=95%}

**Would more data help?** We retrained HOG + k-NN with 10 % to 100 % of the training images. The score keeps rising (0.71 → 0.86 with stickers, 0.66 → 0.98 without), with smaller gains at the end. So the next step is **more varied data and cleaner labels**, not a bigger model.

![Learning curve: test macro-F1 versus number of training images.](figures/learning_curve.png){width=55%}

# Conclusions and future work

- Colour rules are fast but depend on the stickers and on manual tuning.
- Learned models recognise the instruments by shape; without stickers YOLO reaches mAP50 0.99 against 0.45 for the rules.
- Decisions were made with a protocol: block split against leakage, grouped cross-validation, model selection on validation, an ablation to test a hypothesis, and a learning curve to decide the next step.
- **Limitations:** small dataset (one camera, one afternoon), labels partly automatic, boxes without orientation.
- **Next steps:** more sessions and consistent scissors labels, and oriented boxes (YOLO-OBB) to also obtain the instrument's orientation.

# References

1. Jocher G., Qiu J. Ultralytics YOLO11. <https://docs.ultralytics.com>
2. Dalal N., Triggs B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
3. Pedregosa F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12.
4. Geirhos R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2.
5. Kaufman S. et al. (2012). Leakage in data mining. *ACM TKDD* 6(4).
