# Model 2: the surgeon's hand (demonstrator, not used in the lab)

Last stage of the project architecture ("adaptive delivery"): detect the surgeon's hand,
recognise what it is doing, and propose where the robot should deliver. Pipeline:

```
camera -> MediaPipe Hand Landmarker (21 points, pretrained)
       -> features (position/size removed)      -> MLP 42-128-64-4 -> hand state + probability
       -> geometry (palm centre, index tip, angle, size)
       -> handover planner (stable? still? confident?) -> action + target (pixels -> robot XY)
```

Code: `hand_pose/`. Nothing in it moves the robot.

## 1. Why these 4 states

Operating-room practice and the literature point to the hand as the communication channel
between surgeon and scrub nurse:
- Surgical hand signals: a published set of 14 signals for the most common requests, each
  copying the movement, configuration and grip of the requested instrument
  (Editor, *Hand signals in the OR*, PMC7436596, https://pmc.ncbi.nlm.nih.gov/articles/PMC7436596).
- Robotic scrub nurse: Gestonurse passed and retrieved instruments on hand gestures and
  speech (Jacob, Li, Akingba, Wachs; Commun. ACM, https://cacm.acm.org/?p=51532).
- Robot-to-human handover: adapting the delivery pose in real time to the receiver's hand
  pose, estimated by AI, versus a fixed pose (arXiv:2604.22378, 2026,
  https://arxiv.org/html/2604.22378). The architecture of this project already planned a
  hand MLP on MediaPipe landmarks ("ready / not ready / out of zone").

The 4 states chosen are the hand configurations that matter for a handover AND exist in a
public set of real MediaPipe landmarks (so the model can be evaluated honestly today):

| State | What the surgeon means | Robot action (proposal) | Target |
|---|---|---|---|
| `open_palm` | "give it to me" | DELIVER_TO_PALM | palm centre |
| `point` | "put it there" | PLACE_AT_POINT | 1.5 palm lengths beyond the index tip |
| `fist` | "I have it" (hand closed on the instrument) | RELEASE (vacuum off, retract) | palm centre |
| `ok` | "finished" | DONE_RETURN (take it back) | - |

`fist` doubles as the grasp confirmation that robots usually get from a force sensor.
Other definitions (palm up / sideways / down / grip, or instrument-request signals) only
need new recordings: `hand_pose.record` + `hand_pose.train --own` (the pipeline is
class-agnostic).

## 2. Data and evaluation

Real landmarks: `keypoint.csv` of the open-source hand-gesture-recognition-mediapipe project
(Kazuhito Takahashi, English fork with the OK class by Nikita Kiselov, Apache-2.0),
4787 frames: open 1522, fist 1572, point 1356, ok 337. Downloaded from a pinned commit
and checked with SHA-256 by `python -m hand_pose.train`; not stored in git.

- **Block split** (as for the instrument dataset): the rows are in recording order, so
  within each class the first 70 % train, next 15 % validation, last 15 % test. A random
  split would put near-copies of the same second of video in train and test.
- Augmentation (train only): mirror (left hands), small noise, anisotropic scale (oblique
  camera), and - for the "rotation aug." models - random rotation +-90 deg.
- Model selection on validation; test used once.

| Model (val macro-F1) | Test macro-F1 |
|---|---|
| MLP 42-64-32-4, landmarks rotated to a canonical angle (0.863) | 0.877 |
| MLP 42-64-32-4, rotation augmentation (0.926) | 0.896 |
| MLP 42-128-64-4, canonical angle (0.815) | 0.869 |
| **MLP 42-128-64-4, rotation augmentation (0.951) - selected** | **0.946** (accuracy 0.933) |
| k-NN k=5 (0.945) | 0.935 |
| random forest (0.943) | 0.934 |
| logistic regression (0.744) | 0.790 |

Per-class recall (test): open_palm 0.87, fist 0.97, point 0.95, ok 1.00. The open-palm
errors are concentrated in one recording segment where the hand is strongly foreshortened
(fingers pointing at the camera): a real limit of 2D landmarks.

![confusion](hand_pose/figures/confusion_test.png)

Robustness (same test frames, transformed): rotated +-90 deg 0.91, mirrored 0.90, landmark
noise 0.94, oblique camera 0.95. Without any angle invariance a rotated hand drops to 0.74.
The canonical-angle idea (tried first) lost to rotation augmentation: aligning on the
wrist -> middle-finger axis is unstable for a closed fist.

![robustness](hand_pose/figures/robustness.png)

**Rejection**: a state is used only if its probability >= 0.93 (chosen on validation so
that accepted answers are >= 98 % right): on test it accepts 88 % of the frames with 97.5 %
accuracy. Below it the planner answers HOLD. Inference: ~0.1 ms per frame (NumPy, no
scikit-learn at run time; `hand_pose/model/hand_state_mlp.json`), MediaPipe adds ~10-20 ms.

## 3. From hand to robot (`hand_pose/handover.py`)

- Action only after 8 consecutive frames of the same state, each >= 0.93, with the palm
  moving < 25 px (the hand is still); otherwise HOLD. Losing the hand resets everything.
- Pixel -> robot X, Y on the table plane with a homography
  (`python -m hand_pose.calibrate_homography`: jog the TCP to >= 4 marks, click them, type
  X Y from the pendant; a 5th point gives the error). The target is clamped to the box of
  the calibrated marks. Yaw: the hand's long axis (handle aligned with the hand).
- Robot side (design, not implemented): the vision PC publishes `/ur3e/hand_target`
  (`--ros`, JSON); the bridge would send `(x, y, yaw)` like the tool number today, and the
  URP would replace the fixed DEL_PLACE by `p[x, y, z_handover, rx, ry, rz]` built from the
  taught DEL_PLACE, only inside the clamped box, at reduced speed.

## 4. Run it (laptop webcam is enough)

```bash
python3 -m venv .venv-hand && source .venv-hand/bin/activate   # separate: mediapipe brings its own OpenCV
pip install -r hand_pose/requirements.txt
python -m hand_pose.live --camera 0 --mirror       # downloads the MediaPipe model once (7.8 MB)
python -m hand_pose.record --camera 0 --session s01_bare_hands   # optional: own data
python -m hand_pose.train --own hand_pose/data/own                 # retrain + evaluate
```
MediaPipe >= 0.10.30 has no `mp.solutions.hands`; `hand_pose/landmarker.py` uses the Tasks
API. It could not be run in the build environment (no camera, no model download), so
the live demo is the one untested piece: everything after the landmarks is tested
(`tests/test_hand_pose.py`).

## 5. Limits

- 2D landmarks: palm up vs palm down, and a hand pointing at the camera, are ambiguous.
  A depth camera or MediaPipe's world landmarks (z) would help.
- The public data are bare hands of a few people at a desk. Surgical gloves (blue/white)
  and the OR light can lower MediaPipe's detection: record a session with gloves and check.
- The homography is valid on the table plane only; a hand 15 cm above the table is
  projected with an error that grows with the camera's angle.
