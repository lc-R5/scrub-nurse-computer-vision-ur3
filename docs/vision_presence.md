# Tool presence check: OpenCV, YOLO and their fusion

Is each instrument on the tray? Three interchangeable methods, one package (`presence/`),
the same command line and the same evaluation. Day-of-lab commands and risk list:
[`LAB_DAY.md`](LAB_DAY.md).

| Script | Method | Needs |
|---|---|---|
| `python -m presence.check_opencv` | colour crosses (shape + disk tests) | OpenCV |
| `python -m presence.check_yolo` | YOLO11n, 4 classes | OpenCV (`.onnx`) or Ultralytics (`.pt`) |
| `python -m presence.check_fusion` | both must agree, in the same place | both |

Common options: `--camera N | --image f.png ... | --folder dir` (a folder with
`labels.json` is scored), `--tools`, `--all` (adds the pliers), `--roi x0,y0,x1,y1`,
`--frames 10`, `--width/--height`, `--json`. The ROS node uses the same code:
`integration.vision_tool_node --detector color|yolo|fusion [--fusion-policy colour_led]`.

## 1. The markers (changed on 17 December 2026)

Every instrument carries a round disk with a coloured cross. The hemostat moved from
white to **blue**: the white range matched the pale table (7/7 report images showed the
hemostat present when it was absent). The white cross went to the pliers, which the robot
does not use. Single source of truth: `presence/tools.py`.

| ID | Instrument | Cross | Disk |
|---|---|---|---|
| 1 | forceps | red | cream |
| 2 | scissors | green | cream |
| 3 | hemostat | blue | grey |
| 4 | pliers (not robot) | white paper tape | grey |

## 2. Colour ranges measured on the lab photos

Data: 8 screenshots of the lab camera (`tests/data/lab_2026-12-17/`, 1280x951, lab light,
16:24-16:34): 4 of the tray with one instrument removed each time, 4 of one instrument on
another background (cardboard on aluminium profiles). Sticker pixels, 0.5-99.5 percentiles
(OpenCV scale, H 0-179):

| Colour | H | S | V | Nearest confusing surface |
|---|---|---|---|---|
| red | 169..6 (wraps) | 82-252 | 55-160 | cardboard H 5-8 in warm areas; skin |
| green | 74..100 | 75-255 | 34-138 | white tape H 92-107 (S <= 87); velcro |
| blue | 105..111 | 101-255 | 108-250 | **grey plastic H 104-110, S up to 125** |
| white | 92..107 | 40-87 | 239-255 | aluminium, top paper strip; grey disk V <= 190 |

Ranges (`config/hsv_ranges.json`, `[H_min, H_max, S_min, V_min, S_max]`):

| Colour | Range | Reason |
|---|---|---|
| red | `[160, 10, 85, 45, 255]` | from 160: cooler light turns the pink-red sticker magenta |
| green | `[62, 96, 110, 12, 255]` | S >= 110 excludes the blue-ish white tape; V >= 12: very dark under the tray light |
| blue | `[100, 125, 150, 60, 255]` | above the grey plastic (S <= 125) |
| white | `[0, 179, 0, 225, 90]` | V and S adapted at run time to exposure and tint |

The old ranges (blue S >= 70, white V >= 170) turn the whole grey pliers into "blue" and
the table into "white" (figure: old masks on the left, hemostat removed):

![legacy vs new](vision/figures/legacy_vs_new.jpg)

## 3. Colour method: threshold + cross test + disk test

1. Threshold in HSV, open/close 5x5, contours.
2. **Cross test**: in all 8 photos every cross has exactly 4 deep concavities (its inner
   corners), aspect 0.82-1.00, fill 0.52-0.62, solidity 0.66-0.77, 0.85-1.6 % of the image.
   Accepted: 4 (3 = partly hidden), aspect >= 0.6, fill 0.42-0.75, solidity 0.55-0.88, 0.15-8 %.
3. **Disk test**: just outside each inner corner (between the arms) the image must be the
   disk: not the sticker colour, not dark, not saturated, and alike in the 4 places. This
   removes cross-like noise on velcro and aluminium.
4. Score = product of soft memberships (0..1); present if the best blob >= 0.5 and it is
   the only one (two crosses of one colour = UNCERTAIN).
5. Two adaptive steps: if a blue-ish light makes the grey disk as blue as the threshold,
   the merged disk is split at its own Otsu saturation (`_split_disk`); white follows the
   exposure and tint of the brightest pixels (`adaptive_white`).

`python -m presence.calibrate` re-measures the ranges on the day from one frame with all
markers visible. It only widens the current ranges (single-frame ranges were *less* robust
than the defaults in simulation), with floors that keep grey plastic out of blue and the
cream disk out of red.

## 4. YOLO: bootstrap model LAB4 (4 classes)

E1-E3 have no hemostat and were trained on another table. With no time to capture and
label a new dataset, `dataset/synth_lab_photos.py` recombines **real pixels** of the 4 tray
photos (each slot is empty in exactly one of them): instrument masks by difference with the
photo without it, an empty tray from uncovered pixels (+ inpainting), then 480 training
images: 45 % instruments in their slots (+-35 px, camera +-6 deg), 55 % instruments cut out
and pasted anywhere at any angle on flipped/cropped trays or plain surfaces, plus
brightness, white balance, gamma, noise, blur and JPEG changes.

![synthetic samples](vision/figures/synthetic_samples.jpg)

Training: YOLO11n from COCO weights, 416 px, CPU. **Shipped model** `runs/yolo/LAB4/` was
trained on the slot-mode data (run v1, 12 epochs, best validation mAP50-95 0.86;
`runs/yolo/LAB4/results.csv`), exported to ONNX (opset 12) and checked: OpenCV DNN and
Ultralytics give the same boxes (confidence within 0.02). A second run with the free-placement
data (v2) generalised better to the unseen single photos (hemostat and pliers found) but
was stopped after 5 epochs and was weaker on the tray, so it is not shipped
(`python -m models.train_lab_yolo` reproduces it; see section 6).

Honest limits: on the tray photos LAB4 is perfect (16/16, conf 0.82-0.95, also under all
simulated light changes), but on the 4 single photos (other background, scale, angle) it
finds nothing. It recognises **this tray scene**, not instruments in general. The fusion
handles this safely (it never says PRESENT then), and `--fusion-policy colour_led` keeps
the demo going if the camera view changes.

## 5. Fusion rule

Thresholds: colour >= 0.5, YOLO >= 0.5, "YOLO sure it is not there" < 0.25.

| colour | YOLO (same class) | where | state | robot |
|---|---|---|---|---|
| present | present | sticker centre inside the YOLO box (+15 %) | PRESENT | go |
| present | present | sticker outside the box | CONFLICT | no |
| present | not on its own box | sticker on a confident box of ANOTHER tool | CONFLICT | no |
| present | < 0.5 | - | UNCERTAIN | no |
| absent | >= 0.25 | - | UNCERTAIN | no |
| absent | < 0.25 | - | ABSENT | no |
| any | class not in model | - | COLOUR_ONLY | no (`--allow-colour-only`: go) |

Only PRESENT confirms: a wrong "present" sends the robot to an empty slot or to the
wrong instrument, which is worse than asking again. Policy `colour_led`: colour decides,
YOLO can only veto (CONFLICT); YOLO alone never confirms. The two methods fail in
different ways: colour is blind if the sticker is covered or swapped; YOLO can confuse
similar shapes or a scene it has not seen. Swapped stickers are caught as CONFLICT.

![fusion](vision/figures/fusion_tray_missing_blue.jpg)

## 6. Results

`python -m evaluation.eval_presence --methods legacy,colour,yolo,fusion` - 8 photos x 4
tools x 24 conditions (original, darker x0.6/x0.8, brighter x1.25, gamma 0.7/1.5, warm,
cool and very warm light, washed-out colour, noise, defocus, 640x480, JPEG q30, 10 random
combinations) = 768 decisions per method. A decision is correct when "confirmed" equals
the truth. False PRESENT is the dangerous error.

| Method | Correct | False PRESENT | False ABSENT | Tray photos (384) | 3 robot tools (576): false PRESENT | ms/frame |
|---|---|---|---|---|---|---|
| legacy (ZIP code, old stickers mapping) | 73.7 % | 181 | 21 | 58 errors | 63 | 14 |
| colour (new) | **96.6 %** | 2 (white) | 24 (mostly white) | 18 errors (all pliers) | **0** | 21 |
| YOLO LAB4 | 87.5 % | 1 | 95 (single photos) | **0 errors** | 1 | 43 |
| fusion (strict) | 85.3 % | **0** | 113 | 18 errors (pliers) | **0** | 64 |

Reading: on the tray scene colour and YOLO are both near perfect for the robot tools and
the fusion never says PRESENT wrongly; off the trained scene YOLO is blind and the fusion
refuses (safe). The colour method alone is the most robust today; the fusion is the safest.
Times: 2-core cloud CPU, 1280x951 frames, ONNX backend (the laptop should be similar or faster).

Tests: `python -m pytest tests -q` (colour on every photo and condition, fusion table,
IDs, the vision node end-to-end with fake ROS and camera, hand model).

## 7. Retrain YOLO in the lab (~30-40 min, optional)

```bash
python -m dataset.capture --camera 2      # b = background with the EMPTY tray, then shots with 0-3 tools
python -m dataset.review                   # fix boxes (touching disks give 'unknown' boxes)
python -m dataset.make_dataset
python -m models.train_lab_yolo --data data/yolo/instruments.yaml --epochs 25 --name LAB5
python -m presence.check_yolo --camera 2 --weights runs/yolo/LAB5/weights/best.onnx
```
Auto-labelling now finds the cross markers (`dataset/autolabel.py`, the old rule rejected
them as too big and not compact). Or regenerate the bootstrap data:
`python -m dataset.synth_lab_photos && python -m models.train_lab_yolo`.
