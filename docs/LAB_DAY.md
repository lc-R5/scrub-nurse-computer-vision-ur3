# Lab day checklist (last session, 18 December 2026)

Goal: the vision module checks whether each of the **three** robot instruments is on the
tray, with OpenCV only, YOLO only, or both together; then the robot program uses it.
Everything below was tested on the 8 lab photos of 17 December (no camera, no robot).

| ID | Instrument | Marker            | Robot |
|----|------------|-------------------|-------|
| 1  | forceps    | red cross         | yes   |
| 2  | scissors   | green cross       | yes   |
| 3  | hemostat   | **blue** cross    | yes   |
| 4  | pliers     | white cross       | no (scripts only, `--all`) |

## 0. Before leaving home (5 min)

```bash
cd ~/UR3e_PROJECT/scrub-nurse-computer-vision-ur3-main
source .venv/bin/activate
python -m pytest tests -q          # 43 tests, ~15 s: colour, fusion, IDs, vision node, hand model
python -m presence.check_opencv --folder tests/data/lab_2026-12-17 --all   # 32/32 correct
python -m presence.check_fusion --folder tests/data/lab_2026-12-17          # tray photos: all correct
```

If `pytest` is missing: `pip install pytest`. Do **not** run `pip install -U` on anything
today (OpenCV 5.1, torch and ROS must stay as they are).

## 1. Camera (10 min)

```bash
ls /dev/v4l/by-id/                 # stable name; the number in /dev/videoN changes on replug
v4l2-ctl -d /dev/video2 --list-ctrls | grep -Ei "exposure|white|gain"
```

1. Put the robot at **CAMERA_DETECT** (the pose used for the check) with all three
   instruments on the tray.
2. Run the colour script and look at it:
   `python -m presence.check_opencv --camera 2 --width 1280 --height 960 --masks`
   All three must be PRESENT with score ~1.00. Remove one: it must become ABSENT.
3. If one is missed: `python -m presence.calibrate --camera 2` (all instruments
   visible, press `c`, read the report, `w` to write). It only *widens* the ranges.
4. Optional, once the image looks right: lock exposure and white balance so the light
   does not drift during the session (names depend on the camera and kernel):
   `v4l2-ctl -d /dev/video2 -c white_balance_automatic=0 -c auto_exposure=1`
   (older names: `white_balance_temperature_auto=0`, `exposure_auto=1`).

## 2. The three scripts (10 min)

```bash
python -m presence.check_opencv --camera 2     # colour crosses only
python -m presence.check_yolo   --camera 2     # YOLO only (runs/yolo/LAB4/weights/best.onnx)
python -m presence.check_fusion --camera 2     # both; only PRESENT counts
```

Keys: `1/2/3` request forceps/scissors/hemostat (answer after 10 frames: FOUND, MISSING
or UNCERTAIN), `s` save snapshot to `results/presence/`, `t` sliders, `w` write HSV, `q` quit.
Take a snapshot (`s`) of every case you show: they are your evidence for the report.

Suggested demo sequence (one script at a time, the camera can only be open once):
all 3 on the tray -> remove forceps -> put it back -> remove hemostat -> swap two
stickers (fusion must say CONFLICT) -> cover a sticker with a finger (fusion: UNCERTAIN).

## 3. Robot pipeline (only after the communication test, supervised)

```bash
# T1 bridge
source /opt/ros/humble/setup.bash && cd ~/UR3e_PROJECT/ubuntu && python3 ros2_tool_bridge.py
# T2 vision node (pick ONE detector)
source /opt/ros/humble/setup.bash && cd ~/UR3e_PROJECT/scrub-nurse-computer-vision-ur3-main && source .venv/bin/activate
python3 -m integration.vision_tool_node --camera 2 --detector color  --ros-preview   # first: preview
python3 -m integration.vision_tool_node --camera 2 --detector fusion --ros-preview
python3 -m integration.vision_tool_node --camera 2 --detector fusion --live --confirm-fixed-inventory
# T3 selector
source /opt/ros/humble/setup.bash && cd ~/UR3e_PROJECT/ubuntu && python3 vision_tool_selector.py --ros-preview
```

If the fusion never confirms because the camera sees the tray differently from the
photos (YOLO silent), use `--fusion-policy colour_led` (colour decides, YOLO can still
veto with CONFLICT) or `--detector color`. Say so in the report.

## 4. Possible problems, and what to do

### Vision

| Risk | Why | What is done / what to do |
|---|---|---|
| Old code reports the hemostat present when absent | stickers changed (hemostat white -> blue, pliers blue -> white) and the old "largest blob" rule matched the pale table and grey plastic | new mapping everywhere (`presence/tools.py`); cross + disk shape tests; legacy code: 75 % correct on the photos, new: 100 % |
| Grey plastic looks blue | under the lab's cool light the hemostat/pliers plastic reaches S 125 at the blue hue | blue S_min 150; if the disk still turns blue, the blob is split at its own saturation (`_split_disk`) |
| White tape looks green | the tape is blue-ish (H 92-107) and close to the green hue | green S_min 110 (tape S <= 87) |
| Light changes between sessions | daylight, auto exposure, auto white balance | tested on 24 simulated conditions: 0 false PRESENT for the 3 robot tools; `presence.calibrate` on the day; lock the camera |
| Blue gloves, skin, sleeves, velcro, aluminium | same colour as a sticker | not crosses on a disk -> rejected; a hand **over** a marker makes it ABSENT/UNCERTAIN (safe) until it moves away |
| Hand/arm over the tray during the request | the 10-frame vote resets | keep hands out of the view for ~1 s after pressing a button |
| White (pliers) is fragile | white has no hue; depends on exposure | not a robot tool; 33/272 misses under light changes, so only show it with `--all` |
| Camera index changes | USB replug | use `/dev/v4l/by-id/...` with `--camera` |
| "Cannot open camera" | another program has it (node, script, Cheese, browser) | only one program at a time |
| Default resolution 640x480 | OpenCV picks the camera default | both work (tested); for the photos' look use `--width 1280 --height 960` |
| Robot shadow over the tray | at CAMERA_DETECT the arm shadows part of the tray | the photos already had it; if a sticker is half in shadow: calibrate there |
| Two stickers of the same colour | e.g. a spare marker on the table | the colour script answers UNCERTAIN (not confirmed) |

### YOLO

| Risk | Why | What is done / what to do |
|---|---|---|
| E1-E3 weights have no hemostat | trained before the hemostat existed | new bootstrap model LAB4 (4 classes) trained from the 4 tray photos |
| LAB4 only knows THIS tray scene | 4 photos, one camera pose | tray photos: 16/16; single photos on another background: it does not find them (honest result, `docs/vision_presence.md`); fusion then says UNCERTAIN, never PRESENT |
| Camera pose or tray layout differs from the photos | the model learned that scene | `--fusion-policy colour_led`, or retrain (section 5 of `docs/vision_presence.md`, ~30 min) |
| `.pt` fails to load (Ultralytics version) | weights saved with Ultralytics 8.4 | use the `.onnx` (default): OpenCV DNN only, no torch |
| Slow frames | CPU | ~45 ms per frame at 1280x951 (ONNX), fusion ~65 ms: fine for 10 frames |

### Robot side (not changed in code, but they decide the day)

| Risk | What to do |
|---|---|
| The 33 waypoints of `Surgical_Tool_Assistant_EXCHANGE_ADAPTED.urp` are NOT taught | this is the longest task: teach CAMERA_DETECT first (vision needs it), then pick/return per tool, at low speed, with the supervisor |
| Vacuum on the marker disk | the crosses are 2-3 overlapping tape strips: the seam in the centre and the paper tape (pliers) can leak. Test the hold on each disk before running; pick off-centre on smooth plastic if needed |
| `receive_tool.script` waits 120 s for a request, then halts | press a button within 2 min of READY, or restart the program |
| IPs | the ZIP uses 192.168.56.1 (laptop) / .101 (robot), port 5000; check `ping -c 3 192.168.56.101` |
| Two command senders | never run `tool_selector.py` and `vision_tool_selector.py` together |
| Surgeon tray not empty at start | `--confirm-empty-start` is a promise, not a sensor |

## 5. If something breaks

- Colour wrong after calibration: `config/hsv_ranges.backup.json` holds the previous file;
  `git checkout config/hsv_ranges.json` restores the calibrated defaults.
- YOLO problem: run the node with `--detector color` (independent of YOLO).
- Save `results/presence/*` and screenshots: they are the evidence for the report.
