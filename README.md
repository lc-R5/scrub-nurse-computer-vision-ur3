# Intelligent Surgical Instrument Delivery with a UR3 Robot

A *robotic scrub nurse* prototype: a UR3 arm uses computer vision to identify the requested
surgical instrument, pick it up and hand it to the surgeon, adapting the delivery to the
position of the surgeon's hand.

> Academic project in progress (BSc in Biomedical Engineering, University of Girona).
> The perception, calibration and robot modules are still unimplemented skeletons.

## Structure

| Folder / file | Role |
|---|---|
| `command/` | Instrument request input (UR3 IO) |
| `perception/` | YOLO detector and hand state (MediaPipe + MLP) |
| `calibration/` | Homography: pixels to robot coordinates |
| `decision/` | State machine |
| `robot/` | UR3 and gripper control |
| `training/` | Training of both models |
| `main.py` | Assembles all modules in one loop |

## Workflow

`WAIT_COMMAND → LOCATE → PICK → WAIT_HAND → VERIFY`

A missing instrument, an uncertain detection or a failed delivery leads to `ERROR`.

## Roadmap

1. Colour marker detection with OpenCV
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
