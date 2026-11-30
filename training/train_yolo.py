"""Train Model 1 (YOLO instrument detector): two experiments, evaluated on held-out sessions.

Usage:
    python -m training.train_yolo                     # E1 then E2
    python -m training.train_yolo --exp E2            # one experiment
    python -m training.train_yolo --epochs 20         # shorter, if the CPU is slow

Design decisions
----------------
- Model: YOLO11n (2.6 M parameters), the smallest YOLO: it must run in real time on a
  laptop CPU next to the robot, and a 3-class problem does not need a bigger network.
- Transfer learning: start from COCO-pretrained weights. ~150 training images are far too
  few to train from scratch; the pretrained backbone already knows edges, metal, shapes.
- Image size 416 (instead of the default 640): faster on CPU; instruments are large in
  the image, so little detail is lost.
- Early stopping (patience) on the validation session, to stop when it stops improving.
- Experiments differ only in data augmentation:
    E1 "default"   Ultralytics defaults (small hue change, horizontal flip, mosaic).
    E2 "task"      what this task needs: the camera looks DOWN on a table, so any rotation
                   and vertical flips are realistic (degrees=180, flipud=0.5); lighting
                   changes (hsv_v); and colour is randomised (strong hue shift, BGR channel
                   swap) so the network cannot learn the sticker colour as a shortcut and
                   must learn the instrument's shape.
    E3 "ablation" E2 without the arbitrary rotation (added after E2 produced looser boxes).
  Hypothesis: E1 scores well while the stickers are present but drops without them; E2
  is more robust. Tested with the "nosticker" set in training.evaluate.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

DATA = Path("data/yolo/instruments.yaml")
PROJECT = Path("runs/yolo").resolve()

COMMON = dict(imgsz=416, batch=8, patience=10, device="cpu", workers=2, seed=0, plots=True)
EXPERIMENTS = {
    "E1": dict(),  # Ultralytics default augmentation
    "E2": dict(degrees=180, flipud=0.5, fliplr=0.5, hsv_h=0.5, hsv_s=0.7, hsv_v=0.5, bgr=0.5),
    # E3 = E2 without arbitrary-angle rotation (ablation): tests whether E2's looser boxes
    # come from rotating axis-aligned boxes. Flips still give 4 orientations for free.
    "E3": dict(degrees=0, flipud=0.5, fliplr=0.5, hsv_h=0.5, hsv_s=0.7, hsv_v=0.5, bgr=0.5),
}


def run(exp: str, model_name: str, epochs: int) -> dict:
    model = YOLO(model_name)
    model.train(data=str(DATA), epochs=epochs, project=str(PROJECT), name=exp, exist_ok=True,
                **COMMON, **EXPERIMENTS[exp])
    save_dir = Path(model.trainer.save_dir)
    best = YOLO(save_dir / "weights" / "best.pt")
    m = best.val(data=str(DATA), split="test", imgsz=COMMON["imgsz"], device="cpu",
                 project=str(PROJECT), name=f"{exp}_test", exist_ok=True)
    names = best.names
    result = {
        "experiment": exp,
        "augmentation": EXPERIMENTS[exp] or "default",
        "epochs_requested": epochs,
        "test": {
            "precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "AP50_per_class": {names[int(c)]: float(ap) for c, ap in zip(m.box.ap_class_index, m.box.ap50)},
            "inference_ms_per_image": float(m.speed["inference"]),
        },
    }
    (save_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", choices=[*EXPERIMENTS, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()
    if not DATA.exists():
        raise SystemExit("Run python -m training.make_dataset first")
    for exp in (EXPERIMENTS if args.exp == "all" else [args.exp]):
        run(exp, args.model, args.epochs)


if __name__ == "__main__":
    main()
