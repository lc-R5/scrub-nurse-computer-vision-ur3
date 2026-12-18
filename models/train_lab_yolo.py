"""Train a YOLO11n presence model for the lab tray and export it for presence/ and the node.

Usage (from the repository root):
    python -m dataset.synth_lab_photos              # bootstrap data from the 4 tray photos
    python -m models.train_lab_yolo                 # -> runs/yolo/LAB4/weights/best.{pt,onnx,json}
    python -m models.train_lab_yolo --data data/yolo/instruments.yaml --epochs 25 --name LAB5   # real captures

Output next to best.pt: best.onnx (OpenCV DNN, no torch needed at run time) and best.json
(class names + image size, read by presence/yolo.py). Then:
    python -m presence.check_yolo --folder tests/data/lab_2026-12-17
Settings: the shipped LAB4 used epochs 45 / patience 12 (stopped at 12, CPU time),
imgsz 416, mosaic, flips, hsv_h 0.1.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "yolo_lab" / "lab.yaml")
    parser.add_argument("--name", default="LAB4")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base", default="yolo11n.pt", help="starting weights (COCO)")
    args = parser.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.base)
    model.train(data=str(args.data), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                batch=args.batch, device="cpu", workers=2, seed=0, project=str(ROOT / "runs" / "yolo"),
                name=args.name, exist_ok=True, degrees=0, translate=0.1, scale=0.3, fliplr=0.5,
                flipud=0.5, mosaic=1.0, close_mosaic=6, hsv_h=0.1, hsv_s=0.5, hsv_v=0.4, bgr=0.1, cache=True)
    best = ROOT / "runs" / "yolo" / args.name / "weights" / "best.pt"
    trained = YOLO(str(best))
    trained.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False)
    names = trained.names
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    best.with_suffix(".json").write_text(json.dumps({"names": names, "imgsz": args.imgsz}) + "\n")
    print(f"Weights: {best} and {best.with_suffix('.onnx')} (+ {best.with_suffix('.json').name})")


if __name__ == "__main__":
    main()
