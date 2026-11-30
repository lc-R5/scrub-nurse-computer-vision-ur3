"""Compare the trained YOLO experiments and produce the report figures.

Usage:  python -m evaluation.evaluate

For each experiment in runs/yolo/E*/weights/best.pt:
  - metrics on the test session (stickers on) and on the no-sticker session
  - CPU inference time
  - prediction examples
Writes results/training/: yolo_summary.json, yolo_summary.md, yolo_comparison.png,
predictions_<exp>_<split>.png, and copies of the training curves / confusion matrices.
"""
import json
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

RUNS = Path("runs/yolo")
DATA = Path("data/yolo")
OUT = Path("results/training")
# set name -> (dataset yaml, split inside it). "val" is used to CHOOSE; test sets only confirm.
SETS = {"val": (DATA / "instruments.yaml", "val"), "test": (DATA / "instruments.yaml", "test"),
        "nosticker": (DATA / "instruments_nosticker.yaml", "test")}
IMGSZ = 416


def prediction_grid(model, split: str, path: Path, n: int = 6) -> None:
    images = sorted((DATA / "images" / split).glob("*.png"))
    if not images:
        return
    pick = [images[i] for i in np.linspace(0, len(images) - 1, min(n, len(images))).astype(int)]
    tiles = []
    for p in pick:
        r = model.predict(str(p), imgsz=IMGSZ, device="cpu", conf=0.25, verbose=False)[0]
        tiles.append(cv2.resize(r.plot(), (416, 312)))
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(path), np.vstack(rows))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    experiments = sorted(p.parent.parent for p in RUNS.glob("E*/weights/best.pt"))
    if not experiments:
        raise SystemExit("No trained models in runs/yolo. Run python -m models.train_yolo first")

    summary = {}
    for run_dir in experiments:
        exp = run_dir.name
        model = YOLO(run_dir / "weights" / "best.pt")
        summary[exp] = {}
        for split, (yaml, part) in SETS.items():
            if not yaml.exists():
                continue
            m = model.val(data=str(yaml), split=part, imgsz=IMGSZ, device="cpu",
                          project=str((RUNS / "eval").resolve()), name=f"{exp}_{split}",
                          exist_ok=True, plots=True, verbose=False)
            summary[exp][split] = {
                "precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3),
                "mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3),
                "AP50_per_class": {model.names[int(c)]: round(float(a), 3)
                                   for c, a in zip(m.box.ap_class_index, m.box.ap50)},
                "inference_ms": round(float(m.speed["inference"]), 1),
            }
            if split != "val":
                prediction_grid(model, split, OUT / f"predictions_{exp}_{split}.png")
            cm = Path(m.save_dir) / "confusion_matrix_normalized.png"
            if cm.exists():
                shutil.copy(cm, OUT / f"confusion_{exp}_{split}.png")
        for name in ("results.png", "labels.jpg"):
            if (run_dir / name).exists():
                shutil.copy(run_dir / name, OUT / f"{exp}_{name}")
        args = run_dir / "args.yaml"
        if args.exists():
            shutil.copy(args, OUT / f"{exp}_args.yaml")

    # Model selection on VALIDATION only (fitness = 0.1 mAP50 + 0.9 mAP50-95, as Ultralytics)
    fitness = {e: 0.1 * v["val"]["mAP50"] + 0.9 * v["val"]["mAP50-95"] for e, v in summary.items() if "val" in v}
    if fitness:
        best = max(fitness, key=fitness.get)
        summary["_selection"] = {"criterion": "validation fitness = 0.1*mAP50 + 0.9*mAP50-95",
                                 "fitness": {e: round(f, 3) for e, f in fitness.items()}, "selected": best}
        print(f"Selected on validation: {best}  {summary['_selection']['fitness']}")
    (OUT / "yolo_summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| Experiment | Set | Precision | Recall | mAP50 | mAP50-95 | ms/image |", "|---|---|---|---|---|---|---|"]
    for exp, sets in summary.items():
        if exp.startswith("_"):
            continue
        for split, r in sets.items():
            lines.append(f"| {exp} | {split} | {r['precision']} | {r['recall']} | {r['mAP50']} | "
                         f"{r['mAP50-95']} | {r['inference_ms']} |")
    (OUT / "yolo_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    exps = {k: v for k, v in summary.items() if not k.startswith("_")}
    splits = [s for s in SETS if any(s in v for v in exps.values())]
    width = 0.8 / len(exps)
    for i, (exp, sets) in enumerate(exps.items()):
        vals = [sets.get(s, {}).get("mAP50", 0) for s in splits]
        bars = ax.bar(np.arange(len(splits)) + i * width, vals, width, label=exp)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    labels = {"val": "validation", "test": "test (stickers)", "nosticker": "test (no stickers)"}
    ax.set_xticks(np.arange(len(splits)) + width * (len(exps) - 1) / 2, [labels[s] for s in splits])
    ax.set_ylabel("mAP@0.5")
    ax.set_ylim(0, 1.1)
    ax.set_title("YOLO11n experiments (selection on validation, confirmation on test)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "yolo_comparison.png")
    print(f"Figures and tables in {OUT}/")


if __name__ == "__main__":
    main()
