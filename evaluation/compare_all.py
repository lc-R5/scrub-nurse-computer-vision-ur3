"""Combine all results into one comparison table and figure for the report.

Usage:  python -m evaluation.compare_all   (after evaluate, train_classic and eval_rule_based)

Rows: rule-based (colour stickers), classical ML (best HOG and HOG+colour models) and YOLO
(E1, E2). Each method is scored with its natural metric, stated in the table:
- detectors (rule-based, YOLO): F1 / recall at IoU 0.5, mAP@0.5 for YOLO
- classical ML: macro-F1 of the crop classification (it is GIVEN the boxes: easier task)
Writes results/training/comparison.md and comparison.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/training")


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    rows = []  # (method, task/metric, test, nosticker, ms)
    rb = load("rule_based_summary.json")
    if rb:
        rows.append(("Rule-based (colour + background)", "detection, F1@IoU0.5",
                     rb.get("test", {}).get("f1"), rb.get("nosticker", {}).get("f1"),
                     rb.get("test", {}).get("ms_per_image")))
    for kind, r in load("classic_summary.json").items():
        rows.append((f"Classical ML: {kind} + {r['best_model']}", "classification, macro-F1",
                     r.get("test", {}).get("macro_f1"), r.get("nosticker", {}).get("macro_f1"),
                     r.get("test", {}).get("ms_per_crop")))
    for exp, r in load("yolo_summary.json").items():
        if exp.startswith("_"):
            continue
        rows.append((f"YOLO11n {exp}", "detection, mAP@0.5",
                     r.get("test", {}).get("mAP50"), r.get("nosticker", {}).get("mAP50"),
                     r.get("test", {}).get("inference_ms")))
    if not rows:
        raise SystemExit("No results yet")

    fmt = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| Method | Task (metric) | Test, stickers | Test, no stickers | ms |", "|---|---|---|---|---|"]
    lines += [f"| {m} | {t} | {fmt(a)} | {fmt(b)} | {fmt(c)} |" for m, t, a, b, c in rows]
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    x = np.arange(len(rows))
    for off, idx, label, color in ((-0.2, 2, "test (stickers)", "#2a62e0"), (0.2, 3, "test (no stickers)", "#e0832a")):
        vals = [r[idx] if r[idx] is not None else 0 for r in rows]
        bars = ax.bar(x + off, vals, 0.4, label=label, color=color)
        ax.bar_label(bars, labels=[fmt(r[idx]) for r in rows], fontsize=7)
    ax.set_xticks(x, [f"{r[0]}\n({r[1]})" for r in rows], fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score (see metric under each method)")
    ax.set_title("Rule-based vs classical ML vs deep learning")
    ax.legend(loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png")
    print(f"Saved {OUT}/comparison.md and comparison.png")


if __name__ == "__main__":
    main()
