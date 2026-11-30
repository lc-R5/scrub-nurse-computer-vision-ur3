"""Learning curve: does more training data help? (classical HOG + k-NN, fast to retrain)

Usage:  python -m training.learning_curve

Trains on growing fractions of the training images (consecutive blocks, never random frames,
repeated with 3 different block offsets) and measures macro-F1 on the test set. If the curve is
still rising at 100 %, collecting more data is the most useful next step.
Writes results/training/learning_curve.json and learning_curve.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.train_classic import augment, features, load_crops

OUT = Path("results/training")
FRACTIONS = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


def main():
    crops, y, g = load_crops("train")
    images = sorted(set(g))
    tests = {s: load_crops(s) for s in ("test", "nosticker")}
    tests = {s: (features(c, "HOG"), yy) for s, (c, yy, _) in tests.items() if len(yy)}
    result = {s: [] for s in tests}
    for frac in FRACTIONS:
        k = max(2, int(round(frac * len(images))))
        runs = {s: [] for s in tests}
        for offset in (0.0, 0.33, 0.66) if frac < 1 else (0.0,):
            start = int(offset * (len(images) - k))
            chosen = set(images[start:start + k])  # a contiguous block of images
            idx = [i for i, gg in enumerate(g) if gg in chosen]
            c, yy, _ = augment([crops[i] for i in idx], y[idx], g[idx])
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
            model.fit(features(c, "HOG"), yy)
            for s, (X, yt) in tests.items():
                runs[s].append(f1_score(yt, model.predict(X), average="macro"))
        for s in tests:
            result[s].append({"fraction": frac, "images": k, "mean_f1": round(float(np.mean(runs[s])), 3),
                              "std_f1": round(float(np.std(runs[s])), 3)})
        print(f"{frac:4.0%} ({k} images): " + "  ".join(f"{s} F1 {np.mean(runs[s]):.3f}" for s in tests))
    (OUT / "learning_curve.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=140)
    for s, pts in result.items():
        x = [p["images"] for p in pts]
        m = np.array([p["mean_f1"] for p in pts])
        sd = np.array([p["std_f1"] for p in pts])
        ax.plot(x, m, "o-", label={"test": "test, stickers", "nosticker": "test, no stickers"}[s])
        ax.fill_between(x, m - sd, m + sd, alpha=0.2)
    ax.set_xlabel("training images")
    ax.set_ylabel("macro-F1 (HOG + k-NN)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Learning curve")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png")


if __name__ == "__main__":
    main()
