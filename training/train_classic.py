"""Classical machine-learning baseline: classify instrument crops with hand-crafted features.

Usage:  python -m training.train_classic

Same data and same session split as YOLO (crops cut from the YOLO labels), so the two
approaches are compared fairly. Unlike YOLO, this model only CLASSIFIES a crop: it needs the
box from elsewhere (here the label; on the robot, background subtraction).

Design decisions
----------------
- Features:
    "HOG"         Histogram of Oriented Gradients on a 64x64 grey crop: describes SHAPE
                  (edge directions), ignores colour.
    "HOG+colour"  HOG plus a hue/saturation histogram: adds colour, i.e. the sticker.
  Same question as YOLO E1 vs E2: does the model rely on the sticker colour?
- Rotation: HOG is not rotation invariant, and the camera sees the instruments at any
  angle, so each training crop is augmented with 90/180/270 rotations and flips (x8).
- Classifiers compared: logistic regression, k-NN, SVM (RBF) and random forest.
- Model selection: grid search with cross-validation GROUPED BY SESSION (GroupKFold) on the
  training sessions (or by blocks of 10 consecutive frames if there is only one session),
  scored by macro-F1. The test sessions are used once, at the end.
Writes results/training/classic_summary.json and classic_confusion_<features>.png.
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from training.autolabel import CLASSES

DATA = Path("data/yolo")
OUT = Path("results/training")
SIZE = 64
CELL, BINS = 8, 9  # HOG: 8x8-pixel cells, 9 unsigned orientation bins, 2x2-cell blocks


def hog(gray: np.ndarray) -> np.ndarray:
    """Histogram of Oriented Gradients (Dalal & Triggs), implemented with numpy so it does
    not depend on the OpenCV version (OpenCV 5.1 dropped cv2.HOGDescriptor)."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180  # unsigned orientation
    b = np.minimum((ang / (180 / BINS)).astype(int), BINS - 1)
    n = gray.shape[0] // CELL
    cells = np.zeros((n, n, BINS), np.float32)
    for i in range(n):
        for j in range(n):
            sl = (slice(i * CELL, (i + 1) * CELL), slice(j * CELL, (j + 1) * CELL))
            cells[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=BINS)
    blocks = []
    for i in range(n - 1):
        for j in range(n - 1):
            v = cells[i:i + 2, j:j + 2].ravel()
            blocks.append(v / np.sqrt((v ** 2).sum() + 1e-6))  # L2 block normalisation
    return np.concatenate(blocks)

MODELS = {
    "LogisticRegression": (LogisticRegression(max_iter=3000), {"logisticregression__C": [0.01, 0.1, 1]}),
    "kNN": (KNeighborsClassifier(), {"kneighborsclassifier__n_neighbors": [1, 3, 7]}),
    "SVM-RBF": (SVC(), {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.001]}),
    "RandomForest": (RandomForestClassifier(random_state=0),
                     {"randomforestclassifier__n_estimators": [100, 300],
                      "randomforestclassifier__max_depth": [None, 20]}),
}


def load_crops(split: str):
    """Return (crops, labels, sessions) for one split."""
    crops, labels, groups = [], [], []
    for img_path in sorted((DATA / "images" / split).glob("*.png")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        label_path = DATA / "labels" / split / f"{img_path.stem}.txt"
        for line in label_path.read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = map(float, line.split())
            x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            side = max(x1 - x0, y1 - y0)  # square crop keeps the shape's proportions
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            sq = img[max(my - side // 2, 0):my + side // 2, max(mx - side // 2, 0):mx + side // 2]
            if sq.size:
                crops.append(cv2.resize(sq, (SIZE, SIZE)))
                labels.append(int(c))
                groups.append(img_path.stem)
    return crops, np.array(labels), np.array(groups)


def augment(crops, labels, groups):
    """8 orientations per crop: 4 rotations x (original, mirrored)."""
    out_c, out_l, out_g = [], [], []
    for c, l, g in zip(crops, labels, groups):
        for flip in (c, cv2.flip(c, 1)):
            for k in range(4):
                out_c.append(np.rot90(flip, k).copy())
                out_l.append(l)
                out_g.append(g)
    return out_c, np.array(out_l), np.array(out_g)


def features(crops, kind: str) -> np.ndarray:
    rows = []
    for c in crops:
        f = hog(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))
        if kind == "HOG+colour":
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
            f = np.concatenate([f, hist / max(hist.sum(), 1)])
        rows.append(f)
    return np.array(rows, dtype=np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr_c, tr_y, tr_g = augment(*load_crops("train"))
    # CV groups: by session; with a single training session, by blocks of 10 consecutive frames
    sessions = np.array([g.split("_")[0] for g in tr_g])
    if len(set(sessions)) >= 2:
        tr_g = sessions
    else:
        tr_g = np.array([f"{g.split('_')[0]}_{int(g.split('_')[1]) // 10}" for g in tr_g])
    eval_sets = {s: load_crops(s) for s in ("test", "nosticker") if (DATA / "images" / s).exists()}
    eval_sets = {s: v for s, v in eval_sets.items() if len(v[1])}  # skip empty sets
    n_groups = len(set(tr_g))
    if n_groups < 2:
        raise SystemExit("Need at least 2 training sessions for grouped cross-validation")
    cv = GroupKFold(n_splits=min(3, n_groups))
    print(f"Training crops (after x8 augmentation): {len(tr_y)} from {n_groups} CV groups")

    summary = {}
    for kind in ("HOG", "HOG+colour"):
        X = features(tr_c, kind)
        summary[kind] = {"cv_macro_f1": {}}
        best_name, best_model, best_score = None, None, -1
        for name, (clf, grid) in MODELS.items():
            search = GridSearchCV(make_pipeline(StandardScaler(), clf), grid, cv=cv,
                                  scoring="f1_macro", n_jobs=-1)
            search.fit(X, tr_y, groups=tr_g)
            summary[kind]["cv_macro_f1"][name] = round(float(search.best_score_), 3)
            print(f"{kind:10s} {name:18s} CV macro-F1 {search.best_score_:.3f}  {search.best_params_}")
            if search.best_score_ > best_score:
                best_name, best_model, best_score = name, search.best_estimator_, search.best_score_
        summary[kind]["best_model"] = best_name

        fig, axes = plt.subplots(1, len(eval_sets), figsize=(4.5 * len(eval_sets), 4), dpi=130, squeeze=False)
        for ax, (split, (crops, y, _)) in zip(axes[0], eval_sets.items()):
            Xs = features(crops, kind)
            t0 = time.perf_counter()
            pred = best_model.predict(Xs)
            ms = (time.perf_counter() - t0) * 1000 / max(len(y), 1)
            summary[kind][split] = {"accuracy": round(float(accuracy_score(y, pred)), 3),
                                    "macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
                                    "crops": int(len(y)), "ms_per_crop": round(ms, 2)}
            ConfusionMatrixDisplay.from_predictions(y, pred, labels=range(len(CLASSES)), display_labels=CLASSES,
                                                    normalize="true", values_format=".2f", ax=ax,
                                                    colorbar=False, cmap="Blues")
            ax.set_title(f"{split}  acc={summary[kind][split]['accuracy']:.2f}")
        fig.suptitle(f"{kind} + {best_name}")
        fig.tight_layout()
        fig.savefig(OUT / f"classic_confusion_{kind.replace('+', '_')}.png")
        plt.close(fig)
        print(f"  best: {best_name}  " + "  ".join(f"{s}: {summary[kind][s]}" for s in eval_sets))

    (OUT / "classic_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {OUT}/classic_summary.json")


if __name__ == "__main__":
    main()
