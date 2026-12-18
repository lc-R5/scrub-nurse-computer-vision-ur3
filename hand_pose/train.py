"""Train and evaluate Model 2 (hand state MLP) on REAL MediaPipe hand landmarks.

Usage (from the repository root):
    python -m hand_pose.train                 # downloads the public data once, trains, evaluates
    python -m hand_pose.train --own hand_pose/data/own   # + your own recordings (hand_pose.record)

Data: "keypoint.csv" of the open-source project hand-gesture-recognition-mediapipe
(Kazuhito Takahashi; English fork with the OK class by Nikita Kiselov), Apache-2.0. Each
row is one camera frame of a real hand: a label and the 21 MediaPipe landmarks (x, y),
relative to the wrist and divided by the largest value. 4 classes, 4787 frames:
    Open (open palm) 1522 | Close (fist) 1572 | Pointer (index) 1356 | OK 337
It is downloaded from a pinned commit and checked with SHA-256 (not stored in git).

Split: the rows are in recording order, so consecutive rows are near-copies. As for the
instrument dataset, frames are split in BLOCKS inside each class (first 70 % train, next
15 % validation, last 15 % test), never at random (a random split leaks near-copies).

Models (same comparison as Model 1): MLPs 42-64-32-4 (the project architecture) and
42-128-64-4, k-NN, logistic regression, random forest. Two ways to make them ignore the
hand's angle: rotate the landmarks to a canonical angle (features.canonical) or train on
randomly rotated copies (+-90 deg). The MLP with the best validation macro-F1 is kept;
the test set is used once. Robustness: the test set is also evaluated rotated (+-90 deg),
mirrored (left hand), with landmark noise and squashed (oblique camera).

Writes hand_pose/model/hand_state_mlp.json (weights, classes, metrics, threshold) and
docs/hand_pose/figures/*.png.
"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from hand_pose.features import canonical, mirror, rotate
from hand_pose.mlp import DEFAULT_MODEL, HandMLP, export_sklearn

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_URL = ("https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
            "0e737bb8c45ea03f6fafb1f5dbfe9246c34a8003/model/keypoint_classifier/keypoint.csv")
DATA_SHA256 = "b26bd6a7cf83b5658ff19d998844a0208432ffbcf3f91acd1bbd4cd73ab54059"
CLASSES = ["open_palm", "fist", "point", "ok"]  # dataset labels 0 Open, 1 Close, 2 Pointer, 3 OK
FIG_DIR = ROOT / "docs" / "hand_pose" / "figures"
ACCEPT_TARGET = 0.98  # rejection threshold: accepted predictions must be >= 98 % right on validation


def load_public() -> tuple[np.ndarray, np.ndarray]:
    path = DATA_DIR / "keypoint.csv"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise SystemExit(f"{path}: unexpected SHA-256 {digest}; delete it and run again")
    raw = np.loadtxt(path, delimiter=",", encoding="utf-8-sig")
    return raw[:, 0].astype(int), raw[:, 1:].reshape(-1, 21, 2)


def load_own(folder: Path) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Own recordings: one CSV per session (hand_pose.record), same row format."""
    out = []
    for f in sorted(Path(folder).glob("*.csv")):
        raw = np.atleast_2d(np.loadtxt(f, delimiter=","))
        out.append((raw[:, 0].astype(int), raw[:, 1:].reshape(-1, 21, 2), f.stem))
    return out


def block_split(y: np.ndarray, fractions=(0.70, 0.15)) -> np.ndarray:
    """0 train / 1 val / 2 test, contiguous blocks inside each class (recording order)."""
    part = np.zeros(len(y), int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        a, b = int(len(idx) * fractions[0]), int(len(idx) * sum(fractions))
        part[idx[a:b]], part[idx[b:]] = 1, 2
    return part


def augment(pts: np.ndarray, y: np.ndarray, rng, copies: int = 3, rot_deg: float = 0.0):
    """Mirror (left hands), small noise, anisotropic scale (camera angle), optional rotation."""
    xs, ys = [pts], [y]
    for _ in range(copies):
        p = pts.copy()
        flip = rng.random(len(p)) < 0.5
        p[flip, :, 0] *= -1
        p = p * rng.uniform(0.85, 1.15, (len(p), 1, 2))
        p = p + rng.normal(0, 0.012, p.shape)
        if rot_deg:
            ang = np.radians(rng.uniform(-rot_deg, rot_deg, len(p)))
            p = np.stack([rotate(q, a) for q, a in zip(p, ang)])
        xs.append(p)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def feats(pts: np.ndarray, align: bool = True) -> np.ndarray:
    return np.stack([canonical(p, align) for p in pts])


CONDITIONS = {
    "as recorded": lambda p, rng: p,
    "rotated +-90 deg": lambda p, rng: np.stack([rotate(q, np.radians(a)) for q, a in
                                                 zip(p, rng.uniform(-90, 90, len(p)))]),
    "mirrored (left hand)": lambda p, rng: np.stack([mirror(q) for q in p]),
    "landmark noise": lambda p, rng: p + rng.normal(0, 0.03, p.shape),
    "oblique camera (y x0.7)": lambda p, rng: p * np.array([1.0, 0.7]),
}


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "recall_per_class": {CLASSES[i]: round(float(r), 4) for i, r in
                                 enumerate(recall_score(y_true, y_pred, average=None, labels=range(4)))}}


def figures(cm: np.ndarray, robust: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ink, ink2 = "#191919", "#666666"
    # confusion matrix: one sequential hue, counts written in every cell
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=10,
                    color="white" if norm[i, j] > 0.6 else ink)
    ax.set_xticks(range(4), CLASSES, color=ink, fontsize=9)
    ax.set_yticks(range(4), CLASSES, color=ink, fontsize=9)
    ax.set_xlabel("predicted", color=ink2)
    ax.set_ylabel("true", color=ink2)
    ax.set_title("Hand state MLP - test set (block split)", color=ink, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_test.png")
    plt.close(fig)
    # robustness: two series, legend + value labels
    conds = list(robust)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=150)
    x = np.arange(len(conds))
    series = (("no_align", "no angle invariance", "#f47230"),
              ("aligned", "landmarks rotated to a canonical angle", "#257de0"),
              ("no_align_rot_aug", "trained on randomly rotated copies", "#00b894"))
    w = 0.27
    for k, (key, label, col) in enumerate(series):
        vals = [robust[c][key]["macro_f1"] for c in conds]
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=col, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, color=ink)
    ax.set_xticks(x, conds, fontsize=8, color=ink)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("macro-F1 (test)", color=ink2)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("Robustness of the hand state model (same test frames, transformed)", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "robustness.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--own", type=Path, help="folder with own recordings (hand_pose.record)")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier

    y, pts = load_public()
    part = block_split(y)
    sources = {"public": int(len(y))}
    if args.own:  # own sessions: the last one is the test session, the one before validation
        sessions = load_own(args.own)
        for k, (yo, po, name) in enumerate(sessions):
            p = 2 if k == len(sessions) - 1 else 1 if k == len(sessions) - 2 else 0
            y, pts, part = np.concatenate([y, yo]), np.concatenate([pts, po]), np.concatenate([part, np.full(len(yo), p)])
            sources[name] = int(len(yo))
    rng = np.random.default_rng(0)
    tr, va, te = (part == 0), (part == 1), (part == 2)
    print(f"frames: train {tr.sum()}  val {va.sum()}  test {te.sum()}  per class "
          + str({CLASSES[c]: int((y == c).sum()) for c in range(4)}))

    # Two ways to make the model ignore the hand's in-plane angle: rotate the landmarks to a
    # canonical angle (features.canonical align=True), or train on randomly rotated copies.
    data = {True: augment(pts[tr], y[tr], np.random.default_rng(0)),
            False: augment(pts[tr], y[tr], np.random.default_rng(0), rot_deg=90)}

    def mlp_like(hidden):
        return MLPClassifier(hidden, activation="relu", alpha=1e-3, max_iter=600, early_stopping=True,
                             n_iter_no_change=20, random_state=0)
    candidates = {  # name: (factory, align)
        "MLP 64-32, aligned": (lambda: mlp_like((64, 32)), True),
        "MLP 64-32, rotation aug.": (lambda: mlp_like((64, 32)), False),
        "MLP 128-64, aligned": (lambda: mlp_like((128, 64)), True),
        "MLP 128-64, rotation aug.": (lambda: mlp_like((128, 64)), False),
        "k-NN (k=5), rotation aug.": (lambda: KNeighborsClassifier(5), False),
        "logistic regression, rotation aug.": (lambda: LogisticRegression(max_iter=3000, C=10.0), False),
        "random forest, rotation aug.": (lambda: RandomForestClassifier(300, random_state=0, n_jobs=2), False),
    }
    results, fitted = {}, {}
    for name, (make, align) in candidates.items():
        xa, ya = data[align]
        clf = make().fit(feats(xa, align), ya)
        fitted[name] = (clf, align)
        results[name] = {"val": metrics(y[va], clf.predict(feats(pts[va], align)))}
        print(f"{name:36s} val macro-F1 {results[name]['val']['macro_f1']:.4f}")
    # Model 2 is an MLP (portable NumPy inference); the best MLP on validation is kept.
    best = max((n for n in fitted if n.startswith("MLP")), key=lambda n: results[n]["val"]["macro_f1"])
    mlp, align = fitted[best]
    print(f"Selected on validation: {best}")
    # ablation for the robustness figure: the same network without any angle invariance
    no_align = mlp_like(mlp.hidden_layer_sizes).fit(feats(data[True][0], False), data[True][1])
    aligned_alt = fitted[best.replace("rotation aug.", "aligned")][0] if not align else mlp
    rot_alt = fitted[best.replace("aligned", "rotation aug.")][0] if align else mlp

    # rejection threshold chosen on validation: highest coverage with >= 99 % accepted accuracy
    pv = mlp.predict_proba(feats(pts[va], align))
    conf, pred = pv.max(1), pv.argmax(1)
    threshold = 0.5
    for t in np.arange(0.5, 0.996, 0.005):
        keep = conf >= t
        if keep.any() and (pred[keep] == y[va][keep]).mean() >= ACCEPT_TARGET:
            threshold = float(round(t, 2))
            break

    test = {name: metrics(y[te], clf.predict(feats(pts[te], al))) for name, (clf, al) in fitted.items()}
    for name in fitted:
        results[name]["test"] = test[name]
    robust = {}
    for cname, fn in CONDITIONS.items():
        p = fn(pts[te], np.random.default_rng(1))
        robust[cname] = {"aligned": metrics(y[te], aligned_alt.predict(feats(p, True))),
                         "no_align": metrics(y[te], no_align.predict(feats(p, False))),
                         "no_align_rot_aug": metrics(y[te], rot_alt.predict(feats(p, False)))}
    pt = mlp.predict_proba(feats(pts[te], align))
    keep = pt.max(1) >= threshold
    rejection = {"threshold": threshold, "test_coverage": round(float(keep.mean()), 4),
                 "test_accuracy_accepted": round(float((pt.argmax(1)[keep] == y[te][keep]).mean()), 4)}
    cm = confusion_matrix(y[te], mlp.predict(feats(pts[te], align)), labels=range(4))

    t0 = time.perf_counter()
    for _ in range(200):
        mlp.predict_proba(feats(pts[te][:1], align))
    ms = (time.perf_counter() - t0) / 200 * 1000

    meta = {"align": bool(align), "selected": best,
            "input": f"21 landmarks (x, y) -> hand_pose.features.canonical(align={bool(align)}) (42 values)",
            "architecture": "42-" + "-".join(str(h) for h in mlp.hidden_layer_sizes) + "-4, ReLU, softmax", "data": sources, "split": "blocks per class 70/15/15",
            "val_selection": {n: r["val"]["macro_f1"] for n, r in results.items()},
            "test": test, "robustness": robust, "rejection": rejection,
            "confusion_test": cm.tolist(), "ms_per_frame_features_and_mlp": round(ms, 3),
            "trained": time.strftime("%Y-%m-%d %H:%M")}
    export_sklearn(mlp, CLASSES, args.out, **meta)
    check = HandMLP(args.out)  # the NumPy re-implementation must give the same answers
    same = (check.proba(feats(pts[te], align)).argmax(1) == pt.argmax(1)).mean()
    print(json.dumps({"test": test, "robustness": {k: {m: v[m]["macro_f1"] for m in v} for k, v in robust.items()},
                      "rejection": rejection, "numpy_equals_sklearn": float(same), "ms": round(ms, 3)}, indent=2))
    print(f"Saved {args.out}")
    if not args.no_figures:
        figures(cm, robust)
        print(f"Figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
