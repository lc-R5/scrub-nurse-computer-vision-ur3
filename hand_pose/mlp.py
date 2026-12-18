"""Tiny MLP inference in NumPy, from a JSON file (no scikit-learn or pickle at run time).

The JSON is written by hand_pose/train.py from a scikit-learn MLPClassifier
(ReLU hidden layers, softmax output) and holds the class names and the metrics.
"""
import json
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent / "model" / "hand_state_mlp.json"


class HandMLP:
    def __init__(self, path: Path = DEFAULT_MODEL):
        data = json.loads(Path(path).read_text())
        self.classes = data["classes"]
        self.align = data.get("align", True)
        self.weights = [np.array(w, dtype=np.float64) for w in data["coefs"]]
        self.biases = [np.array(b, dtype=np.float64) for b in data["intercepts"]]
        self.meta = {k: v for k, v in data.items() if k not in ("coefs", "intercepts")}

    def proba(self, x: np.ndarray) -> np.ndarray:
        h = np.atleast_2d(np.asarray(x, dtype=np.float64))
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> tuple[str, float, np.ndarray]:
        p = self.proba(x)[0]
        k = int(p.argmax())
        return self.classes[k], float(p[k]), p


def export_sklearn(clf, classes: list[str], path: Path, **meta) -> None:
    data = {"classes": classes, "coefs": [w.tolist() for w in clf.coefs_],
            "intercepts": [b.tolist() for b in clf.intercepts_], **meta}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data))
