"""YOLO presence check, with two interchangeable backends.

- `.pt` weights  -> Ultralytics (needs torch + ultralytics, as in models/train_yolo.py).
- `.onnx` weights -> OpenCV DNN only (no torch, no ultralytics). Fallback if the laptop's
  Ultralytics version cannot load weights trained with another version, or if torch breaks.
  onnxruntime is used instead if OpenCV cannot read the file and onnxruntime is installed.

The class names of an `.onnx` file are read from a sidecar JSON with the same stem
(`best.json`: {"names": [...], "imgsz": 416}), written by models/train_lab_yolo.py.

Every detection has `name`, `conf` and `center`, like models.yolo_detector.Detection, so
it can be fed to integration.vision_tool_node.VisionGate unchanged.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "runs" / "yolo" / "LAB4" / "weights" / "best.onnx"
CONF_MIN = 0.5  # presence threshold (same as the vision node's --confidence default)


@dataclass
class Box:
    name: str
    conf: float
    center: tuple[float, float]  # pixels
    xyxy: tuple[float, float, float, float]  # pixels


@dataclass
class YoloResult:
    name: str
    supported: bool  # the model has this class
    present: bool
    confidence: float  # best box of this class, 0 if none
    box: Box | None
    candidates: int  # boxes of this class above the threshold


def _letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping the aspect ratio and pad to size x size with grey 114 (as Ultralytics)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    out = cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


class OnnxYolo:
    """YOLOv8/YOLO11 ONNX (Ultralytics export, output 1 x (4 + classes) x anchors)."""

    def __init__(self, weights: Path, imgsz: int | None = None, names: list[str] | None = None):
        weights = Path(weights)
        meta_path = weights.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.names = list(names or meta.get("names") or [])
        if not self.names:
            raise SystemExit(f"Class names unknown for {weights}: put {meta_path.name} next to it "
                             '({"names": [...], "imgsz": 416}) or pass names.')
        self.imgsz = int(imgsz or meta.get("imgsz", 416))
        self.backend = "opencv"
        try:
            self.net = cv2.dnn.readNetFromONNX(str(weights))
            self._run(np.zeros((self.imgsz, self.imgsz, 3), np.uint8))  # fail now, not mid-demo
        except cv2.error as exc:
            try:
                import onnxruntime as ort
            except ImportError:
                raise SystemExit(f"OpenCV DNN cannot run {weights} ({exc}); install onnxruntime "
                                 "or use the .pt weights") from exc
            self.sess = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
            self.backend = "onnxruntime"

    def _run(self, img: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        if getattr(self, "backend", "opencv") == "onnxruntime":
            out = self.sess.run(None, {self.sess.get_inputs()[0].name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        out = np.asarray(out)
        return out.reshape(out.shape[-2], out.shape[-1]) if out.ndim == 3 else out

    def predict(self, frame: np.ndarray, conf: float = 0.25, iou: float = 0.7) -> list[Box]:
        img, r, (left, top) = _letterbox(frame, self.imgsz)
        out = self._run(img)
        nc = len(self.names)
        if out.shape[0] == 4 + nc:  # (4+nc, anchors) -> (anchors, 4+nc)
            out = out.T
        scores = out[:, 4:4 + nc]
        cls = scores.argmax(1)
        best = scores[np.arange(len(scores)), cls]
        keep = best >= conf
        if not keep.any():
            return []
        xywh, cls, best = out[keep, :4], cls[keep], best[keep]
        x0 = (xywh[:, 0] - xywh[:, 2] / 2 - left) / r
        y0 = (xywh[:, 1] - xywh[:, 3] / 2 - top) / r
        w, h = xywh[:, 2] / r, xywh[:, 3] / r
        rects = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x0, y0, w, h)]
        idx = cv2.dnn.NMSBoxesBatched(rects, best.tolist(), cls.tolist(), conf, iou)
        H, W = frame.shape[:2]
        boxes = []
        for i in np.array(idx).reshape(-1):
            bx, by, bw, bh = rects[i]
            xa, ya = max(0.0, bx), max(0.0, by)
            xb, yb = min(float(W), bx + bw), min(float(H), by + bh)
            boxes.append(Box(self.names[int(cls[i])], float(best[i]), ((xa + xb) / 2, (ya + yb) / 2),
                             (xa, ya, xb, yb)))
        return sorted(boxes, key=lambda b: b.conf, reverse=True)


class UltralyticsYolo:
    def __init__(self, weights: Path, imgsz: int | None = None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        names = self.model.names
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
        self.imgsz = int(imgsz or 416)
        self.backend = "ultralytics"

    def predict(self, frame: np.ndarray, conf: float = 0.25, iou: float = 0.7) -> list[Box]:
        res = self.model.predict(frame, imgsz=self.imgsz, conf=conf, iou=iou, device="cpu", verbose=False)[0]
        boxes = []
        for (xa, ya, xb, yb), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            boxes.append(Box(res.names[int(k)], float(c), ((xa + xb) / 2, (ya + yb) / 2), (xa, ya, xb, yb)))
        return sorted(boxes, key=lambda b: b.conf, reverse=True)


class YoloPresence:
    """Detector + per-tool presence. `low_conf` is the threshold for *reporting* boxes."""

    def __init__(self, weights: Path = DEFAULT_WEIGHTS, imgsz: int | None = None, conf: float = CONF_MIN,
                 low_conf: float = 0.1):
        weights = Path(weights)
        if not weights.is_file():
            raise SystemExit(f"YOLO weights not found: {weights}")
        self.model = OnnxYolo(weights, imgsz) if weights.suffix == ".onnx" else UltralyticsYolo(weights, imgsz)
        self.conf, self.low_conf = conf, low_conf
        self.weights = weights
        self.last: list[Box] = []

    @property
    def names(self) -> list[str]:
        return self.model.names

    def detect(self, frame: np.ndarray) -> list[Box]:
        self.last = self.model.predict(frame, conf=self.low_conf)
        return self.last

    def check(self, frame: np.ndarray, tools, boxes: list[Box] | None = None) -> dict[str, YoloResult]:
        boxes = self.detect(frame) if boxes is None else boxes
        out = {}
        for t in tools:
            mine = [b for b in boxes if b.name == t.name]
            best = mine[0] if mine else None
            n = sum(1 for b in mine if b.conf >= self.conf)
            out[t.name] = YoloResult(t.name, t.name in self.names, best is not None and best.conf >= self.conf,
                                     best.conf if best else 0.0, best, n)
        return out


CLASS_BGR = {"forceps": (0, 0, 255), "scissors": (0, 200, 0), "hemostat": (255, 80, 0), "pliers": (200, 200, 200)}


def draw(frame: np.ndarray, boxes: list[Box], conf_min: float = CONF_MIN) -> np.ndarray:
    out = frame.copy()
    for b in boxes:
        bgr = CLASS_BGR.get(b.name, (0, 255, 255))
        thick = 2 if b.conf >= conf_min else 1
        xa, ya, xb, yb = (int(v) for v in b.xyxy)
        cv2.rectangle(out, (xa, ya), (xb, yb), bgr, thick)
        cv2.putText(out, f"{b.name} {b.conf:.2f}", (xa, max(ya - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr,
                    thick)
    return out
