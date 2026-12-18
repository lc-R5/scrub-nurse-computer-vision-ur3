"""MediaPipe Hand Landmarker (Tasks API) wrapper: frame -> 21 landmarks in pixels.

MediaPipe >= 0.10.30 no longer ships the old `mp.solutions.hands`; the Tasks API needs a
model file, downloaded once (7.8 MB) from Google to hand_pose/model/hand_landmarker.task.

Install in a SEPARATE environment (mediapipe pulls opencv-contrib-python, which would
replace the OpenCV 5.1 of the main .venv):
    python3 -m venv .venv-hand && source .venv-hand/bin/activate
    pip install -r hand_pose/requirements.txt
"""
import time
import urllib.request
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "model" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/latest/hand_landmarker.task")


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the MediaPipe hand model to {path} ...")
        with urllib.request.urlopen(MODEL_URL, timeout=60) as r:
            data = r.read()
        if len(data) < 1_000_000:
            raise SystemExit(f"Download failed (got {len(data)} bytes). Download it by hand:\n  {MODEL_URL}")
        path.write_bytes(data)
    return path


class HandLandmarker:
    def __init__(self, model: Path = MODEL_PATH, num_hands: int = 1, min_conf: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_model(Path(model)))),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.t0 = time.monotonic()
        self.last_ms = -1

    def __call__(self, frame_bgr: np.ndarray) -> list[dict]:
        """[{"landmarks": (21, 2) pixels, "handedness": "Left"/"Right", "score": float}, ...]"""
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ms = int((time.monotonic() - self.t0) * 1000)
        ms = max(ms, self.last_ms + 1)  # VIDEO mode needs strictly increasing timestamps
        self.last_ms = ms
        res = self.landmarker.detect_for_video(image, ms)
        h, w = frame_bgr.shape[:2]
        hands = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float64)
            hands.append({"landmarks": pts, "handedness": hd[0].category_name, "score": float(hd[0].score)})
        return hands

    def close(self):
        self.landmarker.close()
