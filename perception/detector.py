"""Model 1: instrument detector (YOLO)."""
from dataclasses import dataclass


@dataclass
class Detection:
    name: str
    conf: float
    center: tuple[float, float]  # pixels


class InstrumentDetector:
    def __call__(self, frame) -> list[Detection]:
        raise NotImplementedError
