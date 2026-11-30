"""Model 2: hand state (MediaPipe + MLP)."""
from enum import Enum


class HandState(Enum):
    READY = "ready"
    NOT_READY = "not ready"
    OUT_OF_ZONE = "out of zone"


class HandEstimator:
    def __call__(self, frame) -> tuple[HandState, tuple[float, float] | None]:
        """Return the hand state and its position in pixels."""
        raise NotImplementedError
