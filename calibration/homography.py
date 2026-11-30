"""Homography: pixels to robot coordinates (known plane)."""


class Homography:
    def __call__(self, point: tuple[float, float]) -> tuple[float, float]:
        raise NotImplementedError
