"""Train Model 2 (hand state MLP).

Input: 63 values (21 landmarks x, y, z) per frame.
Output: ready / not ready / out of zone.
The train/val/test split must be done by session.
"""
from sklearn.neural_network import MLPClassifier


def build_model() -> MLPClassifier:
    return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=0)


def main() -> None:
    raise NotImplementedError("The landmark dataset is missing")


if __name__ == "__main__":
    main()
