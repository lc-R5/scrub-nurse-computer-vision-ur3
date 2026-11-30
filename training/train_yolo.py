"""Train Model 1 (YOLO) on the custom 10-class dataset."""
from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolo11n.pt")  # pretrained starting model
    model.train(data="instruments.yaml", epochs=100,
                degrees=15, hsv_v=0.4)  # data augmentation
    model.val(split="test")  # mAP, precision, recall


if __name__ == "__main__":
    main()
