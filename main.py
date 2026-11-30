"""Assemble all modules in one loop."""
import cv2

from calibration.homography import Homography
from command.reader import CommandReader
from decision.state_machine import StateMachine
from perception.detector import InstrumentDetector
from perception.hand import HandEstimator
from robot.controller import RobotController


def is_delivered(frame) -> bool:
    """Visually verify that the instrument has been delivered."""
    raise NotImplementedError


def main() -> None:
    camera = cv2.VideoCapture(0)
    detector = InstrumentDetector()
    hand = HandEstimator()
    machine = StateMachine(CommandReader(), Homography(), RobotController(), is_delivered)

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            hand_state, hand_position = hand(frame)
            machine.step(frame, detector(frame), hand_state, hand_position)
    finally:
        camera.release()


if __name__ == "__main__":
    main()
