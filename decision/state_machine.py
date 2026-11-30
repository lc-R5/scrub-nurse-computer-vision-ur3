"""Delivery state machine."""
from enum import Enum, auto

from perception.hand import HandState

CONFIDENCE_THRESHOLD = 0.5  # provisional: tune with validation data


class State(Enum):
    WAIT_COMMAND = auto()
    LOCATE = auto()
    PICK = auto()
    WAIT_HAND = auto()
    VERIFY = auto()
    ERROR = auto()


class StateMachine:
    def __init__(self, command, homography, robot, is_delivered,
                 threshold: float = CONFIDENCE_THRESHOLD):
        self.command = command
        self.homography = homography
        self.robot = robot
        self.is_delivered = is_delivered
        self.threshold = threshold
        self.state = State.WAIT_COMMAND
        self.target = None
        self.position = None

    def step(self, frame, instruments, hand_state, hand_position) -> State:
        if self.state is State.WAIT_COMMAND:
            self.target = self.command.read()
            if self.target is not None:
                self.state = State.LOCATE

        elif self.state is State.LOCATE:
            matches = [d for d in instruments if d.name == self.target]
            best = max(matches, key=lambda d: d.conf, default=None)
            if best is None or best.conf < self.threshold:
                self.state = State.ERROR  # missing or uncertain
            else:
                self.position = self.homography(best.center)
                self.state = State.PICK

        elif self.state is State.PICK:
            self.robot.pick(self.position)
            self.state = State.WAIT_HAND

        elif self.state is State.WAIT_HAND:
            if hand_state is HandState.READY and hand_position is not None:
                self.robot.deliver(self.homography(hand_position))
                self.state = State.VERIFY

        elif self.state is State.VERIFY:
            delivered = self.is_delivered(frame)
            self.state = State.WAIT_COMMAND if delivered else State.ERROR

        elif self.state is State.ERROR:
            # Provisional: recovery still to be defined (alert, retry, return).
            self.target = self.position = None
            self.state = State.WAIT_COMMAND

        return self.state
