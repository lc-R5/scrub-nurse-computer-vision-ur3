"""UR3 and gripper control."""


class RobotController:
    def pick(self, position: tuple[float, float]) -> None:
        raise NotImplementedError

    def deliver(self, position: tuple[float, float]) -> None:
        raise NotImplementedError
