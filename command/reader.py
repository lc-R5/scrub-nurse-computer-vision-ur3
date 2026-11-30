"""Instrument request input (UR3 IO)."""


class CommandReader:
    def read(self) -> str | None:
        """Return the requested instrument name, or None if there is no request."""
        raise NotImplementedError
