"""Structural interfaces so the env/training loop can run against either the
real screen/input devices or fakes in tests, without importing platform-specific
backends (mss, pynput) outside of the modules that actually need them.
"""

from typing import Protocol

import numpy as np

from .actions import Action


class FrameSource(Protocol):
    def grab(self) -> np.ndarray:
        """Return an HxWx3 RGB uint8 frame."""
        ...


class ActionSink(Protocol):
    def execute(self, action: Action) -> None:
        ...


class RewardComponent(Protocol):
    def reset(self) -> None:
        ...

    def compute(self, frame: np.ndarray) -> tuple[float, bool]:
        """Return (reward, done) for the latest frame."""
        ...
