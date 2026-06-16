"""Real screen capture backend, used outside of tests."""

import mss
import numpy as np


class ScreenCapturer:
    def __init__(self, monitor_index: int = 1, region: tuple[int, int, int, int] | None = None):
        self._sct = mss.mss()
        if region is not None:
            left, top, width, height = region
            self._monitor = {"left": left, "top": top, "width": width, "height": height}
        else:
            self._monitor = self._sct.monitors[monitor_index]

    def grab(self) -> np.ndarray:
        shot = self._sct.grab(self._monitor)
        bgra = np.asarray(shot)
        return np.ascontiguousarray(bgra[:, :, [2, 1, 0]])  # BGRA -> RGB

    def close(self) -> None:
        self._sct.close()
