"""Frame preprocessing and temporal frame-stacking for the policy's observation."""

import cv2
import numpy as np


def to_observation(frame: np.ndarray, width: int, height: int, grayscale: bool) -> np.ndarray:
    """Resize an HxWx3 RGB uint8 frame and scale to float32 in [0, 1], HWC layout."""
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    if grayscale:
        resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        resized = resized[..., None]
    return resized.astype(np.float32) / 255.0


def hwc_to_chw(frame: np.ndarray) -> np.ndarray:
    return np.transpose(frame, (2, 0, 1))


class FrameStacker:
    """Maintains a sliding window of the last `num_frames` preprocessed frames,
    stacked along the channel axis (CHW), mirroring the classic Atari frame-stack.
    """

    def __init__(self, num_frames: int, height: int, width: int, channels: int):
        self.num_frames = num_frames
        self.channels = channels
        self._buffer = np.zeros((num_frames * channels, height, width), dtype=np.float32)

    def reset(self, frame_chw: np.ndarray) -> np.ndarray:
        self._buffer[:] = np.tile(frame_chw, (self.num_frames, 1, 1))
        return self._buffer.copy()

    def push(self, frame_chw: np.ndarray) -> np.ndarray:
        self._buffer = np.roll(self._buffer, -self.channels, axis=0)
        self._buffer[-self.channels:] = frame_chw
        return self._buffer.copy()
