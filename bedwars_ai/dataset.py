"""Dataset of recorded human demonstrations (frames + actions) for
behavioral-cloning pretraining of the policy, recorded by scripts/record_demo.py.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import hwc_to_chw, to_observation


class DemoDataset(Dataset):
    """Each .npz file holds one episode: 'frames' (N, H, W, 3) uint8 RGB and
    'actions' (N,) int64. Samples are individual (frame_stack, action) pairs,
    where the stack is built by looking back within the same episode.
    """

    def __init__(
        self,
        demo_dir: str | Path,
        frame_width: int = 84,
        frame_height: int = 84,
        grayscale: bool = False,
        frame_stack: int = 4,
    ):
        self._files = sorted(Path(demo_dir).glob("*.npz"))
        if not self._files:
            raise FileNotFoundError(f"No demo files (*.npz) found in {demo_dir}")
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._grayscale = grayscale
        self._frame_stack = frame_stack
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        self._index: list[tuple[int, int]] = []
        for file_idx, path in enumerate(self._files):
            with np.load(path) as data:
                n = len(data["actions"])
            self._index.extend((file_idx, local_idx) for local_idx in range(n))

    def _load(self, file_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if file_idx not in self._cache:
            with np.load(self._files[file_idx]) as data:
                self._cache[file_idx] = (data["frames"], data["actions"])
        return self._cache[file_idx]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        file_idx, local_idx = self._index[idx]
        frames, actions = self._load(file_idx)

        stacked = []
        for k in range(self._frame_stack):
            j = max(0, local_idx - self._frame_stack + 1 + k)
            obs = to_observation(frames[j], self._frame_width, self._frame_height, self._grayscale)
            stacked.append(hwc_to_chw(obs))
        obs = np.concatenate(stacked, axis=0)

        return torch.from_numpy(obs), torch.tensor(actions[local_idx], dtype=torch.long)
