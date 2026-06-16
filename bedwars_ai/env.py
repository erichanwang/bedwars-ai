"""Gymnasium environment wrapping screen capture, input control, and reward
into the standard reset()/step() interface so PPO (or any RL/IL algorithm)
can train against live Bedwars gameplay.
"""

import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .actions import Action, NUM_ACTIONS
from .interfaces import ActionSink, FrameSource, RewardComponent
from .preprocessing import FrameStacker, hwc_to_chw, to_observation


class BedwarsEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        capturer: FrameSource,
        controller: ActionSink,
        reward_fn: RewardComponent,
        *,
        frame_width: int = 84,
        frame_height: int = 84,
        frame_stack: int = 4,
        grayscale: bool = False,
        fps: int = 10,
        max_episode_steps: int = 4500,
    ):
        super().__init__()
        self._capturer = capturer
        self._controller = controller
        self._reward_fn = reward_fn
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._grayscale = grayscale
        self._channels = 1 if grayscale else 3
        self._frame_interval = 1.0 / fps
        self._max_steps = max_episode_steps
        self._step_count = 0

        self._stacker = FrameStacker(frame_stack, frame_height, frame_width, self._channels)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(frame_stack * self._channels, frame_height, frame_width),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

    def _observe(self, frame: np.ndarray, *, is_reset: bool) -> np.ndarray:
        processed = to_observation(frame, self._frame_width, self._frame_height, self._grayscale)
        frame_chw = hwc_to_chw(processed)
        return self._stacker.reset(frame_chw) if is_reset else self._stacker.push(frame_chw)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self._reward_fn.reset()
        frame = self._capturer.grab()
        obs = self._observe(frame, is_reset=True)
        return obs, {}

    def step(self, action: int):
        start = time.time()
        self._controller.execute(Action(int(action)))

        elapsed = time.time() - start
        time.sleep(max(0.0, self._frame_interval - elapsed))

        frame = self._capturer.grab()
        reward, terminated = self._reward_fn.compute(frame)
        obs = self._observe(frame, is_reset=False)

        self._step_count += 1
        truncated = self._step_count >= self._max_steps
        return obs, reward, terminated, truncated, {}

    def close(self):
        close = getattr(self._capturer, "close", None)
        if close is not None:
            close()
