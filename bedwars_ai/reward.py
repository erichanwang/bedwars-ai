"""Reward signal for live training.

Bedwars exposes no API for score/health, so the reward is composed from a few
cheap, pluggable signals instead of a single ground-truth function:

- SurvivalReward: a small constant per step, so standing still and dying isn't
  free.
- DeathScreenDetector: template-matches a captured "you died / respawn" screen
  to detect episode end and apply a penalty.
- ManualRewardChannel: lets a human supervisor inject +1/-1 reward in real time
  via hotkeys while watching the agent play (human-in-the-loop shaping), which
  is what makes this trainable at all without reading the game's memory/HUD.

Components are combined with CompositeReward. Each implements the
RewardComponent protocol: reset() and compute(frame) -> (reward, done).
"""

import queue
import threading
from pathlib import Path

import cv2
import numpy as np


class SurvivalReward:
    def __init__(self, reward_per_step: float = 0.01):
        self._reward_per_step = reward_per_step

    def reset(self) -> None:
        pass

    def compute(self, frame: np.ndarray) -> tuple[float, bool]:
        return self._reward_per_step, False


class DeathScreenDetector:
    """Detects a death/respawn screen via normalized template matching against
    a reference screenshot (e.g. data/templates/death_screen.png), captured
    once by the user from their own client.
    """

    def __init__(self, template_path: str | Path | None, threshold: float = 0.85, penalty: float = -1.0):
        self._threshold = threshold
        self._penalty = penalty
        self._template = None
        if template_path is not None and Path(template_path).exists():
            template_bgr = cv2.imread(str(template_path))
            if template_bgr is not None:
                self._template = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)

    def reset(self) -> None:
        pass

    def compute(self, frame: np.ndarray) -> tuple[float, bool]:
        if self._template is None:
            return 0.0, False
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        th, tw = self._template.shape
        if gray.shape[0] < th or gray.shape[1] < tw:
            return 0.0, False
        result = cv2.matchTemplate(gray, self._template, cv2.TM_CCOEFF_NORMED)
        if result.max() >= self._threshold:
            return self._penalty, True
        return 0.0, False


class ManualRewardChannel:
    """Human-in-the-loop reward shaping. Call `push` directly (e.g. in tests),
    or use `start_keyboard_listener` to bind hotkeys while training live.
    """

    def __init__(self, positive_value: float = 1.0, negative_value: float = -1.0):
        self._positive_value = positive_value
        self._negative_value = negative_value
        self._queue: queue.Queue[float] = queue.Queue()
        self._listener = None

    def push(self, value: float) -> None:
        self._queue.put(value)

    def start_keyboard_listener(self, positive_key: str = "+", negative_key: str = "-"):
        from pynput import keyboard

        def on_press(key):
            char = getattr(key, "char", None)
            if char == positive_key:
                self.push(self._positive_value)
            elif char == negative_key:
                self.push(self._negative_value)

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.start()
        return self._listener

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def reset(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()

    def compute(self, frame: np.ndarray) -> tuple[float, bool]:
        total = 0.0
        while not self._queue.empty():
            total += self._queue.get_nowait()
        return total, False


class CompositeReward:
    def __init__(self, components):
        self._components = list(components)

    def reset(self) -> None:
        for component in self._components:
            component.reset()

    def compute(self, frame: np.ndarray) -> tuple[float, bool]:
        total_reward = 0.0
        done = False
        for component in self._components:
            reward, component_done = component.compute(frame)
            total_reward += reward
            done = done or component_done
        return total_reward, done
