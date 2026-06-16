"""Record a human-played episode (screen frames + the action taken on each
tick) for later behavioral-cloning pretraining.

Usage:
    python scripts/record_demo.py --seconds 120 --out data/demos/ep001.npz

Run it while you play Bedwars normally. It samples your keyboard/mouse state
at the configured FPS and labels each captured frame with a single discrete
action (see HumanActionTracker below for the priority order used to collapse
simultaneous inputs into one label). Press Ctrl+C to stop early and still
save what was recorded.
"""

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bedwars_ai.actions import Action
from bedwars_ai.capture import ScreenCapturer
from bedwars_ai.config import CaptureConfig, DEMO_DIR, EnvConfig


class HumanActionTracker:
    """Collapses live keyboard/mouse state into one Action per tick."""

    _MOVE_KEYS = {"w": Action.FORWARD, "s": Action.BACKWARD, "a": Action.LEFT, "d": Action.RIGHT}

    def __init__(self, turn_threshold: int = 20):
        from pynput import keyboard, mouse

        self._mouse_button = mouse.Button
        self._pressed_keys: set[str] = set()
        self._space_pressed = False
        self._click_queue: queue.Queue = queue.Queue()
        self._mouse_dx_accum = 0
        self._last_pos: tuple[int, int] | None = None
        self._turn_threshold = turn_threshold

        self._keyboard_listener = keyboard.Listener(on_press=self._on_key_press, on_release=self._on_key_release)
        self._mouse_listener = mouse.Listener(on_click=self._on_click, on_move=self._on_move)
        self._keyboard_key = keyboard.Key

    def start(self) -> None:
        self._keyboard_listener.start()
        self._mouse_listener.start()

    def stop(self) -> None:
        self._keyboard_listener.stop()
        self._mouse_listener.stop()

    def _on_key_press(self, key) -> None:
        char = getattr(key, "char", None)
        if char in self._MOVE_KEYS:
            self._pressed_keys.add(char)
        elif key == self._keyboard_key.space:
            self._space_pressed = True

    def _on_key_release(self, key) -> None:
        char = getattr(key, "char", None)
        if char in self._MOVE_KEYS:
            self._pressed_keys.discard(char)
        elif key == self._keyboard_key.space:
            self._space_pressed = False

    def _on_click(self, x, y, button, pressed) -> None:
        if pressed:
            self._click_queue.put(button)

    def _on_move(self, x, y) -> None:
        if self._last_pos is not None:
            self._mouse_dx_accum += x - self._last_pos[0]
        self._last_pos = (x, y)

    def sample(self) -> Action:
        while not self._click_queue.empty():
            button = self._click_queue.get_nowait()
            if button == self._mouse_button.left:
                return Action.ATTACK
            if button == self._mouse_button.right:
                return Action.PLACE_BLOCK

        if self._space_pressed:
            return Action.JUMP

        for char, action in self._MOVE_KEYS.items():
            if char in self._pressed_keys:
                self._mouse_dx_accum = 0
                return action

        dx, self._mouse_dx_accum = self._mouse_dx_accum, 0
        if dx > self._turn_threshold:
            return Action.TURN_RIGHT
        if dx < -self._turn_threshold:
            return Action.TURN_LEFT
        return Action.NO_OP


def record(seconds: float, out_path: Path, fps: int, capture_cfg: CaptureConfig) -> None:
    capturer = ScreenCapturer(monitor_index=capture_cfg.monitor_index, region=capture_cfg.region)
    tracker = HumanActionTracker()
    tracker.start()

    frames: list[np.ndarray] = []
    actions: list[int] = []
    frame_interval = 1.0 / fps
    deadline = time.time() + seconds

    print(f"Recording for {seconds:.0f}s at {fps} FPS. Press Ctrl+C to stop early.")
    try:
        while time.time() < deadline:
            start = time.time()
            frame = capturer.grab()
            action = tracker.sample()
            frames.append(frame)
            actions.append(int(action))
            elapsed = time.time() - start
            time.sleep(max(0.0, frame_interval - elapsed))
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        tracker.stop()
        capturer.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, frames=np.stack(frames), actions=np.array(actions, dtype=np.int64))
    print(f"Saved {len(frames)} frames to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=DEMO_DIR / f"demo_{int(time.time())}.npz")
    parser.add_argument("--fps", type=int, default=EnvConfig().fps)
    parser.add_argument("--monitor-index", type=int, default=CaptureConfig().monitor_index)
    args = parser.parse_args()

    capture_cfg = CaptureConfig(monitor_index=args.monitor_index)
    record(args.seconds, args.out, args.fps, capture_cfg)


if __name__ == "__main__":
    main()
