"""Real input backend (keyboard/mouse), used outside of tests."""

import time

from pynput.keyboard import Controller as KeyboardController
from pynput.keyboard import Key
from pynput.mouse import Button
from pynput.mouse import Controller as MouseController

from .actions import Action

_KEY_MAP = {
    Action.FORWARD: "w",
    Action.BACKWARD: "s",
    Action.LEFT: "a",
    Action.RIGHT: "d",
}


class ActionController:
    def __init__(self, hold_seconds: float = 0.1, turn_pixels: int = 30):
        self._keyboard = KeyboardController()
        self._mouse = MouseController()
        self._hold_seconds = hold_seconds
        self._turn_pixels = turn_pixels

    def execute(self, action: Action) -> None:
        if action == Action.NO_OP:
            return
        if action in _KEY_MAP:
            self._tap_key(_KEY_MAP[action])
        elif action == Action.JUMP:
            self._tap_key(Key.space)
        elif action == Action.ATTACK:
            self._mouse.click(Button.left)
        elif action == Action.PLACE_BLOCK:
            self._mouse.click(Button.right)
        elif action == Action.TURN_LEFT:
            self._mouse.move(-self._turn_pixels, 0)
        elif action == Action.TURN_RIGHT:
            self._mouse.move(self._turn_pixels, 0)
        else:
            raise ValueError(f"Unhandled action: {action}")

    def _tap_key(self, key) -> None:
        self._keyboard.press(key)
        time.sleep(self._hold_seconds)
        self._keyboard.release(key)
