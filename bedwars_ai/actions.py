"""Discrete action space shared by data recording, training, and inference."""

from enum import IntEnum


class Action(IntEnum):
    NO_OP = 0
    FORWARD = 1
    BACKWARD = 2
    LEFT = 3
    RIGHT = 4
    JUMP = 5
    ATTACK = 6
    PLACE_BLOCK = 7
    TURN_LEFT = 8
    TURN_RIGHT = 9


NUM_ACTIONS = len(Action)
ACTION_NAMES = {action.value: action.name.lower() for action in Action}
