import numpy as np

from bedwars_ai.actions import Action, NUM_ACTIONS
from bedwars_ai.env import BedwarsEnv


class FakeCapturer:
    def __init__(self):
        self.calls = 0

    def grab(self) -> np.ndarray:
        self.calls += 1
        return np.full((64, 64, 3), fill_value=self.calls % 256, dtype=np.uint8)


class FakeController:
    def __init__(self):
        self.executed = []

    def execute(self, action: Action) -> None:
        self.executed.append(action)


class FakeReward:
    def __init__(self, reward=1.0, done_on_step=None):
        self.reward = reward
        self.done_on_step = done_on_step
        self.steps = 0
        self.was_reset = False

    def reset(self) -> None:
        self.was_reset = True
        self.steps = 0

    def compute(self, frame):
        self.steps += 1
        done = self.steps == self.done_on_step
        return self.reward, done


def make_env(**kwargs):
    capturer = FakeCapturer()
    controller = FakeController()
    reward_fn = FakeReward(**kwargs)
    env = BedwarsEnv(
        capturer,
        controller,
        reward_fn,
        frame_width=16,
        frame_height=16,
        frame_stack=2,
        grayscale=False,
        fps=10_000,  # avoid real sleeping in tests
        max_episode_steps=3,
    )
    return env, capturer, controller, reward_fn


def test_observation_space_matches_config():
    env, *_ = make_env()
    assert env.observation_space.shape == (6, 16, 16)
    assert env.action_space.n == NUM_ACTIONS


def test_reset_returns_correctly_shaped_obs_and_resets_reward():
    env, _, _, reward_fn = make_env()
    obs, info = env.reset()
    assert obs.shape == (6, 16, 16)
    assert reward_fn.was_reset is True
    assert info == {}


def test_step_executes_action_and_returns_reward():
    env, _, controller, _ = make_env(reward=2.5)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(Action.FORWARD)
    assert controller.executed == [Action.FORWARD]
    assert reward == 2.5
    assert terminated is False
    assert truncated is False
    assert obs.shape == (6, 16, 16)


def test_truncates_after_max_episode_steps():
    env, *_ = make_env()
    env.reset()
    for _ in range(2):
        _, _, terminated, truncated, _ = env.step(Action.NO_OP)
        assert truncated is False
    _, _, terminated, truncated, _ = env.step(Action.NO_OP)
    assert truncated is True


def test_terminates_when_reward_fn_signals_done():
    env, *_ = make_env(done_on_step=2)
    env.reset()
    _, _, terminated, _, _ = env.step(Action.NO_OP)
    assert terminated is False
    _, _, terminated, _, _ = env.step(Action.NO_OP)
    assert terminated is True
