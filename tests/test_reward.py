import numpy as np
import pytest

from bedwars_ai.reward import CompositeReward, DeathScreenDetector, ManualRewardChannel, SurvivalReward


def test_survival_reward_is_constant_and_never_done():
    reward_fn = SurvivalReward(reward_per_step=0.05)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    reward, done = reward_fn.compute(frame)
    assert reward == 0.05
    assert done is False


def test_death_screen_detector_without_template_is_inert():
    detector = DeathScreenDetector(template_path=None)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    reward, done = detector.compute(frame)
    assert reward == 0.0
    assert done is False


def test_death_screen_detector_matches_saved_template(tmp_path):
    import cv2

    rng = np.random.default_rng(0)
    full_frame = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    template_region = full_frame[10:30, 10:30]

    template_path = tmp_path / "death.png"
    cv2.imwrite(str(template_path), cv2.cvtColor(template_region, cv2.COLOR_RGB2BGR))

    detector = DeathScreenDetector(template_path=template_path, threshold=0.9, penalty=-2.0)
    reward, done = detector.compute(full_frame)
    assert done is True
    assert reward == -2.0


def test_death_screen_detector_no_match_on_unrelated_frame(tmp_path):
    import cv2

    rng = np.random.default_rng(1)
    template = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    template_path = tmp_path / "death.png"
    cv2.imwrite(str(template_path), cv2.cvtColor(template, cv2.COLOR_RGB2BGR))

    detector = DeathScreenDetector(template_path=template_path, threshold=0.9)
    unrelated_frame = np.zeros((64, 64, 3), dtype=np.uint8)
    reward, done = detector.compute(unrelated_frame)
    assert done is False
    assert reward == 0.0


def test_manual_reward_channel_accumulates_and_drains():
    channel = ManualRewardChannel(positive_value=1.0, negative_value=-1.0)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    channel.push(1.0)
    channel.push(1.0)
    channel.push(-1.0)
    reward, done = channel.compute(frame)
    assert reward == 1.0
    assert done is False

    # queue should be drained after compute()
    reward_again, _ = channel.compute(frame)
    assert reward_again == 0.0


def test_composite_reward_sums_and_ors_done():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    a = SurvivalReward(reward_per_step=1.0)

    class DoneAfterOne:
        def __init__(self):
            self.calls = 0

        def reset(self):
            self.calls = 0

        def compute(self, frame):
            self.calls += 1
            return 0.5, self.calls >= 1

    composite = CompositeReward([a, DoneAfterOne()])
    reward, done = composite.compute(frame)
    assert reward == pytest.approx(1.5)
    assert done is True
