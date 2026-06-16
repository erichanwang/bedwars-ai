import numpy as np

from bedwars_ai.preprocessing import FrameStacker, hwc_to_chw, to_observation


def test_to_observation_rgb_shape_and_range():
    frame = np.random.randint(0, 256, size=(600, 800, 3), dtype=np.uint8)
    obs = to_observation(frame, width=84, height=84, grayscale=False)
    assert obs.shape == (84, 84, 3)
    assert obs.dtype == np.float32
    assert obs.min() >= 0.0 and obs.max() <= 1.0


def test_to_observation_grayscale_shape():
    frame = np.random.randint(0, 256, size=(600, 800, 3), dtype=np.uint8)
    obs = to_observation(frame, width=84, height=84, grayscale=True)
    assert obs.shape == (84, 84, 1)


def test_hwc_to_chw():
    frame = np.zeros((84, 84, 3), dtype=np.float32)
    chw = hwc_to_chw(frame)
    assert chw.shape == (3, 84, 84)


def test_frame_stacker_reset_fills_all_slots_with_same_frame():
    stacker = FrameStacker(num_frames=4, height=84, width=84, channels=3)
    frame = np.full((3, 84, 84), 0.5, dtype=np.float32)
    stacked = stacker.reset(frame)
    assert stacked.shape == (12, 84, 84)
    for i in range(4):
        np.testing.assert_array_equal(stacked[i * 3 : (i + 1) * 3], frame)


def test_frame_stacker_push_slides_window():
    stacker = FrameStacker(num_frames=2, height=2, width=2, channels=1)
    first = np.full((1, 2, 2), 1.0, dtype=np.float32)
    second = np.full((1, 2, 2), 2.0, dtype=np.float32)
    stacker.reset(first)
    stacked = stacker.push(second)
    np.testing.assert_array_equal(stacked[0:1], first)
    np.testing.assert_array_equal(stacked[1:2], second)
