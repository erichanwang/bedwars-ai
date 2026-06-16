import numpy as np

from bedwars_ai.dataset import DemoDataset


def write_demo(path, n_frames=5):
    frames = np.random.randint(0, 256, size=(n_frames, 64, 64, 3), dtype=np.uint8)
    actions = np.arange(n_frames, dtype=np.int64) % 10
    np.savez_compressed(path, frames=frames, actions=actions)


def test_dataset_length_and_item_shapes(tmp_path):
    write_demo(tmp_path / "ep1.npz", n_frames=5)
    write_demo(tmp_path / "ep2.npz", n_frames=3)

    dataset = DemoDataset(tmp_path, frame_width=16, frame_height=16, grayscale=False, frame_stack=4)
    assert len(dataset) == 8

    obs, action = dataset[0]
    assert obs.shape == (12, 16, 16)
    assert action.dtype == __import__("torch").long
    assert 0 <= action.item() < 10


def test_dataset_raises_when_no_files(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        DemoDataset(tmp_path)
