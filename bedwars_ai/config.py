"""Central configuration for capture, environment, and training hyperparameters."""

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
DEMO_DIR = REPO_ROOT / "data" / "demos"
LOG_DIR = REPO_ROOT / "runs"


@dataclass(frozen=True)
class CaptureConfig:
    monitor_index: int = 1
    # (left, top, width, height) - overrides monitor_index when set.
    region: tuple | None = None


@dataclass(frozen=True)
class EnvConfig:
    frame_width: int = 84
    frame_height: int = 84
    frame_stack: int = 4
    grayscale: bool = False  # color carries team/bed information in Bedwars
    fps: int = 10
    action_hold_seconds: float = 0.1
    turn_pixels: int = 30
    max_episode_steps: int = 4500  # ~7.5 minutes at 10 fps

    @property
    def channels(self) -> int:
        return 1 if self.grayscale else 3

    @property
    def obs_channels(self) -> int:
        return self.frame_stack * self.channels


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    minibatch_size: int = 256
    update_epochs: int = 4
    total_updates: int = 500
    checkpoint_every: int = 10


@dataclass(frozen=True)
class BCConfig:
    learning_rate: float = 1e-4
    batch_size: int = 64
    epochs: int = 20
