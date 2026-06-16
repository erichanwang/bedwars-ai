"""Run a trained policy live against Bedwars (inference only, no learning).

Usage:
    python scripts/play.py --checkpoint checkpoints/ppo_update200.pt
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bedwars_ai.actions import Action, NUM_ACTIONS
from bedwars_ai.capture import ScreenCapturer
from bedwars_ai.config import CaptureConfig, EnvConfig
from bedwars_ai.controller import ActionController
from bedwars_ai.model import ActorCriticCNN
from bedwars_ai.preprocessing import FrameStacker, hwc_to_chw, to_observation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--monitor-index", type=int, default=CaptureConfig().monitor_index)
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    env_cfg = EnvConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy = ActorCriticCNN(env_cfg.obs_channels, NUM_ACTIONS, env_cfg.frame_height, env_cfg.frame_width).to(device)
    policy.load_state_dict(torch.load(args.checkpoint, map_location=device))
    policy.eval()

    capturer = ScreenCapturer(monitor_index=args.monitor_index)
    controller = ActionController(hold_seconds=env_cfg.action_hold_seconds, turn_pixels=env_cfg.turn_pixels)
    stacker = FrameStacker(env_cfg.frame_stack, env_cfg.frame_height, env_cfg.frame_width, env_cfg.channels)

    frame_interval = 1.0 / env_cfg.fps
    frame = capturer.grab()
    obs = stacker.reset(hwc_to_chw(to_observation(frame, env_cfg.frame_width, env_cfg.frame_height, env_cfg.grayscale)))

    print("Playing. Press Ctrl+C to stop.")
    try:
        while True:
            start = time.time()
            obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = policy.act(obs_tensor, deterministic=args.deterministic)
            controller.execute(Action(action.item()))

            elapsed = time.time() - start
            time.sleep(max(0.0, frame_interval - elapsed))

            frame = capturer.grab()
            obs = stacker.push(hwc_to_chw(to_observation(frame, env_cfg.frame_width, env_cfg.frame_height, env_cfg.grayscale)))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        capturer.close()


if __name__ == "__main__":
    main()
