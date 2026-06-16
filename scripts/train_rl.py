"""Train the policy with PPO against a live Bedwars match.

Capture the game window's region/monitor ahead of time, start a match, then
run this script. While it's running you can press '+' / '-' (configurable)
to shape reward in real time -- see bedwars_ai.reward.ManualRewardChannel.

Usage:
    python scripts/train_rl.py --init checkpoints/bc.pt --updates 200
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bedwars_ai.actions import NUM_ACTIONS
from bedwars_ai.capture import ScreenCapturer
from bedwars_ai.config import CaptureConfig, CHECKPOINT_DIR, EnvConfig, LOG_DIR, PPOConfig
from bedwars_ai.controller import ActionController
from bedwars_ai.env import BedwarsEnv
from bedwars_ai.model import ActorCriticCNN
from bedwars_ai.ppo import RolloutBuffer, ppo_update
from bedwars_ai.reward import CompositeReward, DeathScreenDetector, ManualRewardChannel, SurvivalReward


def build_env(env_cfg: EnvConfig, capture_cfg: CaptureConfig, death_template: Path | None) -> BedwarsEnv:
    capturer = ScreenCapturer(monitor_index=capture_cfg.monitor_index, region=capture_cfg.region)
    controller = ActionController(hold_seconds=env_cfg.action_hold_seconds, turn_pixels=env_cfg.turn_pixels)
    manual_reward = ManualRewardChannel()
    manual_reward.start_keyboard_listener()
    reward_fn = CompositeReward(
        [
            SurvivalReward(),
            DeathScreenDetector(death_template),
            manual_reward,
        ]
    )
    return BedwarsEnv(
        capturer,
        controller,
        reward_fn,
        frame_width=env_cfg.frame_width,
        frame_height=env_cfg.frame_height,
        frame_stack=env_cfg.frame_stack,
        grayscale=env_cfg.grayscale,
        fps=env_cfg.fps,
        max_episode_steps=env_cfg.max_episode_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=None, help="BC checkpoint to warm-start from")
    parser.add_argument("--resume", type=Path, default=None, help="PPO checkpoint to resume from")
    parser.add_argument("--updates", type=int, default=PPOConfig().total_updates)
    parser.add_argument("--rollout-steps", type=int, default=PPOConfig().rollout_steps)
    parser.add_argument("--death-template", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--monitor-index", type=int, default=CaptureConfig().monitor_index)
    args = parser.parse_args()

    env_cfg = EnvConfig()
    ppo_cfg = PPOConfig(rollout_steps=args.rollout_steps, total_updates=args.updates)
    capture_cfg = CaptureConfig(monitor_index=args.monitor_index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = build_env(env_cfg, capture_cfg, args.death_template)
    policy = ActorCriticCNN(env_cfg.obs_channels, NUM_ACTIONS, env_cfg.frame_height, env_cfg.frame_width).to(device)

    if args.resume is not None:
        policy.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed PPO weights from {args.resume}")
    elif args.init is not None:
        policy.load_state_dict(torch.load(args.init, map_location=device))
        print(f"Warm-started from behavioral-cloning weights {args.init}")

    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.learning_rate)
    buffer = RolloutBuffer(ppo_cfg.rollout_steps, env.observation_space.shape, device)
    writer = SummaryWriter(log_dir=str(LOG_DIR / f"ppo_{int(time.time())}"))

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    obs, _ = env.reset()

    try:
        for update in range(1, ppo_cfg.total_updates + 1):
            buffer.reset()
            episode_reward = 0.0
            episode_rewards = []

            for _ in range(ppo_cfg.rollout_steps):
                obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
                action, log_prob, value = policy.act(obs_tensor)
                next_obs, reward, terminated, truncated, _ = env.step(action.item())

                buffer.add(obs, action.item(), log_prob.item(), value.item(), reward, terminated)
                episode_reward += reward
                global_step += 1

                if terminated or truncated:
                    episode_rewards.append(episode_reward)
                    writer.add_scalar("episode/reward", episode_reward, global_step)
                    episode_reward = 0.0
                    obs, _ = env.reset()
                else:
                    obs = next_obs

            with torch.no_grad():
                last_value = policy.forward(torch.as_tensor(obs, device=device).unsqueeze(0))[1].item()

            batch = buffer.get_tensors(last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)
            stats = ppo_update(
                policy,
                optimizer,
                batch,
                clip_range=ppo_cfg.clip_range,
                value_coef=ppo_cfg.value_coef,
                entropy_coef=ppo_cfg.entropy_coef,
                max_grad_norm=ppo_cfg.max_grad_norm,
                update_epochs=ppo_cfg.update_epochs,
                minibatch_size=ppo_cfg.minibatch_size,
            )
            for key, value in stats.items():
                writer.add_scalar(f"train/{key}", value, update)

            mean_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else float("nan")
            print(
                f"update {update:4d}/{ppo_cfg.total_updates}  "
                f"mean_episode_reward={mean_reward:.3f}  "
                f"policy_loss={stats['policy_loss']:.4f}  value_loss={stats['value_loss']:.4f}"
            )

            if update % ppo_cfg.checkpoint_every == 0:
                ckpt_path = args.checkpoint_dir / f"ppo_update{update}.pt"
                torch.save(policy.state_dict(), ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")
    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    main()
