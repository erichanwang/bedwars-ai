"""Pretrain the policy's action head via behavioral cloning on recorded
demonstrations (scripts/record_demo.py). This gives PPO a sane starting
policy instead of exploring randomly inside a live Bedwars match.

Usage:
    python scripts/train_bc.py --demo-dir data/demos --out checkpoints/bc.pt
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bedwars_ai.actions import NUM_ACTIONS
from bedwars_ai.config import BCConfig, CHECKPOINT_DIR, DEMO_DIR, EnvConfig
from bedwars_ai.dataset import DemoDataset
from bedwars_ai.model import ActorCriticCNN


def train(demo_dir: Path, out_path: Path, env_cfg: EnvConfig, bc_cfg: BCConfig, device: torch.device) -> None:
    dataset = DemoDataset(
        demo_dir,
        frame_width=env_cfg.frame_width,
        frame_height=env_cfg.frame_height,
        grayscale=env_cfg.grayscale,
        frame_stack=env_cfg.frame_stack,
    )
    val_size = max(1, int(0.1 * len(dataset)))
    train_set, val_set = random_split(dataset, [len(dataset) - val_size, val_size])
    train_loader = DataLoader(train_set, batch_size=bc_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=bc_cfg.batch_size)

    policy = ActorCriticCNN(
        env_cfg.obs_channels, NUM_ACTIONS, env_cfg.frame_height, env_cfg.frame_width
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=bc_cfg.learning_rate)

    for epoch in range(1, bc_cfg.epochs + 1):
        policy.train()
        train_loss = 0.0
        for obs, actions in train_loader:
            obs, actions = obs.to(device), actions.to(device)
            logits, _ = policy(obs)
            loss = torch.nn.functional.cross_entropy(logits, actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * obs.size(0)
        train_loss /= len(train_set)

        policy.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for obs, actions in val_loader:
                obs, actions = obs.to(device), actions.to(device)
                logits, _ = policy(obs)
                correct += (logits.argmax(dim=-1) == actions).sum().item()
                total += obs.size(0)
        val_acc = correct / max(total, 1)
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_acc={val_acc:.3f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out_path)
    print(f"Saved pretrained weights to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DIR)
    parser.add_argument("--out", type=Path, default=CHECKPOINT_DIR / "bc.pt")
    parser.add_argument("--epochs", type=int, default=BCConfig().epochs)
    parser.add_argument("--batch-size", type=int, default=BCConfig().batch_size)
    parser.add_argument("--lr", type=float, default=BCConfig().learning_rate)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_cfg = BCConfig(learning_rate=args.lr, batch_size=args.batch_size, epochs=args.epochs)
    train(args.demo_dir, args.out, EnvConfig(), bc_cfg, device)


if __name__ == "__main__":
    main()
