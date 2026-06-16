"""Actor-critic CNN policy shared by behavioral cloning and PPO."""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCriticCNN(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, frame_height: int = 84, frame_width: int = 84):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, frame_height, frame_width)
            n_flatten = self.backbone(dummy).shape[1]

        self.shared = nn.Sequential(nn.Linear(n_flatten, 512), nn.ReLU(inplace=True))
        self.actor = nn.Linear(512, num_actions)
        self.critic = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(self.backbone(x))
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def act(self, x: torch.Tensor, deterministic: bool = False):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(self, x: torch.Tensor, actions: torch.Tensor):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value
